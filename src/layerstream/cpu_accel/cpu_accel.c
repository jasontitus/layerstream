// Zero-Metal Cross-Platform CPU Acceleration Kernels:
// - Apple Silicon / macOS: Arm64 NEON + SME2/AMX (Accelerate cblas_sgemm) + GCD + Mach VM
// - Linux x86_64 / arm64:  AVX2 / NEON + POSIX pthreads + /proc/meminfo + C11 tiled GEMM
// Compiled with -O3 -fno-fast-math -ffp-contract=off for 0-bit-diff IEEE-754 RNE parity.

#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(_GNU_SOURCE)
#define _GNU_SOURCE 1
#endif
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#define LS_HAS_NEON 1
#else
#define LS_HAS_NEON 0
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#define LS_HAS_AVX2 1
#else
#define LS_HAS_AVX2 0
#endif

#if defined(__APPLE__)
// ---------------------------------------------------------------------------
// Thread-local single-threaded BLAS init (1 SME2/AMX issuer per worker thread)
// Fixes MEDIUM-4: exact unsigned int signature per vecLib/thread_api.h + Sonoma fallback.
// ---------------------------------------------------------------------------
typedef int (*ls_blas_set_threading_fn)(unsigned int);
static pthread_once_t g_blas_lookup_once = PTHREAD_ONCE_INIT;
static ls_blas_set_threading_fn g_blas_set_threading = NULL;

static void ls_lookup_blas_threading(void) {
    void *sym = dlsym(RTLD_DEFAULT, "BLASSetThreading");
    if (sym != NULL) {
        memcpy(&g_blas_set_threading, &sym, sizeof(sym));
    } else {
        (void)setenv("VECLIB_MAXIMUM_THREADS", "1", 0);
    }
}

static inline void ls_ensure_single_threaded_blas(void) {
    static _Thread_local int tls_set = 0;
    if (!tls_set) {
        pthread_once(&g_blas_lookup_once, ls_lookup_blas_threading);
        if (g_blas_set_threading != NULL) {
            // BLAS_THREADING_SINGLE_THREADED == 1u in Accelerate/vecLib
            if (g_blas_set_threading(1u) != 0) {
                (void)setenv("VECLIB_MAXIMUM_THREADS", "1", 0);
            }
        }
        tls_set = 1;
    }
}
#endif

static inline size_t ls_ceil_div(size_t a, size_t b) {
    return (b == 0) ? 0 : (a / b + ((a % b) != 0 ? 1u : 0u));
}

static inline uint16_t ls_load_u16_unaligned(const uint8_t *base, size_t idx) {
    uint16_t raw;
    memcpy(&raw, base + idx * sizeof(uint16_t), sizeof(raw));
    return raw;
}

// ---------------------------------------------------------------------------
// Portable parallel range runner (GCD on macOS, POSIX pthreads on Linux)
// ---------------------------------------------------------------------------
typedef void (*ls_task_fn)(void *ctx, size_t task_idx);

#if !defined(__APPLE__)
typedef struct {
    ls_task_fn fn;
    void *ctx;
    size_t n_tasks;
    size_t next_idx;
    pthread_mutex_t mtx;
} ls_ptask_pool_t;

static void *ls_pthread_worker(void *arg) {
    ls_ptask_pool_t *pool = (ls_ptask_pool_t *)arg;
    for (;;) {
        pthread_mutex_lock(&pool->mtx);
        size_t idx = pool->next_idx;
        if (idx < pool->n_tasks) {
            pool->next_idx = idx + 1;
        }
        pthread_mutex_unlock(&pool->mtx);
        if (idx >= pool->n_tasks) {
            break;
        }
        pool->fn(pool->ctx, idx);
    }
    return NULL;
}

static size_t ls_num_hw_threads(void) {
    static size_t cached = 0;
    if (cached == 0) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        if (n < 1) n = 1;
        if (n > 8) n = 8;
        cached = (size_t)n;
    }
    return cached;
}
#endif

static void ls_parallel_for(size_t n_tasks, ls_task_fn fn, void *ctx) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(ctx, 0);
        return;
    }
#if defined(__APPLE__)
    dispatch_apply(n_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        fn(ctx, t);
    });
#else
    size_t n_workers = ls_num_hw_threads();
    if (n_workers <= 1) {
        for (size_t t = 0; t < n_tasks; ++t) {
            fn(ctx, t);
        }
        return;
    }
    if (n_workers > n_tasks) n_workers = n_tasks;
    ls_ptask_pool_t pool;
    pool.fn = fn;
    pool.ctx = ctx;
    pool.n_tasks = n_tasks;
    pool.next_idx = 0;
    if (pthread_mutex_init(&pool.mtx, NULL) != 0) {
        for (size_t t = 0; t < n_tasks; ++t) {
            fn(ctx, t);
        }
        return;
    }
    pthread_t threads[8];
    size_t spawned = 0;
    for (size_t w = 0; w + 1 < n_workers; ++w) {
        if (pthread_create(&threads[spawned], NULL, ls_pthread_worker, &pool) == 0) {
            spawned++;
        }
    }
    ls_pthread_worker(&pool);
    for (size_t w = 0; w < spawned; ++w) {
        pthread_join(threads[w], NULL);
    }
    pthread_mutex_destroy(&pool.mtx);
#endif
}

// ---------------------------------------------------------------------------
// Zero-subprocess Host Memory Probe (Mach VM on macOS, /proc/meminfo on Linux)
// ---------------------------------------------------------------------------
int ls_host_memory_probe(uint64_t *out_avail_bytes, uint64_t *out_compressor_bytes) {
    if (out_avail_bytes == NULL || out_compressor_bytes == NULL) return -1;
#if defined(__APPLE__)
    mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    if (host_page_size(host, &page_size) != KERN_SUCCESS || page_size == 0) {
        page_size = 16384;
    }

    vm_statistics64_data_t vm_stat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    kern_return_t kr = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm_stat, &count);
    mach_port_deallocate(mach_task_self(), host);
    if (kr != KERN_SUCCESS) {
        return -2;
    }

    uint64_t ps = (uint64_t)page_size;
    uint64_t avail_pages = (uint64_t)vm_stat.free_count +
                           (uint64_t)vm_stat.inactive_count +
                           (uint64_t)vm_stat.speculative_count;
    *out_avail_bytes = avail_pages * ps;
    *out_compressor_bytes = ((uint64_t)vm_stat.compressor_page_count) * ps;
    return 0;
#else
    FILE *fp = fopen("/proc/meminfo", "r");
    if (fp == NULL) return -2;
    char line[256];
    uint64_t mem_avail_kb = 0;
    bool found_avail = false;
    uint64_t mem_free_kb = 0;
    uint64_t cached_kb = 0;
    while (fgets(line, sizeof(line), fp) != NULL) {
        unsigned long long val = 0;
        if (sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
            mem_avail_kb = (uint64_t)val;
            found_avail = true;
            break;
        } else if (sscanf(line, "MemFree: %llu kB", &val) == 1) {
            mem_free_kb = (uint64_t)val;
        } else if (sscanf(line, "Cached: %llu kB", &val) == 1) {
            cached_kb = (uint64_t)val;
        }
    }
    fclose(fp);
    uint64_t eff_kb = found_avail ? mem_avail_kb : (mem_free_kb + cached_kb);
    if (eff_kb == 0) return -2;
    *out_avail_bytes = eff_kb * 1024ULL;
    *out_compressor_bytes = 0ULL;
    return 0;
#endif
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 Round-to-Nearest-Even (RNE) float32 <-> BF16 helpers
// Matches layerstream.shards.f32_to_bf16_u16 bit-for-bit (including 0x7FC0 NaN).
// ---------------------------------------------------------------------------
static inline uint16_t ls_scalar_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)0x7FC0u;
    }
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static inline float ls_scalar_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float ls_sanitize_f32_for_quant(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return 0.0f;  // NaN -> 0.0
    }
    if (abs_u == 0x7F800000u) {
        return (u & 0x80000000u) ? -3.0e38f : 3.0e38f;
    }
    return f;
}

static inline float ls_decode_scale_u16(uint16_t raw, int is_bf16) {
    if (is_bf16) {
        return ls_scalar_bf16_to_f32(raw);
    }
#if LS_HAS_NEON
    __fp16 h;
    memcpy(&h, &raw, sizeof(h));
    return (float)h;
#else
    uint32_t sign = ((uint32_t)(raw & 0x8000u)) << 16;
    uint32_t exp = (raw >> 10) & 0x1Fu;
    uint32_t mant = raw & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

#if LS_HAS_NEON
static inline uint16x4_t ls_neon_f32x4_to_bf16(float32x4_t vf) {
    uint32x4_t u = vreinterpretq_u32_f32(vf);
    uint32x4_t abs_u = vandq_u32(u, vdupq_n_u32(0x7FFFFFFFu));
    uint32x4_t is_nan = vcgtq_u32(abs_u, vdupq_n_u32(0x7F800000u));
    uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u));
    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFFu), lsb);
    uint32x4_t r = vshrq_n_u32(vaddq_u32(u, bias), 16);
    r = vbslq_u32(is_nan, vdupq_n_u32(0x7FC0u), r);
    return vmovn_u32(r);
}

static inline uint16x8_t ls_neon_f32x8_to_bf16(float32x4_t v0, float32x4_t v1) {
    return vcombine_u16(ls_neon_f32x4_to_bf16(v0), ls_neon_f32x4_to_bf16(v1));
}
#endif

#if LS_HAS_AVX2
static inline __m128i ls_avx2_f32x8_to_bf16(__m256 vf) {
    __m256i u = _mm256_castps_si256(vf);
    __m256i abs_u = _mm256_and_si256(u, _mm256_set1_epi32(0x7FFFFFFF));
    // Both operands are in [0, 0x7FFFFFFF], so signed cmpgt_epi32 equals unsigned >.
    __m256i is_nan = _mm256_cmpgt_epi32(abs_u, _mm256_set1_epi32(0x7F800000));
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    __m256i r = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
    r = _mm256_blendv_epi8(r, _mm256_set1_epi32(0x7FC0), is_nan);
    // Pack low 16 bits of each 32-bit lane cleanly across 128-bit lanes
    __m256i shuf = _mm256_shuffle_epi8(
        r,
        _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1
        )
    );
    __m256i perm = _mm256_permute4x64_epi64(shuf, 0x08);
    return _mm256_castsi256_si128(perm);
}
#endif

static void ls_f32_to_bf16_slice(const float *src, uint16_t *dst, size_t start, size_t end) {
    size_t i = start;
#if LS_HAS_NEON
    for (; i + 8 <= end; i += 8) {
        float32x4_t v0 = vld1q_f32(src + i);
        float32x4_t v1 = vld1q_f32(src + i + 4);
        vst1q_u16(dst + i, ls_neon_f32x8_to_bf16(v0, v1));
    }
#elif LS_HAS_AVX2
    for (; i + 8 <= end; i += 8) {
        __m256 vf = _mm256_loadu_ps(src + i);
        _mm_storeu_si128((__m128i *)(dst + i), ls_avx2_f32x8_to_bf16(vf));
    }
#endif
    for (; i < end; ++i) {
        dst[i] = ls_scalar_f32_to_bf16(src[i]);
    }
}

typedef struct {
    const float *src_f32;
    const uint16_t *src_u16;
    float *dst_f32;
    uint16_t *dst_u16;
    size_t n;
    size_t chunk;
} ls_bf16_conv_ctx_t;

static void ls_f32_to_bf16_task(void *raw_ctx, size_t c) {
    const ls_bf16_conv_ctx_t *ctx = (const ls_bf16_conv_ctx_t *)raw_ctx;
    size_t s = c * ctx->chunk;
    size_t e = (ctx->n - s > ctx->chunk) ? (s + ctx->chunk) : ctx->n;
    ls_f32_to_bf16_slice(ctx->src_f32, ctx->dst_u16, s, e);
}

int ls_f32_to_bf16_u16(const float *src, uint16_t *dst, size_t n) {
    if (n == 0) return 0;
    if (src == NULL || dst == NULL) return -1;
    if (n >= 524288) {
        const size_t chunk = 131072;
        const size_t n_chunks = ls_ceil_div(n, chunk);
        ls_bf16_conv_ctx_t ctx = {src, NULL, NULL, dst, n, chunk};
        ls_parallel_for(n_chunks, ls_f32_to_bf16_task, &ctx);
    } else {
        ls_f32_to_bf16_slice(src, dst, 0, n);
    }
    return 0;
}

static void ls_bf16_to_f32_slice(const uint16_t *src, float *dst, size_t start, size_t end) {
    size_t i = start;
#if LS_HAS_NEON
    for (; i + 8 <= end; i += 8) {
        uint16x8_t b = vld1q_u16(src + i);
        uint32x4_t u0 = vshlq_n_u32(vmovl_u16(vget_low_u16(b)), 16);
        uint32x4_t u1 = vshlq_n_u32(vmovl_u16(vget_high_u16(b)), 16);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(u0));
        vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(u1));
    }
#elif LS_HAS_AVX2
    for (; i + 8 <= end; i += 8) {
        __m128i b = _mm_loadu_si128((const __m128i *)(src + i));
        __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u));
    }
#endif
    for (; i < end; ++i) {
        dst[i] = ls_scalar_bf16_to_f32(src[i]);
    }
}

static void ls_bf16_to_f32_task(void *raw_ctx, size_t c) {
    const ls_bf16_conv_ctx_t *ctx = (const ls_bf16_conv_ctx_t *)raw_ctx;
    size_t s = c * ctx->chunk;
    size_t e = (ctx->n - s > ctx->chunk) ? (s + ctx->chunk) : ctx->n;
    ls_bf16_to_f32_slice(ctx->src_u16, ctx->dst_f32, s, e);
}

int ls_bf16_u16_to_f32(const uint16_t *src, float *dst, size_t n) {
    if (n == 0) return 0;
    if (src == NULL || dst == NULL) return -1;
    if (n >= 524288) {
        const size_t chunk = 131072;
        const size_t n_chunks = ls_ceil_div(n, chunk);
        ls_bf16_conv_ctx_t ctx = {NULL, src, dst, NULL, n, chunk};
        ls_parallel_for(n_chunks, ls_bf16_to_f32_task, &ctx);
    } else {
        ls_bf16_to_f32_slice(src, dst, 0, n);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Direct Single-Pass C11 + SIMD .lscache Quantizers (0 B transient heap!)
// Matches quantize_activation_block (fp8 & int4) with 0-bit-diff RNE parity.
// ---------------------------------------------------------------------------
typedef struct {
    const float *src;
    size_t total_elems;
    size_t num_groups;
    size_t group_size;
    size_t groups_per_task;
    uint16_t *scales_u16;
    uint16_t *zeros_u16;
    int8_t *q_i8;
    uint8_t *packed_u8;
} ls_quant_ctx_t;

static void ls_quant_fp8_group_range(
    const float *src,
    size_t total_elems,
    size_t group_size,
    uint16_t *out_scales,
    int8_t *out_q,
    size_t g_start,
    size_t g_end
) {
    for (size_t g = g_start; g < g_end; ++g) {
        size_t base = g * group_size;
        size_t lim = 0;
        if (base < total_elems) {
            size_t rem = total_elems - base;
            lim = (rem < group_size) ? rem : group_size;
        }
        float absmax = 0.0f;
        for (size_t j = 0; j < lim; ++j) {
            float v = ls_sanitize_f32_for_quant(src[base + j]);
            float av = fabsf(v);
            if (av > absmax) absmax = av;
        }
        float sc_cand = absmax / 127.0f;
        if (sc_cand < 1e-12f) sc_cand = 1e-12f;
        uint16_t sc_u16 = ls_scalar_f32_to_bf16(sc_cand);
        out_scales[g] = sc_u16;
        float sc_f32 = ls_scalar_bf16_to_f32(sc_u16);
        if (sc_f32 < 1e-12f) sc_f32 = 1e-12f;

        int8_t *qp = out_q + base;
        for (size_t j = 0; j < lim; ++j) {
            float v = ls_sanitize_f32_for_quant(src[base + j]);
            float r = rintf(v / sc_f32);
            if (r != r) {
                r = 0.0f;
            } else if (r < -127.0f) {
                r = -127.0f;
            } else if (r > 127.0f) {
                r = 127.0f;
            }
            qp[j] = (int8_t)r;
        }
        for (size_t j = lim; j < group_size; ++j) {
            qp[j] = 0;
        }
    }
}

static void ls_quant_fp8_task(void *raw_ctx, size_t t) {
    const ls_quant_ctx_t *ctx = (const ls_quant_ctx_t *)raw_ctx;
    size_t gs = t * ctx->groups_per_task;
    size_t ge = (ctx->num_groups - gs > ctx->groups_per_task) ? (gs + ctx->groups_per_task) : ctx->num_groups;
    ls_quant_fp8_group_range(
        ctx->src, ctx->total_elems, ctx->group_size, ctx->scales_u16, ctx->q_i8, gs, ge
    );
}

int ls_quant_fp8_from_f32(
    const float *src,
    size_t total_elems,
    size_t num_groups,
    size_t group_size,
    uint16_t *out_scales_bf16,
    int8_t *out_q_i8
) {
    if (total_elems == 0) return 0;
    if (src == NULL || out_scales_bf16 == NULL || out_q_i8 == NULL) return -1;
    if (group_size == 0 || num_groups == 0 || num_groups > SIZE_MAX / group_size) return -2;
    if (total_elems > num_groups * group_size) return -3;

    if (total_elems >= 262144 && num_groups >= 64) {
        size_t gpt = ls_ceil_div(num_groups, 6);
        if (gpt < 1024) gpt = 1024;
        size_t n_tasks = ls_ceil_div(num_groups, gpt);
        ls_quant_ctx_t ctx = {
            src, total_elems, num_groups, group_size, gpt, out_scales_bf16, NULL, out_q_i8, NULL
        };
        ls_parallel_for(n_tasks, ls_quant_fp8_task, &ctx);
    } else {
        ls_quant_fp8_group_range(
            src, total_elems, group_size, out_scales_bf16, out_q_i8, 0, num_groups
        );
    }
    return 0;
}

static void ls_quant_int4_group_range(
    const float *src,
    size_t total_elems,
    size_t group_size,
    uint16_t *out_scales,
    uint16_t *out_zeros,
    uint8_t *out_packed,
    size_t g_start,
    size_t g_end
) {
    const size_t half_gs = group_size / 2;
    for (size_t g = g_start; g < g_end; ++g) {
        size_t base = g * group_size;
        size_t lim = 0;
        if (base < total_elems) {
            size_t rem = total_elems - base;
            lim = (rem < group_size) ? rem : group_size;
        }
        float g_min = 0.0f;
        float g_max = 0.0f;
        if (lim > 0) {
            float v0 = ls_sanitize_f32_for_quant(src[base]);
            g_min = v0;
            g_max = v0;
            for (size_t j = 1; j < lim; ++j) {
                float v = ls_sanitize_f32_for_quant(src[base + j]);
                if (v < g_min) g_min = v;
                if (v > g_max) g_max = v;
            }
            if (lim < group_size) {
                // Account for 0.0f tail pad matching np.pad(flat, (0, pad))
                if (0.0f < g_min) g_min = 0.0f;
                if (0.0f > g_max) g_max = 0.0f;
            }
        }
        float sc_cand = (g_max - g_min) / 15.0f;
        if (sc_cand < 1e-12f) sc_cand = 1e-12f;
        uint16_t sc_u16 = ls_scalar_f32_to_bf16(sc_cand);
        uint16_t zr_u16 = ls_scalar_f32_to_bf16(g_min);
        out_scales[g] = sc_u16;
        out_zeros[g] = zr_u16;

        float sc_f32 = ls_scalar_bf16_to_f32(sc_u16);
        if (sc_f32 < 1e-12f) sc_f32 = 1e-12f;
        float zr_f32 = ls_scalar_bf16_to_f32(zr_u16);

        uint8_t *pp = out_packed + g * half_gs;
        for (size_t k = 0; k < half_gs; ++k) {
            size_t j0 = 2 * k;
            size_t j1 = j0 + 1;
            float v0 = (j0 < lim) ? ls_sanitize_f32_for_quant(src[base + j0]) : 0.0f;
            float v1 = (j1 < lim) ? ls_sanitize_f32_for_quant(src[base + j1]) : 0.0f;
            float r0 = rintf((v0 - zr_f32) / sc_f32);
            float r1 = rintf((v1 - zr_f32) / sc_f32);
            if (!(r0 >= 0.0f)) r0 = 0.0f;
            if (r0 > 15.0f) r0 = 15.0f;
            if (!(r1 >= 0.0f)) r1 = 0.0f;
            if (r1 > 15.0f) r1 = 15.0f;
            uint8_t q0 = (uint8_t)r0;
            uint8_t q1 = (uint8_t)r1;
            pp[k] = (uint8_t)((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
    }
}

static void ls_quant_int4_task(void *raw_ctx, size_t t) {
    const ls_quant_ctx_t *ctx = (const ls_quant_ctx_t *)raw_ctx;
    size_t gs = t * ctx->groups_per_task;
    size_t ge = (ctx->num_groups - gs > ctx->groups_per_task) ? (gs + ctx->groups_per_task) : ctx->num_groups;
    ls_quant_int4_group_range(
        ctx->src, ctx->total_elems, ctx->group_size, ctx->scales_u16, ctx->zeros_u16, ctx->packed_u8, gs, ge
    );
}

int ls_quant_int4_from_f32(
    const float *src,
    size_t total_elems,
    size_t num_groups,
    size_t group_size,
    uint16_t *out_scales_bf16,
    uint16_t *out_zeros_bf16,
    uint8_t *out_packed_u8
) {
    if (total_elems == 0) return 0;
    if (src == NULL || out_scales_bf16 == NULL || out_zeros_bf16 == NULL || out_packed_u8 == NULL) return -1;
    if (group_size == 0 || (group_size & 1u) != 0 || num_groups == 0 || num_groups > SIZE_MAX / group_size) {
        return -2;
    }
    if (total_elems > num_groups * group_size) return -3;

    if (total_elems >= 262144 && num_groups >= 64) {
        size_t gpt = ls_ceil_div(num_groups, 6);
        if (gpt < 1024) gpt = 1024;
        size_t n_tasks = ls_ceil_div(num_groups, gpt);
        ls_quant_ctx_t ctx = {
            src, total_elems, num_groups, group_size, gpt, out_scales_bf16, out_zeros_bf16, NULL, out_packed_u8
        };
        ls_parallel_for(n_tasks, ls_quant_int4_task, &ctx);
    } else {
        ls_quant_int4_group_range(
            src, total_elems, group_size, out_scales_bf16, out_zeros_bf16, out_packed_u8, 0, num_groups
        );
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Direct-to-BF16 SIMD .lscache Unpackers (0 B transient float32 heap buffer!)
// Fixes CRITICAL-3 (overflow-free ceil_div) & LOW-1 (unaligned uint8_t scale loads).
// ---------------------------------------------------------------------------
static void ls_dequant_fp8_group_range(
    const uint8_t *scales_bytes,
    int scale_is_bf16,
    const int8_t *q_i8,
    size_t group_size,
    size_t total_elems,
    uint16_t *out_bf16,
    size_t g_start,
    size_t g_end
) {
    for (size_t g = g_start; g < g_end; ++g) {
        size_t base = g * group_size;
        if (base >= total_elems) break;
        uint16_t raw_sc = ls_load_u16_unaligned(scales_bytes, g);
        float sc = ls_decode_scale_u16(raw_sc, scale_is_bf16);
        size_t rem = total_elems - base;
        size_t lim = rem < group_size ? rem : group_size;
        const int8_t *qp = q_i8 + base;
        uint16_t *op = out_bf16 + base;
        size_t j = 0;
#if LS_HAS_NEON
        float32x4_t vsc = vdupq_n_f32(sc);
        for (; j + 16 <= lim; j += 16) {
            int8x16_t q16 = vld1q_s8(qp + j);
            int16x8_t q_lo = vmovl_s8(vget_low_s8(q16));
            int16x8_t q_hi = vmovl_s8(vget_high_s8(q16));

            float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_lo))), vsc);
            float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q_lo))), vsc);
            float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_hi))), vsc);
            float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q_hi))), vsc);

            vst1q_u16(op + j, ls_neon_f32x8_to_bf16(f0, f1));
            vst1q_u16(op + j + 8, ls_neon_f32x8_to_bf16(f2, f3));
        }
#elif LS_HAS_AVX2
        __m256 vsc = _mm256_set1_ps(sc);
        for (; j + 16 <= lim; j += 16) {
            __m128i q16 = _mm_loadu_si128((const __m128i *)(qp + j));
            __m256 f_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16)), vsc);
            __m256 f_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16, 8))), vsc);
            _mm_storeu_si128((__m128i *)(op + j), ls_avx2_f32x8_to_bf16(f_lo));
            _mm_storeu_si128((__m128i *)(op + j + 8), ls_avx2_f32x8_to_bf16(f_hi));
        }
#endif
        for (; j < lim; ++j) {
            float val = ((float)qp[j]) * sc;
            op[j] = ls_scalar_f32_to_bf16(val);
        }
    }
}

typedef struct {
    const uint8_t *scales_bytes;
    const uint8_t *zeros_bytes;
    int scale_is_bf16;
    const int8_t *q_i8;
    const uint8_t *packed_u8;
    size_t num_groups;
    size_t group_size;
    size_t total_elems;
    size_t groups_per_task;
    uint16_t *out_bf16;
} ls_dequant_ctx_t;

static void ls_dequant_fp8_task(void *raw_ctx, size_t t) {
    const ls_dequant_ctx_t *ctx = (const ls_dequant_ctx_t *)raw_ctx;
    size_t gs = t * ctx->groups_per_task;
    size_t ge = (ctx->num_groups - gs > ctx->groups_per_task) ? (gs + ctx->groups_per_task) : ctx->num_groups;
    ls_dequant_fp8_group_range(
        ctx->scales_bytes, ctx->scale_is_bf16, ctx->q_i8, ctx->group_size, ctx->total_elems, ctx->out_bf16, gs, ge
    );
}

int ls_dequant_fp8_to_bf16(
    const uint8_t *scales_bytes,
    int scale_is_bf16,
    const int8_t *q_i8,
    size_t num_groups,
    size_t group_size,
    size_t total_elems,
    uint16_t *out_bf16
) {
    if (total_elems == 0) return 0;
    if (scales_bytes == NULL || q_i8 == NULL || out_bf16 == NULL) return -1;
    if (group_size == 0 || num_groups == 0 || num_groups > SIZE_MAX / group_size) return -2;
    if (total_elems > num_groups * group_size) return -3;

    if (total_elems >= 262144 && num_groups >= 64) {
        size_t groups_per_task = ls_ceil_div(num_groups, 6);
        if (groups_per_task < 1024) groups_per_task = 1024;
        size_t n_tasks = ls_ceil_div(num_groups, groups_per_task);
        ls_dequant_ctx_t ctx = {
            scales_bytes, NULL, scale_is_bf16, q_i8, NULL, num_groups, group_size, total_elems, groups_per_task, out_bf16
        };
        ls_parallel_for(n_tasks, ls_dequant_fp8_task, &ctx);
    } else {
        ls_dequant_fp8_group_range(
            scales_bytes, scale_is_bf16, q_i8, group_size, total_elems, out_bf16, 0, num_groups
        );
    }
    return 0;
}

static void ls_dequant_int4_group_range(
    const uint8_t *scales_bytes,
    const uint8_t *zeros_bytes,
    int scale_is_bf16,
    const uint8_t *packed_u8,
    size_t group_size,
    size_t total_elems,
    uint16_t *out_bf16,
    size_t g_start,
    size_t g_end
) {
    const size_t half_gs = group_size / 2;
    for (size_t g = g_start; g < g_end; ++g) {
        size_t base = g * group_size;
        if (base >= total_elems) break;
        float sc = ls_decode_scale_u16(ls_load_u16_unaligned(scales_bytes, g), scale_is_bf16);
        float zr = ls_decode_scale_u16(ls_load_u16_unaligned(zeros_bytes, g), scale_is_bf16);
        size_t rem = total_elems - base;
        size_t lim = rem < group_size ? rem : group_size;
        const uint8_t *pp = packed_u8 + g * half_gs;
        uint16_t *op = out_bf16 + base;
        size_t j = 0;
#if LS_HAS_NEON
        float32x4_t vsc = vdupq_n_f32(sc);
        float32x4_t vzr = vdupq_n_f32(zr);
        for (; j + 16 <= lim; j += 16) {
            uint8x8_t p8 = vld1_u8(pp + (j / 2));
            uint8x8_t lo = vand_u8(p8, vdup_n_u8(0x0Fu));
            uint8x8_t hi = vshr_n_u8(p8, 4);
            uint8x8x2_t zipped = vzip_u8(lo, hi);

            uint16x8_t u16_a = vmovl_u8(zipped.val[0]);
            uint16x8_t u16_b = vmovl_u8(zipped.val[1]);

            // Exact IEEE mul followed by add (-ffp-contract=off matches NumPy zeros + scales * q)
            float32x4_t f0 = vaddq_f32(vzr, vmulq_f32(vsc, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_a)))));
            float32x4_t f1 = vaddq_f32(vzr, vmulq_f32(vsc, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_a)))));
            float32x4_t f2 = vaddq_f32(vzr, vmulq_f32(vsc, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_b)))));
            float32x4_t f3 = vaddq_f32(vzr, vmulq_f32(vsc, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_b)))));

            vst1q_u16(op + j, ls_neon_f32x8_to_bf16(f0, f1));
            vst1q_u16(op + j + 8, ls_neon_f32x8_to_bf16(f2, f3));
        }
#elif LS_HAS_AVX2
        __m256 vsc = _mm256_set1_ps(sc);
        __m256 vzr = _mm256_set1_ps(zr);
        for (; j + 16 <= lim; j += 16) {
            __m128i p8 = _mm_loadl_epi64((const __m128i *)(pp + (j / 2)));
            __m128i lo = _mm_and_si128(p8, _mm_set1_epi8(0x0F));
            __m128i hi = _mm_and_si128(_mm_srli_epi16(p8, 4), _mm_set1_epi8(0x0F));
            __m128i interleaved = _mm_unpacklo_epi8(lo, hi);
            // Exact IEEE mul followed by add (-ffp-contract=off, NO FMA!)
            __m256 f_lo = _mm256_add_ps(vzr, _mm256_mul_ps(vsc, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(interleaved))));
            __m256 f_hi = _mm256_add_ps(
                vzr,
                _mm256_mul_ps(vsc, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(interleaved, 8))))
            );
            _mm_storeu_si128((__m128i *)(op + j), ls_avx2_f32x8_to_bf16(f_lo));
            _mm_storeu_si128((__m128i *)(op + j + 8), ls_avx2_f32x8_to_bf16(f_hi));
        }
#endif
        for (; j < lim; ++j) {
            uint8_t byte_v = pp[j / 2];
            uint8_t nib = (j & 1u) ? ((byte_v >> 4) & 0x0Fu) : (byte_v & 0x0Fu);
            float prod = sc * (float)nib;
            float val = zr + prod;
            op[j] = ls_scalar_f32_to_bf16(val);
        }
    }
}

static void ls_dequant_int4_task(void *raw_ctx, size_t t) {
    const ls_dequant_ctx_t *ctx = (const ls_dequant_ctx_t *)raw_ctx;
    size_t gs = t * ctx->groups_per_task;
    size_t ge = (ctx->num_groups - gs > ctx->groups_per_task) ? (gs + ctx->groups_per_task) : ctx->num_groups;
    ls_dequant_int4_group_range(
        ctx->scales_bytes,
        ctx->zeros_bytes,
        ctx->scale_is_bf16,
        ctx->packed_u8,
        ctx->group_size,
        ctx->total_elems,
        ctx->out_bf16,
        gs,
        ge
    );
}

int ls_dequant_int4_to_bf16(
    const uint8_t *scales_bytes,
    const uint8_t *zeros_bytes,
    int scale_is_bf16,
    const uint8_t *packed_u8,
    size_t num_groups,
    size_t group_size,
    size_t total_elems,
    uint16_t *out_bf16
) {
    if (total_elems == 0) return 0;
    if (scales_bytes == NULL || zeros_bytes == NULL || packed_u8 == NULL || out_bf16 == NULL) return -1;
    if (group_size == 0 || (group_size & 1u) != 0 || num_groups == 0 || num_groups > SIZE_MAX / group_size) {
        return -2;
    }
    if (total_elems > num_groups * group_size) return -3;

    if (total_elems >= 262144 && num_groups >= 64) {
        size_t groups_per_task = ls_ceil_div(num_groups, 6);
        if (groups_per_task < 1024) groups_per_task = 1024;
        size_t n_tasks = ls_ceil_div(num_groups, groups_per_task);
        ls_dequant_ctx_t ctx = {
            scales_bytes,
            zeros_bytes,
            scale_is_bf16,
            NULL,
            packed_u8,
            num_groups,
            group_size,
            total_elems,
            groups_per_task,
            out_bf16
        };
        ls_parallel_for(n_tasks, ls_dequant_int4_task, &ctx);
    } else {
        ls_dequant_int4_group_range(
            scales_bytes, zeros_bytes, scale_is_bf16, packed_u8, group_size, total_elems, out_bf16, 0, num_groups
        );
    }
    return 0;
}

// ---------------------------------------------------------------------------
// O(N + E) Stable Counting-Sort MoE Routers (QMM _prep_indices & STQ expert_slots)
// ---------------------------------------------------------------------------
int ls_moe_counting_sort_prep_i32(
    const int32_t *idx,
    size_t c_len,
    size_t k_top,
    size_t n_exp,
    uint32_t *out_sorted_e,
    uint32_t *out_tok_of,
    uint32_t *out_order,
    uint32_t *out_inv_order,
    uint8_t *out_valid
) {
    if (k_top == 0 || n_exp == 0 || n_exp > (size_t)INT32_MAX) return -1;
    if (c_len == 0) return 0;
    if (idx == NULL || out_sorted_e == NULL || out_tok_of == NULL || out_order == NULL ||
        out_inv_order == NULL || out_valid == NULL) {
        return -1;
    }
    if (c_len > SIZE_MAX / k_top) return -2;
    const size_t total = c_len * k_top;
    if (total > (size_t)UINT32_MAX) return -2;

    uint32_t stack_buf[2048];
    uint32_t *heap_buf = NULL;
    uint32_t *counts = stack_buf;
    if (n_exp > 1024) {
        if (n_exp > (SIZE_MAX / (2 * sizeof(uint32_t)))) return -2;
        heap_buf = (uint32_t *)calloc(n_exp * 2, sizeof(uint32_t));
        if (heap_buf == NULL) return -3;
        counts = heap_buf;
    } else {
        memset(stack_buf, 0, n_exp * 2 * sizeof(uint32_t));
    }
    uint32_t *cursors = counts + n_exp;

    for (size_t i = 0; i < total; ++i) {
        int32_t raw = idx[i];
        uint32_t e;
        if (raw < 0) {
            out_valid[i] = 0;
            e = 0;
        } else if ((size_t)raw >= n_exp) {
            free(heap_buf);
            return -4;
        } else {
            out_valid[i] = 1;
            e = (uint32_t)raw;
        }
        counts[e]++;
    }

    uint32_t sum = 0;
    for (size_t e = 0; e < n_exp; ++e) {
        cursors[e] = sum;
        sum += counts[e];
    }

    size_t i = 0;
    for (size_t t = 0; t < c_len; ++t) {
        const uint32_t t_u32 = (uint32_t)t;
        for (size_t j = 0; j < k_top; ++j, ++i) {
            int32_t raw = idx[i];
            uint32_t e = (raw < 0) ? 0u : (uint32_t)raw;
            if (e >= (uint32_t)n_exp) {
                free(heap_buf);
                return -4;
            }
            uint32_t pos = cursors[e]++;
            if (pos >= (uint32_t)total) {
                free(heap_buf);
                return -4;
            }
            out_sorted_e[pos] = e;
            out_order[pos] = (uint32_t)i;
            out_inv_order[i] = pos;
            out_tok_of[pos] = t_u32;
        }
    }

    free(heap_buf);
    return 0;
}

int ls_moe_expert_slots_i32(
    const int32_t *idx,
    size_t s_len,
    size_t k_top,
    size_t n_exp,
    int32_t *out_toks,
    int32_t *out_slots,
    int32_t *out_offsets
) {
    if (n_exp == 0 || n_exp > (size_t)INT32_MAX || out_offsets == NULL) return -1;
    if (s_len == 0 || k_top == 0) {
        memset(out_offsets, 0, (n_exp + 1) * sizeof(int32_t));
        return 0;
    }
    if (idx == NULL || out_toks == NULL || out_slots == NULL) return -1;
    if (s_len > SIZE_MAX / k_top) return -2;
    const size_t total = s_len * k_top;
    if (total > (size_t)INT32_MAX) return -2;

    int32_t stack_cursors[1024];
    int32_t *heap_cursors = NULL;
    int32_t *cursors = stack_cursors;
    if (n_exp > 1024) {
        heap_cursors = (int32_t *)malloc(n_exp * sizeof(int32_t));
        if (heap_cursors == NULL) return -3;
        cursors = heap_cursors;
    }

    memset(out_offsets, 0, (n_exp + 1) * sizeof(int32_t));
    for (size_t i = 0; i < total; ++i) {
        int32_t raw = idx[i];
        if (raw < 0) continue;
        if ((size_t)raw >= n_exp) {
            free(heap_cursors);
            return -4;
        }
        out_offsets[raw + 1]++;
    }

    for (size_t e = 0; e < n_exp; ++e) {
        out_offsets[e + 1] += out_offsets[e];
        cursors[e] = out_offsets[e];
    }

    for (size_t t = 0; t < s_len; ++t) {
        const int32_t *row = idx + t * k_top;
        for (size_t j = 0; j < k_top; ++j) {
            int32_t raw = row[j];
            if (raw < 0) continue;
            int32_t pos = cursors[raw]++;
            out_toks[pos] = (int32_t)t;
            out_slots[pos] = (int32_t)j;
        }
    }

    free(heap_cursors);
    return 0;
}

// ---------------------------------------------------------------------------
// Zero-Wired-VRAM Clean Page-Cache Warmer for DiskStreamedQMMBank
// Fixes HIGH-1: initialized stat check + S_ISREG guard.
// ---------------------------------------------------------------------------
int ls_pagecache_warm_file(const char *path, size_t max_bytes) {
    if (path == NULL) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -2;

    struct stat st;
    memset(&st, 0, sizeof(st));
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        return -3;
    }
    if (st.st_size == 0) {
        close(fd);
        return 0;
    }
    size_t len = (size_t)st.st_size;
    if (max_bytes > 0 && len > max_bytes) {
        len = max_bytes;
    }

    void *map = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return -4;
    }
    (void)posix_madvise(map, len, POSIX_MADV_SEQUENTIAL);
    (void)posix_madvise(map, len, POSIX_MADV_WILLNEED);

    const volatile uint8_t *bytes = (const volatile uint8_t *)map;
    uint64_t sink = 0;
#if defined(__APPLE__)
    const size_t page_step = 16384;
#else
    const size_t page_step = 4096;
#endif
    for (size_t off = 0; off < len; off += page_step) {
        sink += bytes[off];
    }
    if (sink == UINT64_MAX) {
        (void)write(-1, &sink, 0);
    }

    munmap(map, len);
    close(fd);
    return 0;
}

#if !defined(__APPLE__)
// Portable row-major C = beta * C + alpha * (A^T @ B), A:[K, M], B:[K, N], C:[M, N]
static void ls_portable_sgemm_tn_accum(
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    const float *A,
    const float *B,
    float *C
) {
    for (int32_t k = 0; k < K; ++k) {
        const float *a_row = A + (size_t)k * (size_t)M;
        const float *b_row = B + (size_t)k * (size_t)N;
        for (int32_t m = 0; m < M; ++m) {
            float s = alpha * a_row[m];
            float *c_row = C + (size_t)m * (size_t)N;
            for (int32_t n = 0; n < N; ++n) {
                c_row[n] += s * b_row[n];
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FP32 LoRA Outer-Product Accumulator (Arm SME2/AMX via Accelerate on macOS,
// portable cache-friendly outer-product accumulate on Linux)
// ---------------------------------------------------------------------------
int ls_cblas_lora_dw_accum(
    const float *x,
    const float *z,
    const float *dy,
    const float *dy_b,
    int32_t c_len,
    int32_t d_in,
    int32_t d_out,
    int32_t rank,
    float scale,
    float *da_acc,
    float *db_acc
) {
    if (c_len < 0 || d_in <= 0 || d_out <= 0 || rank <= 0) return -1;
    if (c_len == 0 || scale == 0.0f) return 0;
    if (x == NULL || z == NULL || dy == NULL || dy_b == NULL || da_acc == NULL || db_acc == NULL ||
        da_acc == db_acc) {
        return -2;
    }

#if defined(__APPLE__)
    ls_ensure_single_threaded_blas();

    cblas_sgemm(
        CblasRowMajor,
        CblasTrans,
        CblasNoTrans,
        d_in,
        rank,
        c_len,
        scale,
        x,
        d_in,
        dy_b,
        rank,
        1.0f,
        da_acc,
        rank
    );

    cblas_sgemm(
        CblasRowMajor,
        CblasTrans,
        CblasNoTrans,
        rank,
        d_out,
        c_len,
        scale,
        z,
        rank,
        dy,
        d_out,
        1.0f,
        db_acc,
        d_out
    );
#else
    ls_portable_sgemm_tn_accum(d_in, rank, c_len, scale, x, dy_b, da_acc);
    ls_portable_sgemm_tn_accum(rank, d_out, c_len, scale, z, dy, db_acc);
#endif

    return 0;
}
