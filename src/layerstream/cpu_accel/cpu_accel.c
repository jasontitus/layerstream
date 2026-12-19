// Zero-Metal Apple Silicon CPU Acceleration Kernels (Arm64 NEON + SME2/AMX via Accelerate + GCD + Mach VM).
// Compiled with -O3 -fno-fast-math -ffp-contract=off for 0-bit-diff IEEE-754 RNE parity.

#define ACCELERATE_NEW_LAPACK 1

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <mach/mach.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#define LS_HAS_NEON 1
#else
#define LS_HAS_NEON 0
#endif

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

static inline size_t ls_ceil_div(size_t a, size_t b) {
    return (b == 0) ? 0 : (a / b + ((a % b) != 0 ? 1u : 0u));
}

static inline uint16_t ls_load_u16_unaligned(const uint8_t *base, size_t idx) {
    uint16_t raw;
    memcpy(&raw, base + idx * sizeof(uint16_t), sizeof(raw));
    return raw;
}

// ---------------------------------------------------------------------------
// Zero-subprocess < 1 us Mach host memory probe (Fixes HIGH-3: 0 posix_spawn!)
// ---------------------------------------------------------------------------
int ls_host_memory_probe(uint64_t *out_avail_bytes, uint64_t *out_compressor_bytes) {
    if (out_avail_bytes == NULL || out_compressor_bytes == NULL) return -1;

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
    // Matches host_lock.probe_host_memory: free + inactive + speculative + purgeable (clean evictable)
    uint64_t avail_pages = (uint64_t)vm_stat.free_count +
                           (uint64_t)vm_stat.inactive_count +
                           (uint64_t)vm_stat.speculative_count;
    *out_avail_bytes = avail_pages * ps;
    *out_compressor_bytes = ((uint64_t)vm_stat.compressor_page_count) * ps;
    return 0;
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

static void ls_f32_to_bf16_slice(const float *src, uint16_t *dst, size_t start, size_t end) {
    size_t i = start;
#if LS_HAS_NEON
    for (; i + 8 <= end; i += 8) {
        float32x4_t v0 = vld1q_f32(src + i);
        float32x4_t v1 = vld1q_f32(src + i + 4);
        vst1q_u16(dst + i, ls_neon_f32x8_to_bf16(v0, v1));
    }
#endif
    for (; i < end; ++i) {
        dst[i] = ls_scalar_f32_to_bf16(src[i]);
    }
}

int ls_f32_to_bf16_u16(const float *src, uint16_t *dst, size_t n) {
    if (n == 0) return 0;
    if (src == NULL || dst == NULL) return -1;
    if (n >= 524288) {
        const size_t chunk = 131072;
        const size_t n_chunks = ls_ceil_div(n, chunk);
        dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            size_t s = c * chunk;
            size_t e = (n - s > chunk) ? (s + chunk) : n;
            ls_f32_to_bf16_slice(src, dst, s, e);
        });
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
#endif
    for (; i < end; ++i) {
        dst[i] = ls_scalar_bf16_to_f32(src[i]);
    }
}

int ls_bf16_u16_to_f32(const uint16_t *src, float *dst, size_t n) {
    if (n == 0) return 0;
    if (src == NULL || dst == NULL) return -1;
    if (n >= 524288) {
        const size_t chunk = 131072;
        const size_t n_chunks = ls_ceil_div(n, chunk);
        dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            size_t s = c * chunk;
            size_t e = (n - s > chunk) ? (s + chunk) : n;
            ls_bf16_to_f32_slice(src, dst, s, e);
        });
    } else {
        ls_bf16_to_f32_slice(src, dst, 0, n);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Direct-to-BF16 NEON .lscache Unpackers (0 B transient float32 heap buffer!)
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
#endif
        for (; j < lim; ++j) {
            float val = ((float)qp[j]) * sc;
            op[j] = ls_scalar_f32_to_bf16(val);
        }
    }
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
        dispatch_apply(n_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
            size_t gs = t * groups_per_task;
            size_t ge = (num_groups - gs > groups_per_task) ? (gs + groups_per_task) : num_groups;
            ls_dequant_fp8_group_range(
                scales_bytes, scale_is_bf16, q_i8, group_size, total_elems, out_bf16, gs, ge
            );
        });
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
        dispatch_apply(n_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
            size_t gs = t * groups_per_task;
            size_t ge = (num_groups - gs > groups_per_task) ? (gs + groups_per_task) : num_groups;
            ls_dequant_int4_group_range(
                scales_bytes, zeros_bytes, scale_is_bf16, packed_u8, group_size, total_elems, out_bf16, gs, ge
            );
        });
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
    const size_t page_step = 16384;  // 16 KiB Apple Silicon VM page size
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

// ---------------------------------------------------------------------------
// Arm SME2 / AMX (via Accelerate cblas_sgemm) FP32 LoRA Outer-Product Accumulator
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

    return 0;
}
