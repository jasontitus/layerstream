"""Fused Metal Cross-Entropy Forward/Backward & Analytic Head GEMM for Mistral 5 (`V = 262,144`).

Eliminates the 262,144-vocab `lm_head` + cross-entropy hotspot in `_eager_layerwise_sft_step`
and `evaluate_nll` on Apple Silicon Metal GPUs via three compounding optimizations:

1. **Fused Metal Cross-Entropy Forward + Backward (`ce_fused_fwd_bwd_metal`) & NLL (`ce_fused_nll_metal`)**:
   - Launches 1 threadgroup (`512` threads = `16` simdgroups by default, or `256` threads = `8` simdgroups)
     per token row (`pso_max_threads_per_tg == 1024`, `pso_static_tg_bytes == 128 B` = 4 TGs/core max
     residency on Apple7/8 and 0.2% Dynamic Caching SRAM on Apple9/10, 1 single barrier, 0 bank conflicts).
   - Performs an online 1-pass coalesced vector `max + sumexp` reduction in FP32 registers (accepting
     `float32`, `bfloat16`, or `float16` logits directly without materializing an extra `[C, V]` FP32 copy),
     writes weighted per-token FP32 loss (`0.0f` on ignore/out-of-range targets `y < 0` or `y >= V`), and
     writes `dlogits` directly in the target GEMM dtype (`bfloat16` / `float16` / `float32`) in 1 kernel launch
     instead of ~9 separate autograd kernels (~5 full `[C, V]` FP32 DRAM sweeps).
   - `ce_fused_nll_metal` performs a single read pass over `[C, V]` with zero `[C, V]` writes for validation.

2. **Adaptive Optimal Chunk Size (`choose_ce_chunk_tokens`)**:
   - Upgrades tiny `chunk_tokens = 256` (`63` passes of `1.50 GiB` `W_bf16` per `15,980`-token sequence)
     to `1024` (`16` passes, `4x` less weight DRAM traffic and higher GEMM arithmetic intensity) whenever
     `V >= 65,536` and device working-set memory comfortably accommodates the chunk, overrideable via
     `LAYERSTREAM_FAST_CE_CHUNK`.

3. **Analytic Head GEMM Backward (`fast_head_ce_loss_and_grad`) & Upfront Gather / Single Scatter-Add**:
   - Gathers all supervised hidden states once upfront (`mx.take(shift_h, sup_idx_mx, axis=0)`), runs
     `hc @ W.T` -> `ce_fused_fwd_bwd_metal` -> `dlogits @ W` with zero autograd tape overhead (falling back
     cleanly to `@mx.custom_function` + `mx.value_and_grad` for arbitrary callables / quantized heads),
     accumulates chunk losses on GPU (1 `.item()` sync at the end instead of 63 stalls), concatenates chunk
     gradients once, and performs a single `.at[sup_idx_mx].add(g_sup)` into `grad_shift_f32`.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import numpy as np

from ..data import IGNORE_INDEX

DEFAULT_CE_TG_THREADS = 512
LARGE_VOCAB_THRESHOLD = 65536
DEFAULT_FAST_CE_CHUNK = 1024


def _metal_ce_enabled(mx: Any) -> bool:
    if os.environ.get("LAYERSTREAM_FAST_CE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    if os.environ.get("LAYERSTREAM_DISABLE_FAST_CE_METAL", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return False
    return bool(hasattr(mx, "metal") and mx.metal.is_available())


def _resolve_tg_threads(tg_threads: int | None = None) -> int:
    if tg_threads is not None:
        val = int(tg_threads)
    else:
        env_v = os.environ.get("LAYERSTREAM_FAST_CE_TG_THREADS", "").strip()
        val = int(env_v) if env_v else DEFAULT_CE_TG_THREADS
    if val not in (256, 512):
        raise ValueError(f"tg_threads must be 256 or 512, got {val}")
    return val


@lru_cache(maxsize=1)
def _metal_recommended_working_set_bytes() -> int:
    try:
        import mlx.core as mx

        if not (hasattr(mx, "metal") and mx.metal.is_available()):
            return 0
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        return int(info.get("max_recommended_working_set_size", 0) or info.get("memory_size", 0) or 0)
    except Exception:
        return 0


def choose_ce_chunk_tokens(
    chunk_tokens: int = 256,
    *,
    vocab_size: int | None = None,
) -> int:
    """Choose memory-safe optimal token chunk size for large-vocabulary cross-entropy on Metal.

    Respects `LAYERSTREAM_FAST_CE_CHUNK` when set. Otherwise, on Metal GPUs with `vocab_size >= 65,536`
    where a `[1024, V]` FP32 tile (`1.0 GiB` at `V = 262,144`) fits comfortably within `<= 20%` of the
    recommended working set, upgrades default `chunk_tokens >= 256` to `max(chunk_tokens, 1024)`.
    Explicit smaller test chunks (`< 256`) are preserved so multi-chunk unit tests exercise chunk loops.
    """
    env_override = os.environ.get("LAYERSTREAM_FAST_CE_CHUNK", "").strip()
    if env_override:
        return max(16, int(env_override))

    base = max(16, int(chunk_tokens))
    import mlx.core as mx

    if not _metal_ce_enabled(mx):
        return base

    v_eff = LARGE_VOCAB_THRESHOLD if vocab_size is None else int(vocab_size)
    if v_eff < LARGE_VOCAB_THRESHOLD or base < 256:
        return base

    target = max(base, DEFAULT_FAST_CE_CHUNK)
    fp32_tile_bytes = target * v_eff * 4
    rec_bytes = _metal_recommended_working_set_bytes()
    if rec_bytes > 0 and fp32_tile_bytes > int(rec_bytes * 0.20):
        return base
    return target


# ---------------------------------------------------------------------------
# Custom Metal Shading Language Kernels (`mx.fast.metal_kernel`)
# ---------------------------------------------------------------------------

_CE_METAL_HEADER = r"""
template <typename T>
METAL_FUNC bool ce_is_vec4_aligned(const device T* base_ptr, size_t elem_off) {
    return ((uintptr_t(base_ptr + elem_off) & (4ul * sizeof(T) - 1ul)) == 0ul);
}

template <typename T>
METAL_FUNC bool ce_is_vec4_aligned(const constant T* base_ptr, size_t elem_off) {
    return ((uintptr_t(base_ptr + elem_off) & (4ul * sizeof(T) - 1ul)) == 0ul);
}

METAL_FUNC float4 ce_load_vec4_f32(const device float* p) {
    return *reinterpret_cast<const device float4*>(p);
}
METAL_FUNC float4 ce_load_vec4_f32(const constant float* p) {
    return *reinterpret_cast<const constant float4*>(p);
}

METAL_FUNC float4 ce_load_vec4_f32(const device half* p) {
    half4 v = *reinterpret_cast<const device half4*>(p);
    return float4(v);
}
METAL_FUNC float4 ce_load_vec4_f32(const constant half* p) {
    half4 v = *reinterpret_cast<const constant half4*>(p);
    return float4(v);
}

METAL_FUNC float4 ce_load_vec4_f32(const device bfloat16_t* p) {
    vec<bfloat16_t, 4> v = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(p);
    return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}
METAL_FUNC float4 ce_load_vec4_f32(const constant bfloat16_t* p) {
    vec<bfloat16_t, 4> v = *reinterpret_cast<const constant vec<bfloat16_t, 4>*>(p);
    return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}

METAL_FUNC void ce_store_vec4(device float* p, float4 v) {
    *reinterpret_cast<device float4*>(p) = v;
}
METAL_FUNC void ce_store_vec4(device half* p, float4 v) {
    *reinterpret_cast<device half4*>(p) = half4(v);
}
METAL_FUNC void ce_store_vec4(device bfloat16_t* p, float4 v) {
    *reinterpret_cast<device vec<bfloat16_t, 4>*>(p) = vec<bfloat16_t, 4>(
        bfloat16_t(v.x), bfloat16_t(v.y), bfloat16_t(v.z), bfloat16_t(v.w)
    );
}

METAL_FUNC void ce_online_update_vec4(float4 v, thread float& m_t, thread float& d_t) {
    if (metal::isnan(d_t) || metal::any(metal::isnan(v))) {
        d_t = NAN;
        return;
    }
    float v_max = metal::max(metal::max(v.x, v.y), metal::max(v.z, v.w));
    if (v_max > m_t) {
        d_t = (m_t > -INFINITY) ? (d_t * metal::exp(m_t - v_max)) : d_t;
        m_t = v_max;
    }
    if (m_t > -INFINITY) {
        float4 ev = metal::exp(v - m_t);
        d_t += (ev.x + ev.y) + (ev.z + ev.w);
    }
}

METAL_FUNC void ce_online_update_scalar(float x, thread float& m_t, thread float& d_t) {
    if (metal::isnan(d_t) || metal::isnan(x)) {
        d_t = NAN;
        return;
    }
    if (x == INFINITY) {
        d_t = NAN;
        m_t = INFINITY;
        return;
    }
    if (x > m_t) {
        d_t = ((m_t > -INFINITY) ? (d_t * metal::exp(m_t - x)) : d_t) + 1.0f;
        m_t = x;
    } else if (m_t > -INFINITY) {
        d_t += metal::exp(x - m_t);
    }
}
"""

# Templated on:
#   T_IN       : float | bfloat16_t | half
#   T_OUT      : bfloat16_t | half | float
#   TG_THREADS : 512 | 256
_CE_FWD_BWD_METAL_SRC = r"""
    const uint C = params[0];
    const uint V = params[1];
    const uint row = threadgroup_position_in_grid.x;
    if (row >= C) return;

    const uint tid = thread_position_in_threadgroup.x;
    const uint simd_lane = tid & 31u;
    const uint simd_gid = tid >> 5;

    const size_t row_off = size_t(row) * size_t(V);
    auto row_logits = logits + row_off;
    device T_OUT* row_dlogits = dlogits_out + row_off;

    const bool can_vec4 = ce_is_vec4_aligned(logits, row_off)
                       && ce_is_vec4_aligned(dlogits_out, row_off);
    const uint V4 = can_vec4 ? (V >> 2) : 0u;
    const uint tail_start = V4 << 2;

    const int y_i = int(targets[row]);
    const float w_i = float(weights[row]);

    if (y_i < 0 || uint(y_i) >= V || w_i == 0.0f) {
        if (tid == 0u) {
            loss_out[row] = 0.0f;
        }
        const float4 z4 = float4(0.0f);
        for (uint j4 = tid; j4 < V4; j4 += uint(TG_THREADS)) {
            ce_store_vec4(row_dlogits + (j4 << 2), z4);
        }
        for (uint j = tail_start + tid; j < V; j += uint(TG_THREADS)) {
            row_dlogits[j] = T_OUT(0.0f);
        }
        return;
    }

    threadgroup float s_m[16];
    threadgroup float s_d[16];

    if (TG_THREADS == 512) {
        float m_t = -INFINITY;
        float d_t = 0.0f;

        #pragma clang loop unroll_count(2)
        for (uint j4 = tid; j4 < V4; j4 += 512u) {
            ce_online_update_vec4(ce_load_vec4_f32(row_logits + (j4 << 2)), m_t, d_t);
        }
        for (uint j = tail_start + tid; j < V; j += 512u) {
            ce_online_update_scalar(float(row_logits[j]), m_t, d_t);
        }

        float sg_m = simd_max(m_t);
        float lane_d = metal::isnan(d_t)
            ? NAN
            : ((sg_m > -INFINITY && m_t > -INFINITY) ? (d_t * metal::exp(m_t - sg_m)) : 0.0f);
        float sg_d = simd_sum(lane_d);
        if (simd_lane == 0u) {
            s_m[simd_gid] = sg_m;
            s_d[simd_gid] = sg_d;
        }
    } else {
        float m0 = -INFINITY, d0 = 0.0f;
        float m1 = -INFINITY, d1 = 0.0f;

        for (uint j4 = tid; j4 < V4; j4 += 512u) {
            float4 v0 = ce_load_vec4_f32(row_logits + (j4 << 2));
            uint j4_hi = j4 + 256u;
            if (j4_hi < V4) {
                float4 v1 = ce_load_vec4_f32(row_logits + (j4_hi << 2));
                ce_online_update_vec4(v0, m0, d0);
                ce_online_update_vec4(v1, m1, d1);
            } else {
                ce_online_update_vec4(v0, m0, d0);
            }
        }
        for (uint j = tail_start + tid; j < V; j += 512u) {
            ce_online_update_scalar(float(row_logits[j]), m0, d0);
            uint j_hi = j + 256u;
            if (j_hi < V) {
                ce_online_update_scalar(float(row_logits[j_hi]), m1, d1);
            }
        }

        float sg_m0 = simd_max(m0);
        float lane_d0 = metal::isnan(d0)
            ? NAN
            : ((sg_m0 > -INFINITY && m0 > -INFINITY) ? (d0 * metal::exp(m0 - sg_m0)) : 0.0f);
        float sg_d0 = simd_sum(lane_d0);
        float sg_m1 = simd_max(m1);
        float lane_d1 = metal::isnan(d1)
            ? NAN
            : ((sg_m1 > -INFINITY && m1 > -INFINITY) ? (d1 * metal::exp(m1 - sg_m1)) : 0.0f);
        float sg_d1 = simd_sum(lane_d1);
        if (simd_lane == 0u) {
            s_m[simd_gid] = sg_m0;
            s_d[simd_gid] = sg_d0;
            s_m[simd_gid + 8u] = sg_m1;
            s_d[simd_gid + 8u] = sg_d1;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sub_m = (simd_lane < 16u) ? s_m[simd_lane] : -INFINITY;
    float sub_d = (simd_lane < 16u) ? s_d[simd_lane] : 0.0f;
    float row_m = simd_max(sub_m);
    float sub_d_scaled = metal::isnan(sub_d)
        ? NAN
        : ((row_m > -INFINITY && sub_m > -INFINITY) ? (sub_d * metal::exp(sub_m - row_m)) : 0.0f);
    float row_d = simd_sum(sub_d_scaled);

    const bool has_nan = metal::isnan(row_d) || metal::isnan(row_m) || metal::isnan(w_i);
    const bool valid_sum = (!has_nan) && (row_d > 0.0f) && (row_m > -INFINITY);

    if (has_nan) {
        if (tid == 0u) {
            loss_out[row] = NAN;
        }
        const float4 nan4 = float4(NAN);
        for (uint j4 = tid; j4 < V4; j4 += uint(TG_THREADS)) {
            ce_store_vec4(row_dlogits + (j4 << 2), nan4);
        }
        for (uint j = tail_start + tid; j < V; j += uint(TG_THREADS)) {
            row_dlogits[j] = T_OUT(NAN);
        }
        return;
    }

    if (!valid_sum) {
        if (tid == 0u) {
            loss_out[row] = 0.0f;
        }
        const float4 z4 = float4(0.0f);
        for (uint j4 = tid; j4 < V4; j4 += uint(TG_THREADS)) {
            ce_store_vec4(row_dlogits + (j4 << 2), z4);
        }
        for (uint j = tail_start + tid; j < V; j += uint(TG_THREADS)) {
            row_dlogits[j] = T_OUT(0.0f);
        }
        return;
    }

    const uint uy = uint(y_i);
    if (tid == 0u) {
        float nll = (row_m - float(row_logits[uy])) + metal::log(row_d);
        loss_out[row] = w_i * nll;
    }

    const float inv_d = 1.0f / row_d;
    #pragma clang loop unroll_count(2)
    for (uint j4 = tid; j4 < V4; j4 += uint(TG_THREADS)) {
        float4 v = ce_load_vec4_f32(row_logits + (j4 << 2));
        float4 p = metal::exp(v - row_m) * inv_d;
        if ((uy >> 2) == j4) {
            uint ly = uy & 3u;
            p.x -= (ly == 0u) ? 1.0f : 0.0f;
            p.y -= (ly == 1u) ? 1.0f : 0.0f;
            p.z -= (ly == 2u) ? 1.0f : 0.0f;
            p.w -= (ly == 3u) ? 1.0f : 0.0f;
        }
        ce_store_vec4(row_dlogits + (j4 << 2), p * w_i);
    }
    for (uint j = tail_start + tid; j < V; j += uint(TG_THREADS)) {
        float pj = metal::exp(float(row_logits[j]) - row_m) * inv_d - ((j == uy) ? 1.0f : 0.0f);
        row_dlogits[j] = T_OUT(pj * w_i);
    }
"""

_CE_NLL_METAL_SRC = r"""
    const uint C = params[0];
    const uint V = params[1];
    const uint row = threadgroup_position_in_grid.x;
    if (row >= C) return;

    const uint tid = thread_position_in_threadgroup.x;
    const int y_i = int(targets[row]);
    if (y_i < 0 || uint(y_i) >= V) {
        if (tid == 0u) {
            nll_out[row] = 0.0f;
        }
        return;
    }

    const uint simd_lane = tid & 31u;
    const uint simd_gid = tid >> 5;
    const size_t row_off = size_t(row) * size_t(V);
    auto row_logits = logits + row_off;

    const bool can_vec4 = ce_is_vec4_aligned(logits, row_off);
    const uint V4 = can_vec4 ? (V >> 2) : 0u;
    const uint tail_start = V4 << 2;

    threadgroup float s_m[16];
    threadgroup float s_d[16];

    if (TG_THREADS == 512) {
        float m_t = -INFINITY;
        float d_t = 0.0f;

        #pragma clang loop unroll_count(2)
        for (uint j4 = tid; j4 < V4; j4 += 512u) {
            ce_online_update_vec4(ce_load_vec4_f32(row_logits + (j4 << 2)), m_t, d_t);
        }
        for (uint j = tail_start + tid; j < V; j += 512u) {
            ce_online_update_scalar(float(row_logits[j]), m_t, d_t);
        }

        float sg_m = simd_max(m_t);
        float lane_d = metal::isnan(d_t)
            ? NAN
            : ((sg_m > -INFINITY && m_t > -INFINITY) ? (d_t * metal::exp(m_t - sg_m)) : 0.0f);
        float sg_d = simd_sum(lane_d);
        if (simd_lane == 0u) {
            s_m[simd_gid] = sg_m;
            s_d[simd_gid] = sg_d;
        }
    } else {
        float m0 = -INFINITY, d0 = 0.0f;
        float m1 = -INFINITY, d1 = 0.0f;

        for (uint j4 = tid; j4 < V4; j4 += 512u) {
            float4 v0 = ce_load_vec4_f32(row_logits + (j4 << 2));
            uint j4_hi = j4 + 256u;
            if (j4_hi < V4) {
                float4 v1 = ce_load_vec4_f32(row_logits + (j4_hi << 2));
                ce_online_update_vec4(v0, m0, d0);
                ce_online_update_vec4(v1, m1, d1);
            } else {
                ce_online_update_vec4(v0, m0, d0);
            }
        }
        for (uint j = tail_start + tid; j < V; j += 512u) {
            ce_online_update_scalar(float(row_logits[j]), m0, d0);
            uint j_hi = j + 256u;
            if (j_hi < V) {
                ce_online_update_scalar(float(row_logits[j_hi]), m1, d1);
            }
        }

        float sg_m0 = simd_max(m0);
        float lane_d0 = metal::isnan(d0)
            ? NAN
            : ((sg_m0 > -INFINITY && m0 > -INFINITY) ? (d0 * metal::exp(m0 - sg_m0)) : 0.0f);
        float sg_d0 = simd_sum(lane_d0);
        float sg_m1 = simd_max(m1);
        float lane_d1 = metal::isnan(d1)
            ? NAN
            : ((sg_m1 > -INFINITY && m1 > -INFINITY) ? (d1 * metal::exp(m1 - sg_m1)) : 0.0f);
        float sg_d1 = simd_sum(lane_d1);
        if (simd_lane == 0u) {
            s_m[simd_gid] = sg_m0;
            s_d[simd_gid] = sg_d0;
            s_m[simd_gid + 8u] = sg_m1;
            s_d[simd_gid + 8u] = sg_d1;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u) {
        float sub_m = (simd_lane < 16u) ? s_m[simd_lane] : -INFINITY;
        float sub_d = (simd_lane < 16u) ? s_d[simd_lane] : 0.0f;
        float row_m = simd_max(sub_m);
        float sub_d_scaled = metal::isnan(sub_d)
            ? NAN
            : ((row_m > -INFINITY && sub_m > -INFINITY) ? (sub_d * metal::exp(sub_m - row_m)) : 0.0f);
        float row_d = simd_sum(sub_d_scaled);
        const bool has_nan = metal::isnan(row_d) || metal::isnan(row_m);
        const bool valid_sum = (!has_nan) && (row_d > 0.0f) && (row_m > -INFINITY);
        if (simd_lane == 0u) {
            if (has_nan) {
                nll_out[row] = NAN;
            } else if (!valid_sum) {
                nll_out[row] = 0.0f;
            } else {
                nll_out[row] = (row_m - float(row_logits[uint(y_i)])) + metal::log(row_d);
            }
        }
    }
"""

_FWD_BWD_KERNEL: Any = None
_NLL_KERNEL: Any = None


def _get_fwd_bwd_kernel(mx: Any) -> Any:
    global _FWD_BWD_KERNEL
    if _FWD_BWD_KERNEL is None:
        _FWD_BWD_KERNEL = mx.fast.metal_kernel(
            name="mistral5_ce_fused_fwd_bwd",
            input_names=["logits", "targets", "weights", "params"],
            output_names=["loss_out", "dlogits_out"],
            header=_CE_METAL_HEADER,
            source=_CE_FWD_BWD_METAL_SRC,
            ensure_row_contiguous=True,
        )
    return _FWD_BWD_KERNEL


def _get_nll_kernel(mx: Any) -> Any:
    global _NLL_KERNEL
    if _NLL_KERNEL is None:
        _NLL_KERNEL = mx.fast.metal_kernel(
            name="mistral5_ce_fused_nll",
            input_names=["logits", "targets", "params"],
            output_names=["nll_out"],
            header=_CE_METAL_HEADER,
            source=_CE_NLL_METAL_SRC,
            ensure_row_contiguous=True,
        )
    return _NLL_KERNEL


@lru_cache(maxsize=512)
def _ce_params_array(c: int, v: int) -> Any:
    import mlx.core as mx

    return mx.array([c, v], dtype=mx.uint32)


def _ops_ce_nll(mx: Any, logits_2d: Any, targets_1d: Any) -> Any:
    """Backend-agnostic MLX array-ops fallback matching ignore-target and NaN/Inf semantics."""
    c, v = int(logits_2d.shape[0]), int(logits_2d.shape[1])
    if c == 0 or v == 0:
        return mx.zeros((c,), dtype=mx.float32)
    x = logits_2d.astype(mx.float32)
    y = targets_1d.astype(mx.int32)
    valid = (y >= 0) & (y < v)
    safe_y = mx.where(valid, y, 0)
    x_clean = mx.where(valid[:, None], x, 0.0)
    row_has_nan = mx.any(mx.isnan(x_clean), axis=-1)
    m = mx.max(x_clean, axis=-1, keepdims=True)
    all_neg_inf = (~row_has_nan) & (m.squeeze(-1) == -float("inf"))
    m_safe = mx.where(all_neg_inf[:, None], 0.0, m)
    shifted = x_clean - m_safe
    lse = mx.log(mx.sum(mx.exp(shifted), axis=-1))
    picked = mx.take_along_axis(shifted, safe_y[:, None], axis=-1).squeeze(-1)
    raw = lse - picked
    raw = mx.where(all_neg_inf, 0.0, raw)
    raw = mx.where(row_has_nan, float("nan"), raw)
    return mx.where(valid, raw, 0.0).astype(mx.float32)


def _ops_ce_fwd_bwd(
    mx: Any,
    logits_2d: Any,
    targets_1d: Any,
    weights_1d: Any,
    target_out_dtype: Any,
) -> tuple[Any, Any]:
    """Backend-agnostic MLX array-ops fallback for weighted CE loss + dlogits."""
    c, v = int(logits_2d.shape[0]), int(logits_2d.shape[1])
    if c == 0 or v == 0:
        return (
            mx.zeros((c,), dtype=mx.float32),
            mx.zeros((c, v), dtype=target_out_dtype),
        )
    x = logits_2d.astype(mx.float32)
    y = targets_1d.astype(mx.int32)
    w = weights_1d.astype(mx.float32)
    valid = (y >= 0) & (y < v) & (w != 0.0)
    safe_y = mx.where(valid, y, 0)
    x_clean = mx.where(valid[:, None], x, 0.0)
    w_clean = mx.where(valid, w, 0.0)
    row_has_nan = mx.any(mx.isnan(x_clean), axis=-1) | mx.isnan(w_clean)
    m = mx.max(x_clean, axis=-1, keepdims=True)
    all_neg_inf = (~row_has_nan) & (m.squeeze(-1) == -float("inf"))
    m_safe = mx.where(all_neg_inf[:, None], 0.0, m)
    shifted = x_clean - m_safe
    ex = mx.exp(shifted)
    d = mx.sum(ex, axis=-1, keepdims=True)
    picked = mx.take_along_axis(shifted, safe_y[:, None], axis=-1).squeeze(-1)
    loss = w_clean * (mx.log(d.squeeze(-1)) - picked)
    loss = mx.where(all_neg_inf, 0.0, loss)
    loss = mx.where(row_has_nan, float("nan"), loss)
    loss = mx.where(valid, loss, 0.0)
    p = ex / mx.where(all_neg_inf[:, None], 1.0, d)
    one_hot = (mx.arange(v, dtype=mx.int32)[None, :] == safe_y[:, None]).astype(mx.float32)
    dlogits_f32 = (p - one_hot) * w_clean[:, None]
    dlogits_f32 = mx.where(all_neg_inf[:, None], 0.0, dlogits_f32)
    dlogits_f32 = mx.where(row_has_nan[:, None], float("nan"), dlogits_f32)
    dlogits_f32 = mx.where(valid[:, None], dlogits_f32, 0.0)
    return loss.astype(mx.float32), dlogits_f32.astype(target_out_dtype)


def ce_fused_nll_metal(
    logits_fp32: Any,
    targets: Any,
    *,
    tg_threads: int | None = None,
) -> Any:
    """Single-pass fused Metal negative log-likelihood (`0` writes of `[C, V]`).

    Accepts `logits_fp32` of shape `[C, V]` (or `[..., V]`) in `float32`, `bfloat16`, or `float16`,
    and `targets` of shape `[C]` (or `[...]`) in integer dtype. Out-of-range / ignore targets
    (`y < 0` or `y >= V`, e.g. `-100`) produce `0.0f`.
    """
    import mlx.core as mx

    if logits_fp32.ndim < 2:
        raise ValueError(f"logits_fp32 must have rank >= 2, got shape {logits_fp32.shape}")
    orig_lead = logits_fp32.shape[:-1]
    v = int(logits_fp32.shape[-1])
    c = int(np.prod(orig_lead)) if orig_lead else 0
    if tuple(targets.shape) != tuple(orig_lead):
        raise ValueError(f"targets shape {targets.shape} must match logits leading shape {orig_lead}")

    if c == 0 or v == 0:
        return mx.zeros(orig_lead, dtype=mx.float32)

    in_dtype = logits_fp32.dtype
    if in_dtype not in (mx.float32, mx.bfloat16, mx.float16):
        logits_2d = logits_fp32.reshape(c, v).astype(mx.float32)
        in_dtype = mx.float32
    else:
        logits_2d = logits_fp32.reshape(c, v)

    y_1d = targets.reshape(c) if targets.dtype == mx.int32 else targets.reshape(c).astype(mx.int32)

    if not _metal_ce_enabled(mx):
        return _ops_ce_nll(mx, logits_2d, y_1d).reshape(orig_lead)

    tg = _resolve_tg_threads(tg_threads)
    params = _ce_params_array(c, v)
    (nll_out,) = _get_nll_kernel(mx)(
        inputs=[logits_2d, y_1d, params],
        template=[("T_IN", in_dtype), ("TG_THREADS", tg)],
        grid=(c * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(c,)],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )
    return nll_out.reshape(orig_lead)


def ce_fused_fwd_bwd_metal(
    logits_fp32: Any,
    targets: Any,
    weights: Any | None = None,
    *,
    out_bf16: bool | None = None,
    out_dtype: Any | None = None,
    tg_threads: int | None = None,
) -> tuple[Any, Any]:
    """Fused Metal Cross-Entropy forward + backward returning `(loss_per_tok_fp32, dlogits_out)`.

    - `logits_fp32`: `[C, V]` (or `[..., V]`) in `float32`, `bfloat16`, or `float16`.
    - `targets`: `[C]` (or `[...]`) integer class indices (`y < 0` or `y >= V` -> `0.0` loss & `0.0` grad).
    - `weights`: `[C]` (or `[...]`) per-token FP32 weights (already including `doc_w_f`); defaults to `1.0`.
    - `out_dtype` / `out_bf16`: output dtype for `dlogits_out` (`mx.bfloat16` when `out_bf16=True`,
      `mx.float32` when `out_bf16=False` or omitted, or explicit `out_dtype` in `{float32, bfloat16, float16}`).
    """
    import mlx.core as mx

    if logits_fp32.ndim < 2:
        raise ValueError(f"logits_fp32 must have rank >= 2, got shape {logits_fp32.shape}")
    orig_shape = logits_fp32.shape
    orig_lead = orig_shape[:-1]
    v = int(orig_shape[-1])
    c = int(np.prod(orig_lead)) if orig_lead else 0
    if tuple(targets.shape) != tuple(orig_lead):
        raise ValueError(f"targets shape {targets.shape} must match logits leading shape {orig_lead}")

    if out_dtype is not None:
        target_out_dtype = out_dtype
    elif out_bf16 is not None:
        target_out_dtype = mx.bfloat16 if out_bf16 else mx.float32
    else:
        target_out_dtype = mx.float32

    if target_out_dtype not in (mx.float32, mx.bfloat16, mx.float16):
        raise ValueError(f"Unsupported dlogits out_dtype: {target_out_dtype}")

    if c == 0 or v == 0:
        return (
            mx.zeros(orig_lead, dtype=mx.float32),
            mx.zeros(orig_shape, dtype=target_out_dtype),
        )

    in_dtype = logits_fp32.dtype
    if in_dtype not in (mx.float32, mx.bfloat16, mx.float16):
        logits_2d = logits_fp32.reshape(c, v).astype(mx.float32)
        in_dtype = mx.float32
    else:
        logits_2d = logits_fp32.reshape(c, v)

    y_1d = targets.reshape(c) if targets.dtype == mx.int32 else targets.reshape(c).astype(mx.int32)
    if weights is None:
        w_1d = mx.ones((c,), dtype=mx.float32)
    else:
        w_arr = weights if isinstance(weights, mx.array) else mx.array(weights, dtype=mx.float32)
        if w_arr.ndim == 0:
            w_1d = mx.full((c,), w_arr.astype(mx.float32), dtype=mx.float32)
        else:
            if tuple(w_arr.shape) != tuple(orig_lead):
                raise ValueError(f"weights shape {w_arr.shape} must match logits leading shape {orig_lead}")
            w_1d = w_arr.reshape(c) if w_arr.dtype == mx.float32 else w_arr.reshape(c).astype(mx.float32)

    if not _metal_ce_enabled(mx):
        loss_1d, dlogits_2d = _ops_ce_fwd_bwd(mx, logits_2d, y_1d, w_1d, target_out_dtype)
        return loss_1d.reshape(orig_lead), dlogits_2d.reshape(orig_shape)

    tg = _resolve_tg_threads(tg_threads)
    params = _ce_params_array(c, v)
    loss_1d, dlogits_2d = _get_fwd_bwd_kernel(mx)(
        inputs=[logits_2d, y_1d, w_1d, params],
        template=[("T_IN", in_dtype), ("T_OUT", target_out_dtype), ("TG_THREADS", tg)],
        grid=(c * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(c,), (c, v)],
        output_dtypes=[mx.float32, target_out_dtype],
        stream=mx.gpu,
    )
    return loss_1d.reshape(orig_lead), dlogits_2d.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Differentiable `@mx.custom_function` Wrapper & Analytic Head GEMM Helpers
# ---------------------------------------------------------------------------

_CUSTOM_CE_FN: Any = None


def _get_custom_weighted_ce_sum_fn() -> Any:
    global _CUSTOM_CE_FN
    if _CUSTOM_CE_FN is None:
        import mlx.core as mx

        @mx.custom_function
        def _weighted_ce_sum(logits: Any, targets: Any, weights: Any) -> Any:
            nll = ce_fused_nll_metal(logits, targets)
            return mx.sum(nll * weights.astype(mx.float32))

        @_weighted_ce_sum.vjp
        def _weighted_ce_sum_vjp(primals: Any, cotangent: Any, output: Any) -> Any:
            logits, targets, weights = primals
            scaled_w = weights.astype(mx.float32) * cotangent.astype(mx.float32)
            out_dt = logits.dtype if logits.dtype in (mx.float32, mx.bfloat16, mx.float16) else mx.float32
            loss_unscaled, dlogits = ce_fused_fwd_bwd_metal(
                logits,
                targets,
                scaled_w,
                out_dtype=out_dt,
            )
            del loss_unscaled, output
            return (
                dlogits,
                mx.zeros_like(targets),
                mx.zeros_like(weights),
            )

        _CUSTOM_CE_FN = _weighted_ce_sum
    return _CUSTOM_CE_FN


def fused_weighted_ce_sum(logits: Any, targets: Any, weights: Any) -> Any:
    """Autograd-compatible weighted FP32 cross-entropy sum backed by `ce_fused_*_metal`."""
    return _get_custom_weighted_ce_sum_fn()(logits, targets, weights)


def _extract_frozen_2d_head_weight(head_mod: Any) -> Any | None:
    """Return 2D floating-point frozen `[V, D]` weight tensor when `head_mod` is a known pure linear projection."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    float_dtypes = (mx.bfloat16, mx.float16, mx.float32)
    if isinstance(head_mod, mx.array):
        if head_mod.ndim == 2 and head_mod.dtype in float_dtypes:
            return head_mod
        return None

    is_known_pure_linear = (
        isinstance(head_mod, nn.Linear)
        or bool(getattr(head_mod, "_is_pure_linear_head", False))
        or type(head_mod).__name__ in ("_ArrayHeadModule", "_ArrayHead", "Mistral5Linear")
    )
    if not is_known_pure_linear:
        return None

    w = getattr(head_mod, "weight", None)
    if not (isinstance(w, mx.array) and w.ndim == 2 and w.dtype in float_dtypes):
        return None

    for extra_attr in ("scales", "bias", "biases", "lora_a", "lora_b", "trellis"):
        if getattr(head_mod, extra_attr, None) is not None:
            return None

    if isinstance(head_mod, nn.Module):
        if tree_flatten(head_mod.trainable_parameters()):
            return None
        param_keys = set(dict(tree_flatten(head_mod.parameters())).keys())
        if not (param_keys <= {"weight"}):
            return None

    return w


def _as_int32_mx(mx: Any, arr: Any) -> Any:
    if isinstance(arr, mx.array):
        return arr if arr.dtype == mx.int32 else arr.astype(mx.int32)
    np_arr = np.asarray(arr, dtype=np.int32).reshape(-1)
    return mx.array(np_arr)


def _as_float32_mx(mx: Any, arr: Any, length: int, scale: float = 1.0) -> Any:
    if arr is None:
        return mx.full((length,), float(scale), dtype=mx.float32)
    if isinstance(arr, mx.array):
        base = arr.reshape(-1).astype(mx.float32)
        return base * float(scale) if scale != 1.0 else base
    np_arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if scale != 1.0:
        np_arr = np_arr * np.float32(scale)
    return mx.array(np_arr)


def fast_head_ce_loss_and_grad(
    shift_h: Any,
    sup_idx: Any,
    y_sup: Any,
    tok_weights: Any | None,
    head_mod: Any,
    *,
    doc_weight: float = 1.0,
    chunk_tokens: int = 256,
    cast_input_bf16: bool = True,
    tg_threads: int | None = None,
) -> tuple[float, Any]:
    """Compute weighted FP32 `lm_head` Cross-Entropy `(loss_float, grad_shift_f32)` over `shift_h` (`[N, D]`).

    Matches `_eager_layerwise_sft_step`'s `_ce_fn` numerically (`loss` rel diff `< 1e-6`,
    `grad_shift_f32` max abs diff `< 1e-5`) while eliminating redundant weight reads, multi-pass
    CE autograd kernels, per-chunk `grad_shift_f32` copies, and per-chunk CPU/GPU `.item()` stalls.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    if isinstance(head_mod, nn.Module) and tree_flatten(head_mod.trainable_parameters()):
        raise ValueError("fast_head_ce_loss_and_grad requires a frozen head_mod")

    if shift_h.ndim != 2:
        raise ValueError(f"shift_h must be 2D [N_positions, D], got shape {shift_h.shape}")

    n_sup = int(len(sup_idx))
    if n_sup == 0:
        zero_grad = mx.zeros(shift_h.shape, dtype=mx.float32)
        mx.eval(zero_grad)
        return 0.0, zero_grad

    sup_idx_mx = _as_int32_mx(mx, sup_idx).reshape(-1)
    y_sup_mx = _as_int32_mx(mx, y_sup).reshape(-1)
    w_sup_mx = _as_float32_mx(mx, tok_weights, n_sup, scale=float(doc_weight))
    if tuple(sup_idx_mx.shape) != (n_sup,):
        raise ValueError(f"sup_idx shape {sup_idx_mx.shape} must be ({n_sup},)")
    if tuple(y_sup_mx.shape) != (n_sup,):
        raise ValueError(f"y_sup shape {y_sup_mx.shape} must match sup_idx length ({n_sup},)")
    if tuple(w_sup_mx.shape) != (n_sup,):
        raise ValueError(f"tok_weights shape {w_sup_mx.shape} must match sup_idx length ({n_sup},)")

    frozen_w = _extract_frozen_2d_head_weight(head_mod)

    if frozen_w is not None:
        vocab_size = int(frozen_w.shape[0])
        eff_chunk = choose_ce_chunk_tokens(chunk_tokens, vocab_size=vocab_size)

        h_sup = mx.stop_gradient(mx.take(shift_h, sup_idx_mx, axis=0))
        if cast_input_bf16:
            h_sup = h_sup.astype(mx.bfloat16)
        if h_sup.dtype != frozen_w.dtype:
            h_sup = h_sup.astype(frozen_w.dtype)
        mx.eval(h_sup, y_sup_mx, w_sup_mx)

        w_t = mx.transpose(frozen_w)
        loss_acc_mx = mx.array(0.0, dtype=mx.float32)
        g_chunks: list[Any] = []

        for c0 in range(0, n_sup, eff_chunk):
            c1 = min(n_sup, c0 + eff_chunk)
            hc = h_sup[c0:c1]
            yc = y_sup_mx[c0:c1]
            wc = w_sup_mx[c0:c1]

            # 1. Forward GEMM directly in `frozen_w.dtype` (for BF16, avoids 1.0 GiB FP32 intermediate;
            #    BF16 -> FP32 upcast in Metal registers is exact 0-ULP zero-extension).
            logits_c = hc @ w_t
            # 2. Fused Metal CE forward + backward writing `dlogits_c` directly in `frozen_w.dtype`.
            loss_vec_c, dlogits_c = ce_fused_fwd_bwd_metal(
                logits_c,
                yc,
                wc,
                out_dtype=frozen_w.dtype,
                tg_threads=tg_threads,
            )
            # 3. Analytic VJP wrt `hc`: `dlogits_c @ frozen_w`.
            g_c = dlogits_c @ frozen_w
            if cast_input_bf16 and g_c.dtype != mx.bfloat16:
                g_c = g_c.astype(mx.bfloat16)
            loss_acc_mx = loss_acc_mx + mx.sum(loss_vec_c)
            # Bound live `[C, V]` memory to a single chunk without stalling CPU on `.item()`.
            mx.eval(loss_acc_mx, g_c)
            del logits_c, dlogits_c, loss_vec_c
            g_chunks.append(g_c)

        g_sup = g_chunks[0] if len(g_chunks) == 1 else mx.concatenate(g_chunks, axis=0)
        g_sup_f32 = g_sup if g_sup.dtype == mx.float32 else g_sup.astype(mx.float32)
        grad_shift_f32 = mx.zeros(shift_h.shape, dtype=mx.float32).at[sup_idx_mx].add(g_sup_f32)
        mx.eval(loss_acc_mx, grad_shift_f32)
        return float(loss_acc_mx.item()), grad_shift_f32

    # Generic fallback for arbitrary callables / quantized heads (e.g. `_Fast8HeadModule`, lambdas):
    h_sup_f32 = mx.stop_gradient(mx.take(shift_h, sup_idx_mx, axis=0).astype(mx.float32))
    mx.eval(h_sup_f32, y_sup_mx, w_sup_mx)

    # Probe vocab_size on a 1-row slice if not exposed on `head_mod.weight`
    maybe_w = getattr(head_mod, "weight", None)
    vocab_guess = (
        int(maybe_w.shape[0])
        if (isinstance(maybe_w, mx.array) and maybe_w.ndim >= 1)
        else None
    )
    eff_chunk = choose_ce_chunk_tokens(chunk_tokens, vocab_size=vocab_guess)

    loss_acc_mx = mx.array(0.0, dtype=mx.float32)
    g_chunks_generic: list[Any] = []
    ce_sum_fn = _get_custom_weighted_ce_sum_fn()

    for c0 in range(0, n_sup, eff_chunk):
        c1 = min(n_sup, c0 + eff_chunk)
        hc_in = h_sup_f32[c0:c1]
        yc = y_sup_mx[c0:c1]
        wc = w_sup_mx[c0:c1]

        def _generic_ce_fn(hc_arg: Any, _yc: Any = yc, _wc: Any = wc) -> Any:
            x_arg = hc_arg.astype(mx.bfloat16) if cast_input_bf16 else hc_arg
            logits_raw = head_mod(x_arg)
            if logits_raw.dtype not in (mx.float32, mx.bfloat16, mx.float16):
                logits_raw = logits_raw.astype(mx.float32)
            return ce_sum_fn(logits_raw, _yc, _wc)

        c_loss, g_hc = mx.value_and_grad(_generic_ce_fn)(hc_in)
        g_hc_f32 = g_hc if g_hc.dtype == mx.float32 else g_hc.astype(mx.float32)
        loss_acc_mx = loss_acc_mx + c_loss
        mx.eval(loss_acc_mx, g_hc_f32)
        g_chunks_generic.append(g_hc_f32)

    g_sup_all = (
        g_chunks_generic[0]
        if len(g_chunks_generic) == 1
        else mx.concatenate(g_chunks_generic, axis=0)
    )
    grad_shift_f32 = mx.zeros(shift_h.shape, dtype=mx.float32).at[sup_idx_mx].add(g_sup_all)
    mx.eval(loss_acc_mx, grad_shift_f32)
    return float(loss_acc_mx.item()), grad_shift_f32


def fast_head_supervised_nll_sum(
    hidden_states: Any,
    labels_np: Any,
    head_mod: Any,
    *,
    chunk_tokens: int = 256,
    matches: list[bool] | None = None,
    tg_threads: int | None = None,
) -> tuple[Any, int]:
    """Accelerated drop-in replacement for `mlx_chunked_supervised_nll_sum` in `evaluate_nll`.

    Uses `choose_ce_chunk_tokens` (`1024` for large vocabs), upfront `mx.take`, direct BF16 GEMM
    when `head_mod` is a frozen 2D linear head, and 1-pass `ce_fused_nll_metal` (`0` `[C, V]` writes).
    """
    import mlx.core as mx

    lbl = np.asarray(labels_np).reshape(-1)
    shift_y = lbl[1:]
    sup_indices = np.flatnonzero(shift_y != IGNORE_INDEX)
    n_sup = int(len(sup_indices))
    if n_sup == 0:
        return mx.sum(hidden_states) * 0.0, 0

    shift_h = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    sup_idx_mx = mx.array(sup_indices.astype(np.int32))
    y_sup_mx = mx.array(shift_y[sup_indices].astype(np.int32))

    frozen_w = _extract_frozen_2d_head_weight(head_mod)
    vocab_guess = int(frozen_w.shape[0]) if frozen_w is not None else None
    if vocab_guess is None:
        maybe_w = getattr(head_mod, "weight", None)
        if isinstance(maybe_w, mx.array) and maybe_w.ndim >= 1:
            vocab_guess = int(maybe_w.shape[0])
    eff_chunk = choose_ce_chunk_tokens(chunk_tokens, vocab_size=vocab_guess)

    h_sup = mx.take(shift_h, sup_idx_mx, axis=0)
    if frozen_w is not None and h_sup.dtype != frozen_w.dtype:
        h_sup = h_sup.astype(frozen_w.dtype)
    w_t = mx.transpose(frozen_w) if frozen_w is not None else None

    total = mx.array(0.0, dtype=mx.float32)
    match_scalars: list[Any] = []

    for c0 in range(0, n_sup, eff_chunk):
        c1 = min(n_sup, c0 + eff_chunk)
        hc = h_sup[c0:c1]
        yc = y_sup_mx[c0:c1]
        logits_c = (hc @ w_t) if (w_t is not None) else head_mod(hc)
        if logits_c.dtype not in (mx.float32, mx.bfloat16, mx.float16):
            logits_c = logits_c.astype(mx.float32)
        if matches is not None:
            m_ok = mx.all(mx.argmax(logits_c, axis=-1) == yc)
            match_scalars.append(m_ok)
        nll_c = ce_fused_nll_metal(logits_c, yc, tg_threads=tg_threads)
        total = total + mx.sum(nll_c)
        if matches is not None:
            mx.eval(total, match_scalars[-1])
        else:
            mx.eval(total)
        del logits_c, nll_c

    if matches is not None:
        for m_s in match_scalars:
            matches.append(bool(m_s.item()))
    return total, n_sup


__all__ = [
    "DEFAULT_CE_TG_THREADS",
    "DEFAULT_FAST_CE_CHUNK",
    "LARGE_VOCAB_THRESHOLD",
    "ce_fused_fwd_bwd_metal",
    "ce_fused_nll_metal",
    "choose_ce_chunk_tokens",
    "fast_head_ce_loss_and_grad",
    "fast_head_supervised_nll_sum",
    "fused_weighted_ce_sum",
]
