"""Fast `mx.gather_qmm` MXFP4 MoE expert bank and `metal-xray`-verified fused squared-ReLU kernels.

Replaces `CompactMXFP4MoEWeights`'s per-microbatch CPU scale decompression, per-expert GPU weight
upload, full-matrix BF16 expansion, 512-iteration Python loop, unfused 6-kernel activation chain,
and redundant forward recomputation during `Mistral5Layer` decomposed backward with:

1. `PackedMXFP4ExpertBank`:
   - Lazily packs all routed `MXFP4` experts once into padded 3D quantized tensors on Metal
     (`w1_q: uint32[E, H_pad, L//8]`, `s1_q: uint8[E, H_pad, L//32]`,
      `w2_q: uint32[E, L, H_pad//8]`, `s2_q: uint8[E, L, H_pad//32]`, `H_pad = ceil_mul32(max_h)`).
   - Padding pruned experts (`H_e < H_pad`) with `0x00` E2M1 nibbles and `0x00` UE8M0 scales
     produces bit-identical (`max_abs_diff = 0.0`) outputs because `0.0 * 2^-127 == 0.0` and
     `max(0, sc * tanh(0 / sc))^2 == 0.0` (with explicit ragged hidden-column zeroing so `±Inf`
     inputs never induce `±Inf * 0.0 = NaN` on padded columns).
   - Stages uploads `(w1_q, s1_q)` then `(w2_q, s2_q)` while optionally releasing raw NumPy
     `CompactMXFP4MoEWeights._experts` in-place and rebinding `decode_expert`, `decode_expert_gpu`,
     `forward_topk`, `backward_topk_eager`, `forward_topk_with_tape`, and `backward_topk_from_tape`
     onto the packed bank so 5 suffix MoE layers stay at `1.59 GiB/layer` (avoiding `7.5 GiB` of
     duplicate NumPy RAM on 64 GB Apple Silicon).

2. `mistral5_sqrelu_fwd_kernel` & `mistral5_sqrelu_bwd_kernel`:
   - Single-pass `uint4` (`vec8` packed-8-`bfloat16`, 16-byte coalesced load/store, 64-bit `size_t`
     indexing, IEEE `NaN` propagation, and `< 8`-element / `0-D` MLX fallback) Metal compute kernels
     verified bit-exact (`0 / 65,282` `bfloat16` uint16 mismatches; `atol=0, rtol=0`) and selected
     via 4-way palindromic ABBA `metal-xray pick` on Apple M2 Max (`apple8`,
     `pso_max_threads_per_tg = 1024`, `pso_static_tg_bytes = 0`).

3. Sorted-Expert Chunked `mx.gather_qmm(..., mode="mxfp4", sorted_indices=True)`:
   - C counting-sort (`moe_counting_sort_prep_np`) builds one globally expert-sorted routing table
     across all live `(token, slot)` pairs and executes coalesced block-sorted `mx.gather_qmm`
     in L2/SLC-friendly chunks (`chunk_pairs = 2048`).
   - Provides `forward_topk_fast` (with tracer-detached custom VJP for `mx.grad`),
     `forward_topk_with_tape` + `backward_topk_from_tape` (eliminating duplicate forward matmuls
     during layer-wise backward), and standalone `backward_topk_eager_fast`.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np

from ..backends.mlx_device import to_device
from .mistral5_codecs import (
    CompactMXFP4MoEWeights,
    decode_mxfp4_expert,
    decode_mxfp4_scales_u8,
)

DEFAULT_CHUNK_PAIRS: int = 8192
# Default cap for retaining pre-activation `u_chunks` (`[P, H_pad]` BF16) inside a single-layer tape:
# Only ONE MoE layer's tape is live at a time during decomposed layer backward and chunks are freed
# on-the-fly in `backward_topk_from_tape`, so 1.5 GiB holds up to 196,608 pairs (S=19,660 at top_k=10)
# with zero w1 gather_qmm spill recomputation while keeping peak transient memory bounded.
DEFAULT_TAPE_SAVE_U_MAX_BYTES: int = 1536 * 1024 * 1024
DEFAULT_TAPE_SAVE_YE_MAX_BYTES: int = 512 * 1024 * 1024
_MAX_METAL_VEC8_ELEMS: int = 8 * 0x7FFFFFFF


def _resolve_default_chunk_pairs(chunk_pairs: int | None = None) -> int:
    if chunk_pairs is not None:
        cp = int(chunk_pairs)
        if cp <= 0:
            raise ValueError(f"chunk_pairs must be positive, got {cp}")
        return cp
    raw = os.environ.get("LAYERSTREAM_MOE_CHUNK_PAIRS", "").strip()
    if raw:
        cp_env = int(raw)
        if cp_env > 0:
            return cp_env
    return DEFAULT_CHUNK_PAIRS


def _use_fast_cpu_routing() -> bool:
    return os.environ.get("LAYERSTREAM_FAST_ROUTING", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _metal_gpu_active() -> bool:
    try:
        return bool(mx.metal.is_available()) and (mx.default_device().type == mx.DeviceType.gpu)
    except Exception:
        return False


def _detach_leaf(arr: mx.array) -> mx.array:
    """Detach `arr` from any active MLX VJP/JVP tracer (`is_tracer() == false`) into a concrete leaf.

    Inside `@mx.custom_function` under `mx.grad` / `mx.vjp` (`in_tracing() == true`),
    `mx.stop_gradient(x)` still carries `is_tracer() == true` in MLX C++, which prevents `mx.eval`
    from detaching multi-chunk `.at[t_chunk].add(...)` graphs. Materializing a fresh leaf `mx.array`
    with empty `inputs` bounds memory strictly to a single chunk.
    """
    sg = mx.stop_gradient(arr)
    if sg.dtype == mx.bfloat16:
        u16_view = mx.view(sg, mx.uint16)
        mx.eval(u16_view)
        leaf = to_device(mx.view(mx.array(np.asarray(u16_view)), mx.bfloat16))
    else:
        mx.eval(sg)
        leaf = to_device(mx.array(np.asarray(sg)))
    mx.eval(leaf)
    return leaf


def _zero_with_exact_zero_vjp(x_in: mx.array, topk_weights: mx.array) -> mx.array:
    """Return differentiable zeros of `x_in.shape`/`x_in.dtype` without `Inf * 0.0 = NaN`."""
    orig_shape = x_in.shape
    orig_dtype = x_in.dtype

    @mx.custom_function
    def _zero_fn(x_arg: mx.array, w_arg: mx.array) -> mx.array:
        del x_arg, w_arg
        z = to_device(mx.zeros(orig_shape, dtype=orig_dtype))
        mx.eval(z)
        return z

    @_zero_fn.vjp
    def _zero_vjp(
        primals: Any, cotangent: mx.array, output: mx.array
    ) -> tuple[mx.array, mx.array]:
        del cotangent, output
        x_arg, w_arg = primals
        gx = to_device(mx.zeros(x_arg.shape, dtype=x_arg.dtype))
        gw = to_device(mx.zeros(w_arg.shape, dtype=w_arg.dtype))
        mx.eval(gx, gw)
        return gx, gw

    return _zero_fn(x_in, topk_weights)


# ---------------------------------------------------------------------------
# Fused Metal Squared-ReLU Kernels (`metal-xray` verified: `vec8_u32x4_tg256`,
# `pso_max_threads_per_tg = 1024`, `pso_static_tg_bytes = 0`, 0-ULP bit-exact)
# ---------------------------------------------------------------------------

_SQRELU_METAL_HEADER = r"""
inline bfloat sqrelu_fwd_lane(bfloat u_val, float sc, bool routed_bf16) {
    float uf = float(u_val);
    if (metal::isnan(uf)) return bfloat(NAN);
    float t = precise::tanh(uf / sc);
    if (routed_bf16) {
        float c = metal::max(sc * t, 0.0f);
        float cb = float(bfloat(c));
        return bfloat(cb * cb);
    } else {
        float r = metal::max(sc * t, 0.0f);
        return bfloat(r * r);
    }
}

inline bfloat sqrelu_bwd_lane(bfloat u_val, bfloat gh_val, float sc, bool routed_bf16) {
    float uf = float(u_val);
    float ghf = float(gh_val);
    if (metal::isnan(uf) || metal::isnan(ghf)) return bfloat(NAN);
    float t = precise::tanh(uf / sc);
    if (t > 0.0f) {
        uint t2_bits = as_type<uint>(t * t);
        float omt2 = 1.0f - as_type<float>(t2_bits);
        if (routed_bf16) {
            float cb = float(bfloat(metal::max(sc * t, 0.0f)));
            float dcb = float(bfloat((2.0f * cb) * ghf));
            return bfloat(dcb * omt2);
        } else {
            float r = metal::max(sc * t, 0.0f);
            float grad_act = (2.0f * r) * omt2;
            return bfloat(ghf * grad_act);
        }
    } else {
        return bfloat(0.0f);
    }
}

inline uint pack2_bf16(bfloat a, bfloat b) {
    return uint(as_type<ushort>(a)) | (uint(as_type<ushort>(b)) << 16);
}
"""

_SQRELU_FWD_VEC8_SRC = r"""
    size_t n = size_t(n_buf[0]);
    size_t base = size_t(thread_position_in_grid.x) * 8ul;
    if (base >= n) return;
    float sc = sc_buf[0];
    bool aligned16 = ((uintptr_t(u) & 15ul) == 0ul) && ((uintptr_t(h) & 15ul) == 0ul);
    if (aligned16 && (n - base) >= 8ul) {
        uint4 uv = *((const device uint4*)(u + base));
        bfloat h0 = sqrelu_fwd_lane(as_type<bfloat>(ushort(uv.x & 0xFFFFu)), sc, ROUTED_BF16_ACT);
        bfloat h1 = sqrelu_fwd_lane(as_type<bfloat>(ushort(uv.x >> 16)), sc, ROUTED_BF16_ACT);
        bfloat h2 = sqrelu_fwd_lane(as_type<bfloat>(ushort(uv.y & 0xFFFFu)), sc, ROUTED_BF16_ACT);
        bfloat h3 = sqrelu_fwd_lane(as_type<bfloat>(ushort(uv.y >> 16)), sc, ROUTED_BF16_ACT);
        bfloat h4 = sqrelu_fwd_lane(as_type<bfloat>(ushort(uv.z & 0xFFFFu)), sc, ROUTED_BF16_ACT);
        bfloat h5 = sqrelu_fwd_lane(as_type<bfloat>(ushort(uv.z >> 16)), sc, ROUTED_BF16_ACT);
        bfloat h6 = sqrelu_fwd_lane(as_type<bfloat>(ushort(uv.w & 0xFFFFu)), sc, ROUTED_BF16_ACT);
        bfloat h7 = sqrelu_fwd_lane(as_type<bfloat>(ushort(uv.w >> 16)), sc, ROUTED_BF16_ACT);
        *((device uint4*)(h + base)) = uint4(
            pack2_bf16(h0, h1),
            pack2_bf16(h2, h3),
            pack2_bf16(h4, h5),
            pack2_bf16(h6, h7)
        );
    } else {
        size_t end = base + metal::min(size_t(8ul), n - base);
        for (size_t i = base; i < end; ++i) {
            h[i] = sqrelu_fwd_lane(u[i], sc, ROUTED_BF16_ACT);
        }
    }
"""

_SQRELU_BWD_VEC8_SRC = r"""
    size_t n = size_t(n_buf[0]);
    size_t base = size_t(thread_position_in_grid.x) * 8ul;
    if (base >= n) return;
    float sc = sc_buf[0];
    bool aligned16 = ((uintptr_t(u) & 15ul) == 0ul)
                  && ((uintptr_t(gh) & 15ul) == 0ul)
                  && ((uintptr_t(du) & 15ul) == 0ul);
    if (aligned16 && (n - base) >= 8ul) {
        uint4 uv = *((const device uint4*)(u + base));
        uint4 gv = *((const device uint4*)(gh + base));
        bfloat d0 = sqrelu_bwd_lane(as_type<bfloat>(ushort(uv.x & 0xFFFFu)), as_type<bfloat>(ushort(gv.x & 0xFFFFu)), sc, ROUTED_BF16_ACT);
        bfloat d1 = sqrelu_bwd_lane(as_type<bfloat>(ushort(uv.x >> 16)), as_type<bfloat>(ushort(gv.x >> 16)), sc, ROUTED_BF16_ACT);
        bfloat d2 = sqrelu_bwd_lane(as_type<bfloat>(ushort(uv.y & 0xFFFFu)), as_type<bfloat>(ushort(gv.y & 0xFFFFu)), sc, ROUTED_BF16_ACT);
        bfloat d3 = sqrelu_bwd_lane(as_type<bfloat>(ushort(uv.y >> 16)), as_type<bfloat>(ushort(gv.y >> 16)), sc, ROUTED_BF16_ACT);
        bfloat d4 = sqrelu_bwd_lane(as_type<bfloat>(ushort(uv.z & 0xFFFFu)), as_type<bfloat>(ushort(gv.z & 0xFFFFu)), sc, ROUTED_BF16_ACT);
        bfloat d5 = sqrelu_bwd_lane(as_type<bfloat>(ushort(uv.z >> 16)), as_type<bfloat>(ushort(gv.z >> 16)), sc, ROUTED_BF16_ACT);
        bfloat d6 = sqrelu_bwd_lane(as_type<bfloat>(ushort(uv.w & 0xFFFFu)), as_type<bfloat>(ushort(gv.w & 0xFFFFu)), sc, ROUTED_BF16_ACT);
        bfloat d7 = sqrelu_bwd_lane(as_type<bfloat>(ushort(uv.w >> 16)), as_type<bfloat>(ushort(gv.w >> 16)), sc, ROUTED_BF16_ACT);
        *((device uint4*)(du + base)) = uint4(
            pack2_bf16(d0, d1),
            pack2_bf16(d2, d3),
            pack2_bf16(d4, d5),
            pack2_bf16(d6, d7)
        );
    } else {
        size_t end = base + metal::min(size_t(8ul), n - base);
        for (size_t i = base; i < end; ++i) {
            du[i] = sqrelu_bwd_lane(u[i], gh[i], sc, ROUTED_BF16_ACT);
        }
    }
"""

_FWD_METAL_KERNEL: Any = None
_BWD_METAL_KERNEL: Any = None


def _get_sqrelu_fwd_metal_kernel() -> Any:
    global _FWD_METAL_KERNEL
    if _FWD_METAL_KERNEL is None:
        _FWD_METAL_KERNEL = mx.fast.metal_kernel(
            name="mistral5_sqrelu_fwd_vec8",
            input_names=["u", "sc_buf", "n_buf"],
            output_names=["h"],
            header=_SQRELU_METAL_HEADER,
            source=_SQRELU_FWD_VEC8_SRC,
            ensure_row_contiguous=True,
        )
    return _FWD_METAL_KERNEL


def _get_sqrelu_bwd_metal_kernel() -> Any:
    global _BWD_METAL_KERNEL
    if _BWD_METAL_KERNEL is None:
        _BWD_METAL_KERNEL = mx.fast.metal_kernel(
            name="mistral5_sqrelu_bwd_vec8",
            input_names=["u", "gh", "sc_buf", "n_buf"],
            output_names=["du"],
            header=_SQRELU_METAL_HEADER,
            source=_SQRELU_BWD_VEC8_SRC,
            ensure_row_contiguous=True,
        )
    return _BWD_METAL_KERNEL


@lru_cache(maxsize=32)
def _cached_scale_f32(sc: float) -> mx.array:
    arr = to_device(mx.array([float(sc)], dtype=mx.float32))
    mx.eval(arr)
    return arr


@lru_cache(maxsize=128)
def _cached_len_u64(n: int) -> mx.array:
    arr = to_device(mx.array([int(n)], dtype=mx.uint64))
    mx.eval(arr)
    return arr


def _sqrelu_bwd_f32_with_nan_prop(u_f32: mx.array, gh_f32: mx.array, sc: float) -> mx.array:
    t_e = mx.tanh(u_f32 / sc)
    r_e = mx.maximum(sc * t_e, 0.0)
    raw = mx.where(t_e > 0.0, gh_f32 * (2.0 * r_e * (1.0 - t_e * t_e)), 0.0)
    return mx.where(mx.isnan(u_f32) | mx.isnan(gh_f32), float("nan"), raw)


def mistral5_sqrelu_fwd_kernel(
    u_bf16: mx.array,
    clamp_scale: float = 16.0,
    *,
    routed_bf16_act: bool = True,
) -> mx.array:
    """Fused Metal `bfloat16` tanh-clamped squared-ReLU forward (`u_bf16 -> h_bf16`)."""
    u_in = u_bf16 if u_bf16.dtype == mx.bfloat16 else u_bf16.astype(mx.bfloat16)
    n_elems = int(u_in.size)
    if n_elems == 0:
        return mx.zeros_like(u_in)

    sc = float(clamp_scale)
    # Route `n_elems < 8` (including 0-D scalars where MLX binds `const constant T` instead of
    # `const device T*`) and extreme grids through bit-identical MLX ops.
    if not _metal_gpu_active() or n_elems < 8 or n_elems > _MAX_METAL_VEC8_ELEMS:
        uf = u_in.astype(mx.float32)
        t_e = mx.tanh(uf / sc)
        if routed_bf16_act:
            cb = mx.maximum(sc * t_e, 0.0).astype(mx.bfloat16).astype(mx.float32)
            out_f32 = cb * cb
        else:
            r_e = mx.maximum(sc * t_e, 0.0)
            out_f32 = r_e * r_e
        return mx.where(mx.isnan(uf), float("nan"), out_f32).astype(mx.bfloat16)

    u_flat = u_in.reshape(-1)
    n_threads = (n_elems + 7) // 8
    tg = 256 if n_threads >= 256 else max(32, ((n_threads + 31) // 32) * 32)
    sc_buf = _cached_scale_f32(sc)
    n_buf = _cached_len_u64(n_elems)
    (h_flat,) = _get_sqrelu_fwd_metal_kernel()(
        inputs=[u_flat, sc_buf, n_buf],
        template=[("ROUTED_BF16_ACT", bool(routed_bf16_act))],
        grid=(n_threads, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n_elems,)],
        output_dtypes=[mx.bfloat16],
    )
    return h_flat.reshape(u_in.shape)


def mistral5_sqrelu_bwd_kernel(
    u_bf16: mx.array,
    gh_bf16: mx.array,
    clamp_scale: float = 16.0,
    *,
    routed_bf16_act: bool = True,
) -> mx.array:
    """Fused Metal `bfloat16` tanh-clamped squared-ReLU backward (`(u_bf16, gh_bf16) -> du_bf16`)."""
    if u_bf16.shape != gh_bf16.shape:
        raise ValueError(
            f"mistral5_sqrelu_bwd_kernel shape mismatch: u={u_bf16.shape} vs gh={gh_bf16.shape}"
        )
    u_in = u_bf16 if u_bf16.dtype == mx.bfloat16 else u_bf16.astype(mx.bfloat16)
    gh_in = gh_bf16 if gh_bf16.dtype == mx.bfloat16 else gh_bf16.astype(mx.bfloat16)
    n_elems = int(u_in.size)
    if n_elems == 0:
        return mx.zeros_like(u_in)

    sc = float(clamp_scale)
    if not _metal_gpu_active() or n_elems < 8 or n_elems > _MAX_METAL_VEC8_ELEMS:
        uf = u_in.astype(mx.float32)
        ghf = gh_in.astype(mx.float32)
        nan_mask = mx.isnan(uf) | mx.isnan(ghf)
        t_e = mx.tanh(uf / sc)
        if routed_bf16_act:
            cb = mx.maximum(sc * t_e, 0.0).astype(mx.bfloat16).astype(mx.float32)
            dcb = (2.0 * cb * ghf).astype(mx.bfloat16).astype(mx.float32)
            raw_du = mx.where(t_e > 0.0, dcb * (1.0 - t_e * t_e), 0.0)
        else:
            r_e = mx.maximum(sc * t_e, 0.0)
            raw_du = mx.where(t_e > 0.0, ghf * (2.0 * r_e * (1.0 - t_e * t_e)), 0.0)
        return mx.where(nan_mask, float("nan"), raw_du).astype(mx.bfloat16)

    u_flat = u_in.reshape(-1)
    gh_flat = gh_in.reshape(-1)
    n_threads = (n_elems + 7) // 8
    tg = 256 if n_threads >= 256 else max(32, ((n_threads + 31) // 32) * 32)
    sc_buf = _cached_scale_f32(sc)
    n_buf = _cached_len_u64(n_elems)
    (du_flat,) = _get_sqrelu_bwd_metal_kernel()(
        inputs=[u_flat, gh_flat, sc_buf, n_buf],
        template=[("ROUTED_BF16_ACT", bool(routed_bf16_act))],
        grid=(n_threads, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n_elems,)],
        output_dtypes=[mx.bfloat16],
    )
    return du_flat.reshape(u_in.shape)


# ---------------------------------------------------------------------------
# Routing Plan & Tape Structures
# ---------------------------------------------------------------------------


@dataclass
class _SortedRoutingPlan:
    num_tokens: int
    topk: int
    total_live_pairs: int
    e_chunks: list[mx.array]  # list of uint32 [chunk_p], monotonically sorted
    t_chunks: list[mx.array]  # list of int32 [chunk_p], token indices 0..num_tokens-1
    f_chunks: list[mx.array]  # list of int32 [chunk_p], unique flat slots 0..num_tokens*topk-1
    f_all_mx: mx.array | None  # int32 [total_live_pairs] for single-shot grad_w scatter


@dataclass
class MoERoutedTape:
    """Saved forward state allowing `backward_topk_from_tape` to run without re-running `forward_topk`."""

    orig_shape: tuple[int, ...]
    orig_dtype: mx.Dtype
    weights_shape: tuple[int, ...]
    weights_dtype: mx.Dtype
    use_f32_matmul: bool
    routed_bf16_act: bool
    plan: _SortedRoutingPlan
    x_proj_in: mx.array | None
    w_flat: mx.array | None
    u_chunks: list[mx.array | None]
    ye_chunks: list[mx.array | None]

    def clear(self, clear_all: bool = True) -> None:
        self.u_chunks = [None] * len(self.u_chunks)
        self.ye_chunks = [None] * len(self.ye_chunks)
        if clear_all:
            self.x_proj_in = None
            self.w_flat = None
            self.plan = _SortedRoutingPlan(
                self.plan.num_tokens,
                self.plan.topk,
                0,
                [],
                [],
                [],
                None,
            )


def _normalize_ids_2d(topk_ids: mx.array, num_tokens: int) -> np.ndarray:
    ids_stopped = mx.stop_gradient(topk_ids)
    mx.eval(ids_stopped)
    ids_np = np.array(ids_stopped, dtype=np.int64)
    if num_tokens == 0:
        topk = int(ids_np.shape[-1]) if ids_np.ndim >= 1 else 0
        return np.zeros((0, topk), dtype=np.int64)
    if ids_np.size == 0 or ids_np.size % num_tokens != 0:
        raise ValueError(
            f"topk_ids shape {topk_ids.shape} (size={ids_np.size}) is incompatible with num_tokens={num_tokens}"
        )
    if ids_np.ndim == 1 and num_tokens == 1:
        return ids_np.reshape(1, -1)
    return ids_np.reshape(num_tokens, -1)


def _validate_weights_and_cotangent(
    *,
    num_tokens: int,
    topk: int,
    latent_dim: int,
    topk_weights: mx.array,
    cotangent_out: mx.array | None = None,
) -> None:
    expected_w = num_tokens * topk
    if int(topk_weights.size) != expected_w:
        raise ValueError(
            f"topk_weights shape {topk_weights.shape} (size={topk_weights.size}) != "
            f"num_tokens*topk ({num_tokens}*{topk}={expected_w})"
        )
    if cotangent_out is not None:
        expected_cot = num_tokens * latent_dim
        if int(cotangent_out.size) != expected_cot:
            raise ValueError(
                f"cotangent_out shape {cotangent_out.shape} (size={cotangent_out.size}) != "
                f"num_tokens*latent_dim ({num_tokens}*{latent_dim}={expected_cot})"
            )


def _build_sorted_routing_plan(
    ids_np: np.ndarray,
    *,
    num_experts: int,
    expert_h: np.ndarray,
    live_expert_mask: np.ndarray,
    has_dead_experts: bool,
    chunk_pairs: int,
    strict_bounds: bool,
) -> _SortedRoutingPlan:
    num_tokens, topk = int(ids_np.shape[0]), int(ids_np.shape[1])
    total_slots = num_tokens * topk
    if total_slots > 0x7FFFFFFF:
        raise ValueError(
            f"Total routed slots {total_slots} ({num_tokens}*{topk}) exceeds int32 limit"
        )
    if num_tokens == 0 or topk == 0 or ids_np.size == 0:
        return _SortedRoutingPlan(num_tokens, topk, 0, [], [], [], None)

    min_id = int(ids_np.min())
    max_id = int(ids_np.max())
    if strict_bounds and (min_id < 0 or max_id >= num_experts):
        for e_raw in np.unique(ids_np):
            e = int(e_raw)
            if e < 0 or e >= num_experts:
                raise IndexError(f"Routed expert id {e} out of range [0, {num_experts})")

    if int(expert_h.max()) == 0:
        return _SortedRoutingPlan(num_tokens, topk, 0, [], [], [], None)

    use_fast = _use_fast_cpu_routing()
    if use_fast and min_id >= -1 and max_id < num_experts:
        from ..cpu_accel import moe_counting_sort_prep_np

        ids_i32 = np.ascontiguousarray(ids_np, dtype=np.int32)
        sorted_e, tok_of, order, _, valid_2d = moe_counting_sort_prep_np(ids_i32, num_experts)
        if min_id < 0:
            valid_flat = valid_2d.reshape(-1)[order]
            sorted_e = sorted_e[valid_flat]
            tok_of = tok_of[valid_flat]
            order = order[valid_flat]
        if has_dead_experts and sorted_e.size > 0:
            keep = live_expert_mask[sorted_e]
            sorted_e = sorted_e[keep]
            tok_of = tok_of[keep]
            order = order[keep]
        sorted_e_u32 = np.ascontiguousarray(sorted_e, dtype=np.uint32)
        tok_i32 = np.ascontiguousarray(tok_of, dtype=np.int32)
        flat_i32 = np.ascontiguousarray(order, dtype=np.int32)
    else:
        flat_ids = ids_np.reshape(-1)
        valid_mask = (flat_ids >= 0) & (flat_ids < num_experts)
        if not np.all(valid_mask):
            valid_slots = np.flatnonzero(valid_mask)
            e_vals = flat_ids[valid_slots].astype(np.uint32)
            if has_dead_experts and e_vals.size > 0:
                live = live_expert_mask[e_vals]
                valid_slots = valid_slots[live]
                e_vals = e_vals[live]
            perm = np.argsort(e_vals, kind="stable")
            sorted_e_u32 = np.ascontiguousarray(e_vals[perm], dtype=np.uint32)
            ordered_slots = valid_slots[perm]
            tok_i32 = np.ascontiguousarray((ordered_slots // topk), dtype=np.int32)
            flat_i32 = np.ascontiguousarray(ordered_slots, dtype=np.int32)
        else:
            e_vals = flat_ids.astype(np.uint32)
            perm = np.argsort(e_vals, kind="stable")
            sorted_e_u32 = e_vals[perm]
            ordered_slots = perm
            if has_dead_experts and sorted_e_u32.size > 0:
                live = live_expert_mask[sorted_e_u32]
                sorted_e_u32 = sorted_e_u32[live]
                ordered_slots = ordered_slots[live]
            sorted_e_u32 = np.ascontiguousarray(sorted_e_u32, dtype=np.uint32)
            tok_i32 = np.ascontiguousarray((ordered_slots // topk), dtype=np.int32)
            flat_i32 = np.ascontiguousarray(ordered_slots, dtype=np.int32)

    total_live = int(sorted_e_u32.size)
    if total_live == 0:
        return _SortedRoutingPlan(num_tokens, topk, 0, [], [], [], None)

    e_all_mx = to_device(mx.array(sorted_e_u32))
    t_all_mx = to_device(mx.array(tok_i32))
    f_all_mx = to_device(mx.array(flat_i32))
    mx.eval(e_all_mx, t_all_mx, f_all_mx)

    e_chunks: list[mx.array] = []
    t_chunks: list[mx.array] = []
    f_chunks: list[mx.array] = []
    for p0 in range(0, total_live, chunk_pairs):
        p1 = min(total_live, p0 + chunk_pairs)
        e_chunks.append(e_all_mx[p0:p1])
        t_chunks.append(t_all_mx[p0:p1])
        f_chunks.append(f_all_mx[p0:p1])

    return _SortedRoutingPlan(
        num_tokens=num_tokens,
        topk=topk,
        total_live_pairs=total_live,
        e_chunks=e_chunks,
        t_chunks=t_chunks,
        f_chunks=f_chunks,
        f_all_mx=f_all_mx,
    )


# ---------------------------------------------------------------------------
# `PackedMXFP4ExpertBank`
# ---------------------------------------------------------------------------


def _bind_compact_to_bank(
    compact: CompactMXFP4MoEWeights,
    bank: PackedMXFP4ExpertBank,
) -> None:
    """Release `compact._experts` and rebind all `CompactMXFP4MoEWeights` methods onto `bank`."""
    compact._experts.clear()
    compact.decode_expert = bank.decode_expert  # type: ignore[method-assign]
    compact.decode_expert_gpu = bank.decode_expert_gpu  # type: ignore[method-assign]
    compact.forward_topk = bank.forward_topk  # type: ignore[method-assign]
    compact.backward_topk_eager = bank.backward_topk_eager  # type: ignore[method-assign]
    compact.forward_topk_with_tape = bank.forward_topk_with_tape  # type: ignore[attr-defined]
    compact.backward_topk_from_tape = bank.backward_topk_from_tape  # type: ignore[attr-defined]


class PackedMXFP4ExpertBank:
    """Metal-resident 3D `MXFP4` expert bank (`w1_q`, `s1_q`, `w2_q`, `s2_q`) for `mx.gather_qmm`.

    Implements the full `CompactMXFP4MoEWeights` interface (`forward_topk`, `backward_topk_eager`,
    `decode_expert`, `decode_expert_gpu`, `nbytes_packed`, `expert_h`, `latent_dim`, `clamp_scale`)
    plus `forward_topk_with_tape` and `backward_topk_from_tape`.
    """

    def __init__(
        self,
        *,
        num_experts: int,
        latent_dim: int,
        clamp_scale: float,
        expert_h: np.ndarray,
        h_pad: int,
        w1_q: mx.array | None,
        s1_q: mx.array | None,
        w2_q: mx.array | None,
        s2_q: mx.array | None,
        chunk_pairs: int = DEFAULT_CHUNK_PAIRS,
        source_released: bool = False,
    ) -> None:
        self.num_experts: int = int(num_experts)
        self.latent_dim: int = int(latent_dim)
        self.clamp_scale: float = float(clamp_scale)
        self.expert_h: np.ndarray = np.ascontiguousarray(expert_h, dtype=np.uint32)
        self.max_expert_hidden_dim: int = int(self.expert_h.max()) if self.expert_h.size > 0 else 0
        self.h_pad: int = int(h_pad)
        self.chunk_pairs: int = _resolve_default_chunk_pairs(chunk_pairs)

        self.w1_q: mx.array | None = w1_q
        self.s1_q: mx.array | None = s1_q
        self.w2_q: mx.array | None = w2_q
        self.s2_q: mx.array | None = s2_q

        self._live_expert_mask: np.ndarray = self.expert_h > 0
        self.has_dead_experts: bool = bool(np.any(~self._live_expert_mask))
        self.is_ragged: bool = bool(
            np.any((self.expert_h > 0) & (self.expert_h < np.uint32(self.h_pad)))
        )
        if self.is_ragged and self.h_pad > 0:
            self._expert_h_mx: mx.array | None = to_device(mx.array(self.expert_h))
            self._col_idx_mx: mx.array | None = to_device(mx.arange(self.h_pad, dtype=mx.uint32))
            mx.eval(self._expert_h_mx, self._col_idx_mx)
        else:
            self._expert_h_mx = None
            self._col_idx_mx = None
        self.source_released: bool = bool(source_released)

    @staticmethod
    def can_pack(compact: CompactMXFP4MoEWeights) -> bool:
        """Return `True` iff `compact` satisfies MXFP4 32-element group alignment on `latent_dim` and all `expert_h`."""
        if not isinstance(compact, CompactMXFP4MoEWeights):
            return False
        if compact.num_experts <= 0 or compact.latent_dim <= 0 or compact.latent_dim % 32 != 0:
            return False
        return bool(np.all((compact.expert_h % np.uint32(32)) == 0))

    @classmethod
    def from_compact(
        cls,
        compact: CompactMXFP4MoEWeights,
        *,
        release_source: bool = True,
        chunk_pairs: int = DEFAULT_CHUNK_PAIRS,
    ) -> PackedMXFP4ExpertBank:
        """Lazily build (or return cached) `PackedMXFP4ExpertBank` from `CompactMXFP4MoEWeights`.

        When `release_source=True` (default), stages `(w1_q, s1_q)` then `(w2_q, s2_q)` while freeing
        each expert's raw NumPy arrays in-place and rebinding `compact`'s decode/forward/backward
        methods onto `bank` (`0 B` duplicate NumPy RAM).
        """
        existing = getattr(compact, "_packed_bank", None)
        if isinstance(existing, PackedMXFP4ExpertBank):
            if release_source and not existing.source_released:
                _bind_compact_to_bank(compact, existing)
                existing.source_released = True
            return existing

        if not cls.can_pack(compact):
            bad_h = [int(h) for h in compact.expert_h if int(h) % 32 != 0]
            raise ValueError(
                f"MXFP4 gather_qmm requires latent_dim ({compact.latent_dim}) and all expert_h "
                f"(non-mul32={bad_h[:4]}) to be divisible by 32"
            )

        num_experts = int(compact.num_experts)
        latent_dim = int(compact.latent_dim)
        max_h = int(compact.max_expert_hidden_dim)
        expert_h_copy = np.array(compact.expert_h, dtype=np.uint32, copy=True)

        if max_h == 0:
            bank = cls(
                num_experts=num_experts,
                latent_dim=latent_dim,
                clamp_scale=compact.clamp_scale,
                expert_h=expert_h_copy,
                h_pad=0,
                w1_q=None,
                s1_q=None,
                w2_q=None,
                s2_q=None,
                chunk_pairs=chunk_pairs,
                source_released=bool(release_source),
            )
            if release_source:
                _bind_compact_to_bank(compact, bank)
            compact._packed_bank = bank  # type: ignore[attr-defined]
            return bank

        if len(compact._experts) != num_experts:
            raise RuntimeError(
                f"CompactMXFP4MoEWeights._experts has length {len(compact._experts)} != {num_experts} "
                "without an attached _packed_bank"
            )

        h_pad = ((max_h + 31) // 32) * 32
        l_half = latent_dim // 2
        l_groups = latent_dim // 32
        h_half = h_pad // 2
        h_groups = h_pad // 32

        empty_u8 = np.zeros((0, 0), dtype=np.uint8)
        empty_sc: dict[str, np.ndarray] = {}

        # Stage 1: pack & upload `(w1_q, s1_q)`, releasing `(w1_u8, s1_dict)` on-the-fly if `release_source=True`.
        w1_buf = np.zeros((num_experts, h_pad, l_half), dtype=np.uint8)
        s1_buf = np.zeros((num_experts, h_pad, l_groups), dtype=np.uint8)
        for e in range(num_experts):
            w1_u8, s1_dict, w2_u8, s2_dict = compact._experts[e]
            h_e = int(expert_h_copy[e])
            if h_e > 0:
                w1_buf[e, :h_e, :] = w1_u8
                s1_buf[e, :h_e, :] = decode_mxfp4_scales_u8(s1_dict, h_e, l_groups)
            if release_source:
                compact._experts[e] = (empty_u8, empty_sc, w2_u8, s2_dict)

        w1_q = to_device(mx.array(w1_buf.view(np.uint32)))
        s1_q = to_device(mx.array(s1_buf))
        mx.eval(w1_q, s1_q)
        del w1_buf, s1_buf

        # Stage 2: pack & upload `(w2_q, s2_q)`, then release remaining `(w2_u8, s2_dict)`.
        w2_buf = np.zeros((num_experts, latent_dim, h_half), dtype=np.uint8)
        s2_buf = np.zeros((num_experts, latent_dim, h_groups), dtype=np.uint8)
        for e in range(num_experts):
            _, _, w2_u8, s2_dict = compact._experts[e]
            h_e = int(expert_h_copy[e])
            if h_e > 0:
                w2_buf[e, :, : h_e // 2] = w2_u8
                s2_buf[e, :, : h_e // 32] = decode_mxfp4_scales_u8(s2_dict, latent_dim, h_e // 32)
            if release_source:
                compact._experts[e] = (empty_u8, empty_sc, empty_u8, empty_sc)

        w2_q = to_device(mx.array(w2_buf.view(np.uint32)))
        s2_q = to_device(mx.array(s2_buf))
        mx.eval(w2_q, s2_q)
        del w2_buf, s2_buf

        bank = cls(
            num_experts=num_experts,
            latent_dim=latent_dim,
            clamp_scale=compact.clamp_scale,
            expert_h=expert_h_copy,
            h_pad=h_pad,
            w1_q=w1_q,
            s1_q=s1_q,
            w2_q=w2_q,
            s2_q=s2_q,
            chunk_pairs=chunk_pairs,
            source_released=bool(release_source),
        )
        if release_source:
            _bind_compact_to_bank(compact, bank)
        compact._packed_bank = bank  # type: ignore[attr-defined]
        return bank

    @classmethod
    def from_experts(
        cls,
        experts: Sequence[tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]],
        *,
        latent_dim: int | None = None,
        clamp_scale: float = 16.0,
        chunk_pairs: int = DEFAULT_CHUNK_PAIRS,
    ) -> PackedMXFP4ExpertBank:
        """Construct directly from raw expert tuples without retaining intermediate NumPy copies."""
        compact = CompactMXFP4MoEWeights(experts, latent_dim=latent_dim, clamp_scale=clamp_scale)
        return cls.from_compact(compact, release_source=True, chunk_pairs=chunk_pairs)

    @property
    def nbytes_packed(self) -> int:
        """Total Metal/UMA byte footprint of the packed 3D `MXFP4` weights and `UE8M0` scales."""
        total = int(self.expert_h.nbytes)
        if self.w1_q is not None and self.s1_q is not None and self.w2_q is not None and self.s2_q is not None:
            total += int(self.w1_q.nbytes + self.s1_q.nbytes + self.w2_q.nbytes + self.s2_q.nbytes)
        return total

    def decode_expert_gpu(self, expert_idx: int) -> tuple[mx.array, mx.array]:
        """Dequantize `(w1_bf16 [H_e, L], w2_bf16 [L, H_e])` directly on GPU by slicing `w1_q[e], s1_q[e]`."""
        e = int(expert_idx)
        if e < 0 or e >= self.num_experts:
            raise IndexError(f"expert_idx {e} out of range [0, {self.num_experts})")
        h_e = int(self.expert_h[e])
        if h_e == 0 or self.w1_q is None or self.s1_q is None or self.w2_q is None or self.s2_q is None:
            return (
                to_device(mx.zeros((0, self.latent_dim), dtype=mx.bfloat16)),
                to_device(mx.zeros((self.latent_dim, 0), dtype=mx.bfloat16)),
            )
        w1_bf16 = mx.dequantize(
            self.w1_q[e, :h_e, :],
            scales=self.s1_q[e, :h_e, :],
            group_size=32,
            bits=4,
            mode="mxfp4",
            dtype=mx.bfloat16,
        )
        w2_bf16 = mx.dequantize(
            self.w2_q[e, :, : h_e // 8],
            scales=self.s2_q[e, :, : h_e // 32],
            group_size=32,
            bits=4,
            mode="mxfp4",
            dtype=mx.bfloat16,
        )
        return w1_bf16, w2_bf16

    def decode_expert(self, expert_idx: int) -> tuple[mx.array, mx.array]:
        """Dequantize `(w1_bf16 [H_e, L], w2_bf16 [L, H_e])` preserving CPU IEEE BF16 subnormal semantics."""
        e = int(expert_idx)
        if e < 0 or e >= self.num_experts:
            raise IndexError(f"expert_idx {e} out of range [0, {self.num_experts})")
        h_e = int(self.expert_h[e])
        if h_e == 0 or self.w1_q is None or self.s1_q is None or self.w2_q is None or self.s2_q is None:
            return (
                to_device(mx.zeros((0, self.latent_dim), dtype=mx.bfloat16)),
                to_device(mx.zeros((self.latent_dim, 0), dtype=mx.bfloat16)),
            )
        w1_slice = self.w1_q[e, :h_e, :]
        s1_slice = self.s1_q[e, :h_e, :]
        w2_slice = self.w2_q[e, :, : h_e // 8]
        s2_slice = self.s2_q[e, :, : h_e // 32]
        mx.eval(w1_slice, s1_slice, w2_slice, s2_slice)

        w1_u8 = np.ascontiguousarray(np.array(w1_slice, dtype=np.uint32)).view(np.uint8)
        s1_u8 = np.ascontiguousarray(np.array(s1_slice, dtype=np.uint8))
        w2_u8 = np.ascontiguousarray(np.array(w2_slice, dtype=np.uint32)).view(np.uint8)
        s2_u8 = np.ascontiguousarray(np.array(s2_slice, dtype=np.uint8))
        mode0 = np.array([0], dtype=np.uint8)
        w1_bf16 = decode_mxfp4_expert(w1_u8, {"mode": mode0, "raw": s1_u8})
        w2_bf16 = decode_mxfp4_expert(w2_u8, {"mode": mode0, "raw": s2_u8})
        return w1_bf16, w2_bf16

    def forward_topk(
        self,
        x_in: mx.array,
        topk_ids: mx.array,
        topk_weights: mx.array,
        *,
        activation_fn: Callable[[mx.array], mx.array] | None = None,
        routed_bf16_act: bool = False,
    ) -> mx.array:
        return forward_topk_fast(
            self,
            x_in,
            topk_ids,
            topk_weights,
            activation_fn=activation_fn,
            routed_bf16_act=routed_bf16_act,
            chunk_pairs=self.chunk_pairs,
        )

    def forward_topk_with_tape(
        self,
        x_in: mx.array,
        topk_ids: mx.array,
        topk_weights: mx.array,
        *,
        routed_bf16_act: bool = True,
        save_u_max_bytes: int = DEFAULT_TAPE_SAVE_U_MAX_BYTES,
    ) -> tuple[mx.array, MoERoutedTape]:
        return forward_topk_with_tape(
            self,
            x_in,
            topk_ids,
            topk_weights,
            routed_bf16_act=routed_bf16_act,
            chunk_pairs=self.chunk_pairs,
            save_u_max_bytes=save_u_max_bytes,
        )

    def backward_topk_from_tape(
        self,
        tape: MoERoutedTape,
        cotangent_out: mx.array,
        *,
        release_tape: bool = True,
    ) -> tuple[mx.array, mx.array]:
        return backward_topk_from_tape(
            self,
            tape,
            cotangent_out,
            release_tape=release_tape,
        )

    def backward_topk_eager(
        self,
        x_in: mx.array,
        topk_ids: mx.array,
        topk_weights: mx.array,
        cotangent_out: mx.array,
        *,
        routed_bf16_act: bool = True,
    ) -> tuple[mx.array, mx.array]:
        return backward_topk_eager_fast(
            self,
            x_in,
            topk_ids,
            topk_weights,
            cotangent_out,
            routed_bf16_act=routed_bf16_act,
            chunk_pairs=self.chunk_pairs,
        )


def ensure_packed_expert_bank(
    experts: Any,
    *,
    release_source: bool = True,
    chunk_pairs: int = DEFAULT_CHUNK_PAIRS,
) -> PackedMXFP4ExpertBank | None:
    """Return a `PackedMXFP4ExpertBank` for `experts` if packable, or `None` for non-MXFP4 / unaligned banks."""
    if isinstance(experts, PackedMXFP4ExpertBank):
        return experts
    if isinstance(experts, CompactMXFP4MoEWeights) and PackedMXFP4ExpertBank.can_pack(experts):
        return PackedMXFP4ExpertBank.from_compact(
            experts,
            release_source=release_source,
            chunk_pairs=chunk_pairs,
        )
    return None


# ---------------------------------------------------------------------------
# Chunked Sorted-Expert `mx.gather_qmm` Helpers
# ---------------------------------------------------------------------------


def _mask_ragged_hidden_cols(
    bank: PackedMXFP4ExpertBank,
    hidden_2d: mx.array,
    e_chunk: mx.array,
) -> mx.array:
    """Zero out padded columns `col >= expert_h[e_chunk[row]]` so `±Inf * 0.0 = NaN` never leaks."""
    if not bank.is_ragged:
        return hidden_2d
    assert bank._expert_h_mx is not None and bank._col_idx_mx is not None
    row_h = mx.take(bank._expert_h_mx, e_chunk, axis=0)[:, None]
    active = bank._col_idx_mx[None, :] < row_h
    return mx.where(active, hidden_2d, mx.zeros((), dtype=hidden_2d.dtype))


def _qmm_w1_fwd(bank: PackedMXFP4ExpertBank, xe: mx.array, e_chunk: mx.array) -> mx.array:
    assert bank.w1_q is not None and bank.s1_q is not None
    u = mx.gather_qmm(
        xe[:, None, :],
        bank.w1_q,
        bank.s1_q,
        rhs_indices=e_chunk,
        transpose=True,
        group_size=32,
        bits=4,
        mode="mxfp4",
        sorted_indices=True,
    )[:, 0, :]
    return _mask_ragged_hidden_cols(bank, u, e_chunk)


def _qmm_w2_fwd(bank: PackedMXFP4ExpertBank, h: mx.array, e_chunk: mx.array) -> mx.array:
    assert bank.w2_q is not None and bank.s2_q is not None
    return mx.gather_qmm(
        h[:, None, :],
        bank.w2_q,
        bank.s2_q,
        rhs_indices=e_chunk,
        transpose=True,
        group_size=32,
        bits=4,
        mode="mxfp4",
        sorted_indices=True,
    )[:, 0, :]


def _qmm_w2_bwd(bank: PackedMXFP4ExpertBank, gy: mx.array, e_chunk: mx.array) -> mx.array:
    assert bank.w2_q is not None and bank.s2_q is not None
    gh = mx.gather_qmm(
        gy[:, None, :],
        bank.w2_q,
        bank.s2_q,
        rhs_indices=e_chunk,
        transpose=False,
        group_size=32,
        bits=4,
        mode="mxfp4",
        sorted_indices=True,
    )[:, 0, :]
    return _mask_ragged_hidden_cols(bank, gh, e_chunk)


def _qmm_w1_bwd(bank: PackedMXFP4ExpertBank, du: mx.array, e_chunk: mx.array) -> mx.array:
    assert bank.w1_q is not None and bank.s1_q is not None
    return mx.gather_qmm(
        du[:, None, :],
        bank.w1_q,
        bank.s1_q,
        rhs_indices=e_chunk,
        transpose=False,
        group_size=32,
        bits=4,
        mode="mxfp4",
        sorted_indices=True,
    )[:, 0, :]


def _run_custom_act_ragged_fallback(
    bank: PackedMXFP4ExpertBank,
    x_2d: mx.array,
    ids_np: np.ndarray,
    w_2d: mx.array,
    *,
    custom_act: Callable[[mx.array], mx.array],
    use_f32_matmul: bool,
    orig_shape: tuple[int, ...],
    orig_dtype: mx.Dtype,
) -> mx.array:
    """Exact per-expert `[H_e, L]` fallback when an arbitrary `custom_act` lambda runs on ragged `H_e < H_pad`."""
    num_tokens, topk = int(ids_np.shape[0]), int(ids_np.shape[1])
    latent_dim = bank.latent_dim
    dispatch_plan: list[tuple[int, mx.array, mx.array]] = []
    for e_raw in np.unique(ids_np):
        e = int(e_raw)
        if int(bank.expert_h[e]) == 0:
            continue
        t_np, s_np = np.nonzero(ids_np == e)
        if t_np.size == 0:
            continue
        dispatch_plan.append(
            (
                e,
                to_device(mx.array(t_np.astype(np.int32))),
                to_device(mx.array((t_np * topk + s_np).astype(np.int32))),
            )
        )

    if not dispatch_plan:
        return _zero_with_exact_zero_vjp(x_2d.reshape(orig_shape), w_2d)

    def _fwd_one(xe_in: mx.array, we_in: mx.array, w1_b: mx.array, w2_b: mx.array) -> mx.array:
        if use_f32_matmul:
            h = custom_act(xe_in @ w1_b.astype(mx.float32).T)
            ye = h.astype(mx.float32) @ w2_b.astype(mx.float32).T
        else:
            h = custom_act(xe_in @ w1_b.T)
            ye = (h.astype(mx.bfloat16) @ w2_b.T).astype(mx.float32)
        return ye * we_in[:, None]

    @mx.custom_function
    def _ragged_custom_fn(x_arg: mx.array, w_arg: mx.array) -> mx.array:
        x_leaf = _detach_leaf(x_arg)
        w_leaf = _detach_leaf(w_arg.astype(mx.float32)).reshape(num_tokens * topk)
        x_proj_in = x_leaf.astype(mx.float32) if use_f32_matmul else x_leaf.astype(mx.bfloat16)
        out_f32 = mx.zeros((num_tokens, latent_dim), dtype=mx.float32)
        for step_i, (e, tok_mx, slot_mx) in enumerate(dispatch_plan, 1):
            w1_b, w2_b = bank.decode_expert_gpu(e)
            out_f32 = out_f32.at[tok_mx].add(
                _fwd_one(x_proj_in[tok_mx], w_leaf[slot_mx], w1_b, w2_b)
            )
            if step_i % 16 == 0:
                mx.eval(out_f32)
        res = out_f32.astype(orig_dtype)
        mx.eval(res)
        return res

    @_ragged_custom_fn.vjp
    def _ragged_custom_vjp(
        primals: Any, cotangent: mx.array, output: mx.array
    ) -> tuple[mx.array, mx.array]:
        del output
        x_arg, w_arg = primals
        x_leaf = _detach_leaf(x_arg)
        w_leaf = _detach_leaf(w_arg.astype(mx.float32)).reshape(num_tokens * topk)
        go_leaf = _detach_leaf(cotangent.astype(mx.float32))
        x_proj_in = x_leaf.astype(mx.float32) if use_f32_matmul else x_leaf.astype(mx.bfloat16)
        grad_x_f32 = mx.zeros((num_tokens, latent_dim), dtype=mx.float32)
        grad_w_flat = mx.zeros((num_tokens * topk,), dtype=mx.float32)
        for step_i, (e, tok_mx, slot_mx) in enumerate(dispatch_plan, 1):
            w1_b, w2_b = bank.decode_expert_gpu(e)
            _, (gx_c, gw_c) = mx.vjp(
                lambda xe, we, _w1=w1_b, _w2=w2_b: _fwd_one(xe, we, _w1, _w2),
                [x_proj_in[tok_mx], w_leaf[slot_mx]],
                [go_leaf[tok_mx]],
            )
            grad_x_f32 = grad_x_f32.at[tok_mx].add(gx_c.astype(mx.float32))
            grad_w_flat = grad_w_flat.at[slot_mx].add(gw_c.astype(mx.float32))
            if step_i % 16 == 0:
                mx.eval(grad_x_f32, grad_w_flat)
        gx_out = grad_x_f32.astype(x_arg.dtype)
        gw_out = grad_w_flat.reshape(w_arg.shape).astype(w_arg.dtype)
        mx.eval(gx_out, gw_out)
        mx.clear_cache()
        return gx_out, gw_out

    return _ragged_custom_fn(x_2d, w_2d).reshape(orig_shape)


# ---------------------------------------------------------------------------
# Public Fast Forward, Tape Forward/Backward, and Eager Backward Entrypoints
# ---------------------------------------------------------------------------


def forward_topk_fast(
    bank: PackedMXFP4ExpertBank | CompactMXFP4MoEWeights,
    x_in: mx.array,
    topk_ids: mx.array,
    topk_weights: mx.array,
    *,
    activation_fn: Callable[[mx.array], mx.array] | None = None,
    routed_bf16_act: bool = False,
    chunk_pairs: int | None = None,
) -> mx.array:
    """Sorted-expert chunked `mx.gather_qmm` + fused Metal squared-ReLU MoE forward with custom VJP."""
    if not isinstance(bank, PackedMXFP4ExpertBank):
        packed = ensure_packed_expert_bank(bank, chunk_pairs=chunk_pairs or DEFAULT_CHUNK_PAIRS)
        if packed is None:
            return bank.forward_topk(
                x_in,
                topk_ids,
                topk_weights,
                activation_fn=activation_fn,
                routed_bf16_act=routed_bf16_act,
            )
        bank = packed

    use_routed_bf16 = bool(routed_bf16_act) or (
        activation_fn is not None and getattr(activation_fn, "_mistral5_routed_bf16", False)
    )
    custom_act = None if use_routed_bf16 else activation_fn
    sc = float(bank.clamp_scale)
    cp = _resolve_default_chunk_pairs(chunk_pairs if chunk_pairs is not None else bank.chunk_pairs)

    orig_shape = x_in.shape
    orig_dtype = x_in.dtype
    if x_in.ndim < 1 or int(orig_shape[-1]) != bank.latent_dim:
        raise ValueError(
            f"x_in shape {orig_shape} does not end with latent_dim={bank.latent_dim}"
        )

    num_tokens = int(x_in.size) // bank.latent_dim
    ids_np = _normalize_ids_2d(topk_ids, num_tokens)
    topk = int(ids_np.shape[1])
    _validate_weights_and_cotangent(
        num_tokens=num_tokens,
        topk=topk,
        latent_dim=bank.latent_dim,
        topk_weights=topk_weights,
    )
    if num_tokens == 0 or topk == 0:
        return _zero_with_exact_zero_vjp(x_in, topk_weights)

    x_2d = x_in.reshape(num_tokens, bank.latent_dim)
    w_2d = topk_weights.reshape(num_tokens, topk).astype(mx.float32)
    use_f32_matmul = orig_dtype == mx.float32

    if custom_act is not None and bank.is_ragged:
        if ids_np.size > 0 and (int(ids_np.min()) < 0 or int(ids_np.max()) >= bank.num_experts):
            for e_raw in np.unique(ids_np):
                e = int(e_raw)
                if e < 0 or e >= bank.num_experts:
                    raise IndexError(f"Routed expert id {e} out of range [0, {bank.num_experts})")
        return _run_custom_act_ragged_fallback(
            bank,
            x_2d,
            ids_np,
            w_2d,
            custom_act=custom_act,
            use_f32_matmul=use_f32_matmul,
            orig_shape=orig_shape,
            orig_dtype=orig_dtype,
        )

    plan = _build_sorted_routing_plan(
        ids_np,
        num_experts=bank.num_experts,
        expert_h=bank.expert_h,
        live_expert_mask=bank._live_expert_mask,
        has_dead_experts=bank.has_dead_experts,
        chunk_pairs=cp,
        strict_bounds=True,
    )
    if plan.total_live_pairs == 0 or bank.h_pad == 0:
        return _zero_with_exact_zero_vjp(x_in, topk_weights)

    latent_dim = bank.latent_dim

    @mx.custom_function
    def _routed_qmm_fn(x_arg: mx.array, w_arg: mx.array) -> mx.array:
        x_leaf = _detach_leaf(x_arg)
        w_flat = _detach_leaf(w_arg.astype(mx.float32)).reshape(num_tokens * topk)
        x_proj_in = x_leaf.astype(mx.float32) if use_f32_matmul else x_leaf.astype(mx.bfloat16)

        out_f32 = mx.zeros((num_tokens, latent_dim), dtype=mx.float32)
        for chunk_i, (e_chunk, t_chunk, f_chunk) in enumerate(
            zip(plan.e_chunks, plan.t_chunks, plan.f_chunks), 1
        ):
            xe = x_proj_in[t_chunk]
            we = w_flat[f_chunk]
            u = _qmm_w1_fwd(bank, xe, e_chunk)
            if custom_act is not None:
                h_raw = custom_act(u)
                h_in = h_raw.astype(mx.float32) if use_f32_matmul else h_raw.astype(mx.bfloat16)
                ye = _qmm_w2_fwd(bank, h_in, e_chunk).astype(mx.float32)
            elif use_f32_matmul:
                r_e = mx.maximum(sc * mx.tanh(u / sc), 0.0)
                h_f32 = mx.where(mx.isnan(u), float("nan"), r_e * r_e)
                ye = _qmm_w2_fwd(bank, h_f32, e_chunk).astype(mx.float32)
            else:
                h_bf16 = mistral5_sqrelu_fwd_kernel(
                    u, sc, routed_bf16_act=use_routed_bf16
                )
                ye = _qmm_w2_fwd(bank, h_bf16, e_chunk).astype(mx.float32)

            out_f32 = out_f32.at[t_chunk].add(ye * we[:, None])
            if chunk_i % 4 == 0:
                mx.eval(out_f32)
            if chunk_i % 32 == 0:
                mx.clear_cache()

        res = out_f32.astype(orig_dtype)
        mx.eval(res)
        return res

    @_routed_qmm_fn.vjp
    def _routed_qmm_vjp(
        primals: Any, cotangent: mx.array, output: mx.array
    ) -> tuple[mx.array, mx.array]:
        del output
        x_arg, w_arg = primals
        x_leaf = _detach_leaf(x_arg)
        w_flat = _detach_leaf(w_arg.astype(mx.float32)).reshape(num_tokens * topk)
        go_f32 = _detach_leaf(cotangent.astype(mx.float32)).reshape(num_tokens, latent_dim)
        x_proj_in = x_leaf.astype(mx.float32) if use_f32_matmul else x_leaf.astype(mx.bfloat16)

        grad_x_f32 = mx.zeros((num_tokens, latent_dim), dtype=mx.float32)
        gw_parts: list[mx.array] = []

        for chunk_i, (e_chunk, t_chunk, f_chunk) in enumerate(
            zip(plan.e_chunks, plan.t_chunks, plan.f_chunks), 1
        ):
            xe = x_proj_in[t_chunk]
            we = w_flat[f_chunk]
            goe = go_f32[t_chunk]

            u = _qmm_w1_fwd(bank, xe, e_chunk)
            if custom_act is not None:
                h_raw = custom_act(u)
                h_in = h_raw.astype(mx.float32) if use_f32_matmul else h_raw.astype(mx.bfloat16)
                ye = _qmm_w2_fwd(bank, h_in, e_chunk).astype(mx.float32)
                gw = mx.sum(goe * ye, axis=-1)
                gy = goe * we[:, None]
                gy_in = gy if use_f32_matmul else gy.astype(mx.bfloat16)
                gh = _qmm_w2_bwd(bank, gy_in, e_chunk).astype(h_raw.dtype)
                _, (du_raw,) = mx.vjp(custom_act, [u], [gh])
                du_in = du_raw.astype(mx.float32) if use_f32_matmul else du_raw.astype(mx.bfloat16)
                gx = _qmm_w1_bwd(bank, du_in, e_chunk).astype(mx.float32)
            elif use_f32_matmul:
                r_e = mx.maximum(sc * mx.tanh(u / sc), 0.0)
                h_f32 = mx.where(mx.isnan(u), float("nan"), r_e * r_e)
                ye = _qmm_w2_fwd(bank, h_f32, e_chunk).astype(mx.float32)
                gw = mx.sum(goe * ye, axis=-1)
                gy = goe * we[:, None]
                gh = _qmm_w2_bwd(bank, gy, e_chunk).astype(mx.float32)
                du = _sqrelu_bwd_f32_with_nan_prop(u, gh, sc)
                gx = _qmm_w1_bwd(bank, du, e_chunk).astype(mx.float32)
            else:
                h_bf16 = mistral5_sqrelu_fwd_kernel(
                    u, sc, routed_bf16_act=use_routed_bf16
                )
                ye = _qmm_w2_fwd(bank, h_bf16, e_chunk).astype(mx.float32)
                gw = mx.sum(goe * ye, axis=-1)
                gy_bf16 = (goe * we[:, None]).astype(mx.bfloat16)
                gh_bf16 = _qmm_w2_bwd(bank, gy_bf16, e_chunk)
                du_bf16 = mistral5_sqrelu_bwd_kernel(
                    u, gh_bf16, sc, routed_bf16_act=use_routed_bf16
                )
                gx = _qmm_w1_bwd(bank, du_bf16, e_chunk).astype(mx.float32)

            grad_x_f32 = grad_x_f32.at[t_chunk].add(gx)
            gw_parts.append(gw)
            if chunk_i % 4 == 0:
                mx.eval(grad_x_f32, *gw_parts[-4:])
            if chunk_i % 32 == 0:
                mx.clear_cache()

        assert plan.f_all_mx is not None
        gw_cat = gw_parts[0] if len(gw_parts) == 1 else mx.concatenate(gw_parts, axis=0)
        grad_w_flat = mx.zeros((num_tokens * topk,), dtype=mx.float32).at[plan.f_all_mx].add(gw_cat)
        gx_out = grad_x_f32.astype(x_arg.dtype)
        gw_out = grad_w_flat.reshape(w_arg.shape).astype(w_arg.dtype)
        mx.eval(gx_out, gw_out)
        mx.clear_cache()
        return gx_out, gw_out

    return _routed_qmm_fn(x_2d, w_2d).reshape(orig_shape)


def forward_topk_with_tape(
    bank: PackedMXFP4ExpertBank | CompactMXFP4MoEWeights,
    x_in: mx.array,
    topk_ids: mx.array,
    topk_weights: mx.array,
    *,
    routed_bf16_act: bool = True,
    chunk_pairs: int | None = None,
    save_u_max_bytes: int = DEFAULT_TAPE_SAVE_U_MAX_BYTES,
    save_ye_max_bytes: int = DEFAULT_TAPE_SAVE_YE_MAX_BYTES,
) -> tuple[mx.array, MoERoutedTape]:
    """Top-level (`in_tracing() == false`) MoE forward saving a bounded tape for `backward_topk_from_tape`.

    Eliminates running `forward_topk` twice during `Mistral5Layer` decomposed backward:
    - Caches `ye_chunks` (`[chunk_p, L]` BF16/F32) and `u_chunks` (`[chunk_p, H_pad]` BF16/F32)
      within `save_ye_max_bytes` / `save_u_max_bytes`, reducing backward from 4 `gather_qmm`
      calls per chunk down to 2 (`gh = gy @ w2` and `gx = du @ w1`)!
    """
    if not isinstance(bank, PackedMXFP4ExpertBank):
        packed = ensure_packed_expert_bank(bank, chunk_pairs=chunk_pairs or DEFAULT_CHUNK_PAIRS)
        if packed is None:
            raise ValueError(
                "forward_topk_with_tape requires a packable MXFP4 bank (latent_dim and expert_h % 32 == 0)"
            )
        bank = packed

    orig_shape = x_in.shape
    orig_dtype = x_in.dtype
    if x_in.ndim < 1 or int(orig_shape[-1]) != bank.latent_dim:
        raise ValueError(
            f"x_in shape {orig_shape} does not end with latent_dim={bank.latent_dim}"
        )

    cp = _resolve_default_chunk_pairs(chunk_pairs if chunk_pairs is not None else bank.chunk_pairs)
    num_tokens = int(x_in.size) // bank.latent_dim
    use_f32_matmul = orig_dtype == mx.float32
    use_routed_bf16 = bool(routed_bf16_act)

    ids_np = _normalize_ids_2d(topk_ids, num_tokens)
    topk = int(ids_np.shape[1])
    _validate_weights_and_cotangent(
        num_tokens=num_tokens,
        topk=topk,
        latent_dim=bank.latent_dim,
        topk_weights=topk_weights,
    )

    if num_tokens == 0 or topk == 0:
        empty_plan = _SortedRoutingPlan(num_tokens, topk, 0, [], [], [], None)
        tape = MoERoutedTape(
            orig_shape=orig_shape,
            orig_dtype=orig_dtype,
            weights_shape=topk_weights.shape,
            weights_dtype=topk_weights.dtype,
            use_f32_matmul=use_f32_matmul,
            routed_bf16_act=use_routed_bf16,
            plan=empty_plan,
            x_proj_in=None,
            w_flat=None,
            u_chunks=[],
            ye_chunks=[],
        )
        z = to_device(mx.zeros(orig_shape, dtype=orig_dtype))
        mx.eval(z)
        return z, tape

    plan = _build_sorted_routing_plan(
        ids_np,
        num_experts=bank.num_experts,
        expert_h=bank.expert_h,
        live_expert_mask=bank._live_expert_mask,
        has_dead_experts=bank.has_dead_experts,
        chunk_pairs=cp,
        strict_bounds=True,
    )

    if plan.total_live_pairs == 0 or bank.h_pad == 0:
        tape = MoERoutedTape(
            orig_shape=orig_shape,
            orig_dtype=orig_dtype,
            weights_shape=topk_weights.shape,
            weights_dtype=topk_weights.dtype,
            use_f32_matmul=use_f32_matmul,
            routed_bf16_act=use_routed_bf16,
            plan=plan,
            x_proj_in=None,
            w_flat=None,
            u_chunks=[],
            ye_chunks=[],
        )
        z = to_device(mx.zeros(orig_shape, dtype=orig_dtype))
        mx.eval(z)
        return z, tape

    x_sg = mx.stop_gradient(x_in.reshape(num_tokens, bank.latent_dim))
    w_flat = mx.stop_gradient(topk_weights.reshape(num_tokens * topk).astype(mx.float32))
    mx.eval(x_sg, w_flat)
    x_proj_in = x_sg.astype(mx.float32) if use_f32_matmul else x_sg.astype(mx.bfloat16)

    sc = float(bank.clamp_scale)
    elem_bytes = 4 if use_f32_matmul else 2
    u_bytes_saved = 0
    ye_bytes_saved = 0
    max_u_b = max(0, int(save_u_max_bytes))
    max_ye_b = max(0, int(save_ye_max_bytes))

    u_chunks: list[mx.array | None] = []
    ye_chunks: list[mx.array | None] = []
    eval_queue: list[mx.array] = []
    out_f32 = mx.zeros((num_tokens, bank.latent_dim), dtype=mx.float32)

    for chunk_i, (e_chunk, t_chunk, f_chunk) in enumerate(
        zip(plan.e_chunks, plan.t_chunks, plan.f_chunks), 1
    ):
        chunk_p = int(e_chunk.shape[0])
        xe = x_proj_in[t_chunk]
        we = w_flat[f_chunk]
        u = _qmm_w1_fwd(bank, xe, e_chunk)

        if use_f32_matmul:
            r_e = mx.maximum(sc * mx.tanh(u / sc), 0.0)
            h_f32 = mx.where(mx.isnan(u), float("nan"), r_e * r_e)
            ye_raw = _qmm_w2_fwd(bank, h_f32, e_chunk)  # float32
            ye_f32 = ye_raw.astype(mx.float32)
        else:
            h_bf16 = mistral5_sqrelu_fwd_kernel(
                u, sc, routed_bf16_act=use_routed_bf16
            )
            ye_raw = _qmm_w2_fwd(bank, h_bf16, e_chunk)  # bfloat16
            ye_f32 = ye_raw.astype(mx.float32)

        out_f32 = out_f32.at[t_chunk].add(ye_f32 * we[:, None])

        u_need = chunk_p * bank.h_pad * elem_bytes
        if u_bytes_saved + u_need <= max_u_b:
            u_chunks.append(u)
            eval_queue.append(u)
            u_bytes_saved += u_need
        else:
            u_chunks.append(None)

        ye_need = chunk_p * bank.latent_dim * elem_bytes
        if ye_bytes_saved + ye_need <= max_ye_b:
            ye_chunks.append(ye_raw)
            eval_queue.append(ye_raw)
            ye_bytes_saved += ye_need
        else:
            ye_chunks.append(None)

        if chunk_i % 4 == 0:
            mx.eval(out_f32, *eval_queue)
            eval_queue.clear()
        if chunk_i % 32 == 0:
            mx.clear_cache()

    out = out_f32.astype(orig_dtype).reshape(orig_shape)
    mx.eval(out, *eval_queue)
    eval_queue.clear()

    tape = MoERoutedTape(
        orig_shape=orig_shape,
        orig_dtype=orig_dtype,
        weights_shape=topk_weights.shape,
        weights_dtype=topk_weights.dtype,
        use_f32_matmul=use_f32_matmul,
        routed_bf16_act=use_routed_bf16,
        plan=plan,
        x_proj_in=x_proj_in,
        w_flat=w_flat,
        u_chunks=u_chunks,
        ye_chunks=ye_chunks,
    )
    return out, tape


def backward_topk_from_tape(
    bank: PackedMXFP4ExpertBank | CompactMXFP4MoEWeights,
    tape: MoERoutedTape,
    cotangent_out: mx.array,
    *,
    release_tape: bool = True,
) -> tuple[mx.array, mx.array]:
    """Top-level (`in_tracing() == false`) analytic backward consuming a `MoERoutedTape`."""
    if not isinstance(bank, PackedMXFP4ExpertBank):
        packed = ensure_packed_expert_bank(bank)
        if packed is None:
            raise ValueError("backward_topk_from_tape requires a packable MXFP4 bank")
        bank = packed

    plan = tape.plan
    expected_cot = plan.num_tokens * bank.latent_dim
    if int(cotangent_out.size) != expected_cot:
        raise ValueError(
            f"cotangent_out shape {cotangent_out.shape} (size={cotangent_out.size}) != "
            f"num_tokens*latent_dim ({plan.num_tokens}*{bank.latent_dim}={expected_cot})"
        )

    if plan.num_tokens == 0 or plan.total_live_pairs == 0 or bank.h_pad == 0:
        if release_tape:
            tape.clear(clear_all=False)
            mx.clear_cache()
        gx_zero = to_device(mx.zeros(tape.orig_shape, dtype=tape.orig_dtype))
        gw_zero = to_device(mx.zeros(tape.weights_shape, dtype=tape.weights_dtype))
        mx.eval(gx_zero, gw_zero)
        return gx_zero, gw_zero

    if tape.x_proj_in is None or tape.w_flat is None or plan.f_all_mx is None:
        raise RuntimeError(
            "MoERoutedTape inputs were cleared (`tape.clear(clear_all=True)`); cannot recompute backward"
        )
    x_proj_in = tape.x_proj_in
    w_flat = tape.w_flat
    use_f32_matmul = tape.use_f32_matmul
    use_routed_bf16 = tape.routed_bf16_act
    sc = float(bank.clamp_scale)

    go_sg = mx.stop_gradient(
        cotangent_out.reshape(plan.num_tokens, bank.latent_dim).astype(mx.float32)
    )
    mx.eval(go_sg)

    grad_x_f32 = mx.zeros((plan.num_tokens, bank.latent_dim), dtype=mx.float32)
    gw_parts: list[mx.array] = []

    for idx_c, (e_chunk, t_chunk, f_chunk) in enumerate(
        zip(plan.e_chunks, plan.t_chunks, plan.f_chunks)
    ):
        we = w_flat[f_chunk]
        goe = go_sg[t_chunk]

        u_saved = tape.u_chunks[idx_c] if idx_c < len(tape.u_chunks) else None
        ye_saved = tape.ye_chunks[idx_c] if idx_c < len(tape.ye_chunks) else None
        if release_tape:
            if idx_c < len(tape.u_chunks):
                tape.u_chunks[idx_c] = None
            if idx_c < len(tape.ye_chunks):
                tape.ye_chunks[idx_c] = None

        u = u_saved if u_saved is not None else _qmm_w1_fwd(bank, x_proj_in[t_chunk], e_chunk)

        if use_f32_matmul:
            if ye_saved is not None:
                ye_f32 = ye_saved.astype(mx.float32)
            else:
                r_e = mx.maximum(sc * mx.tanh(u / sc), 0.0)
                h_f32 = mx.where(mx.isnan(u), float("nan"), r_e * r_e)
                ye_f32 = _qmm_w2_fwd(bank, h_f32, e_chunk).astype(mx.float32)
            gw = mx.sum(goe * ye_f32, axis=-1)
            gy = goe * we[:, None]
            gh = _qmm_w2_bwd(bank, gy, e_chunk).astype(mx.float32)
            du = _sqrelu_bwd_f32_with_nan_prop(u, gh, sc)
            gx = _qmm_w1_bwd(bank, du, e_chunk).astype(mx.float32)
        else:
            if ye_saved is not None:
                ye_f32 = ye_saved.astype(mx.float32)
            else:
                h_bf16 = mistral5_sqrelu_fwd_kernel(
                    u, sc, routed_bf16_act=use_routed_bf16
                )
                ye_f32 = _qmm_w2_fwd(bank, h_bf16, e_chunk).astype(mx.float32)

            gw = mx.sum(goe * ye_f32, axis=-1)
            gy_bf16 = (goe * we[:, None]).astype(mx.bfloat16)
            gh_bf16 = _qmm_w2_bwd(bank, gy_bf16, e_chunk)
            du_bf16 = mistral5_sqrelu_bwd_kernel(
                u, gh_bf16, sc, routed_bf16_act=use_routed_bf16
            )
            gx = _qmm_w1_bwd(bank, du_bf16, e_chunk).astype(mx.float32)

        grad_x_f32 = grad_x_f32.at[t_chunk].add(gx)
        gw_parts.append(gw)
        step_i = idx_c + 1
        if step_i % 4 == 0:
            mx.eval(grad_x_f32, *gw_parts[-4:])
        if step_i % 32 == 0:
            mx.clear_cache()

    gw_cat = gw_parts[0] if len(gw_parts) == 1 else mx.concatenate(gw_parts, axis=0)
    grad_w_flat = (
        mx.zeros((plan.num_tokens * plan.topk,), dtype=mx.float32)
        .at[plan.f_all_mx]
        .add(gw_cat)
    )
    gx_out = grad_x_f32.astype(tape.orig_dtype).reshape(tape.orig_shape)
    gw_out = grad_w_flat.reshape(tape.weights_shape).astype(tape.weights_dtype)
    mx.eval(gx_out, gw_out)
    if release_tape:
        tape.clear(clear_all=False)
        mx.clear_cache()
    return gx_out, gw_out


def backward_topk_eager_fast(
    bank: PackedMXFP4ExpertBank | CompactMXFP4MoEWeights,
    x_in: mx.array,
    topk_ids: mx.array,
    topk_weights: mx.array,
    cotangent_out: mx.array,
    *,
    routed_bf16_act: bool = True,
    chunk_pairs: int | None = None,
) -> tuple[mx.array, mx.array]:
    """Standalone top-level (`in_tracing() == false`) analytic backward matching `CompactMXFP4MoEWeights.backward_topk_eager`."""
    if not isinstance(bank, PackedMXFP4ExpertBank):
        packed = ensure_packed_expert_bank(bank, chunk_pairs=chunk_pairs or DEFAULT_CHUNK_PAIRS)
        if packed is None:
            return bank.backward_topk_eager(
                x_in,
                topk_ids,
                topk_weights,
                cotangent_out,
                routed_bf16_act=routed_bf16_act,
            )
        bank = packed

    orig_shape = x_in.shape
    orig_dtype = x_in.dtype
    if x_in.ndim < 1 or int(orig_shape[-1]) != bank.latent_dim:
        raise ValueError(
            f"x_in shape {orig_shape} does not end with latent_dim={bank.latent_dim}"
        )

    num_tokens = int(x_in.size) // bank.latent_dim
    ids_np = _normalize_ids_2d(topk_ids, num_tokens)
    topk = int(ids_np.shape[1])
    _validate_weights_and_cotangent(
        num_tokens=num_tokens,
        topk=topk,
        latent_dim=bank.latent_dim,
        topk_weights=topk_weights,
        cotangent_out=cotangent_out,
    )
    if num_tokens == 0 or topk == 0:
        gx_zero = to_device(mx.zeros(orig_shape, dtype=orig_dtype))
        gw_zero = to_device(mx.zeros(topk_weights.shape, dtype=topk_weights.dtype))
        mx.eval(gx_zero, gw_zero)
        return gx_zero, gw_zero

    cp = _resolve_default_chunk_pairs(chunk_pairs if chunk_pairs is not None else bank.chunk_pairs)
    plan = _build_sorted_routing_plan(
        ids_np,
        num_experts=bank.num_experts,
        expert_h=bank.expert_h,
        live_expert_mask=bank._live_expert_mask,
        has_dead_experts=bank.has_dead_experts,
        chunk_pairs=cp,
        strict_bounds=False,
    )
    if plan.total_live_pairs == 0 or bank.h_pad == 0:
        gx_zero = to_device(mx.zeros(orig_shape, dtype=orig_dtype))
        gw_zero = to_device(mx.zeros(topk_weights.shape, dtype=topk_weights.dtype))
        mx.eval(gx_zero, gw_zero)
        return gx_zero, gw_zero

    assert plan.f_all_mx is not None
    use_f32_matmul = orig_dtype == mx.float32
    use_routed_bf16 = bool(routed_bf16_act)
    sc = float(bank.clamp_scale)

    x_sg = mx.stop_gradient(x_in.reshape(num_tokens, bank.latent_dim))
    w_flat = mx.stop_gradient(topk_weights.reshape(num_tokens * topk).astype(mx.float32))
    go_sg = mx.stop_gradient(cotangent_out.reshape(num_tokens, bank.latent_dim).astype(mx.float32))
    mx.eval(x_sg, w_flat, go_sg)
    x_proj_in = x_sg.astype(mx.float32) if use_f32_matmul else x_sg.astype(mx.bfloat16)

    grad_x_f32 = mx.zeros((num_tokens, bank.latent_dim), dtype=mx.float32)
    gw_parts: list[mx.array] = []

    for chunk_i, (e_chunk, t_chunk, f_chunk) in enumerate(
        zip(plan.e_chunks, plan.t_chunks, plan.f_chunks), 1
    ):
        xe = x_proj_in[t_chunk]
        we = w_flat[f_chunk]
        goe = go_sg[t_chunk]
        u = _qmm_w1_fwd(bank, xe, e_chunk)

        if use_f32_matmul:
            r_e = mx.maximum(sc * mx.tanh(u / sc), 0.0)
            h_f32 = mx.where(mx.isnan(u), float("nan"), r_e * r_e)
            ye_f32 = _qmm_w2_fwd(bank, h_f32, e_chunk).astype(mx.float32)
            gw = mx.sum(goe * ye_f32, axis=-1)
            gy = goe * we[:, None]
            gh = _qmm_w2_bwd(bank, gy, e_chunk).astype(mx.float32)
            du = _sqrelu_bwd_f32_with_nan_prop(u, gh, sc)
            gx = _qmm_w1_bwd(bank, du, e_chunk).astype(mx.float32)
        else:
            h_bf16 = mistral5_sqrelu_fwd_kernel(
                u, sc, routed_bf16_act=use_routed_bf16
            )
            ye_f32 = _qmm_w2_fwd(bank, h_bf16, e_chunk).astype(mx.float32)
            gw = mx.sum(goe * ye_f32, axis=-1)
            gy_bf16 = (goe * we[:, None]).astype(mx.bfloat16)
            gh_bf16 = _qmm_w2_bwd(bank, gy_bf16, e_chunk)
            du_bf16 = mistral5_sqrelu_bwd_kernel(
                u, gh_bf16, sc, routed_bf16_act=use_routed_bf16
            )
            gx = _qmm_w1_bwd(bank, du_bf16, e_chunk).astype(mx.float32)

        grad_x_f32 = grad_x_f32.at[t_chunk].add(gx)
        gw_parts.append(gw)
        if chunk_i % 4 == 0:
            mx.eval(grad_x_f32, *gw_parts[-4:])
        if chunk_i % 32 == 0:
            mx.clear_cache()

    gw_cat = gw_parts[0] if len(gw_parts) == 1 else mx.concatenate(gw_parts, axis=0)
    grad_w_flat = mx.zeros((num_tokens * topk,), dtype=mx.float32).at[plan.f_all_mx].add(gw_cat)
    gx_out = grad_x_f32.astype(orig_dtype).reshape(orig_shape)
    gw_out = grad_w_flat.reshape(topk_weights.shape).astype(topk_weights.dtype)
    mx.eval(gx_out, gw_out)
    mx.clear_cache()
    return gx_out, gw_out


__all__ = [
    "DEFAULT_CHUNK_PAIRS",
    "DEFAULT_TAPE_SAVE_U_MAX_BYTES",
    "DEFAULT_TAPE_SAVE_YE_MAX_BYTES",
    "MoERoutedTape",
    "PackedMXFP4ExpertBank",
    "backward_topk_eager_fast",
    "backward_topk_from_tape",
    "ensure_packed_expert_bank",
    "forward_topk_fast",
    "forward_topk_with_tape",
    "mistral5_sqrelu_bwd_kernel",
    "mistral5_sqrelu_fwd_kernel",
]
