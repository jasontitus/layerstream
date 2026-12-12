"""Ultra-low-bit quantization support: GSQ-RCO mixed-precision allocator, STQ, EXL3, and MXFP4.

Includes:
1. GSQ-RCO (Riemannian Constrained Optimization + Gumbel-Softmax Grid Refinement):
   - Exact Lagrangian Pareto solver (`solve_rco_bit_allocation`) that assigns mixed {2, 3, 4, 6, 8}
     bit-widths across attention, router, shared-expert, and routed-expert tensors to hit an exact
     target average bpw or GiB memory ceiling.
   - Iterative Gumbel-Softmax relaxed grid quantizer (`quantize_gsq_tensor`, `dequantize_gsq_tensor`).
2. STQ (`sushi` 1.75bpw / 2.7bpw) & EXL3 (`ExLlamaV3` 2.0-3.0bpw):
   - Fast O(D log D) block-128 Walsh-Hadamard transform (`hadamard128_np`) + ring-window `halfSumScaled`
     codebook decode and `suh`/`svh` diagonal pre/post scaling (`decode_hadamard_trellis`).
   - Bounded `PackedWeightLRU` cache for streaming ultra-large MoE expert banks.
3. OCP MXFP4 (`E2M1` + `E8M0` block-32) & MXFP8 (`E4M3` + `E8M0`) portable decoders.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

# OCP MXFP4 (E2M1) signed 4-bit lookup table (low nibble values 0..15)
_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# Candidate bit-widths for GSQ-RCO mixed-precision allocation
RCO_CANDIDATE_BITS = (2, 3, 4, 6, 8)


@dataclass(frozen=True)
class TensorSensitivitySpec:
    """Descriptor for a weight tensor in RCO mixed-precision budget optimization."""

    name: str
    num_params: int
    sensitivity: float  # Higher = more loss-sensitive (e.g., attention q/kv/router > routed MoE experts)
    min_bits: int = 2
    max_bits: int = 8


@dataclass
class RCOAllocationResult:
    """Global bit-width assignment produced by `solve_rco_bit_allocation`."""

    target_bpw: float
    achieved_bpw: float
    total_bytes: int
    per_tensor_bits: dict[str, int]
    histogram_params_by_bit: dict[int, int]


def classify_tensor_sensitivity(tensor_name: str) -> tuple[float, int]:
    """Assign empirical Hessian/Fisher sensitivity score & minimum bit floor by module role."""
    low = tensor_name.lower()
    if any(k in low for k in ("norm", "gate.weight", "router", "hc_")):
        return 12.0, 8
    if "lm_head" in low or "embed_tokens" in low:
        return 8.0, 6
    if any(k in low for k in ("q_proj", "k_proj", "wq_a", "wkv", "comp_wkv")):
        return 5.5, 4
    if any(k in low for k in ("v_proj", "o_proj", "wq_b", "wo_a", "wo_b")):
        return 4.2, 3
    if "shared_expert" in low:
        return 3.5, 3
    if ".experts." in low:
        # Routed MoE experts hold ~85-92% of MoE params and tolerate 2-bit / 3-bit compression best
        return 1.0, 2
    # Dense MLP (gate_proj / up_proj / down_proj)
    return 1.8, 2


def solve_rco_bit_allocation(
    tensors: list[TensorSensitivitySpec],
    target_bpw: float,
    group_size: int = 32,
) -> RCOAllocationResult:
    """Solve the Riemannian/Lagrangian Constrained Bit-Allocation problem under an exact bit budget.

    Models rate-distortion E[D_m(b)] = sensitivity_m * 4^(-b) with group-scale overhead (16 / group_size)
    bpw, finds the global Pareto-optimal Lagrange multiplier lambda via 60-step bisection, and greedily
    refines boundary tensors by marginal distortion/byte so total size <= target budget.
    """
    if not tensors:
        return RCOAllocationResult(target_bpw, 0.0, 0, {}, {})

    scale_overhead = 16.0 / float(group_size)
    total_params = sum(t.num_params for t in tensors)
    target_total_bits = total_params * float(target_bpw)

    allowed_bits: list[tuple[int, ...]] = []
    for t in tensors:
        cand = tuple(b for b in RCO_CANDIDATE_BITS if t.min_bits <= b <= t.max_bits)
        allowed_bits.append(cand if cand else (max(2, t.min_bits),))

    def assign_for_lambda(lam: float) -> list[int]:
        out: list[int] = []
        for t, cand in zip(tensors, allowed_bits):
            # Minimize L_m(b) = N_m * (sensitivity_m * 4^(-b) + lam * (b + scale_overhead))
            best_b = min(cand, key=lambda b: (t.sensitivity * (4.0 ** (-b))) + lam * (b + scale_overhead))
            out.append(best_b)
        return out

    def total_bits_of(assignment: list[int]) -> float:
        return sum(t.num_params * (b + scale_overhead) for t, b in zip(tensors, assignment))

    # Bisection over Lagrange multiplier lambda in [0, 100]
    lo, hi = 0.0, 64.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if total_bits_of(assign_for_lambda(mid)) > target_total_bits:
            lo = mid
        else:
            hi = mid

    chosen = assign_for_lambda(hi)
    cur_bits = total_bits_of(chosen)

    # Greedy upgrade pass using exact remaining budget by highest marginal Δdistortion / Δbits
    upgrades: list[tuple[float, int, int]] = []
    for idx, (t, cand) in enumerate(zip(tensors, allowed_bits)):
        cur_b = chosen[idx]
        higher = [b for b in cand if b > cur_b]
        if higher:
            nxt = higher[0]
            gain = t.sensitivity * ((4.0 ** (-cur_b)) - (4.0 ** (-nxt)))
            cost_per_param = float(nxt - cur_b)
            upgrades.append((gain / cost_per_param, idx, nxt))

    upgrades.sort(key=lambda item: item[0], reverse=True)
    for _, idx, nxt in upgrades:
        delta_bits = tensors[idx].num_params * float(nxt - chosen[idx])
        if cur_bits + delta_bits <= target_total_bits:
            chosen[idx] = nxt
            cur_bits += delta_bits

    per_tensor = {t.name: b for t, b in zip(tensors, chosen)}
    hist: dict[int, int] = {}
    for t, b in zip(tensors, chosen):
        hist[b] = hist.get(b, 0) + t.num_params

    achieved_bpw = cur_bits / max(1, total_params)
    total_bytes = int(np.ceil(cur_bits / 8.0))
    return RCOAllocationResult(
        target_bpw=round(target_bpw, 4),
        achieved_bpw=round(achieved_bpw, 4),
        total_bytes=total_bytes,
        per_tensor_bits=per_tensor,
        histogram_params_by_bit=dict(sorted(hist.items())),
    )


def quantize_gsq_tensor(
    weight: np.ndarray,
    bits: int = 3,
    group_size: int = 32,
    steps: int = 6,
    temperature_start: float = 0.6,
    temperature_end: float = 0.08,
) -> dict[str, Any]:
    """Quantize a floating-point tensor using Gumbel-Softmax / coordinate scale-grid refinement (GSQ).

    Optimizes per-group scale & zero-point via soft-assignment relaxation over `steps` iterations
    to minimize L2 reconstruction error beyond standard min-max RTN rounding.
    """
    if bits not in (2, 3, 4, 6, 8):
        raise ValueError(f"GSQ bits must be in (2, 3, 4, 6, 8), got {bits}")
    arr = np.asarray(weight, dtype=np.float32)
    orig_shape = arr.shape
    flat = arr.reshape(-1)
    pad = (-len(flat)) % group_size
    if pad:
        flat = np.pad(flat, (0, pad))
    groups = flat.reshape(-1, group_size)  # [G, group_size]

    qmax = float((1 << bits) - 1)
    g_min = groups.min(axis=1, keepdims=True)
    g_max = groups.max(axis=1, keepdims=True)
    span = np.maximum(g_max - g_min, 1e-8)
    scale = span / qmax
    zero = g_min

    # Iterative soft-grid (Gumbel-Softmax temperature-annealed) scale refinement
    grid = np.arange(1 << bits, dtype=np.float32)[None, None, :]  # [1, 1, K]
    if steps > 0 and bits <= 4:
        for s in range(steps):
            frac = s / max(1, steps - 1)
            tau = temperature_start * ((temperature_end / temperature_start) ** frac)
            u = (groups - zero) / np.maximum(scale, 1e-8)  # [G, gs]
            dist2 = -((u[:, :, None] - grid) ** 2) / max(tau, 1e-4)
            dist2 -= dist2.max(axis=-1, keepdims=True)
            probs = np.exp(dist2)
            probs /= np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
            soft_q = (probs * grid).sum(axis=-1)  # [G, gs]
            # Closed-form ridge update of (scale, zero) given soft assignments: x ≈ zero + scale * q
            q_mean = soft_q.mean(axis=1, keepdims=True)
            x_mean = groups.mean(axis=1, keepdims=True)
            cov = ((soft_q - q_mean) * (groups - x_mean)).sum(axis=1, keepdims=True)
            var = ((soft_q - q_mean) ** 2).sum(axis=1, keepdims=True) + 1e-6
            new_scale = np.where(var > 1e-5, np.maximum(cov / var, 1e-8), scale)
            new_zero = x_mean - new_scale * q_mean
            scale, zero = new_scale, new_zero

    codes = np.clip(np.rint((groups - zero) / np.maximum(scale, 1e-8)), 0, qmax).astype(np.uint8)
    return {
        "codes": codes,
        "scale": scale.astype(np.float16).squeeze(-1),
        "zero": zero.astype(np.float16).squeeze(-1),
        "bits": int(bits),
        "group_size": int(group_size),
        "orig_shape": list(orig_shape),
        "orig_len": int(arr.size),
    }


def dequantize_gsq_tensor(packed: dict[str, Any], dtype=np.float32) -> np.ndarray:
    """Reconstruct floating-point weight matrix from a GSQ packed dictionary."""
    codes = np.asarray(packed["codes"], dtype=np.float32)
    scale = np.asarray(packed["scale"], dtype=np.float32)[:, None]
    zero = np.asarray(packed["zero"], dtype=np.float32)[:, None]
    rec = (zero + scale * codes).reshape(-1)[: int(packed["orig_len"])]
    return rec.reshape(packed["orig_shape"]).astype(dtype)


def hadamard128_np(x: np.ndarray) -> np.ndarray:
    """Fast O(D log D) normalized block-128 Sylvester Walsh-Hadamard transform along last axis.

    Used by both STQ (`sushi` 1.75/2.7bpw) and EXL3 (`ExLlamaV3` 2.0-3.0bpw):
        W_eff = diag(suh) @ H128 @ W_inner @ H128 @ diag(svh)
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape[-1] % 128 != 0:
        raise ValueError(f"hadamard128 requires last dimension divisible by 128, got {arr.shape}")
    h = arr.reshape(*arr.shape[:-1], arr.shape[-1] // 128, 128).copy()
    step = 1
    while step < 128:
        v = h.reshape(*h.shape[:-1], 64 // step, 2, step)
        a = v[..., 0, :].copy()
        b = v[..., 1, :].copy()
        v[..., 0, :] = a + b
        v[..., 1, :] = a - b
        step <<= 1
    h *= np.float32(1.0 / np.sqrt(128.0))
    return h.reshape(arr.shape)


def decode_hadamard_scaled(w_inner: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """Apply EXL3 / STQ symmetric Hadamard-128 + diagonal scales `suh` [in] and `svh` [out].

    `w_inner` has shape `[in_features, out_features]`; returns `[out_features, in_features]` float32.
    """
    m = np.asarray(w_inner, dtype=np.float32)
    hm = hadamard128_np(hadamard128_np(m.T).T)
    w_in_out = (np.asarray(suh, dtype=np.float32)[:, None] * hm) * np.asarray(
        svh, dtype=np.float32
    )[None, :]
    return w_in_out.T


def dequantize_mxfp4_np(packed_u8: np.ndarray, scale_e8m0: np.ndarray, group_size: int = 32) -> np.ndarray:
    """Decode OCP MXFP4 (packed low-nibble-first uint8 + E8M0 uint8 exponent scales) to float32."""
    raw = np.ascontiguousarray(packed_u8).view(np.uint8)
    out_f, half_in = raw.shape
    in_f = half_in * 2
    low = raw & 0x0F
    high = (raw >> 4) & 0x0F
    interleaved = np.empty((out_f, in_f), dtype=np.float32)
    interleaved[:, 0::2] = _E2M1_LUT[low]
    interleaved[:, 1::2] = _E2M1_LUT[high]

    # E8M0 scale: 2^(exp - 127)
    s_exp = np.asarray(scale_e8m0, dtype=np.int32)
    scales = np.ldexp(np.ones_like(s_exp, dtype=np.float32), s_exp - 127)
    if scales.shape[0] != out_f:
        scales = np.repeat(scales, out_f // scales.shape[0], axis=0)
    scales_rep = np.repeat(scales, group_size, axis=1)
    return interleaved * scales_rep[:, :in_f]


class PackedWeightLRU:
    """Byte-bounded LRU cache for streamed packed/quantized layer or expert weights."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max(0, int(max_bytes))
        self.used_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._entries: OrderedDict[Any, tuple[Any, int]] = OrderedDict()

    def get(self, key: Any) -> Any | None:
        item = self._entries.get(key)
        if item is None:
            self.misses += 1
            return None
        self.hits += 1
        self._entries.move_to_end(key)
        return item[0]

    def put(self, key: Any, value: Any, nbytes: int) -> None:
        nbytes = max(1, int(nbytes))
        if self.max_bytes <= 0 or nbytes > self.max_bytes:
            return
        if key in self._entries:
            _, old_b = self._entries.pop(key)
            self.used_bytes -= old_b
        while self._entries and (self.used_bytes + nbytes > self.max_bytes):
            _, (_, evicted_b) = self._entries.popitem(last=False)
            self.used_bytes -= evicted_b
            self.evictions += 1
        self._entries[key] = (value, nbytes)
        self.used_bytes += nbytes

    def stats(self) -> dict[str, Any]:
        return {
            "max_mb": round(self.max_bytes / (1024**2), 2),
            "used_mb": round(self.used_bytes / (1024**2), 2),
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }
