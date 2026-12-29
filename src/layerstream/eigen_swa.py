"""Curvature-Conditioned LoRA Eigen-SWA & Bilinear Rank-Gauge Symmetry Teleportation.

Adapts the two zero-extra-forward-pass geometric training primitives from Fermion
Research (`fermionresearch/eigen-swa`) to low-rank adapters (`ΔW = scale * A @ B`)
and recurrent sidecars across Apple Silicon (MLX) and Linux/CUDA (PyTorch):

1. **Bilinear LoRA Rank-Gauge Symmetry Teleportation (`teleport_lora_pair_*`)**:
   Every rank channel `k in 0..r-1` of `ΔW = A @ B` (`A: [d_in, r], B: [r, d_out]` in
   MLX; transposed in PyTorch) admits an exact continuous iso-loss symmetry:

       (A[:, k], B[k, :]) -> (c_k * A[:, k], c_k^-1 * B[k, :])   =>   A' @ B' == A @ B

   Zero-initialized `B = 0` creates a severe early conditioning gap (`||B_k|| << ||A_k||`
   and `||G_{A,k}|| << ||G_{B,k}||`). Once channel `k` wakes up past `min_factor_norm`,
   damped relative-gradient teleportation moves `(A_k, B_k)` along `Δy = 0` toward
   balanced relative gradient norms `||G'_{A,k}|| / ||A'_k|| == ||G'_{B,k}|| / ||B'_k||`
   while covariantly transporting AdamW `(m, v)`, gradient-norm EMAs, and trailing
   Eigen-SWA weight EMAs across the jump.
   Unlike full-MLP neuron teleportation, we intentionally do **not** divide `c*` by its
   cross-channel geometric mean: in zero-init LoRA all `r` channels share the same
   global `||A|| >> ||B||` offset, so geometric-mean centering would cancel the global
   re-balancing signal.

2. **Rank-Gauge-Invariant Curvature-Conditioned LoRA Eigen-SWA (`apply_eigen_swa_*`)**:
   At training readout, reuses AdamW's existing second-moment buffer `v` (`exp_avg_sq`)
   to blend each coordinate between the final iterate `theta_T` and a trailing FP32 EMA
   `E` accumulated over the tail of training:

       z_ij      = zscore_feat(log(max(v_ij, floor_k)))
       lambda_ij = lam_min + (lam_max - lam_min) * sigmoid(z_ij)
       W_eval    = theta_T + lambda * (E_aligned - theta_T)

   On LoRA factors, log-variance z-scoring is performed **per rank channel along the
   feature axis** (`axis=0` for MLX `lora_a [d_in, r]`, `axis=1` for MLX `lora_b [r, d_out]`;
   transposed for PEFT) and Procrustes `O(r)` alignment runs in gauge-balanced channel
   coordinates, making `A_eval @ B_eval` **identically invariant** to any per-channel
   scale transform `(A_k, B_k, v_{A,k}, v_{B,k}) -> (c_k A_k, c_k^-1 B_k, c_k^-2 v_{A,k}, c_k^2 v_{B,k})`
   while isolating dormant zero-gradient channels from active ones.
   Row-RMS restoration is intentionally skipped on LoRA factors (whose norms grow
   monotonically from `0`) and available optionally on non-LoRA 2D/3D mixer matrices.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .config import RunConfig


def resolve_eigen_swa_tau(steps: int, configured_tau: float | None) -> float:
    """Choose a horizon-appropriate EMA time constant `tau > 1.0` (in steps)."""
    if configured_tau is not None:
        val = float(configured_tau)
        if not math.isfinite(val) or val <= 1.0:
            raise ValueError("eigen_swa_tau must be a finite number > 1.0")
        return val
    return float(max(3.0, min(120.0, 0.08 * max(1, int(steps)))))


def resolve_eigen_swa_start_step(steps: int, start_frac: float) -> int:
    """1-based step index at which trailing Eigen-SWA accumulation begins."""
    total = max(1, int(steps))
    if total <= 1:
        return 1
    raw = int(math.floor(total * float(start_frac)))
    return min(max(1, raw), total - 1)


def is_matrix_like_shape(shape: tuple[int, ...]) -> bool:
    """Return True only when at least two axes have extent > 1 and total size >= 4."""
    non_singleton = sum(1 for d in shape if int(d) > 1)
    total = math.prod(int(d) for d in shape) if shape else 0
    return non_singleton >= 2 and total >= 4


def _split_mlx_lora_key(key: str) -> tuple[str, str] | None:
    """Split `'foo.bar.lora_a'` -> `('foo.bar', 'a')` or `'lora_a'` -> `('', 'a')`."""
    if key == "lora_a":
        return "", "a"
    if key == "lora_b":
        return "", "b"
    if key.endswith(".lora_a"):
        return key[: -len(".lora_a")], "a"
    if key.endswith(".lora_b"):
        return key[: -len(".lora_b")], "b"
    return None


def _split_peft_lora_key(key: str) -> tuple[str, str] | None:
    """Split `'foo.bar.lora_A'` -> `('foo.bar', 'A')` or `'lora_A'` -> `('', 'A')`."""
    if key == "lora_A":
        return "", "A"
    if key == "lora_B":
        return "", "B"
    if key.endswith(".lora_A"):
        return key[: -len(".lora_A")], "A"
    if key.endswith(".lora_B"):
        return key[: -len(".lora_B")], "B"
    return None


_GATE_SUFFIXES = (".gs", ".gm", ".gs_pass", ".gs_rem", ".gm_pass", ".gm_rem")


def is_gate_or_vector_param(key: str, shape: tuple[int, ...]) -> bool:
    """Return True for 1D vectors, norms, biases, and horizon-conditioned loop gates."""
    if ".gates." in key or key in ("gs", "gm", "gs_pass", "gs_rem", "gm_pass", "gm_rem"):
        return True
    if any(key.endswith(sfx) for sfx in _GATE_SUFFIXES):
        return True
    return not is_matrix_like_shape(shape)


def curvature_filter_weights_np(
    variance: np.ndarray,
    *,
    lam_min: float = -0.2,
    lam_max: float = 1.0,
    reduce_axis: int | tuple[int, ...] | None = None,
) -> np.ndarray:
    """Map per-coordinate second moments `v_ij` to Eigen-SWA weights `lambda_ij`.

    When `reduce_axis` is provided (e.g. the feature axis of a LoRA factor), z-scoring
    is performed independently per rank channel so any per-channel gauge factor `c_k^+-2`
    cancels identically (`log(c_k^2 v) - mean(log(c_k^2 v)) == log(v) - mean(log(v))`)
    and dormant zero-gradient channels receive the midpoint weight without skewing active
    channels.
    """
    out_dtype = np.float64 if variance.dtype == np.float64 else np.float32
    v = np.asarray(variance, dtype=np.float64)
    mid = 0.5 * (float(lam_min) + float(lam_max))
    if v.size == 0 or not np.all(np.isfinite(v)):
        return np.zeros_like(variance, dtype=out_dtype)

    v_nonneg = np.maximum(v, 0.0)
    if reduce_axis is None:
        v_max = float(np.max(v_nonneg))
        if v_max <= 0.0:
            return np.full(v.shape, mid, dtype=out_dtype)
        floor = max(v_max, 1e-30) * 1e-12
        log_v = np.log(np.maximum(v_nonneg, floor))
        std = float(np.std(log_v))
        if std < 1e-12:
            return np.full(v.shape, mid, dtype=out_dtype)
        z = np.clip((log_v - float(np.mean(log_v))) / std, -40.0, 40.0)
        sig = 1.0 / (1.0 + np.exp(-z))
        lam = float(lam_min) + (float(lam_max) - float(lam_min)) * sig
        return lam.astype(out_dtype, copy=False)

    v_max_k = np.max(v_nonneg, axis=reduce_axis, keepdims=True)
    floor_k = np.maximum(v_max_k, 1e-30) * 1e-12
    log_v = np.log(np.maximum(v_nonneg, floor_k))
    mean_k = np.mean(log_v, axis=reduce_axis, keepdims=True)
    std_k = np.std(log_v, axis=reduce_axis, keepdims=True)
    valid_k = (v_max_k > 0.0) & (std_k >= 1e-12)
    safe_std = np.where(valid_k, std_k, 1.0)
    z = np.clip((log_v - mean_k) / safe_std, -40.0, 40.0)
    sig = 1.0 / (1.0 + np.exp(-z))
    lam_active = float(lam_min) + (float(lam_max) - float(lam_min)) * sig
    lam = np.where(valid_k, lam_active, mid)
    return lam.astype(out_dtype, copy=False)


def restore_row_rms_np(
    weight: np.ndarray,
    rms_sq: np.ndarray | None,
    *,
    feature_axis: int = -1,
) -> np.ndarray:
    """Optionally restore per-output-row Euclidean norm to trajectory RMS `sqrt(rms_sq)`.

    Reduces over `feature_axis=-1` (`in_features`), handling both 2D `[out, in]` Linear
    matrices and 3D `[experts, out, in]` MoE SwitchLinear tensors cleanly.
    """
    if rms_sq is None or not is_matrix_like_shape(weight.shape):
        return weight
    w = np.asarray(weight, dtype=np.float64)
    cur_norm = np.sqrt(np.sum(w * w, axis=feature_axis, keepdims=True))
    target_norm = np.sqrt(np.maximum(np.asarray(rms_sq, dtype=np.float64), 0.0))
    if target_norm.shape != cur_norm.shape:
        return weight
    scale = target_norm / np.maximum(cur_norm, 1e-12)
    return (w * scale).astype(weight.dtype, copy=False)


def align_lora_ema_procrustes_np(
    ema_a: np.ndarray,
    ema_b: np.ndarray,
    cur_a: np.ndarray,
    cur_b: np.ndarray,
    *,
    layout: str = "mlx",
) -> tuple[np.ndarray, np.ndarray]:
    """Orthogonally rotate `(ema_a, ema_b)` into `(cur_a, cur_b)`'s rank basis (`Q in O(r)`).

    Operates in gauge-balanced rank coordinates `s_k = sqrt(||A_{T,:,k}|| / ||B_{T,k,:}||)`
    so `Q` and the resulting composed operator `(A_eval @ B_eval)` are invariant under
    arbitrary per-channel diagonal gauge transforms `(A_k, B_k) -> (c_k A_k, c_k^-1 B_k)`,
    while preserving `E_A' @ E_B' == E_A @ E_B` to machine precision.
    """
    if layout == "mlx":
        # A: [d_in, r], B: [r, d_out] -> E_A' = (E_A * s^-1) @ Q * s, E_B' = s^-1 * Q^T @ (s * E_B)
        ea = np.asarray(ema_a, dtype=np.float64)
        eb = np.asarray(ema_b, dtype=np.float64)
        at = np.asarray(cur_a, dtype=np.float64)
        bt = np.asarray(cur_b, dtype=np.float64)
        if not (
            np.all(np.isfinite(ea))
            and np.all(np.isfinite(eb))
            and np.all(np.isfinite(at))
            and np.all(np.isfinite(bt))
        ):
            return ema_a, ema_b

        na = np.linalg.norm(at, axis=0)
        nb = np.linalg.norm(bt, axis=1)
        both_pos = (na > 1e-12) & (nb > 1e-12)
        s = np.ones_like(na, dtype=np.float64)
        s[both_pos] = np.sqrt(na[both_pos] / nb[both_pos])
        sinv = 1.0 / s

        at_bal = at * sinv[None, :]
        bt_bal = bt * s[:, None]
        ea_bal = ea * sinv[None, :]
        eb_bal = eb * s[:, None]

        cross = ea_bal.T @ at_bal + eb_bal @ bt_bal.T  # [r, r], invariant to diagonal gauge C!
        if not np.all(np.isfinite(cross)):
            return ema_a, ema_b
        try:
            u, _, vt = np.linalg.svd(cross, full_matrices=False)
        except np.linalg.LinAlgError:
            return ema_a, ema_b
        q = u @ vt
        ea_out = (ea_bal @ q) * s[None, :]
        eb_out = (q.T @ eb_bal) * sinv[:, None]
        return ea_out.astype(ema_a.dtype, copy=False), eb_out.astype(ema_b.dtype, copy=False)

    if layout == "peft":
        # A: [r, d_in], B: [d_out, r] -> B @ A
        ea_t, eb_t = align_lora_ema_procrustes_np(
            ema_a.T, ema_b.T, cur_a.T, cur_b.T, layout="mlx"
        )
        return ea_t.T.copy(), eb_t.T.copy()
    raise ValueError(f"Unsupported LoRA layout {layout!r}; expected 'mlx' or 'peft'")


def compute_lora_teleport_scales_np(
    norm_a: np.ndarray,
    norm_b: np.ndarray,
    grad_rms_a: np.ndarray,
    grad_rms_b: np.ndarray,
    *,
    alpha: float = 0.25,
    max_scale: float = 1.5,
    min_factor_norm: float = 1e-4,
    min_grad_rms: float = 1e-12,
) -> tuple[np.ndarray, int]:
    """Compute damped per-rank scale factors `c_k` for `(A_k, B_k) -> (c_k A_k, c_k^-1 B_k)`.

    Inactive or freshly initialized zero channels (`norm_b <= min_factor_norm`) keep
    `c_k == 1.0` exactly so zero-initialized LoRA channels are never choked before waking.
    Returns `(c, num_active_channels)` in `float64`.
    """
    na = np.asarray(norm_a, dtype=np.float64)
    nb = np.asarray(norm_b, dtype=np.float64)
    ga = np.asarray(grad_rms_a, dtype=np.float64)
    gb = np.asarray(grad_rms_b, dtype=np.float64)
    if not (na.shape == nb.shape == ga.shape == gb.shape and na.ndim == 1):
        raise ValueError(
            f"Rank norm/grad vectors must share 1D shape (r,), got {na.shape}, {nb.shape}, {ga.shape}, {gb.shape}"
        )

    c = np.ones_like(na, dtype=np.float64)
    finite = np.isfinite(na) & np.isfinite(nb) & np.isfinite(ga) & np.isfinite(gb)
    active = (
        finite
        & (na > float(min_factor_norm))
        & (nb > float(min_factor_norm))
        & (ga > float(min_grad_rms))
        & (gb > float(min_grad_rms))
    )
    n_active = int(np.sum(active))
    if n_active == 0:
        return c, 0

    rel_a = ga[active] / na[active]
    rel_b = gb[active] / nb[active]
    ratio = np.maximum(rel_a / np.maximum(rel_b, 1e-30), 1e-30)
    # Exact relative-gradient balance exponent 1/4, damped by alpha in (0, 1].
    c_star = np.power(ratio, 0.25 * float(alpha))
    hi = max(1.0001, float(max_scale))
    lo = 1.0 / hi
    c[active] = np.clip(c_star, lo, hi)
    return c, n_active


def should_run_teleport(
    step: int,
    total_steps: int,
    config: "RunConfig",
    *,
    lora_lr: float,
) -> bool:
    """Determine whether bilinear LoRA rank teleportation should execute after `step`."""
    if not getattr(config, "rank_teleport", False):
        return False
    if lora_lr <= 0.0 or step >= total_steps:
        return False
    warmup = max(1, int(round(total_steps * float(config.warmup_ratio))))
    min_step = max(
        warmup + 1,
        int(config.freeze_lora_steps) + 1,
        int(math.ceil(total_steps * float(config.teleport_start_frac))),
    )
    if step < min_step:
        return False
    return (step % max(1, int(config.teleport_every_steps))) == 0


def _update_channel_grad_sq_ema(
    store: dict[str, np.ndarray],
    site: str,
    sq: np.ndarray,
    beta: float,
) -> None:
    """Initialize each rank channel on its first positive finite gradient (`G_{A,1}=0` safe)."""
    if not np.all(np.isfinite(sq)):
        return
    prev = store.get(site)
    if prev is None or prev.shape != sq.shape:
        store[site] = sq.copy()
    else:
        store[site] = np.where(prev > 0.0, beta * prev + (1.0 - beta) * sq, sq)


class _BaseGeometryController:
    """Shared serialization and horizon-extension lifecycle state for MLX & PyTorch controllers."""

    def __init__(self, config: "RunConfig") -> None:
        self.eigen_swa_enabled = bool(getattr(config, "eigen_swa", False))
        self.rank_teleport_enabled = bool(getattr(config, "rank_teleport", False))
        self.ema_tau = resolve_eigen_swa_tau(config.steps, getattr(config, "eigen_swa_tau", None))
        self.rms_tau = max(3.0, min(65.0, 0.5 * self.ema_tau))
        self.start_step = resolve_eigen_swa_start_step(
            config.steps, getattr(config, "eigen_swa_start_frac", 0.70)
        )
        self.restore_rms = bool(getattr(config, "eigen_swa_restore_rms", False))
        self.procrustes = bool(getattr(config, "eigen_swa_procrustes", True))
        self.lam_min = float(getattr(config, "eigen_swa_lam_min", -0.2))
        self.lam_max = float(getattr(config, "eigen_swa_lam_max", 1.0))
        self.teleport_alpha = float(getattr(config, "teleport_alpha", 0.25))
        self.teleport_max_scale = float(getattr(config, "teleport_max_scale", 1.5))
        self.grad_ema_beta = 0.9

        self.ema: dict[str, np.ndarray] = {}
        self.rms_sq: dict[str, np.ndarray] = {}
        self.grad_sq_a: dict[str, np.ndarray] = {}
        self.grad_sq_b: dict[str, np.ndarray] = {}
        self.ema_updates: int = 0
        self.teleport_count: int = 0
        self.last_ema_step: int = 0

    @property
    def active(self) -> bool:
        return self.eigen_swa_enabled or self.rank_teleport_enabled

    @property
    def eigen_swa_ready(self) -> bool:
        return (
            self.eigen_swa_enabled
            and self.ema_updates >= 2
            and self.last_ema_step >= self.start_step
            and bool(self.ema)
        )

    def _reset_stale_ema_if_needed(self, *, current_step: int | None = None) -> None:
        """Clear pre-extension EMA state if `--steps` moved `start_step` past `last_ema_step`."""
        if self.last_ema_step > 0 and self.last_ema_step < self.start_step - 1:
            self.ema.clear()
            self.rms_sq.clear()
            self.ema_updates = 0
            self.last_ema_step = 0
        elif (
            current_step is not None
            and self.last_ema_step > 0
            and current_step > self.last_ema_step + 1
            and self.last_ema_step < self.start_step
        ):
            self.ema.clear()
            self.rms_sq.clear()
            self.ema_updates = 0
            self.last_ema_step = 0

    def save(self, path: Path) -> None:
        if not self.active:
            return
        arrays: dict[str, np.ndarray] = {
            "__meta__": np.array(
                [self.ema_updates, self.teleport_count, self.last_ema_step], dtype=np.int64
            )
        }
        for k, v in self.ema.items():
            arrays[f"ema::{k}"] = v
        for k, v in self.rms_sq.items():
            arrays[f"rms::{k}"] = v
        for k, v in self.grad_sq_a.items():
            arrays[f"ga::{k}"] = v
        for k, v in self.grad_sq_b.items():
            arrays[f"gb::{k}"] = v
        np.savez(path, **arrays)

    def load(self, path: Path) -> None:
        if not path.is_file():
            return
        with np.load(path, allow_pickle=False) as data:
            if "__meta__" in data:
                meta = data["__meta__"]
                self.ema_updates = int(meta[0])
                self.teleport_count = int(meta[1])
                self.last_ema_step = int(meta[2]) if meta.size >= 3 else 0
            self.ema = {k[5:]: data[k] for k in data.files if k.startswith("ema::")}
            self.rms_sq = {k[5:]: data[k] for k in data.files if k.startswith("rms::")}
            self.grad_sq_a = {k[4:]: data[k] for k in data.files if k.startswith("ga::")}
            self.grad_sq_b = {k[4:]: data[k] for k in data.files if k.startswith("gb::")}
        self._reset_stale_ema_if_needed()


class MLXLoRAGeometryController(_BaseGeometryController):
    """Zero-extra-forward-pass Rank-Teleport + Eigen-SWA state manager for MLX backends."""

    def record_lora_grads(self, clipped_lora_grads: Any, *, key_prefix: str = "") -> None:
        """Update per-rank squared-gradient EMAs from clipped MLX LoRA gradients."""
        if not self.rank_teleport_enabled or not clipped_lora_grads:
            return
        from mlx.utils import tree_flatten

        beta = self.grad_ema_beta
        for raw_key, g_mx in tree_flatten(clipped_lora_grads):
            full_key = f"{key_prefix}.{raw_key}" if key_prefix else raw_key
            parsed = _split_mlx_lora_key(full_key)
            if parsed is None:
                continue
            site, part = parsed
            g_np = np.asarray(g_mx, dtype=np.float32)
            if part == "a":
                sq = np.sum(g_np.astype(np.float64) ** 2, axis=0)  # [r]
                _update_channel_grad_sq_ema(self.grad_sq_a, site, sq, beta)
            else:
                sq = np.sum(g_np.astype(np.float64) ** 2, axis=1)  # [r]
                _update_channel_grad_sq_ema(self.grad_sq_b, site, sq, beta)

    def maybe_teleport_mlx(
        self,
        mx: Any,
        target_module: Any,
        lora_optimizer: Any,
        *,
        step: int,
        total_steps: int,
        config: "RunConfig",
        lora_lr: float,
        key_prefix: str = "",
    ) -> dict[str, Any] | None:
        """Execute exact `Δ(A @ B) = 0` LoRA rank teleportation + covariant MLX AdamW transport."""
        if not should_run_teleport(step, total_steps, config, lora_lr=lora_lr):
            return None
        from mlx.utils import tree_flatten, tree_unflatten

        flat_params = dict(tree_flatten(target_module.trainable_parameters()))
        flat_opt = (
            dict(tree_flatten(lora_optimizer.state))
            if (lora_optimizer is not None and lora_optimizer.state)
            else {}
        )

        a_sites = {
            parsed[0]
            for k in flat_params
            if (parsed := _split_mlx_lora_key(k)) is not None and parsed[1] == "a"
        }
        b_sites = {
            parsed[0]
            for k in flat_params
            if (parsed := _split_mlx_lora_key(k)) is not None and parsed[1] == "b"
        }
        sites = sorted(a_sites & b_sites)
        if not sites:
            return None

        teleported_sites = 0
        teleported_channels = 0
        max_applied = 1.0
        param_changed = False
        opt_changed = False

        for site in sites:
            full_site = f"{key_prefix}.{site}" if (key_prefix and site) else (key_prefix or site)
            ga_sq = self.grad_sq_a.get(full_site)
            gb_sq = self.grad_sq_b.get(full_site)
            if ga_sq is None or gb_sq is None:
                continue

            ka = f"{site}.lora_a" if site else "lora_a"
            kb = f"{site}.lora_b" if site else "lora_b"
            a_np = np.asarray(flat_params[ka], dtype=np.float32)
            b_np = np.asarray(flat_params[kb], dtype=np.float32)
            na = np.linalg.norm(a_np.astype(np.float64), axis=0)
            nb = np.linalg.norm(b_np.astype(np.float64), axis=1)
            c, n_act = compute_lora_teleport_scales_np(
                na,
                nb,
                np.sqrt(np.maximum(ga_sq, 0.0)),
                np.sqrt(np.maximum(gb_sq, 0.0)),
                alpha=self.teleport_alpha,
                max_scale=self.teleport_max_scale,
            )
            if n_act == 0 or np.allclose(c, 1.0, atol=1e-7):
                continue

            cinv = 1.0 / c
            c_f32 = c.astype(np.float32)
            cinv_f32 = cinv.astype(np.float32)

            flat_params[ka] = mx.array(a_np * c_f32[None, :], dtype=flat_params[ka].dtype)
            flat_params[kb] = mx.array(b_np * cinv_f32[:, None], dtype=flat_params[kb].dtype)
            param_changed = True

            # Covariant transport of MLX AdamW moments: G_A' = c^-1 G_A, G_B' = c G_B
            ka_m, ka_v = f"{ka}.m", f"{ka}.v"
            kb_m, kb_v = f"{kb}.m", f"{kb}.v"
            if ka_m in flat_opt:
                m_np = np.asarray(flat_opt[ka_m], dtype=np.float32) * cinv_f32[None, :]
                flat_opt[ka_m] = mx.array(m_np, dtype=flat_opt[ka_m].dtype)
                opt_changed = True
            if ka_v in flat_opt:
                v_np = np.asarray(flat_opt[ka_v], dtype=np.float32) * (cinv_f32 * cinv_f32)[None, :]
                flat_opt[ka_v] = mx.array(v_np, dtype=flat_opt[ka_v].dtype)
                opt_changed = True
            if kb_m in flat_opt:
                m_np = np.asarray(flat_opt[kb_m], dtype=np.float32) * c_f32[:, None]
                flat_opt[kb_m] = mx.array(m_np, dtype=flat_opt[kb_m].dtype)
                opt_changed = True
            if kb_v in flat_opt:
                v_np = np.asarray(flat_opt[kb_v], dtype=np.float32) * (c_f32 * c_f32)[:, None]
                flat_opt[kb_v] = mx.array(v_np, dtype=flat_opt[kb_v].dtype)
                opt_changed = True

            # Covariant transport of gradient-norm EMAs & Eigen-SWA trailing factor EMAs
            self.grad_sq_a[full_site] = ga_sq * (cinv * cinv)
            self.grad_sq_b[full_site] = gb_sq * (c * c)
            ema_ka = f"{full_site}.lora_a" if full_site else "lora_a"
            ema_kb = f"{full_site}.lora_b" if full_site else "lora_b"
            if ema_ka in self.ema:
                self.ema[ema_ka] = self.ema[ema_ka] * c_f32[None, :]
            if ema_kb in self.ema:
                self.ema[ema_kb] = self.ema[ema_kb] * cinv_f32[:, None]

            teleported_sites += 1
            teleported_channels += n_act
            max_applied = max(max_applied, float(np.max(np.maximum(c, cinv))))

        if param_changed:
            target_module.update(tree_unflatten(list(flat_params.items())))
            eval_list = [target_module.parameters()]
            if opt_changed and lora_optimizer is not None:
                lora_optimizer.state = tree_unflatten(list(flat_opt.items()))
                eval_list.append(lora_optimizer.state)
            mx.eval(*eval_list)
            self.teleport_count += 1

        return {
            "teleported_sites": teleported_sites,
            "teleported_channels": teleported_channels,
            "max_scale_ratio": round(max_applied, 5),
        }

    def update_ema_mlx(self, container: Any, *, step: int) -> None:
        """Update trailing FP32 parameter EMAs from an MLX container module."""
        if not self.eigen_swa_enabled:
            return
        self._reset_stale_ema_if_needed(current_step=step)
        if step < self.start_step:
            return
        from mlx.utils import tree_flatten

        a_ema = 1.0 / self.ema_tau
        a_rms = 1.0 / self.rms_tau
        for key, val_mx in tree_flatten(container.trainable_parameters()):
            arr = np.asarray(val_mx, dtype=np.float32)
            prev = self.ema.get(key)
            if prev is None:
                self.ema[key] = arr.copy()
            else:
                self.ema[key] = ((1.0 - a_ema) * prev + a_ema * arr).astype(np.float32, copy=False)

            is_lora = _split_mlx_lora_key(key) is not None
            if self.restore_rms and not is_lora and not is_gate_or_vector_param(key, arr.shape):
                row_sq = np.sum(arr.astype(np.float64) ** 2, axis=-1, keepdims=True).astype(
                    np.float32
                )
                prev_r = self.rms_sq.get(key)
                self.rms_sq[key] = (
                    row_sq
                    if prev_r is None
                    else ((1.0 - a_rms) * prev_r + a_rms * row_sq).astype(np.float32)
                )
        self.ema_updates += 1
        self.last_ema_step = int(step)

    def build_filtered_mlx_params(
        self,
        mx: Any,
        container: Any,
        optimizer_bindings: list[tuple[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Compute Curvature-Conditioned Eigen-SWA parameter dict for an MLX container."""
        from mlx.utils import tree_flatten

        flat_cur = dict(tree_flatten(container.trainable_parameters()))
        variance_map: dict[str, np.ndarray] = {}
        for prefix, opt in optimizer_bindings:
            if opt is None or not getattr(opt, "state", None):
                continue
            for skey, sval in tree_flatten(opt.state):
                if skey.endswith(".v"):
                    param_subkey = skey[: -len(".v")]
                    full_key = f"{prefix}.{param_subkey}" if prefix else param_subkey
                    variance_map[full_key] = np.asarray(sval, dtype=np.float32)

        # Pre-align paired LoRA EMAs via gauge-balanced orthogonal r x r Procrustes if enabled.
        aligned_ema: dict[str, np.ndarray] = dict(self.ema)
        procrustes_pairs = 0
        if self.procrustes:
            a_sites = {
                parsed[0]
                for k in flat_cur
                if k in aligned_ema
                and (parsed := _split_mlx_lora_key(k)) is not None
                and parsed[1] == "a"
            }
            b_sites = {
                parsed[0]
                for k in flat_cur
                if k in aligned_ema
                and (parsed := _split_mlx_lora_key(k)) is not None
                and parsed[1] == "b"
            }
            for site in sorted(a_sites & b_sites):
                ka = f"{site}.lora_a" if site else "lora_a"
                kb = f"{site}.lora_b" if site else "lora_b"
                ea_al, eb_al = align_lora_ema_procrustes_np(
                    aligned_ema[ka],
                    aligned_ema[kb],
                    np.asarray(flat_cur[ka], dtype=np.float32),
                    np.asarray(flat_cur[kb], dtype=np.float32),
                    layout="mlx",
                )
                aligned_ema[ka] = ea_al
                aligned_ema[kb] = eb_al
                procrustes_pairs += 1

        out_flat: dict[str, Any] = {}
        filtered_tensors = 0
        mean_lams: list[float] = []
        for key, cur_mx in flat_cur.items():
            if key not in aligned_ema:
                out_flat[key] = cur_mx
                continue
            cur_np = np.asarray(cur_mx, dtype=np.float32)
            es_np = aligned_ema[key]
            lora_parsed = _split_mlx_lora_key(key)
            if is_gate_or_vector_param(key, cur_np.shape):
                filtered_np = es_np
            else:
                v_np = variance_map.get(key)
                if v_np is not None and v_np.shape == cur_np.shape:
                    # Per-channel feature-axis z-score for LoRA (`lora_a [d_in, r]` -> axis 0,
                    # `lora_b [r, d_out]` -> axis 1) ensures exact rank-gauge invariance!
                    red_axis = (
                        (0 if lora_parsed[1] == "a" else 1)
                        if (lora_parsed is not None and cur_np.ndim == 2)
                        else None
                    )
                    lam = curvature_filter_weights_np(
                        v_np,
                        lam_min=self.lam_min,
                        lam_max=self.lam_max,
                        reduce_axis=red_axis,
                    )
                    mean_lams.append(float(np.mean(lam)))
                    filtered_np = cur_np + lam * (es_np - cur_np)
                else:
                    mid = 0.5 * (self.lam_min + self.lam_max)
                    filtered_np = cur_np + mid * (es_np - cur_np)
                if self.restore_rms and lora_parsed is None:
                    filtered_np = restore_row_rms_np(filtered_np, self.rms_sq.get(key))
            out_flat[key] = mx.array(filtered_np.astype(np.float32, copy=False), dtype=cur_mx.dtype)
            filtered_tensors += 1

        stats = {
            "ema_updates": self.ema_updates,
            "ema_tau": round(self.ema_tau, 3),
            "filtered_tensors": filtered_tensors,
            "procrustes_aligned_pairs": procrustes_pairs,
            "mean_lambda": round(float(np.mean(mean_lams)), 5) if mean_lams else None,
            "teleport_jumps": self.teleport_count,
        }
        return out_flat, stats


def _geometry_fp64(tensor):
    # Metal has no FP64. Keep reductions in double precision and only move
    # inputs to the host on MPS; CUDA can reduce before the host transfer.
    value = tensor.detach()
    if value.device.type == "mps":
        value = value.cpu()
    return value.double()


class TorchLoRAGeometryController(_BaseGeometryController):
    """Zero-extra-forward-pass Rank-Teleport + Eigen-SWA state manager for PyTorch backends."""

    def record_lora_grads(self, lora_modules: dict[str, Any]) -> None:
        """Update per-rank squared-gradient EMAs from clipped PyTorch `TorchLoRALinear` grads."""
        if not self.rank_teleport_enabled:
            return
        beta = self.grad_ema_beta
        for site, mod in lora_modules.items():
            ga = mod.lora_A.grad
            gb = mod.lora_B.grad
            if ga is not None:
                # PyTorch lora_A: [rank, in_features]
                sq_a = _geometry_fp64(ga).square().sum(dim=1).cpu().numpy()
                _update_channel_grad_sq_ema(self.grad_sq_a, site, sq_a, beta)
            if gb is not None:
                # PyTorch lora_B: [out_features, rank]
                sq_b = _geometry_fp64(gb).square().sum(dim=0).cpu().numpy()
                _update_channel_grad_sq_ema(self.grad_sq_b, site, sq_b, beta)

    def maybe_teleport_torch(
        self,
        torch: Any,
        lora_modules: dict[str, Any],
        optimizer: Any,
        *,
        step: int,
        total_steps: int,
        config: "RunConfig",
        lora_lr: float,
    ) -> dict[str, Any] | None:
        """Execute exact `Δ(B @ A) = 0` LoRA rank teleportation + covariant PyTorch AdamW transport."""
        if not should_run_teleport(step, total_steps, config, lora_lr=lora_lr):
            return None

        teleported_sites = 0
        teleported_channels = 0
        max_applied = 1.0

        with torch.no_grad():
            for site in sorted(lora_modules):
                ga_sq = self.grad_sq_a.get(site)
                gb_sq = self.grad_sq_b.get(site)
                if ga_sq is None or gb_sq is None:
                    continue
                mod = lora_modules[site]
                # lora_A: [r, in], lora_B: [out, r]
                na = _geometry_fp64(mod.lora_A).norm(dim=1).cpu().numpy()
                nb = _geometry_fp64(mod.lora_B).norm(dim=0).cpu().numpy()
                c, n_act = compute_lora_teleport_scales_np(
                    na,
                    nb,
                    np.sqrt(np.maximum(ga_sq, 0.0)),
                    np.sqrt(np.maximum(gb_sq, 0.0)),
                    alpha=self.teleport_alpha,
                    max_scale=self.teleport_max_scale,
                )
                if n_act == 0 or np.allclose(c, 1.0, atol=1e-7):
                    continue

                cinv = 1.0 / c
                c_t = torch.tensor(c, device=mod.lora_A.device, dtype=mod.lora_A.dtype)
                cinv_t = torch.tensor(cinv, device=mod.lora_A.device, dtype=mod.lora_A.dtype)

                mod.lora_A.mul_(c_t[:, None])
                mod.lora_B.mul_(cinv_t[None, :].to(mod.lora_B.dtype))
                if hasattr(mod, "invalidate_eval_cache"):
                    mod.invalidate_eval_cache()

                if optimizer is not None:
                    st_a = optimizer.state.get(mod.lora_A)
                    if st_a is not None:
                        if "exp_avg" in st_a:
                            st_a["exp_avg"].mul_(cinv_t[:, None].to(st_a["exp_avg"].dtype))
                        for v_key in ("exp_avg_sq", "max_exp_avg_sq"):
                            if v_key in st_a:
                                st_a[v_key].mul_(
                                    (cinv_t * cinv_t)[:, None].to(st_a[v_key].dtype)
                                )
                    st_b = optimizer.state.get(mod.lora_B)
                    if st_b is not None:
                        if "exp_avg" in st_b:
                            st_b["exp_avg"].mul_(c_t[None, :].to(st_b["exp_avg"].dtype))
                        for v_key in ("exp_avg_sq", "max_exp_avg_sq"):
                            if v_key in st_b:
                                st_b[v_key].mul_((c_t * c_t)[None, :].to(st_b[v_key].dtype))

                self.grad_sq_a[site] = ga_sq * (cinv * cinv)
                self.grad_sq_b[site] = gb_sq * (c * c)
                c_f32 = c.astype(np.float32)
                cinv_f32 = cinv.astype(np.float32)
                ka = f"{site}.lora_A" if site else "lora_A"
                kb = f"{site}.lora_B" if site else "lora_B"
                if ka in self.ema:
                    self.ema[ka] = self.ema[ka] * c_f32[:, None]
                if kb in self.ema:
                    self.ema[kb] = self.ema[kb] * cinv_f32[None, :]

                teleported_sites += 1
                teleported_channels += n_act
                max_applied = max(max_applied, float(np.max(np.maximum(c, cinv))))

        if teleported_sites > 0:
            self.teleport_count += 1
        return {
            "teleported_sites": teleported_sites,
            "teleported_channels": teleported_channels,
            "max_scale_ratio": round(max_applied, 5),
        }

    def update_ema_torch(self, named_params: dict[str, Any], *, step: int) -> None:
        """Update trailing FP32 parameter EMAs from named PyTorch trainable parameters."""
        if not self.eigen_swa_enabled:
            return
        self._reset_stale_ema_if_needed(current_step=step)
        if step < self.start_step:
            return
        a_ema = 1.0 / self.ema_tau
        a_rms = 1.0 / self.rms_tau
        for key, param in named_params.items():
            if not getattr(param, "requires_grad", False):
                continue
            arr = param.detach().float().cpu().numpy()
            prev = self.ema.get(key)
            if prev is None:
                self.ema[key] = arr.copy()
            else:
                self.ema[key] = ((1.0 - a_ema) * prev + a_ema * arr).astype(np.float32, copy=False)

            is_lora = _split_peft_lora_key(key) is not None
            if self.restore_rms and not is_lora and not is_gate_or_vector_param(key, arr.shape):
                row_sq = np.sum(arr.astype(np.float64) ** 2, axis=-1, keepdims=True).astype(
                    np.float32
                )
                prev_r = self.rms_sq.get(key)
                self.rms_sq[key] = (
                    row_sq
                    if prev_r is None
                    else ((1.0 - a_rms) * prev_r + a_rms * row_sq).astype(np.float32)
                )
        self.ema_updates += 1
        self.last_ema_step = int(step)

    def apply_eigen_swa_torch(
        self,
        torch: Any,
        named_params: dict[str, Any],
        lora_modules: dict[str, Any],
        optimizer: Any,
    ) -> dict[str, Any]:
        """Apply Curvature-Conditioned Eigen-SWA in-place on named PyTorch trainable parameters."""
        aligned_ema = dict(self.ema)
        procrustes_pairs = 0
        if self.procrustes:
            for site in sorted(lora_modules):
                ka = f"{site}.lora_A" if site else "lora_A"
                kb = f"{site}.lora_B" if site else "lora_B"
                if (
                    ka in aligned_ema
                    and kb in aligned_ema
                    and ka in named_params
                    and kb in named_params
                ):
                    ea_al, eb_al = align_lora_ema_procrustes_np(
                        aligned_ema[ka],
                        aligned_ema[kb],
                        named_params[ka].detach().float().cpu().numpy(),
                        named_params[kb].detach().float().cpu().numpy(),
                        layout="peft",
                    )
                    aligned_ema[ka] = ea_al
                    aligned_ema[kb] = eb_al
                    procrustes_pairs += 1

        filtered_tensors = 0
        mean_lams: list[float] = []
        with torch.no_grad():
            for key, param in named_params.items():
                if key not in aligned_ema:
                    continue
                cur_np = param.detach().float().cpu().numpy()
                es_np = aligned_ema[key]
                lora_parsed = _split_peft_lora_key(key)
                if is_gate_or_vector_param(key, cur_np.shape):
                    filtered_np = es_np
                else:
                    st = optimizer.state.get(param, {}) if optimizer is not None else {}
                    v_t = st.get("exp_avg_sq")
                    if v_t is not None and tuple(v_t.shape) == cur_np.shape:
                        # PEFT lora_A: [r, d_in] -> reduce axis 1; lora_B: [d_out, r] -> reduce axis 0
                        red_axis = (
                            (1 if lora_parsed[1] == "A" else 0)
                            if (lora_parsed is not None and cur_np.ndim == 2)
                            else None
                        )
                        lam = curvature_filter_weights_np(
                            v_t.detach().float().cpu().numpy(),
                            lam_min=self.lam_min,
                            lam_max=self.lam_max,
                            reduce_axis=red_axis,
                        )
                        mean_lams.append(float(np.mean(lam)))
                        filtered_np = cur_np + lam * (es_np - cur_np)
                    else:
                        mid = 0.5 * (self.lam_min + self.lam_max)
                        filtered_np = cur_np + mid * (es_np - cur_np)
                    if self.restore_rms and lora_parsed is None:
                        filtered_np = restore_row_rms_np(filtered_np, self.rms_sq.get(key))
                param.copy_(
                    torch.from_numpy(filtered_np.astype(np.float32, copy=False)).to(
                        device=param.device, dtype=param.dtype
                    )
                )
                filtered_tensors += 1
            for mod in lora_modules.values():
                if hasattr(mod, "invalidate_eval_cache"):
                    mod.invalidate_eval_cache()

        return {
            "ema_updates": self.ema_updates,
            "ema_tau": round(self.ema_tau, 3),
            "filtered_tensors": filtered_tensors,
            "procrustes_aligned_pairs": procrustes_pairs,
            "mean_lambda": round(float(np.mean(mean_lams)), 5) if mean_lams else None,
            "teleport_jumps": self.teleport_count,
        }
