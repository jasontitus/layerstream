"""Native Apple Silicon MLX + MLX-LM streaming backend (`mlx` + `mlx_lm`).

Hardened for 24 GB - 128 GB Unified Memory & multi-round workflows:
- Single-layer decoder instantiation (zero N-layer full-skeleton graph bloat).
- Tensor-by-tensor `BF16` / pre-quantized `U32` / per-expert-projection streaming (`0` full-layer `float32` spike).
- Hardware-accelerated mixed-bit GSQ-RCO `{2, 3, 4, 6, 8}` across BOTH `nn.Linear` AND MoE `SwitchLinear` (`QuantizedSwitchLinear`).
- Per-block `mlx.nn.checkpoint` activation checkpointing during training.
- Full `sft`, `looped_sft` (Horizon-Conditioned `MLXWorkspaceEntry`, `lora_rank=0`, KL + Progressive Margin,
  `evaluate_multi_depth_nll` with `anchor_only` `state_gain`), and `dpo` parity.
- Exact `AdamW` optimizer state checkpointing (`--resume`), `warmstart_weights`, and fixed `mlx_adapter` `num_layers`.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import tempfile
import time
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import QWEN4_MODEL_TYPES, ModelSpec, RunConfig, resolve_model_spec, text_model_type, validate_optimizer_value
from ..cpu_accel import BoundaryCachePrefetcher
from ..data import TokenizedExample
from ..loss import (
    DpoScoringSpec,
    compute_dpo_pair_loss_and_weights,
    compute_fixed_share_token_weights,
    mlx_chunked_ce_loss,
    mlx_chunked_supervised_nll_sum,
    mlx_evaluate_row,
    mlx_weighted_ce_vjp,
    ordered_pairs,
)
from ..optimizations import StepRNGStreams, sample_loop_depth
from ..quant_cache import LayerPingPongBuffer, PackedBoundaryCache
from ..quants import TensorSensitivitySpec, classify_tensor_sensitivity, solve_rco_bit_allocation
from ..shards import SafetensorsShardStreamer, bf16_u16_to_f32, f32_to_bf16_u16
from .base import StreamingBackend, warmstart_metadata, warmstart_mlx_weights
from .mlx_device import on_mlx_cuda, to_device

_EXPERT_PROJ_RE = re.compile(r"^(.*mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def _validate_mlx_gradients(mx: Any, step: int, *groups: tuple[Any, Any]) -> float:
    """Force lazy clipping and check every group before the first optimizer update."""
    from mlx.utils import tree_flatten

    norms = [norm for _, norm in groups if norm is not None]
    if not norms:
        return 0.0
    finite = mx.all(mx.stack([
        mx.all(mx.isfinite(g))
        for grads, _ in groups if grads is not None
        for _, g in tree_flatten(grads)
    ]))
    mx.eval(*norms, finite)
    norm = math.hypot(*(float(n.item()) for n in norms))
    if not math.isfinite(norm) or not finite.item():
        raise ValueError(f"Non-finite MLX gradient or norm at step {step}")
    return norm


def _validate_mlx_optimizer(optimizer: Any, lr: float) -> None:
    decay = getattr(optimizer, "weight_decay", 0.0)
    validate_optimizer_value("optimizer weight_decay", decay)
    validate_optimizer_value("effective learning_rate * weight_decay", lr * decay)


def _u16_to_mlx_bf16(mx: Any, u16_arr: np.ndarray) -> Any:
    """Zero-`float32` conversion from raw IEEE BF16 `uint16` bit-patterns into `mx.bfloat16`.

    On MLX CUDA the result is copied to device memory (see `mlx_device`).
    """
    contig = np.ascontiguousarray(u16_arr, dtype=np.uint16)
    if hasattr(mx, "view"):
        return to_device(mx.view(mx.array(contig), mx.bfloat16))
    return to_device(mx.array(bf16_u16_to_f32(contig), dtype=mx.bfloat16))


def _mlx_bf16_to_u16(mx: Any, arr_mx: Any) -> np.ndarray:
    """Convert an `mx.bfloat16` / `mx.float32` tensor directly to compact `uint16` BF16 NumPy array."""
    bf = arr_mx.astype(mx.bfloat16)
    if hasattr(mx, "view"):
        u16_mx = mx.view(bf, mx.uint16)
        mx.eval(u16_mx)
        return np.array(u16_mx, dtype=np.uint16)
    f32 = arr_mx.astype(mx.float32)
    mx.eval(f32)
    return f32_to_bf16_u16(np.array(f32, dtype=np.float32))


# Replay the same adapter dropout in the score pass, branch VJP and block
# recomputation. Distinct draws of a repeated pair still have independent keys.
_dpo_draw: ContextVar[tuple[int, int] | None] = ContextVar("dpo_draw", default=None)


def _build_mlx_modules():
    import mlx.core as mx
    import mlx.nn as nn

    class MLXLoRALinear(nn.Module):
        """MLX LoRA layer wrapping `nn.Linear`, `nn.QuantizedLinear`, `SwitchLinear`, or `QuantizedSwitchLinear`."""

        def __init__(
            self,
            base: nn.Module,
            rank: int = 16,
            alpha: float = 32.0,
            dropout: float = 0.0,
            seed: int = 42,
        ):
            super().__init__()
            self.base = base
            self.base.freeze()
            self.is_switch = bool(getattr(base, "routed", False)) or (hasattr(base, "num_experts") and base.weight.ndim == 3)

            if hasattr(base, "input_dims") and hasattr(base, "output_dims"):
                in_dims = int(base.input_dims)
                out_dims = int(base.output_dims)
            elif isinstance(base, nn.QuantizedLinear):
                out_dims = int(base.weight.shape[0])
                in_dims = (int(base.weight.shape[1]) * 32) // int(base.bits)
            else:
                out_dims, in_dims = int(base.weight.shape[-2]), int(base.weight.shape[-1])

            self.in_dims = in_dims
            self.out_dims = out_dims
            self.rank = max(1, int(rank))
            self.alpha = float(alpha)
            self.scale = (self.alpha / float(self.rank)) if rank > 0 else 0.0
            self.dropout = nn.Dropout(float(dropout)) if dropout > 0.0 else None
            self.dropout_keep = 1.0 - float(dropout)
            self.dropout_seed = int(seed)
            self.adapter_enabled = True

            rng = np.random.default_rng(int(seed))
            bound = 1.0 / math.sqrt(in_dims)
            a_np = rng.uniform(-bound, bound, size=(in_dims, self.rank)).astype(np.float32)
            self.lora_a = mx.array(a_np)
            self.lora_b = mx.zeros((self.rank, out_dims), dtype=mx.float32)

        def __call__(self, x: mx.array, *args: Any, **kwargs: Any) -> mx.array:
            y = self.base(x, *args, **kwargs)
            if not self.adapter_enabled or self.scale == 0.0:
                return y
            x_in = x.astype(mx.float32)
            if self.dropout is not None and self.training:
                draw = _dpo_draw.get()
                if draw is None:
                    x_in = self.dropout(x_in)
                else:
                    key = mx.random.key(hash((self.dropout_seed, *draw)) & 0x7FFFFFFFFFFFFFFF)
                    keep = mx.random.bernoulli(self.dropout_keep, x_in.shape, key=key)
                    x_in = mx.where(keep, x_in / self.dropout_keep, 0.0)
            z = x_in @ self.lora_a
            project = getattr(self, "tile_projection", None)
            delta = (project(z, self.lora_b) if project else z @ self.lora_b) * self.scale
            return y + delta.astype(y.dtype)

    class _MLXGateGroup(nn.Module):
        def __init__(self, max_passes: int):
            super().__init__()
            self.gs = mx.zeros((1, 1, 1), dtype=mx.float32)
            self.gm = mx.zeros((1, 1, 1), dtype=mx.float32)
            self.gs_pass = mx.zeros((max_passes, 1, 1), dtype=mx.float32)
            self.gm_pass = mx.zeros((max_passes, 1, 1), dtype=mx.float32)
            self.gs_rem = mx.zeros((max_passes, 1, 1), dtype=mx.float32)
            self.gm_rem = mx.zeros((max_passes, 1, 1), dtype=mx.float32)

    class _MLXMixerGroup(nn.Module):
        def __init__(self, hidden_size: int, entry_rank: int, seed: int = 42):
            super().__init__()
            self.norm_anchor = nn.RMSNorm(hidden_size)
            self.norm_state = nn.RMSNorm(hidden_size)
            self.down_proj = nn.Linear(hidden_size * 2, entry_rank, bias=False)
            self.up_proj = nn.Linear(entry_rank, hidden_size, bias=False)
            rng = np.random.default_rng(int(seed))
            bound = 1.0 / math.sqrt(hidden_size * 2)
            self.down_proj.weight = mx.array(
                rng.uniform(-bound, bound, size=(entry_rank, hidden_size * 2)).astype(np.float32)
            )
            # The zero gate preserves identity. Zeroing both factors would
            # block gradients into the gate and mixer for the entire fit.
            self.up_proj.weight = mx.array(
                rng.normal(0.0, 1.0 / math.sqrt(entry_rank), size=(hidden_size, entry_rank)).astype(np.float32)
            )

    class MLXWorkspaceEntry(nn.Module):
        """Horizon-conditioned `(pass_idx, rem_idx)` WorkspaceEntry for Apple Silicon MLX `looped_sft`."""

        def __init__(
            self,
            hidden_size: int,
            entry_rank: int = 64,
            max_passes: int = 4,
            delta_rms_match: bool = True,
            seed: int = 42,
        ):
            super().__init__()
            self.hidden_size = hidden_size
            self.max_passes = max_passes
            self.delta_rms_match = delta_rms_match
            self.gates = _MLXGateGroup(max_passes)
            self.mixer = _MLXMixerGroup(hidden_size, entry_rank, seed=seed)

        def __call__(
            self,
            anchor: mx.array,
            state: mx.array,
            *,
            pass_idx: int,
            total_passes: int,
            anchor_only: bool = False,
            carry_mask: mx.array | None = None,
        ) -> mx.array:
            if anchor_only:
                state = anchor
            p_slot = min(max(0, pass_idx), self.max_passes - 1)
            rem_slot = min(max(0, total_passes - 1 - pass_idx), self.max_passes - 1)

            a = anchor.astype(mx.float32)
            s = state.astype(mx.float32)
            a_rms = mx.sqrt(mx.mean(a * a, axis=-1, keepdims=True) + 1e-6)
            s_rms = mx.sqrt(mx.mean(s * s, axis=-1, keepdims=True) + 1e-6)
            s_matched = s * (a_rms / s_rms)

            na = self.mixer.norm_anchor(a)
            ns = self.mixer.norm_state(s_matched)
            cat = mx.concatenate([na, ns], axis=-1)
            delta = self.mixer.up_proj(nn.silu(self.mixer.down_proj(cat)))
            if self.delta_rms_match:
                d_rms = mx.sqrt(mx.mean(delta * delta, axis=-1, keepdims=True) + 1e-6)
                delta = delta * (a_rms / mx.maximum(d_rms, 1e-4))

            g = self.gates
            gs_eff = mx.tanh(g.gs + g.gs_pass[p_slot : p_slot + 1] + g.gs_rem[rem_slot : rem_slot + 1])
            gm_eff = mx.tanh(g.gm + g.gm_pass[p_slot : p_slot + 1] + g.gm_rem[rem_slot : rem_slot + 1])
            if carry_mask is not None:
                cm = carry_mask.reshape(1, -1, 1).astype(mx.float32)
                gs_eff = gs_eff * (1.0 - cm) + cm

            out = a + gs_eff * (s_matched - a) + gm_eff * delta
            return out.astype(anchor.dtype)

    return MLXLoRALinear, MLXWorkspaceEntry


def _inference_mode(fn):
    """Disable adapter dropout while scoring, including nested and failed evaluations."""
    @wraps(fn)
    def run(self, *args, **kwargs):
        if self.container is None:
            return fn(self, *args, **kwargs)
        was_training = self.container.training
        self.container.eval()
        try:
            return fn(self, *args, **kwargs)
        finally:
            self.container.train(was_training)
    return run


def _recorded_lora_updates(journal: Path, step: int) -> int:
    """Count the committed prefix, not the freeze schedule requested on resume."""
    seen = updates = 0
    with journal.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] != "train_step":
                continue
            seen += 1
            if type(event["step"]) is not int or event["step"] != seen:
                raise ValueError("Incomplete LoRA optimizer history")
            eligible = event.get("eligible_update")
            # Historical writers recorded the effective LoRA rate, not the flag.
            # Base LR alone cannot distinguish a frozen group from an active one.
            if "lora_lr" in event:
                validate_optimizer_value("recorded lora_lr", event["lora_lr"])
                active = event["lora_lr"] > 0
                if "eligible_update" in event and eligible is not active:
                    raise ValueError("Inconsistent LoRA optimizer eligibility")
                eligible = active
            if type(eligible) is not bool:
                raise ValueError("Missing LoRA optimizer eligibility")
            updates += eligible
            if seen == step:
                return updates
    raise ValueError("Incomplete LoRA optimizer history")


class _MLXScoringBackend(StreamingBackend):
    """Shared, frozen-head scoring for ordinary and wide-stream MLX suffixes."""

    def checkpoint_tensors(self):
        from mlx.utils import tree_flatten

        return dict(tree_flatten(self.container.trainable_parameters()))

    def _checkpoint_optimizers(self):
        return {name: (opt, root) for name, opt, root in (
            ("lora", self.lora_optimizer, "blocks_group."),
            ("gate", self.gate_optimizer, "workspace_entry.gates."),
            ("mixer", self.mixer_optimizer, "workspace_entry.mixer."),
        ) if opt is not None}

    def _optimizer_layout(self):
        return list(self._checkpoint_optimizers())

    def _save_optimizer(self, directory: Path) -> None:
        from mlx.utils import tree_flatten

        flat = {f"{name}.{key}": value for name, (opt, _) in self._checkpoint_optimizers().items()
                for key, value in tree_flatten(opt.state)}
        if flat:
            self.mx.save_safetensors(str(directory / "optimizer.safetensors"), flat)

    def _read_optimizer(self, path: Path, state: dict[str, Any]):
        from mlx.utils import tree_unflatten

        step = state.get("step")
        mx = self.mx
        params = self.checkpoint_tensors()
        result = {}
        try:
            flat = mx.load(str(path.resolve()))
            checks = []
            for name, (opt, root) in self._checkpoint_optimizers().items():
                # Frozen or unused groups still have a step and learning rate,
                # but AdamW allocates moments lazily on the first update.
                items = {}
                for key in ("step", "learning_rate"):
                    value = flat.pop(f"{name}.{key}")
                    if value.shape != () or value.dtype != opt.state[key].dtype:
                        raise ValueError(f"Invalid {name}.{key}")
                    items[key] = value
                validate_optimizer_value("optimizer lr", items["learning_rate"].item())
                count = items["step"].item()
                if count < 0 or (step is not None and count > step):
                    raise ValueError(f"Invalid {name}.step")
                # A workspace optimizer steps on every batch, even at zero LR.
                # Only LoRA skips frozen steps. Empty groups never allocate slots.
                if step and (count or any(key.startswith(root) for key in params)):
                    expected = step
                    if name == "lora" and (count < step or "checkpoint_components" not in state):
                        checkpoints = path.parent.parent
                        journal = checkpoints.parent / "events.jsonl"
                        if checkpoints.name == "checkpoints" and journal.is_file():
                            expected = _recorded_lora_updates(journal, step)
                    if count != expected:
                        raise ValueError(f"Invalid {name}.step: expected {expected} updates, got {count}")
                if count:
                    for key, param in params.items():
                        if not key.startswith(root):
                            continue
                        for moment in ("m", "v"):
                            subkey = f"{key[len(root):]}.{moment}"
                            value = flat.pop(f"{name}.{subkey}")
                            if value.shape != param.shape or value.dtype != param.dtype:
                                raise ValueError(f"Incompatible {name}.{subkey}")
                            checks.append(mx.all(mx.isfinite(value)))
                            if moment == "v":
                                checks.append(mx.all(value >= 0))
                            items[subkey] = value
                    if len(items) == 2:
                        raise ValueError(f"No parameters for updated group {name}")
                result[name] = tree_unflatten(list(items.items()))
            if flat or (checks and not mx.all(mx.stack(checks)).item()):
                raise ValueError("Unexpected or invalid AdamW moments")
        except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid checkpoint optimizer: {path}: {exc}") from exc
        return result

    def load_checkpoint(self, ckpt_dir: Path) -> dict[str, Any]:
        from mlx.utils import tree_unflatten

        path, state, optimizer, geometry = self._read_checkpoint(ckpt_dir)
        weights = self.mx.load(str(path.resolve()))
        self.container.update(tree_unflatten(list(weights.items())))
        for name, (opt, _) in self._checkpoint_optimizers().items():
            opt.state = optimizer[name]
        self.mx.eval(self.container.parameters())
        if geometry is not None:
            self._geometry = geometry
        return state

    def scoring_fingerprint(self, cfg):
        from ..models import stq

        device = self.mx.default_device()
        runtime = "cpu" if device.type == self.mx.DeviceType.cpu else (
            "metal" if self.mx.metal.is_available() else "cuda"
        )
        decoder = None
        fused = False
        precision = hashlib.sha256()
        for path, mod in self.container.named_modules():
            if path.startswith("workspace_entry"):
                continue
            weight = getattr(mod, "weight", None)
            if weight is None and not hasattr(mod, "trellis"):
                continue
            resident = getattr(mod, "_resident", None)
            if isinstance(mod, stq.STQLinear):
                if decoder is None:
                    decoder = stq.decode_backend()
                if not mod.routed and (resident is None or resident[0] is not mod.trellis):
                    fused = decoder == "metal" and stq._stq_fused_enabled()
            entry = (path.removesuffix(".base"), type(mod).__name__, str(getattr(weight, "dtype", None)),
                     getattr(mod, "bits", None), getattr(mod, "group_size", None),
                     getattr(mod, "mode", None), resident is not None)
            precision.update(json.dumps(entry).encode())
        return dict(backend=self.name, device=str(device), runtime=runtime,
                    stq_decode=decoder, stq_fused=fused, compute_dtype=str(self.mx.bfloat16),
                    precision_sha256=precision.hexdigest(), native_quant=self.spec.native_quant,
                    train_full_suffix=cfg.train_full_suffix)


    @_inference_mode
    def evaluate_nll(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        chunk_tokens: int = 256,
        adapter_enabled: bool = True,
        track_questions: bool = False,
        loop_depth: int | None = None,
        return_per_example: bool = False,
        scoring_spec: DpoScoringSpec | None = None,
    ) -> dict[str, Any]:
        passes = max(1, int(loop_depth or 1)) if adapter_enabled else 1
        total_nll = 0.0
        total_sup = 0
        rows = []
        use_pf = os.environ.get("LAYERSTREAM_PREFETCH_CACHE", "0").strip().lower() in ("1", "true", "yes", "on")
        pf = BoundaryCachePrefetcher(cache, [ex.cache_key for ex in examples]) if use_pf else None
        self._set_adapters_enabled(adapter_enabled)
        try:
            for ex in examples:
                inputs = self._get_cached_mx(cache, ex.cache_key, prefetcher=pf)
                detailed = return_per_example or (track_questions and len(rows) < 32)
                row = mlx_evaluate_row(
                    self._forward_container(inputs, loop_passes=passes), ex, self.container.head,
                    chunk_tokens=chunk_tokens, scoring_spec=scoring_spec, score_only=not detailed,
                )
                total_nll += row["nll_sum"]
                total_sup += row["supervised_tokens"]
                if detailed:
                    rows.append(row)
        finally:
            self._set_adapters_enabled(True)
            if pf is not None:
                pf.close()

        mean_nll = total_nll / max(1, total_sup)
        return {
            **({"questions": rows[:32] if len(rows) > 32 else rows} if track_questions else {}),
            **({"row_nlls": rows} if return_per_example else {}),
            "nll": round(mean_nll, 6),
            "perplexity": round(math.exp(min(20.0, mean_nll)), 4),
            "supervised_tokens": total_sup,
            "adapter_enabled": adapter_enabled,
            "loop_depth": passes,
        }

    def _dpo_readout_vjp(self, weighted_loss: Callable[[Any], Any]) -> Callable[[Any], tuple[Any, Any]]:
        return self.mx.value_and_grad(lambda h: weighted_loss(self.container.norm(h)))

    def _dpo_batch(
        self,
        batch: list[TokenizedExample],
        cache: PackedBoundaryCache,
        config: RunConfig,
        step: int,
        *,
        blockwise: Callable | None = None,
    ) -> tuple[dict[str, Any], int, float, int]:
        """Score without a tape, then differentiate one scalar-weighted branch at a time.

        The frozen head's CE tiles are always bounded, independently of suffix
        checkpointing. Materialize each sum before building the next graph.
        """
        import mlx.nn as nn
        from mlx.utils import tree_map

        mx = self.mx
        spec = DpoScoringSpec.from_config(config)
        pairs = ordered_pairs(batch)
        chunk = config.ce_chunk_tokens
        head = self.container.head
        use_pf = os.environ.get("LAYERSTREAM_PREFETCH_CACHE", "0").strip().lower() in ("1", "true", "yes", "on")
        pf = BoundaryCachePrefetcher(cache, [ex.cache_key for ex in batch]) if use_pf else None
        acc_grads = None
        total_loss = 0.0
        total_tokens = 0

        def score(inputs, ex, draw):
            _dpo_draw.set((step, draw))
            hidden = mx.stop_gradient(self._forward_container(inputs))
            mx.eval(hidden)
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            return hidden, mlx_evaluate_row(hidden, ex, head, chunk_tokens=chunk, scoring_spec=spec, score_only=True)

        def branch_grad(inputs, hidden, ex, draw, score_ce, anchor_ce):
            _dpo_draw.set((step, draw))
            ce, cotangent = mlx_weighted_ce_vjp(
                hidden, ex, head, spec, score_ce, anchor_ce, chunk_tokens=chunk
            )

            def weighted_loss(readout):
                # Feed the materialized cotangent into the replayed suffix, without
                # tracing any head tiles or retaining a second copy of the logits.
                linear = mx.sum(readout.astype(mx.float32) * cotangent)
                return linear - mx.stop_gradient(linear) + ce

            if blockwise is not None:
                # Routed STQ / eager Mistral5 decoders need concrete layer-by-layer replay.
                top_vjp = self._dpo_readout_vjp(weighted_loss)
                value, grads = blockwise(inputs, top_vjp)
            else:
                def loss_fn():
                    return weighted_loss(self._forward_container(inputs, use_ckpt=config.grad_checkpoint))

                value, grads = nn.value_and_grad(self.container, loss_fn)()
            mx.eval(value, grads)
            if not math.isfinite(float(value.item())):
                raise ValueError("Non-finite MLX DPO weighted CE")
            return grads

        token = _dpo_draw.set(None)
        try:
            for i, (ec, er) in enumerate(pairs):
                rc, rr = self.reference_scores([ec, er], cache, chunk_tokens=chunk)
                hc = self._get_cached_mx(cache, ec.cache_key, prefetcher=pf)
                hr = self._get_cached_mx(cache, er.cache_key, prefetcher=pf)
                out_c, c = score(hc, ec, 2 * i)
                out_r, r = score(hr, er, 2 * i + 1)
                pair = compute_dpo_pair_loss_and_weights(
                    spec, c["dpo_score"], r["dpo_score"], rc, rr, c["dpo_anchor_nll"],
                )
                total_loss += pair.loss / len(pairs)
                total_tokens += c["supervised_tokens"] + r["supervised_tokens"]
                for args in (
                    (hc, out_c, ec, 2 * i, pair.chosen_ce, pair.anchor_ce),
                    (hr, out_r, er, 2 * i + 1, pair.rejected_ce, 0.0),
                ):
                    grads = branch_grad(*args)
                    acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
                    mx.eval(acc_grads)
                    del grads
                    if hasattr(mx, "clear_cache"):
                        mx.clear_cache()
                del hc, hr, out_c, out_r, args
        finally:
            _dpo_draw.reset(token)
            if pf is not None:
                pf.close()
        return acc_grads, len(pairs), total_loss, total_tokens


class MLXStreamingBackend(_MLXScoringBackend):
    """Apple Silicon Unified Memory layer-streaming trainer powered by MLX & MLX-LM."""

    name = "mlx"

    def __init__(
        self,
        model_path_or_id: str,
        *,
        evict_page_cache: bool = True,
        local_cache_dir: str | None = None,
        target_memory_gb: float | None = None,
        reserve_memory_gb: float | None = None,
    ):
        import mlx.core as mx
        import psutil

        self.mx = mx
        self.host_ram_gb = psutil.virtual_memory().total / (1024**3)
        self.target_memory_gb = float(target_memory_gb) if target_memory_gb is not None else None
        self.effective_budget_gb = (
            min(self.host_ram_gb, self.target_memory_gb)
            if self.target_memory_gb is not None
            else self.host_ram_gb
        )
        reserve_gb = (
            float(reserve_memory_gb)
            if reserve_memory_gb is not None
            else round(min(24.0, max(4.0, self.effective_budget_gb * 0.16)), 2)
        )
        self.usable_limit_gb = max(2.0, self.effective_budget_gb - reserve_gb)
        self.memory_limit_bytes: int | None = (
            int(self.usable_limit_gb * (1024**3)) if self.target_memory_gb is not None else None
        )

        if self.memory_limit_bytes is not None and hasattr(mx, "set_memory_limit"):
            mx.set_memory_limit(self.memory_limit_bytes)

        if self.effective_budget_gb <= 28.0:
            cache_cap = 256 * 1024 * 1024
        elif self.effective_budget_gb <= 36.0:
            cache_cap = 512 * 1024 * 1024
        else:
            cache_cap = 2 * 1024 * 1024 * 1024
        try:
            mx.set_cache_limit(cache_cap)
        except Exception:
            pass
        if hasattr(mx, "reset_peak_memory"):
            try:
                mx.reset_peak_memory()
            except Exception:
                pass

        self.streamer = SafetensorsShardStreamer(
            model_path_or_id,
            local_cache_dir=local_cache_dir,
            evict_page_cache=evict_page_cache,
        )
        self.spec: ModelSpec = resolve_model_spec(str(self.streamer.model_dir))
        self._mlx_cfg = self._normalize_mlx_config(self.streamer.config)
        self.inkling = None
        if self.spec.model_type.startswith("inkling2"):
            from ..models.inkling import Inkling

            self.inkling = Inkling(self.streamer)
            self.model_args = self.inkling.cfg
        else:
            self.model_cls, self.args_cls = self._resolve_mlx_classes()
            self.model_args = self.args_cls.from_dict(self._mlx_cfg)
        self._prequant_mlx, self._prequant_cfg = self.streamer.is_mlx_prequantized()

        # Discover single DecoderLayer class once using a 1-layer tiny-vocab probe (`~0 MB` vs 40-layer skeleton!)
        self._decoder_layer_args: Any = self.model_args
        self._has_hc_mixer: bool = False
        self._hc_count: int = 1
        self._hc_lowrank: int = 0
        self._layer_kw_qwen4: bool = False
        if not self.inkling:
            self._sanitize_helper, self._decoder_layer_cls, self._layer_takes_idx = self._init_single_layer_factory()

        self.boundary_layer: int = 0
        self.suffix_layers: dict[int, Any] = {}
        self.norm_mod: Any = None
        self.lm_head_mod: Any = None
        self.tie_word_embeddings: bool = bool(
            self._mlx_cfg.get("tie_word_embeddings", getattr(self.model_args, "tie_word_embeddings", False))
        )
        self.lora_paths: list[tuple[int, str]] = []
        self.container: Any = None
        self.workspace_entry: Any = None
        self.loop_core_range: tuple[int, int] | None = None
        self.lora_optimizer: Any = None
        self.gate_optimizer: Any = None
        self.mixer_optimizer: Any = None
        self.rco_bit_map: dict[str, int] = {}
        self.prefix_stq_gb = 0.0
        self._rng_streams = StepRNGStreams(42)
        self._geometry: Any = None
        self._sft_kl_store: Any = None
        from ..sft_kl_anchor import detect_hf_think_end_id

        self.think_end_id: int | None = detect_hf_think_end_id(self.streamer.model_dir)

    def bind_sft_kl_store(self, store: Any) -> None:
        self._sft_kl_store = store

    def _compute_sft_sup_and_token_weights(
        self,
        ex: TokenizedExample,
        config: RunConfig,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from ..sft_kl_anchor import supervised_shift_positions_and_targets

        span_shares = getattr(config, "span_shares", None)
        span_mask = getattr(ex, "span_mask", None)
        if span_shares is None and span_mask is None:
            sup_idx, y_sup = supervised_shift_positions_and_targets(ex.labels)
            n_sup = int(len(sup_idx))
            w = np.full((n_sup,), 1.0 / float(n_sup), dtype=np.float32) if n_sup > 0 else np.empty((0,), dtype=np.float32)
            return sup_idx, y_sup, w
        if span_shares is not None and self.think_end_id is None and span_mask is None:
            raise ValueError(
                f"--span-shares={span_shares!r} requires a single-token '</think>' or '[/THINK]' delimiter in "
                f"{self.streamer.model_dir} (or pre-tagged ex.span_mask)"
            )
        sup_idx, y_sup, tok_w, _used = compute_fixed_share_token_weights(
            ex.labels,
            think_end_id=int(self.think_end_id if self.think_end_id is not None else -999999),
            span_shares=span_shares,
            span_mask_np=span_mask,
        )
        return sup_idx, y_sup, tok_w

    @staticmethod
    def _normalize_mlx_config(raw_cfg: dict[str, Any]) -> dict[str, Any]:
        """Bridge HuggingFace `transformers>=5.0` nested config schemas to `mlx_lm` `ModelArgs.from_dict`."""
        cfg = dict(raw_cfg)
        if isinstance(cfg.get("text_config"), dict):
            cfg.update(cfg["text_config"])
        cfg["model_type"] = text_model_type(raw_cfg)
        rope_p = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
        if "rope_theta" not in cfg or cfg["rope_theta"] is None:
            cfg["rope_theta"] = float(rope_p.get("rope_theta", 10000.0)) if isinstance(rope_p, dict) else 10000.0
        if ("head_dim" not in cfg or cfg["head_dim"] is None) and "hidden_size" in cfg and "num_attention_heads" in cfg:
            cfg["head_dim"] = int(cfg["hidden_size"]) // max(1, int(cfg["num_attention_heads"]))
        if "num_experts" not in cfg or cfg["num_experts"] is None:
            for alt in ("n_routed_experts", "num_local_experts"):
                if cfg.get(alt) is not None:
                    cfg["num_experts"] = int(cfg[alt])
                    break
        return cfg

    def _resolve_mlx_classes(self) -> tuple[Any, Any]:
        if self._mlx_cfg["model_type"] in QWEN4_MODEL_TYPES:
            from ..models.qwen4_moe_mlx import Model as Qwen4Model
            from ..models.qwen4_moe_mlx import ModelArgs as Qwen4ModelArgs

            return Qwen4Model, Qwen4ModelArgs

        from mlx_lm.utils import _get_classes

        return _get_classes(config=self._mlx_cfg)

    def _init_single_layer_factory(self) -> tuple[Any, Any, bool]:
        probe_cfg = copy.deepcopy(self._mlx_cfg)
        probe_cfg["num_hidden_layers"] = 1
        probe_cfg["vocab_size"] = min(32, int(probe_cfg.get("vocab_size", 32)))
        if isinstance(probe_cfg.get("text_config"), dict):
            probe_cfg["text_config"] = dict(probe_cfg["text_config"])
            probe_cfg["text_config"]["num_hidden_layers"] = 1
            probe_cfg["text_config"]["vocab_size"] = min(32, int(probe_cfg["text_config"].get("vocab_size", 32)))
            probe_cfg["text_config"]["ple_layer_ids"] = []
        try:
            probe_args = self.args_cls.from_dict(probe_cfg)
            probe = self.model_cls(probe_args)
        except Exception:
            probe = self.model_cls(self.model_args)

        inner_probe = getattr(probe, "model", None) or getattr(
            getattr(probe, "language_model", None), "model", None
        )
        layer0 = inner_probe.layers[0]
        layer_cls = type(layer0)

        # Build true TextArgs / ModelArgs for full-vocab single-layer construction without allocating N layers
        if hasattr(probe, "language_model") and hasattr(probe.language_model, "args"):
            true_text_cls = type(probe.language_model.args)
            tc_full = dict(self._mlx_cfg.get("text_config") or self._mlx_cfg)
            self._decoder_layer_args = true_text_cls.from_dict(tc_full)
        else:
            self._decoder_layer_args = self.model_args

        self._has_hc_mixer = hasattr(inner_probe, "hyper_connection_mixer")
        self._hc_count = int(getattr(self._decoder_layer_args, "hc_count", 1) or 1)
        self._hc_lowrank = int(getattr(self._decoder_layer_args, "hc_lowrank", 0) or 0)

        call_params = inspect.signature(layer_cls.__call__).parameters
        self._layer_kw_qwen4 = ("input_ids" in call_params and "ssm_mask" in call_params)

        # Strip all weights off the sanitize helper so it holds 0 bytes
        inner_probe.layers = []
        inner_probe.embed_tokens = None
        if hasattr(inner_probe, "hyper_connection_mixer"):
            inner_probe.hyper_connection_mixer = None
        if hasattr(probe, "lm_head"):
            probe.lm_head = None
        if hasattr(probe, "language_model") and hasattr(probe.language_model, "lm_head"):
            probe.language_model.lm_head = None
        if hasattr(probe, "args"):
            probe.args = self.model_args
        if hasattr(probe, "language_model") and hasattr(probe.language_model, "args"):
            probe.language_model.args = self._decoder_layer_args

        sig_params = [p for p in inspect.signature(layer_cls.__init__).parameters.values() if p.name != "self"]
        takes_idx = len(sig_params) >= 2
        return probe, layer_cls, takes_idx

    def _build_single_decoder_layer(self, layer_idx: int) -> Any:
        if self._layer_takes_idx:
            return self._decoder_layer_cls(self._decoder_layer_args, layer_idx)
        return self._decoder_layer_cls(self._decoder_layer_args)

    def _build_embed_module(self) -> Any:
        import mlx.nn as nn

        return nn.Embedding(self.spec.vocab_size, self.spec.hidden_size)

    def _build_norm_module(self) -> Any:
        import mlx.nn as nn

        if self._has_hc_mixer:
            from ..models.qwen4_moe_mlx import GatedResidual

            return GatedResidual(self._decoder_layer_args, use_combine=False)

        eps = float(getattr(self._decoder_layer_args, "rms_norm_eps", self.streamer.config.get("rms_norm_eps", 1e-6)))
        return nn.RMSNorm(self.spec.hidden_size, eps=eps)

    def _apply_selective_prequant(self, mod: Any, raw_tensors: dict[str, tuple[Any, str]]) -> Any:
        """Selectively quantize ONLY submodules that carry `.scales` in `raw_tensors`, inferring exact `(bits, group_size)`."""
        import mlx.nn as nn
        from mlx.utils import tree_flatten

        mx = self.mx
        tensors = dict(raw_tensors)
        if self._has_hc_mixer and self._hc_lowrank > 0:
            from ..models.qwen4_moe_mlx import split_merged_qwen4_hc_arrays

            tensors = split_merged_qwen4_hc_arrays(tensors, self._hc_lowrank, self._hc_count)

        normalized: dict[str, tuple[Any, str]] = {}
        for k, (arr, dt) in tensors.items():
            nk = k
            if nk.endswith("ple.conv1d.weight"):
                nk = nk[: -len("ple.conv1d.weight")] + "ple.conv_weight"
                if arr.ndim == 3 and int(arr.shape[-1]) != 1:
                    arr = mx.moveaxis(arr, 2, 1)
            elif nk.endswith("linear_attn.conv1d.weight") and arr.ndim == 3 and int(arr.shape[-1]) != 1:
                arr = mx.moveaxis(arr, 2, 1)
            normalized[nk] = (arr, dt)

        if any(k.endswith(".trellis") for k in normalized):
            from ..models.stq import STQLinear

            for name in list(normalized):
                if not name.endswith(".trellis"):
                    continue
                path = name.removesuffix(".trellis")
                args = [normalized.pop(f"{path}.{k}")[0] for k in ("trellis", "suh", "svh")]
                packed = STQLinear(*args, self.streamer.config)
                old = self._get_nested_attr(mod, path)
                expected = (*packed.trellis.shape[:-3], packed.output_dims, packed.input_dims)
                if old.weight.shape != expected:
                    raise ValueError(f"{path} expected {old.weight.shape}, got {expected}")
                self._set_nested_attr(mod, path, packed)

        flat_params = dict(tree_flatten(mod.parameters()))
        default_mode = str(self._prequant_cfg.get("mode", "affine"))

        # Case 1: Top-level leaf module (`nn.Embedding` or `nn.Linear`)
        if "weight" in flat_params and "scales" in normalized and "weight" in normalized:
            w_arr = normalized["weight"][0]
            sc_arr = normalized["scales"][0]
            if w_arr.dtype == mx.uint32 and hasattr(mod, "to_quantized"):
                in_f = int(flat_params["weight"].shape[-1])
                bits = (int(w_arr.shape[-1]) * 32) // in_f
                gs = in_f // int(sc_arr.shape[-1])
                mod = mod.to_quantized(group_size=gs, bits=bits, mode=default_mode)
            mod.load_weights([(k, v) for k, (v, _) in normalized.items()], strict=False)
            return mod

        # Case 2: Composite module (`DecoderLayer`, `GatedResidual`, etc.)
        qmap: dict[str, dict[str, Any]] = {}
        for pth, orig_w in flat_params.items():
            if not pth.endswith(".weight") or getattr(orig_w, "ndim", 0) < 2:
                continue
            mod_path = pth[: -len(".weight")]
            w_key = f"{mod_path}.weight"
            s_key = f"{mod_path}.scales"
            if w_key in normalized and s_key in normalized:
                w_arr = normalized[w_key][0]
                sc_arr = normalized[s_key][0]
                if w_arr.dtype == mx.uint32:
                    in_f = int(orig_w.shape[-1])
                    bits = (int(w_arr.shape[-1]) * 32) // in_f
                    gs = in_f // int(sc_arr.shape[-1])
                    qmap[mod_path] = {"bits": bits, "group_size": gs, "mode": default_mode}

        if qmap:
            def _qpred(pth: str, submod: Any):
                if not hasattr(submod, "to_quantized"):
                    return False
                return qmap.get(pth, False)

            nn.quantize(
                mod,
                group_size=int(self._prequant_cfg.get("group_size", 64)),
                bits=int(self._prequant_cfg.get("bits", 4)),
                mode=default_mode,
                class_predicate=_qpred,
            )

        if self._layer_kw_qwen4:
            expected = dict(tree_flatten(mod.parameters()))
            missing = [key for key in expected if key not in normalized and
                       not key.endswith((".trellis", ".suh", ".svh",
                                         ".layer_multipliers", ".ngram_heads_offsets", ".ngram_heads_vocab_sizes"))]
            bad = [key for key, (value, _) in normalized.items()
                   if key not in expected or value.shape != expected[key].shape]
            if missing or bad:
                raise ValueError(f"Qwen4 weight mismatch: missing={missing}, unexpected or wrong shape={bad}")
        mod.load_weights([(k, v) for k, (v, _) in normalized.items()], strict=False)
        return mod

    def _call_decoder_layer(
        self,
        blk: Any,
        h: Any,
        mask: Any = None,
        *,
        input_ids: Any | None = None,
        cache: Any | None = None,
    ) -> Any:
        if self._layer_kw_qwen4:
            return blk(h, input_ids=input_ids, ssm_mask=None, cache=cache)
        return blk(h, mask, cache=cache)

    @staticmethod
    def _set_nested_attr(root: Any, rel_path: str, new_mod: Any) -> None:
        parts = rel_path.split(".")
        parent = root
        for p in parts[:-1]:
            parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
        last = parts[-1]
        if last.isdigit():
            parent[int(last)] = new_mod
        else:
            setattr(parent, last, new_mod)

    @staticmethod
    def _get_nested_attr(root: Any, rel_path: str) -> Any:
        cur = root
        for p in rel_path.split("."):
            cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
        return cur

    def _resolve_target_bits(self, layer_idx: int, rel_mod_path: str, rco_bits: dict[str, int] | None) -> int | None:
        if not rco_bits:
            return None
        direct_key = f"model.layers.{layer_idx}.{rel_mod_path}.weight"
        if direct_key in rco_bits:
            return rco_bits[direct_key]
        # Map MLX `mlp.switch_mlp.{proj}` or `mlp.experts.switch_mlp.{proj}` back to HF v4/v5 MoE keys!
        if "switch_mlp." in rel_mod_path:
            proj = rel_mod_path.split("switch_mlp.")[-1]
            for cand in (
                f"model.layers.{layer_idx}.mlp.experts.0.{proj}.weight",
                f"model.layers.{layer_idx}.mlp.experts.{proj}",
                f"model.layers.{layer_idx}.mlp.experts.gate_up_proj",
            ):
                if cand in rco_bits:
                    return rco_bits[cand]
            for k, b in rco_bits.items():
                if k.startswith(f"model.layers.{layer_idx}.") and ".experts." in k:
                    if k.endswith(f".{proj}.weight") or k.endswith(f".{proj}") or (proj in ("gate_proj", "up_proj") and k.endswith(".gate_up_proj")):
                        return b
        return None

    def _quantize_layer_modules(self, layer: Any, layer_idx: int, rco_bits: dict[str, int] | None) -> None:
        """Quantize BOTH `nn.Linear` AND MoE `SwitchLinear` (`to_quantized`) across `{2, 3, 4, 6, 8}` bits!"""
        import mlx.nn as nn

        if not rco_bits:
            return

        def _pred(rel_path: str, m: Any) -> dict[str, Any] | bool:
            if isinstance(m, nn.QuantizedLinear) or type(m).__name__ == "QuantizedSwitchLinear":
                return False
            if not (hasattr(m, "to_quantized") and hasattr(m, "weight")):
                return False
            b = self._resolve_target_bits(layer_idx, rel_path, rco_bits)
            if b in (2, 3, 4, 6, 8) and int(m.weight.shape[-1]) % 32 == 0:
                return {"group_size": 32, "bits": int(b)}
            return False

        nn.quantize(layer, class_predicate=_pred)

    def _strip_layer_prefix(self, tname: str, layer_idx: int) -> str:
        for pref in (
            f"model.layers.{layer_idx}.",
            f"model.language_model.layers.{layer_idx}.",
            f"language_model.model.layers.{layer_idx}.",
        ):
            if tname.startswith(pref):
                return tname[len(pref) :]
        return tname

    def _load_single_layer(self, layer_idx: int, rco_bits: dict[str, int] | None = None) -> Any:
        """Stream a single decoder block into Unified Memory WITHOUT full-layer `float32` expansion."""
        mx = self.mx
        layer = self._build_single_decoder_layer(layer_idx)
        prefix = f"model.layers.{layer_idx}."
        layer_keys = self.streamer.keys_for_layer(layer_idx)

        # Zero-GPU-RAM SSD-mmapped PLE n-gram table attachment (`0 MB` table residency instead of 11.5-32 GB!)
        if "ple" in layer and hasattr(layer.ple, "ple_embedding"):
            ng_emb = layer.ple.ple_embedding
            if hasattr(ng_emb, "ngram_embedding") and hasattr(ng_emb.ngram_embedding, "attach_model_dir"):
                for file in {self.streamer.weight_map[k] for k in layer_keys if ".ngram_embedding." in k}:
                    self.streamer.ensure_shard(file)
                attached = ng_emb.ngram_embedding.attach_model_dir(
                    self.streamer.model_dir,
                    self.streamer.weight_map,
                    layer_idx=layer_idx,
                    num_heads=ng_emb.ngram_heads,
                    cfg_dict=self.streamer.config,
                )
                if not attached:
                    raise ValueError(f"No supported n-gram table for layer {layer_idx}")
                if (self.spec.model_type in ("qwen4_moe", "qwen4_moe_text")
                        and self._mlx_cfg.get("split_ngram_parts") == 128):
                    from ..models.ngram_shards import ShardedNgrams

                    table = getattr(ng_emb.ngram_embedding, "_sidecar", None)
                    if not isinstance(table, ShardedNgrams) or table.scale is not None:
                        raise ValueError("Use layerstream qwen-bf16 to attach original Qwen4 BF16 n-grams")
                if attached:
                    layer_keys = [
                        k for k in layer_keys if ".ple.ple_embedding.ngram_embedding." not in k
                    ]

        # Fast-path 1: Native MLX pre-quantized checkpoint (`U32` + `.scales`) -> selective per-module quant + 0 dequant!
        if self._prequant_mlx:
            raw_rel: dict[str, tuple[Any, str]] = {}
            for tname, arr, dt in self.streamer.iter_tensors_raw(layer_keys):
                rel = self._strip_layer_prefix(tname, layer_idx)
                mx_val = _u16_to_mlx_bf16(mx, arr) if dt == "BF16" else to_device(mx.array(arr))
                raw_rel[rel] = (mx_val, dt)
            layer = self._apply_selective_prequant(layer, raw_rel)
            del raw_rel
            mx.eval(layer.parameters())
            self._check_memory_limit(f"load_layer_{layer_idx}")
            return layer

        # Fast-path 2: Separate per-expert MoE weights (`mlp.experts.{e}.{proj}.weight`) vs standard tensors
        # Stream ONE expert projection (`gate_proj`, then `up_proj`, then `down_proj`) at a time in 2-byte BF16
        # and quantize immediately -> cuts 384-expert MoE transient load RAM by >10x!
        expert_groups: dict[tuple[str, str], list[tuple[int, str]]] = {}
        regular_keys: list[str] = []
        for k in layer_keys:
            m = _EXPERT_PROJ_RE.match(k)
            if m:
                expert_groups.setdefault((m.group(1), m.group(3)), []).append((int(m.group(2)), k))
            else:
                regular_keys.append(k)

        # Load regular (non-routed-expert) & HF v5 fused 3D expert (`mlp.experts.gate_up_proj` / `down_proj`) tensors
        reg_mx: dict[str, Any] = {}
        if self._layer_kw_qwen4:
            # Hash constants are exact int64 values. A BF16 round-trip corrupts the row IDs.
            for key in regular_keys.copy():
                if key.endswith((".layer_multipliers", ".ngram_heads_offsets", ".ngram_heads_vocab_sizes")):
                    array, dtype = self.streamer.load_tensors_raw([key])[key]
                    if dtype not in ("I32", "I64"):
                        raise ValueError(f"Expected integer n-gram metadata for {key}")
                    reg_mx[key] = mx.array(array).astype(mx.int64)
                    regular_keys.remove(key)
        for tname, u16 in self.streamer.iter_tensors_bf16_u16(regular_keys):
            mx_t = _u16_to_mlx_bf16(mx, u16)
            if tname.endswith(".mlp.experts.gate_up_proj") and mx_t.ndim == 3:
                half = int(mx_t.shape[1]) // 2
                base_mlp = tname[: -len(".experts.gate_up_proj")]
                reg_mx[f"{base_mlp}.switch_mlp.gate_proj.weight"] = mx_t[:, :half, :]
                reg_mx[f"{base_mlp}.switch_mlp.up_proj.weight"] = mx_t[:, half:, :]
            elif tname.endswith(".mlp.experts.down_proj") and mx_t.ndim == 3:
                base_mlp = tname[: -len(".experts.down_proj")]
                reg_mx[f"{base_mlp}.switch_mlp.down_proj.weight"] = mx_t
            else:
                reg_mx[tname] = mx_t
        if self._layer_kw_qwen4:
            reg_mx = self._sanitize_helper.sanitize(reg_mx)
        elif hasattr(self._sanitize_helper, "sanitize") and not expert_groups:
            try:
                reg_mx = self._sanitize_helper.sanitize(reg_mx)
            except KeyError:
                pass
        rel_items = [(k[len(prefix) :], v) for k, v in reg_mx.items() if k.startswith(prefix)]
        if self._layer_kw_qwen4:
            from mlx.utils import tree_flatten

            names = dict(tree_flatten(layer.parameters()))
            supplied = dict(rel_items)
            for (pref, proj), indexed in expert_groups.items():
                if sorted(idx for idx, _ in indexed) != list(range(self.spec.num_experts)):
                    raise ValueError(f"Incomplete expert set for {pref}.{proj}")
                rel = self._strip_layer_prefix(pref, layer_idx)
                supplied[f"{rel}.switch_mlp.{proj}.weight"] = None
            missing = set(names) - set(supplied)
            bad = [k for k, v in supplied.items() if k not in names or
                   (v is not None and v.shape != names[k].shape)]
            if missing or bad:
                raise ValueError(f"Qwen4 layer {layer_idx} missing={missing}, invalid={bad}")
        if rel_items:
            layer.load_weights(rel_items, strict=False)
        del reg_mx, rel_items

        # Stream routed MoE expert projections one projection (`gate_proj` -> `up_proj` -> `down_proj`) at a time!
        for (mlp_pref, proj_name), indexed_keys in expert_groups.items():
            indexed_keys.sort(key=lambda pair: pair[0])
            stacked_bf16 = mx.stack(
                [_u16_to_mlx_bf16(mx, u16) for _, u16 in self.streamer.iter_tensors_bf16_u16([k for _, k in indexed_keys])]
            )
            rel_mlp = self._strip_layer_prefix(mlp_pref, layer_idx)
            cand_paths = (
                f"{rel_mlp}.switch_mlp.{proj_name}",
                f"{rel_mlp}.experts.switch_mlp.{proj_name}",
            )
            placed = False
            for cpath in cand_paths:
                try:
                    sw_mod = self._get_nested_attr(layer, cpath)
                except (AttributeError, KeyError, IndexError):
                    continue
                if self._layer_kw_qwen4 and sw_mod.weight.shape != stacked_bf16.shape:
                    raise ValueError(f"Bad expert dimensions for {cpath}: {stacked_bf16.shape}")
                sw_mod.weight = stacked_bf16
                b = self._resolve_target_bits(layer_idx, cpath, rco_bits)
                if b in (2, 3, 4, 6, 8) and hasattr(sw_mod, "to_quantized") and int(stacked_bf16.shape[-1]) % 32 == 0:
                    q_sw = sw_mod.to_quantized(group_size=32, bits=int(b))
                    mx.eval(q_sw.parameters())
                    self._set_nested_attr(layer, cpath, q_sw)
                else:
                    mx.eval(sw_mod.parameters())
                placed = True
                break
            if not placed:
                layer.load_weights([(f"{rel_mlp}.switch_mlp.{proj_name}.weight", stacked_bf16)], strict=False)
            del stacked_bf16
            mx.clear_cache()

        # Quantize remaining linear & SwitchLinear modules according to RCO bit map
        self._quantize_layer_modules(layer, layer_idx, rco_bits)
        mx.eval(layer.parameters())
        mx.clear_cache()
        self._check_memory_limit(f"load_layer_{layer_idx}")
        return layer

    def _load_embedding_only(self) -> Any:
        mx = self.mx
        emb_mod = self._build_embed_module()
        if self._prequant_mlx:
            raw_emb: dict[str, tuple[Any, str]] = {}
            for tname, arr, dt in self.streamer.iter_tensors_raw(self.streamer.keys_for_non_layer("embed")):
                rel = tname.split("embed_tokens.")[-1] if "embed_tokens." in tname else tname
                mx_val = _u16_to_mlx_bf16(mx, arr) if dt == "BF16" else to_device(mx.array(arr))
                raw_emb[rel] = (mx_val, dt)
            emb_mod = self._apply_selective_prequant(emb_mod, raw_emb)
        else:
            for tname, u16 in self.streamer.iter_tensors_bf16_u16(self.streamer.keys_for_non_layer("embed")):
                rel = tname.split("embed_tokens.")[-1] if "embed_tokens." in tname else "weight"
                emb_mod.load_weights([(rel, _u16_to_mlx_bf16(mx, u16))], strict=False)
        mx.eval(emb_mod.parameters())
        self._check_memory_limit("load_embed_tokens")
        return emb_mod

    def _load_norm_only(self) -> Any:
        mx = self.mx
        norm_mod = self._build_norm_module()
        norm_keys = self.streamer.keys_for_non_layer("norm")
        if self._has_hc_mixer:
            if self._prequant_mlx:
                raw_n: dict[str, tuple[Any, str]] = {}
                for tname, arr, dt in self.streamer.iter_tensors_raw(norm_keys):
                    rel = (
                        tname.split("hyper_connection_mixer.")[-1]
                        if "hyper_connection_mixer." in tname
                        else tname
                    )
                    mx_val = _u16_to_mlx_bf16(mx, arr) if dt == "BF16" else to_device(mx.array(arr))
                    if rel in raw_n:
                        raise ValueError(f"Duplicate output mixer tensor {rel}")
                    raw_n[rel] = (mx_val, dt)
                norm_mod = self._apply_selective_prequant(norm_mod, raw_n)
            else:
                bf_items = []
                for tname, u16 in self.streamer.iter_tensors_bf16_u16(norm_keys):
                    rel = (
                        tname.split("hyper_connection_mixer.")[-1]
                        if "hyper_connection_mixer." in tname
                        else tname
                    )
                    value = _u16_to_mlx_bf16(mx, u16)
                    if self._layer_kw_qwen4 and tname.startswith("model.language_model.") and rel == "hc_norm.weight":
                        value = (value.astype(mx.float32) + 1).astype(mx.bfloat16)
                    bf_items.append((rel, value))
                if bf_items:
                    norm_mod.load_weights(bf_items, strict=self._layer_kw_qwen4)
        else:
            for tname, u16 in self.streamer.iter_tensors_bf16_u16(norm_keys):
                if tname.endswith("norm.weight") or tname.endswith("ln_f.weight") or tname == "weight":
                    norm_mod.weight = _u16_to_mlx_bf16(mx, u16)
        norm_mod.freeze()
        return norm_mod

    def _cache_routed_layer(self, layer):
        """Decode each routed expert bank once for a group of prefix rows.

        The decoded arrays are owned by this layer only. Leave room for
        activations and the largest temporary decode buffer.
        """
        from ..models.stq import STQLinear

        used = 0
        budget = self.prefix_stq_gb * 2**30
        limit = (self.usable_limit_gb - 3) * 2**30
        for _, mod in layer.named_modules():
            if not isinstance(mod, STQLinear) or not mod.routed:
                continue
            size = mod.decoded_bytes
            if used + size <= budget and self.mx.get_active_memory() + 1.5 * size <= limit:
                mod.cache_frozen_matrix()
                used += size
        return used

    def precache_prefix(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        boundary_layer: int,
        *,
        purge_during_stream: bool = False,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        from mlx_lm.models.base import create_attention_mask

        mx = self.mx
        if hasattr(mx, "reset_peak_memory"):
            try:
                mx.reset_peak_memory()
            except Exception:
                pass
        if self.inkling:
            if boundary_layer != self.inkling.boundary or purge_during_stream:
                raise ValueError(f"Inkling 2 requires K={self.inkling.boundary} and retained weights")
            return self.inkling.precache(examples, cache, self, on_progress)
        uncached = {ex.cache_key: ex for ex in examples if not cache.has(ex.cache_key)}
        if not uncached:
            return {
                "newly_cached": 0,
                "reused": len(examples),
                "boundary_layer": boundary_layer,
                "purged_shards": [],
                "peak_memory_gb": self.peak_memory_gb(),
                "process_rss_gb": self.process_rss_gb(),
                "memory_limit_gb": self.memory_limit_gb(),
            }

        pp_cap = (256 << 20) if self.effective_budget_gb <= 36.0 else None
        work_buf = LayerPingPongBuffer(cache.dir / ".tmp_mlx_pingpong", in_memory_max_bytes=pp_cap)
        total_stages = boundary_layer + 1
        purged_during: list[str] = []

        try:
            # Stage 0: Stream embed_tokens ONLY in 2-byte BF16 -> write compact BF16 ping-pong -> free!
            emb_mod = self._load_embedding_only()
            for ckey, ex in uncached.items():
                ids = mx.array([ex.input_ids], dtype=mx.int32)
                h0 = emb_mod(ids)
                if self._has_hc_mixer and self._hc_count > 1:
                    h0 = mx.tile(h0, (1, 1, self._hc_count))
                work_buf.write_u16(ckey, _mlx_bf16_to_u16(mx, h0[0]))

            del emb_mod
            mx.clear_cache()
            self._check_memory_limit("precache_embed_tokens")
            if purge_during_stream:
                p_emb = self.streamer.purge_prefix_shards(boundary_layer, up_to_layer=-1)
                purged_during.extend(p_emb["purged_shards"])

            if on_progress:
                on_progress(
                    {
                        "phase": "precache",
                        "stage": "embed_tokens",
                        "completed_stages": 1,
                        "total_stages": total_stages,
                        "rows": len(uncached),
                        "active_memory_gb": self.active_memory_gb(),
                        "peak_memory_gb": self.peak_memory_gb(),
                        "process_rss_gb": self.process_rss_gb(),
                        "memory_limit_gb": self.memory_limit_gb(),
                    }
                )

            # Stages 1..K: Stream 1 frozen transformer block at a time (zero N-layer skeleton, zero float32 dict)!
            for lidx in range(boundary_layer):
                layer = self._load_single_layer(lidx)
                decoded = 0
                decode_sec = 0.0
                if self.prefix_stq_gb and self._layer_kw_qwen4 and len(uncached) >= 4:
                    started = time.perf_counter()
                    decoded = self._cache_routed_layer(layer)
                    decode_sec = time.perf_counter() - started
                for ckey, ex in uncached.items():
                    h_u16 = work_buf.read_u16(ckey)
                    h_mx = _u16_to_mlx_bf16(mx, h_u16[None, :, :])
                    mask = None if self._layer_kw_qwen4 else create_attention_mask(h_mx)
                    ids_mx = mx.array([ex.input_ids], dtype=mx.int32) if self._layer_kw_qwen4 else None
                    h_out = self._call_decoder_layer(layer, h_mx, mask, input_ids=ids_mx, cache=None)
                    work_buf.write_u16(ckey, _mlx_bf16_to_u16(mx, h_out[0]))

                del layer
                mx.clear_cache()
                self._check_memory_limit(f"precache_layer_{lidx}")
                if purge_during_stream:
                    p_l = self.streamer.purge_prefix_shards(boundary_layer, up_to_layer=lidx)
                    purged_during.extend(p_l["purged_shards"])

                if on_progress:
                    on_progress(
                        {
                            "phase": "precache",
                            "stage": f"layer_{lidx}",
                            "layer": lidx,
                            "completed_stages": lidx + 2,
                            "decoded_prefix_bytes": decoded,
                            "prefix_predecode_sec": round(decode_sec, 6),
                            "total_stages": total_stages,
                            "rows": len(uncached),
                            "active_memory_gb": self.active_memory_gb(),
                            "peak_memory_gb": self.peak_memory_gb(),
                            "process_rss_gb": self.process_rss_gb(),
                            "memory_limit_gb": self.memory_limit_gb(),
                        }
                    )

            for ckey in uncached:
                cache.put(ckey, work_buf.read(ckey), flush=False)
            cache.flush_index()
        finally:
            work_buf.cleanup()
            gc.collect()

        return {
            "newly_cached": len(uncached),
            "reused": len(examples) - len(uncached),
            "boundary_layer": boundary_layer,
            "purged_shards": purged_during,
            "peak_memory_gb": self.peak_memory_gb(),
            "process_rss_gb": self.process_rss_gb(),
            "memory_limit_gb": self.memory_limit_gb(),
        }

    def setup_suffix(self, boundary_layer: int, config: RunConfig) -> dict[str, Any]:
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten

        from ..native_head import is_ane_head_enabled

        old_ane_pool = getattr(self, "_ane_head_pool", None)
        if old_ane_pool is not None:
            old_ane_pool.close()
            self._ane_head_pool = None
            self._ane_offloaded_head = None
            self._ane_verified_jobs = 0

        if (config.native_workspace or is_ane_head_enabled(config)) and self.inkling:
            raise ValueError("Native output-head jobs do not implement Inkling's logit softcap")
        if config.objective == "looped_sft" and self.inkling:
            raise ValueError("Inkling has its own fixed recurrence. Use SFT for its LoRA adapters.")
        if config.objective == "looped_sft" and config.loop_core_span:
            start, end = map(int, config.loop_core_span.split("-"))
            if not boundary_layer <= start <= end < self.spec.num_layers:
                raise ValueError("The complete loop core must be inside the uncached suffix")
        mx = self.mx
        if hasattr(mx, "reset_peak_memory"):
            try:
                mx.reset_peak_memory()
            except Exception:
                pass
        self.boundary_layer = int(boundary_layer)
        self._rng_streams = StepRNGStreams(config.seed)
        n_layers = self.spec.num_layers
        suffix_ids = list(range(boundary_layer, n_layers))

        self.rco_bit_map = {}
        if not self._prequant_mlx and not self._layer_kw_qwen4 and config.quant_mode in ("gsq_rco", "nf4", "mxfp4", "fp8", "int8"):
            if config.quant_mode == "gsq_rco":
                target_bpw = config.rco_target_bpw
                max_b = 8
            elif config.quant_mode in ("fp8", "int8"):
                target_bpw = 8.0
                max_b = 8
            else:
                target_bpw = 4.25
                max_b = 4
            specs: list[TensorSensitivitySpec] = []
            for lidx in suffix_ids:
                for k in self.streamer.keys_for_layer(lidx):
                    if not (k.endswith(".weight") or k.endswith(".gate_up_proj") or k.endswith(".down_proj")):
                        continue
                    sens, min_b = classify_tensor_sensitivity(k)
                    if config.quant_mode != "gsq_rco":
                        min_b = max_b
                    shard_p = self.streamer.ensure_shard(self.streamer.weight_map[k])
                    hdr, _ = self.streamer._get_header(shard_p)
                    specs.append(
                        TensorSensitivitySpec(
                            name=k,
                            num_params=int(np.prod(hdr[k]["shape"])),
                            sensitivity=sens,
                            min_bits=min_b,
                            max_bits=max_b,
                        )
                    )
            if specs:
                self.rco_bit_map = solve_rco_bit_allocation(specs, target_bpw=target_bpw).per_tensor_bits

        self.suffix_layers.clear()
        for lidx in suffix_ids:
            layer = (self.inkling.layer(lidx) if self.inkling else
                     self._load_single_layer(lidx, rco_bits=self.rco_bit_map or None))
            layer.freeze()
            self.suffix_layers[lidx] = layer

        # Load norm / hyper_connection_mixer + lm_head ONLY without instantiating a full-model skeleton!
        self.norm_mod = None if self.inkling else self._load_norm_only()

        head_keys = self.streamer.keys_for_non_layer("head")
        source_keys = head_keys if head_keys else self.streamer.keys_for_non_layer("embed")
        self.lm_head_mod = None
        if self.inkling:
            self.norm_mod, self.lm_head_mod = self.inkling.readout()
        elif any(key.endswith(".trellis") for key in source_keys):
            from ..models.stq import STQLinear

            head = {k.rsplit(".", 1)[1]: mx.array(a)
                    for k, a, _ in self.streamer.iter_tensors_raw(source_keys)}
            self.lm_head_mod = STQLinear(**head, config=self.streamer.config)
            if (self.lm_head_mod.input_dims, self.lm_head_mod.output_dims) != (
                    self.spec.hidden_size, self.spec.vocab_size):
                raise ValueError("STQ output head dimensions disagree with model config")
        elif self._prequant_mlx:
            raw_h = dict(
                (k, (arr, dt)) for k, arr, dt in self.streamer.iter_tensors_raw(source_keys)
            )
            w_key = next(k for k in raw_h if k.endswith(".weight"))
            s_key = w_key[: -len(".weight")] + ".scales"
            b_key = w_key[: -len(".weight")] + ".biases"
            if s_key in raw_h:
                w_arr = mx.array(raw_h[w_key][0])
                s_arr = _u16_to_mlx_bf16(mx, raw_h[s_key][0]) if raw_h[s_key][1] == "BF16" else mx.array(raw_h[s_key][0])
                head_bits = (int(w_arr.shape[-1]) * 32) // self.spec.hidden_size
                head_gs = self.spec.hidden_size // int(s_arr.shape[-1])
                q_head = nn.QuantizedLinear(
                    self.spec.hidden_size,
                    int(w_arr.shape[0]),
                    bias=False,
                    group_size=head_gs,
                    bits=head_bits,
                    mode=self._prequant_cfg.get("mode", "affine"),
                )
                q_head.weight = w_arr
                q_head.scales = s_arr
                if b_key in raw_h:
                    q_head.biases = _u16_to_mlx_bf16(mx, raw_h[b_key][0]) if raw_h[b_key][1] == "BF16" else mx.array(raw_h[b_key][0])
                self.lm_head_mod = q_head
        if self.lm_head_mod is None:
            _, head_u16 = next(self.streamer.iter_tensors_bf16_u16(source_keys))
            head_lin = nn.Linear(int(head_u16.shape[1]), int(head_u16.shape[0]), bias=False)
            head_lin.weight = _u16_to_mlx_bf16(mx, head_u16)
            del head_u16
            if not self._layer_kw_qwen4 and config.quant_mode in ("gsq_rco", "nf4", "mxfp4", "fp8", "int8") and int(head_lin.weight.shape[-1]) % 32 == 0:
                # Quantize lm_head to 8-bit (matching FitPlan head_and_norm_bytes(8.0) -> saves 50% head RAM!)
                self.lm_head_mod = head_lin.to_quantized(group_size=32, bits=8)
                del head_lin
            else:
                self.lm_head_mod = head_lin
        self.lm_head_mod.freeze()
        mx.eval(self.norm_mod.parameters(), self.lm_head_mod.parameters())
        mx.clear_cache()

        # Attach MLXLoRALinear across trainable suffix layers (supports lora_rank == 0 cleanly!)
        MLXLoRALinear, MLXWorkspaceEntry = _build_mlx_modules()
        freeze_tail = max(0, int(config.freeze_readout_layers))
        adapt_end = max(boundary_layer + 1, n_layers - freeze_tail)
        targets = set(config.target_modules)
        effective_targets = set(targets)
        if targets and "all" not in targets:
            if "q_proj" in targets:
                effective_targets.add("in_proj_qkv")
            if "v_proj" in targets:
                effective_targets.add("in_proj_z")
            if "o_proj" in targets:
                effective_targets.add("out_proj")
        self.lora_paths.clear()

        for lidx in range(boundary_layer, adapt_end):
            if config.lora_layers is not None and lidx not in config.lora_layers:
                continue
            layer = self.suffix_layers[lidx]
            if config.train_full_suffix:
                layer.unfreeze()
                continue
            if config.lora_rank <= 0:
                continue
            has_shared_expert = hasattr(getattr(layer, "mlp", None), "shared_expert")
            flat_modules = list(layer.named_modules())
            idx_counter = 0
            for mpath, mod in flat_modules:
                if self.inkling and not mpath.startswith("self_attn."):
                    continue
                if not mpath:
                    continue
                is_switch = type(mod).__name__ in ("SwitchLinear", "QuantizedSwitchLinear")
                if type(mod).__name__ == "STQLinear":
                    is_switch = mod.routed
                is_lin = isinstance(mod, (nn.Linear, nn.QuantizedLinear)) or is_switch or type(mod).__name__ == "STQLinear"
                if not is_lin:
                    continue
                leaf = mpath.split(".")[-1]
                if leaf == "index_qk_proj" and "index_qk_proj" not in targets:
                    continue
                if is_switch and has_shared_expert and "switch_mlp" not in targets and "all" not in targets:
                    continue
                if effective_targets and leaf not in effective_targets and "all" not in effective_targets:
                    continue
                wrapped = MLXLoRALinear(
                    mod,
                    rank=config.lora_rank,
                    alpha=config.lora_alpha,
                    dropout=config.lora_dropout,
                    seed=config.seed + lidx * 97 + idx_counter,
                )
                wrapped.freeze()
                wrapped.unfreeze(keys=["lora_a", "lora_b"], strict=False)
                self._set_nested_attr(layer, mpath, wrapped)
                self.lora_paths.append((lidx, mpath))
                idx_counter += 1

        if config.lora_layers is not None and set(config.lora_layers) != {i for i, _ in self.lora_paths}:
            raise ValueError("Some requested layers have no matching LoRA projections")
        if config.objective in ("sft", "dpo") and not config.train_full_suffix and not self.lora_paths:
            raise ValueError("No trainable LoRA sites matched the requested suffix and target modules")

        # Optional Horizon-Conditioned MLXWorkspaceEntry for `looped_sft` (sized to `boundary_width` for 4-stream HC!)
        self.workspace_entry = None
        self.loop_core_range = None
        if config.objective == "looped_sft":
            if config.loop_core_span:
                c0, c1 = [int(x.strip()) for x in config.loop_core_span.split("-")]
            else:
                span = max(1, (n_layers - boundary_layer - freeze_tail) // 2)
                c0 = boundary_layer
                c1 = min(n_layers - 1, boundary_layer + span - 1)
            self.loop_core_range = (c0, c1)
            entry_r = max(32, config.lora_rank * 4) if config.lora_rank > 0 else 128
            self.workspace_entry = MLXWorkspaceEntry(
                self.spec.boundary_width,
                entry_rank=entry_r,
                max_passes=max(4, config.max_train_passes + 1),
                delta_rms_match=config.delta_rms_match,
                seed=config.seed + 7919,
            )

        class _BlocksGroup(nn.Module):
            def __init__(self, blocks: list[Any]):
                super().__init__()
                self.blocks = blocks

        class _SuffixContainer(nn.Module):
            def __init__(self, layers_list: list[Any], norm: Any, head: Any, entry: Any | None):
                super().__init__()
                self.blocks_group = _BlocksGroup(layers_list)
                self.norm = norm
                self.head = head
                self.workspace_entry = entry

            @property
            def blocks(self) -> list[Any]:
                return self.blocks_group.blocks

        self.container = _SuffixContainer(
            [self.suffix_layers[i] for i in suffix_ids],
            self.norm_mod,
            self.lm_head_mod,
            self.workspace_entry,
        )
        mx.eval(self.container.parameters())

        resident_bytes = 0
        if config.stq_resident_gb:
            from ..models.stq import STQLinear

            matrices = [m for _, m in self.container.named_modules() if isinstance(m, STQLinear)]
            if not matrices or not self._layer_kw_qwen4:
                raise ValueError("Decoded weight caching requires a Qwen4 STQ suffix")
            budget = int(min(config.stq_resident_gb, self.usable_limit_gb) * 1024**3)
            # Routed projections otherwise need a CPU route sync on every invocation.
            for matrix in sorted(matrices, key=lambda m: not m.routed):
                size = matrix.decoded_bytes
                if resident_bytes + size > budget:
                    continue
                if mx.get_active_memory() + size * 1.5 > self.usable_limit_gb * 1024**3:
                    continue
                matrix.cache_frozen_matrix()
                resident_bytes += size
                self._check_memory_limit("cache_frozen_matrix")

        self.lora_optimizer = optim.AdamW(
            learning_rate=config.learning_rate, weight_decay=config.weight_decay
        )
        self.gate_optimizer = optim.AdamW(
            learning_rate=config.learning_rate * config.gate_lr_mult, weight_decay=0.0
        )
        self.mixer_optimizer = optim.AdamW(
            learning_rate=config.learning_rate, weight_decay=config.weight_decay
        )
        self.reset_geometry_state(config)

        # Use only the unspent part of the requested decode budget during
        # grouped generation. The suffix remains resident across sweeps.
        self.prefix_stq_gb = max(0.0, config.stq_resident_gb - resident_bytes / 2**30)
        self._check_memory_limit("setup_suffix")
        n_trainable = sum(int(v.size) for _, v in tree_flatten(self.container.trainable_parameters()))
        return {
            "backend": "mlx",
            "device": str(mx.default_device()),
            "boundary_layer": boundary_layer,
            "trainable_params": n_trainable,
            "stq_resident_bytes": resident_bytes,
            "lora_sites": len(self.lora_paths),
            "loop_core_range": list(self.loop_core_range) if self.loop_core_range else None,
            "rco_allocated_tensors": len(self.rco_bit_map),
            "active_memory_gb": self.active_memory_gb(),
            "peak_memory_gb": self.peak_memory_gb(),
            "process_rss_gb": self.process_rss_gb(),
            "memory_limit_gb": self.memory_limit_gb(),
        }

    def _iter_lora_wrappers(self):
        for lidx, mpath in self.lora_paths:
            yield lidx, mpath, self._get_nested_attr(self.suffix_layers[lidx], mpath)

    def _set_adapters_enabled(self, enabled: bool) -> None:
        for _, _, mod in self._iter_lora_wrappers():
            mod.adapter_enabled = enabled

    def reset_geometry_state(self, config: RunConfig) -> None:
        from ..eigen_swa import MLXLoRAGeometryController

        self._geometry = MLXLoRAGeometryController(config)

    def eigen_swa_ready(self) -> bool:
        return bool(self._geometry is not None and self._geometry.eigen_swa_ready)

    def snapshot_trainable_weights(self) -> dict[str, Any]:
        from mlx.utils import tree_flatten

        mx = self.mx
        if self.container is None:
            return {}
        snap = {k: mx.array(v) for k, v in tree_flatten(self.container.trainable_parameters())}
        if snap:
            mx.eval(*snap.values())
        return snap

    def restore_trainable_weights(self, snapshot: dict[str, Any]) -> None:
        from mlx.utils import tree_unflatten

        if not snapshot or self.container is None:
            return
        self.container.update(tree_unflatten(list(snapshot.items())))
        self.mx.eval(self.container.parameters())

    def apply_eigen_swa(self) -> dict[str, Any]:
        from mlx.utils import tree_unflatten

        if not self.eigen_swa_ready() or self.container is None:
            return {"applied": False}
        filtered_flat, stats = self._geometry.build_filtered_mlx_params(
            self.mx,
            self.container,
            [
                ("blocks_group", self.lora_optimizer),
                ("workspace_entry.gates", self.gate_optimizer),
                ("workspace_entry.mixer", self.mixer_optimizer),
            ],
        )
        self.container.update(tree_unflatten(list(filtered_flat.items())))
        self.mx.eval(self.container.parameters())
        return {"applied": True, **stats}

    def _get_cached_mx(
        self,
        cache: PackedBoundaryCache,
        ckey: str,
        prefetcher: BoundaryCachePrefetcher | None = None,
    ) -> Any:
        u16 = prefetcher.next_u16(ckey) if prefetcher is not None else cache.get_bf16_u16(ckey)
        return _u16_to_mlx_bf16(self.mx, u16[None, :, :])

    def _run_block(self, blk: Any, h: Any, mask: Any, *, use_ckpt: bool) -> Any:
        from mlx.nn.utils import checkpoint as mlx_checkpoint

        if use_ckpt and not getattr(blk, "_browser_tile", False):
            def _step_fn(x_in: Any) -> Any:
                return self._call_decoder_layer(blk, x_in, mask, cache=None)

            return mlx_checkpoint(blk, _step_fn)(h)
        return self._call_decoder_layer(blk, h, mask, cache=None)

    def _loss_and_grad_blockwise(
        self,
        h_mx: Any,
        head_loss_and_norm_grad_fn: Any,
    ) -> tuple[Any, dict[str, Any]]:
        """Exact layer-by-layer detached VJP for `loop_passes == 1` LoRA on `stq_4` suffixes.

        `STQLinear` calls `np.asarray(ids)` on MoE router indices, which cannot execute inside
        `mlx.nn.utils.checkpoint` symbolic traces, while an uncheckpointed 8-layer MoE backward
        graph materializes all 24 decoded 256-expert FP32 weight matrices (~88 GB) simultaneously.
        Evaluating forward and backward one suffix block at a time keeps at most 1 block's decoded
        expert weights live (~11-15 GB peak on Qwen4-35B-A3B at T=7725) with exact chain-rule parity.
        """
        from mlx.utils import tree_flatten
        from mlx_lm.models.base import create_attention_mask

        mx = self.mx
        mask = None if self._layer_kw_qwen4 else create_attention_mask(h_mx)
        blocks = self.container.blocks
        saved_inputs: list[Any] = []
        h_cur = mx.stop_gradient(h_mx)
        for blk in blocks:
            saved_inputs.append(h_cur)
            h_next = mx.stop_gradient(self._call_decoder_layer(blk, h_cur, mask, cache=None))
            mx.eval(h_next)
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            h_cur = h_next

        loss_mx, dh_cur = head_loss_and_norm_grad_fn(h_cur)
        mx.eval(loss_mx, dh_cur)
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        full_tparams = self.container.trainable_parameters()
        blk_tparams_list = full_tparams.get("blocks_group", {}).get(
            "blocks", [blk.trainable_parameters() for blk in blocks]
        )
        block_grads: list[Any] = [None] * len(blocks)
        for b_idx in range(len(blocks) - 1, -1, -1):
            blk = blocks[b_idx]
            h_in = saved_inputs[b_idx]
            saved_inputs[b_idx] = None
            cotangent = mx.stop_gradient(dh_cur)
            tp = blk_tparams_list[b_idx]
            if tree_flatten(tp):
                def _blk_vjp_fn(params: Any, x_in: Any, _blk: Any = blk, _cot: Any = cotangent) -> Any:
                    _blk.update(params)
                    out = self._call_decoder_layer(_blk, x_in, mask, cache=None)
                    return mx.sum(out.astype(mx.float32) * _cot.astype(mx.float32))

                try:
                    _, (b_grad, dh_prev) = mx.value_and_grad(_blk_vjp_fn, argnums=(0, 1))(tp, h_in)
                    mx.eval(b_grad, dh_prev)
                finally:
                    blk.update(tp)
                block_grads[b_idx] = b_grad
            else:
                def _frozen_blk_vjp_fn(x_in: Any, _blk: Any = blk, _cot: Any = cotangent) -> Any:
                    out = self._call_decoder_layer(_blk, x_in, mask, cache=None)
                    return mx.sum(out.astype(mx.float32) * _cot.astype(mx.float32))

                _, dh_prev = mx.value_and_grad(_frozen_blk_vjp_fn)(h_in)
                mx.eval(dh_prev)
                block_grads[b_idx] = tp
            dh_cur = dh_prev.astype(h_in.dtype)
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()

        grads = dict(full_tparams)
        grads["blocks_group"] = {"blocks": block_grads}
        return loss_mx, grads

    def _loop_start(self, h: Any, mask: Any, *, use_ckpt: bool) -> tuple[Any, Any]:
        """Prelude and first core pass precede all horizon-conditioned gates."""
        c0, c1 = self.loop_core_range
        blocks = self.container.blocks
        for i in range(self.boundary_layer, c0):
            h = self._run_block(blocks[i - self.boundary_layer], h, mask, use_ckpt=use_ckpt)
        anchor = h
        for i in range(c0, c1 + 1):
            h = self._run_block(blocks[i - self.boundary_layer], h, mask, use_ckpt=use_ckpt)
        return anchor, h

    def _forward_container(
        self,
        h_mx: Any,
        *,
        use_ckpt: bool = False,
        loop_passes: int = 1,
        anchor_only: bool = False,
        carry_mask: Any | None = None,
    ) -> Any:
        from mlx_lm.models.base import create_attention_mask

        if self.inkling:
            return self.inkling.suffix(self.container, h_mx, use_ckpt)
        mask = None if self._layer_kw_qwen4 else create_attention_mask(h_mx)
        blocks = self.container.blocks

        if self.loop_core_range is None or loop_passes <= 1 or self.workspace_entry is None:
            h = h_mx
            for blk in blocks:
                h = self._run_block(blk, h, mask, use_ckpt=use_ckpt)
            return self.container.norm(h)

        start = self._loop_start(h_mx, mask, use_ckpt=use_ckpt)
        return self._finish_loop(
            start, mask, loop_passes, use_ckpt=use_ckpt, anchor_only=anchor_only, carry_mask=carry_mask,
        )

    def _finish_loop(
        self, start: tuple[Any, Any], mask: Any, loop_passes: int, *,
        use_ckpt: bool = False, anchor_only: bool = False, carry_mask: Any | None = None,
    ) -> Any:
        b_base = self.boundary_layer
        blocks = self.container.blocks
        c0, c1 = self.loop_core_range
        anchor, state = start
        for p in range(1, loop_passes):
            state = self.workspace_entry(
                anchor, state, pass_idx=p, total_passes=loop_passes,
                anchor_only=anchor_only, carry_mask=carry_mask,
            )
            for lidx in range(c0, c1 + 1):
                state = self._run_block(blocks[lidx - b_base], state, mask, use_ckpt=use_ckpt)
        for lidx in range(c1 + 1, self.spec.num_layers):
            state = self._run_block(blocks[lidx - b_base], state, mask, use_ckpt=use_ckpt)
        return self.container.norm(state)

    def _build_partial_carry_mask(self, seq_len: int, step: int, row_idx: int, config: RunConfig) -> Any | None:
        if config.anchor_dropout <= 0.0:
            return None
        drng = self._rng_streams.dropout_rng(step * 31 + row_idx)
        if drng.random() >= config.anchor_dropout:
            return None
        mask_np = np.zeros((seq_len,), dtype=np.float32)
        if config.partial_anchor_dropout and seq_len >= 4:
            half = seq_len // 2
            start = drng.randint(0, seq_len - half)
            mask_np[start : start + half] = 1.0
        else:
            mask_np[:] = 1.0
        return self.mx.array(mask_np)

    @_inference_mode
    def cache_sft_kl_topk(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        requested_topk: int = 64,
        chunk_tokens: int = 256,
    ) -> int:
        from ..sft_kl_anchor import (
            SFTKLTopKStore,
            extract_teacher_topk_mlx,
            supervised_shift_positions_and_targets,
        )

        if self._sft_kl_store is None:
            ro_cache = bool(getattr(cache, "_read_only", False))
            fallback_out = (
                Path(tempfile.gettempdir()) / f"ls_sft_kl_mlx_{os.getpid()}"
                if ro_cache
                else cache.dir
            )
            self._sft_kl_store = SFTKLTopKStore(
                cache_dir=cache.dir,
                run_out_dir=fallback_out,
                context_sha16=f"adhoc_mlx_b{self.boundary_layer}_k{int(requested_topk)}",
                requested_topk=requested_topk,
                cache_writable=not ro_cache,
            )
        store = self._sft_kl_store
        computed = 0
        self._set_adapters_enabled(False)
        try:
            for ex in examples:
                sup_idx, _ = supervised_shift_positions_and_targets(ex.labels)
                if len(sup_idx) == 0 or store.has(ex.cache_key, sup_idx):
                    continue
                h_mx = self._get_cached_mx(cache, ex.cache_key)
                h_out = self._forward_container(h_mx, use_ckpt=False, loop_passes=1)
                shift_h = h_out[:, :-1, :].reshape(-1, h_out.shape[-1])
                top_idx, top_logp, vocab_sz = extract_teacher_topk_mlx(
                    shift_h,
                    sup_idx,
                    self.container.head,
                    requested_topk=requested_topk,
                    chunk_tokens=chunk_tokens,
                )
                store.put(ex.cache_key, sup_idx, top_idx, top_logp, vocab_size=vocab_sz)
                computed += 1
        finally:
            self._set_adapters_enabled(True)
        return computed

    def train_step(
        self,
        batch: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        step: int,
        total_steps: int,
        config: RunConfig,
        sampled_depth: int | None = None,
    ) -> dict[str, Any]:
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten, tree_map

        mx = self.mx
        base_lr, lora_lr, gate_lr = config.optimizer_rates(step, total_steps)
        _validate_mlx_optimizer(self.lora_optimizer, lora_lr)
        _validate_mlx_optimizer(self.gate_optimizer, gate_lr)
        _validate_mlx_optimizer(self.mixer_optimizer, base_lr)
        self._set_adapters_enabled(True)

        use_ckpt = bool(config.grad_checkpoint) and self.spec.native_quant != "stq_4"
        use_stq_blockwise_sft = (
            bool(config.grad_checkpoint)
            and self.spec.native_quant == "stq_4"
            and not self.inkling
            and not config.train_full_suffix
        )
        acc_grads = None
        phone_stats = {"attempts": 0, "accepted": 0}
        native_stats = dict(site="head", rows=0, jobs=0, verified=config.native_verify) if getattr(config, "native_workspace", None) else None
        total_loss = 0.0
        total_tokens = 0

        if config.objective == "dpo":
            blockwise = self.spec.native_quant == "stq_4" and not self.inkling and not config.train_full_suffix
            acc_grads, denom, total_loss, total_tokens = self._dpo_batch(
                batch, cache, config, step, blockwise=self._loss_and_grad_blockwise if blockwise else None,
            )

        elif config.objective == "looped_sft":
            depth = sampled_depth
            if depth is None:
                depth = sample_loop_depth(
                    self._rng_streams.batch_rng(step), config.max_train_passes, config.t2_prob,
                    config.min_train_passes,
                )
            active_batch = [ex for ex in batch if ex.supervised_tokens > 0]
            denom = max(1, len(active_batch))

            def _looped_fn(
                h_in: Any,
                labels: list[int],
                t_passes: int,
                cmask: Any | None,
                ref_nll_d1: float,
                ref_nll_prev: float | None,
                doc_weight: float,
            ):
                h_out = self._forward_container(
                    h_in, use_ckpt=use_ckpt, loop_passes=t_passes, carry_mask=cmask
                )
                ce_mean, _ = mlx_chunked_ce_loss(
                    h_out, labels, self.container.head, chunk_tokens=config.ce_chunk_tokens
                )
                loss = ce_mean * doc_weight
                if config.prog_margin_w > 0.0 and t_passes >= 2:
                    m_d1 = mx.maximum(mx.array(0.0, dtype=mx.float32), ce_mean - (ref_nll_d1 - float(config.prog_margin_d1)))
                    m_term = m_d1
                    if ref_nll_prev is not None and t_passes >= 3:
                        m_prev = mx.maximum(
                            mx.array(0.0, dtype=mx.float32), ce_mean - (ref_nll_prev - float(config.prog_margin_prev))
                        )
                        m_term = m_term + m_prev
                    loss = loss + float(config.prog_margin_w) * m_term
                return loss

            # Capture the module. Passing it as an extra MLX argument also traces
            # every frozen trellis, defeating identity-based decoded weight reuse.
            vg = nn.value_and_grad(self.container, _looped_fn)
            use_pf = os.environ.get("LAYERSTREAM_PREFETCH_CACHE", "0").strip().lower() in ("1", "true", "yes", "on")
            pf = BoundaryCachePrefetcher(cache, [ex.cache_key for ex in active_batch]) if use_pf else None
            try:
                for r_idx, ex in enumerate(active_batch):
                    row_depth = (
                        min(depth, config.long_row_max_passes)
                        if (config.long_row_tokens > 0 and ex.seq_len > config.long_row_tokens)
                        else depth
                    )
                    h_mx = self._get_cached_mx(cache, ex.cache_key, prefetcher=pf)
                    # Pre-backward detached reference NLL evaluation (evicts pass-0/T-1 states before autograd!)
                    ref_d1 = 0.0
                    ref_prev: float | None = None
                    if config.prog_margin_w > 0.0 and row_depth >= 2:
                        self._set_adapters_enabled(False)
                        h_d1 = self._forward_container(h_mx, use_ckpt=False, loop_passes=1)
                        l_d1, _ = mlx_chunked_ce_loss(h_d1, ex.labels, self.container.head, chunk_tokens=config.ce_chunk_tokens)
                        mx.eval(l_d1)
                        ref_d1 = float(l_d1.item())
                        del h_d1
                        self._set_adapters_enabled(True)
                        if row_depth >= 3:
                            h_p = self._forward_container(h_mx, use_ckpt=False, loop_passes=row_depth - 1)
                            l_p, _ = mlx_chunked_ce_loss(h_p, ex.labels, self.container.head, chunk_tokens=config.ce_chunk_tokens)
                            mx.eval(l_p)
                            ref_prev = float(l_p.item())
                            del h_p

                    cmask = self._build_partial_carry_mask(ex.seq_len, step, r_idx, config)
                    doc_w = (1.0 / math.sqrt(max(1, ex.supervised_tokens))) * 16.0 if config.per_doc_ce == "sqrt" else 1.0
                    loss_mx, grads = vg(h_mx, ex.labels, row_depth, cmask, ref_d1, ref_prev, doc_w)
                    mx.eval(loss_mx, grads)
                    total_loss += float(loss_mx.item()) / float(denom)
                    total_tokens += ex.supervised_tokens
                    acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
            finally:
                if pf is not None:
                    pf.close()

        else:
            active_batch = [ex for ex in batch if ex.supervised_tokens > 0]
            denom = max(1, len(active_batch))
            sft_kl_w = float(getattr(config, "sft_kl_weight", 0.0) or 0.0)
            has_span_shares = getattr(config, "span_shares", None) is not None
            sft_ce_acc = 0.0
            sft_kl_acc = 0.0
            from ..native_head import ane_pipelined_batch, assisted_head, is_ane_head_enabled

            use_ane_head = (
                is_ane_head_enabled(config)
                and not config.phone_gradient
                and sft_kl_w <= 0.0
                and not has_span_shares
            )
            if use_ane_head and active_batch:
                if native_stats is None:
                    native_stats = dict(site="ane_head", rows=0, jobs=0, verified=config.native_verify)
                else:
                    native_stats["site"] = "ane_head"
                total_loss, total_tokens, acc_grads = ane_pipelined_batch(
                    self, active_batch, cache, config, native_stats, use_ckpt=use_ckpt
                )
            elif sft_kl_w > 0.0 or (has_span_shares and not config.train_full_suffix):
                if config.train_full_suffix:
                    raise ValueError("sft_kl_weight > 0 requires LoRA SFT (frozen lm_head)")
                from ..sft_kl_anchor import chunked_head_ce_kl_loss_and_grad
                from ..models.mistral5_ce_fast import fast_head_ce_loss_and_grad

                use_pf = os.environ.get("LAYERSTREAM_PREFETCH_CACHE", "0").strip().lower() in ("1", "true", "yes", "on")
                pf = BoundaryCachePrefetcher(cache, [ex.cache_key for ex in active_batch]) if use_pf else None
                try:
                    for ex in active_batch:
                        sup_idx, y_sup, tok_weights = self._compute_sft_sup_and_token_weights(ex, config)
                        n_sup = int(len(sup_idx))
                        if n_sup == 0:
                            continue
                        top_idx_np: np.ndarray | None = None
                        top_lp_np: np.ndarray | None = None
                        if sft_kl_w > 0.0:
                            if self._sft_kl_store is None or not self._sft_kl_store.has(ex.cache_key, sup_idx):
                                self.cache_sft_kl_topk(
                                    [ex],
                                    cache,
                                    requested_topk=config.sft_kl_topk,
                                    chunk_tokens=config.ce_chunk_tokens,
                                )
                            top_idx_np, top_lp_np = self._sft_kl_store.get(ex.cache_key, sup_idx)
                        doc_w = (1.0 / math.sqrt(max(1, n_sup))) * 16.0 if config.per_doc_ce == "sqrt" else 1.0
                        sup_idx_mx = mx.array(sup_idx)
                        h_mx = self._get_cached_mx(cache, ex.cache_key, prefetcher=pf)
                        step_stats: dict[str, float] = {}

                        if use_stq_blockwise_sft:
                            def _top_ce_kl_and_dh(
                                h_top_det: Any,
                                _sup_idx: np.ndarray = sup_idx,
                                _sup_idx_mx: Any = sup_idx_mx,
                                _y_sup: np.ndarray = y_sup,
                                _tok_w: np.ndarray = tok_weights,
                                _t_idx: np.ndarray | None = top_idx_np,
                                _t_lp: np.ndarray | None = top_lp_np,
                                _doc_w: float = doc_w,
                                _stats: dict[str, float] = step_stats,
                            ) -> tuple[Any, Any]:
                                h_out_det = mx.stop_gradient(self.container.norm(h_top_det))
                                shift_det = h_out_det[:, :-1, :].reshape(-1, h_out_det.shape[-1])
                                act_det = mx.take(shift_det, _sup_idx_mx, axis=0)
                                if type(self.container.head).__name__ == "STQLinear":
                                    act_det = act_det.astype(mx.float32)
                                mx.eval(act_det)
                                if sft_kl_w > 0.0 and _t_idx is not None and _t_lp is not None:
                                    tot_v, ce_v, kl_v, dh_sup = chunked_head_ce_kl_loss_and_grad(
                                        act_det,
                                        _y_sup,
                                        _tok_w,
                                        _t_idx,
                                        _t_lp,
                                        self.container.head,
                                        doc_weight=_doc_w,
                                        sft_kl_weight=sft_kl_w,
                                        chunk_tokens=config.ce_chunk_tokens,
                                        cast_input_bf16=False,
                                    )
                                else:
                                    tot_v, grad_shift = fast_head_ce_loss_and_grad(
                                        mx.stop_gradient(shift_det.astype(mx.float32)),
                                        _sup_idx,
                                        _y_sup,
                                        _tok_w,
                                        self.container.head,
                                        doc_weight=_doc_w,
                                        chunk_tokens=config.ce_chunk_tokens,
                                        cast_input_bf16=False,
                                    )
                                    ce_v, kl_v = tot_v, 0.0
                                    dh_sup = mx.take(grad_shift, _sup_idx_mx, axis=0)
                                mx.eval(dh_sup)
                                _stats["ce"] = ce_v
                                _stats["kl"] = kl_v
                                dh_sup_det = mx.stop_gradient(dh_sup.astype(mx.float32))

                                def _norm_surrogate(ht: Any) -> Any:
                                    ho = self.container.norm(ht)
                                    sh = ho[:, :-1, :].reshape(-1, ho.shape[-1])
                                    ac = mx.take(sh, _sup_idx_mx, axis=0).astype(mx.float32)
                                    return mx.sum(ac * dh_sup_det)

                                _, dh_top = mx.value_and_grad(_norm_surrogate)(h_top_det)
                                return mx.array(tot_v, dtype=mx.float32), dh_top.astype(h_top_det.dtype)

                            loss_mx, grads = self._loss_and_grad_blockwise(h_mx, _top_ce_kl_and_dh)
                        else:
                            def _surrogate_ce_kl_fn(
                                h_in: Any,
                                _sup_idx: np.ndarray = sup_idx,
                                _sup_idx_mx: Any = sup_idx_mx,
                                _y_sup: np.ndarray = y_sup,
                                _tok_w: np.ndarray = tok_weights,
                                _t_idx: np.ndarray | None = top_idx_np,
                                _t_lp: np.ndarray | None = top_lp_np,
                                _doc_w: float = doc_w,
                                _stats: dict[str, float] = step_stats,
                            ) -> Any:
                                h_out = self._forward_container(h_in, use_ckpt=use_ckpt, loop_passes=1)
                                shift_h = h_out[:, :-1, :].reshape(-1, h_out.shape[-1])
                                act = mx.take(shift_h, _sup_idx_mx, axis=0)
                                if type(self.container.head).__name__ == "STQLinear":
                                    act = act.astype(mx.float32)
                                if sft_kl_w > 0.0 and _t_idx is not None and _t_lp is not None:
                                    tot_v, ce_v, kl_v, dh_sup = chunked_head_ce_kl_loss_and_grad(
                                        act,
                                        _y_sup,
                                        _tok_w,
                                        _t_idx,
                                        _t_lp,
                                        self.container.head,
                                        doc_weight=_doc_w,
                                        sft_kl_weight=sft_kl_w,
                                        chunk_tokens=config.ce_chunk_tokens,
                                        cast_input_bf16=False,
                                    )
                                else:
                                    tot_v, grad_shift = fast_head_ce_loss_and_grad(
                                        mx.stop_gradient(shift_det := shift_h.astype(mx.float32)),
                                        _sup_idx,
                                        _y_sup,
                                        _tok_w,
                                        self.container.head,
                                        doc_weight=_doc_w,
                                        chunk_tokens=config.ce_chunk_tokens,
                                        cast_input_bf16=False,
                                    )
                                    ce_v, kl_v = tot_v, 0.0
                                    dh_sup = mx.take(grad_shift, _sup_idx_mx, axis=0)
                                _stats["ce"] = ce_v
                                _stats["kl"] = kl_v
                                linear = mx.sum(act.astype(mx.float32) * mx.stop_gradient(dh_sup))
                                return linear - mx.stop_gradient(linear) + mx.array(tot_v, dtype=mx.float32)

                            vg_kl = nn.value_and_grad(self.container, _surrogate_ce_kl_fn)
                            loss_mx, grads = vg_kl(h_mx)
                        mx.eval(loss_mx, grads)
                        total_loss += float(loss_mx.item()) / float(denom)
                        sft_ce_acc += float(step_stats.get("ce", 0.0)) / float(denom)
                        sft_kl_acc += float(step_stats.get("kl", 0.0)) / float(denom)
                        total_tokens += n_sup
                        acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
                        if acc_grads is not grads:
                            mx.eval(acc_grads)
                        del loss_mx, grads, h_mx
                        if hasattr(mx, "clear_cache"):
                            mx.clear_cache()
                finally:
                    if pf is not None:
                        pf.close()
            else:
                if has_span_shares:
                    raise ValueError("--span-shares requires LoRA SFT (--no-train-full-suffix)")
                def _ce_fn(h_in: Any, labels: list[int], doc_weight: float):
                    h_out = self._forward_container(h_in, use_ckpt=use_ckpt, loop_passes=1)
                    # STQ returns its input dtype. Keep supervised logits and CE
                    # gradients in FP32, as on the decoded native output head.
                    if type(self.container.head).__name__ == "STQLinear":
                        h_out = h_out.astype(mx.float32)
                    loss, _ = mlx_chunked_ce_loss(
                        h_out, labels, self.container.head, chunk_tokens=config.ce_chunk_tokens
                    )
                    return loss * doc_weight

                vg = nn.value_and_grad(self.container, _ce_fn)
                use_pf = os.environ.get("LAYERSTREAM_PREFETCH_CACHE", "0").strip().lower() in ("1", "true", "yes", "on")
                pf = BoundaryCachePrefetcher(cache, [ex.cache_key for ex in active_batch]) if use_pf else None
                try:
                    for ex in active_batch:
                        h_mx = self._get_cached_mx(cache, ex.cache_key, prefetcher=pf)
                        doc_w = (1.0 / math.sqrt(max(1, ex.supervised_tokens))) * 16.0 if config.per_doc_ce == "sqrt" else 1.0
                        assisted = None
                        if native_stats is not None and sft_kl_w <= 0.0:
                            assisted = assisted_head(
                                self, h_mx, ex.labels, doc_w, config, native_stats, use_ckpt=use_ckpt
                            )
                        if config.phone_gradient and not phone_stats["attempts"] and lora_lr > 0:
                            from ..phone import assisted_grad
                            assisted = assisted_grad(
                                self, lambda _m, hi, lb, dw: _ce_fn(hi, lb, dw), ex, h_mx, doc_w, phone_stats,
                                step=step, projection=config.phone_target,
                            )
                        if assisted is not None:
                            loss_mx, grads = assisted
                        elif use_stq_blockwise_sft:
                            def _top_ce_and_dh(
                                h_top_det: Any,
                                _labels: list[int] = ex.labels,
                                _dw: float = doc_w,
                            ) -> tuple[Any, Any]:
                                def _norm_ce(ht: Any) -> Any:
                                    ho = self.container.norm(ht)
                                    if type(self.container.head).__name__ == "STQLinear":
                                        ho = ho.astype(mx.float32)
                                    l_val, _ = mlx_chunked_ce_loss(
                                        ho, _labels, self.container.head, chunk_tokens=config.ce_chunk_tokens
                                    )
                                    return l_val * _dw

                                l_mx, dh_top = mx.value_and_grad(_norm_ce)(h_top_det)
                                return l_mx, dh_top.astype(h_top_det.dtype)

                            loss_mx, grads = self._loss_and_grad_blockwise(h_mx, _top_ce_and_dh)
                        else:
                            loss_mx, grads = vg(h_mx, ex.labels, doc_w)
                        mx.eval(loss_mx, grads)
                        total_loss += float(loss_mx.item()) / float(denom)
                        total_tokens += ex.supervised_tokens
                        acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
                        if acc_grads is not grads:
                            mx.eval(acc_grads)
                        del loss_mx, grads, h_mx
                        if hasattr(mx, "clear_cache"):
                            mx.clear_cache()
                finally:
                    if pf is not None:
                        pf.close()

        if not math.isfinite(total_loss):
            raise ValueError(f"Non-finite MLX loss at step {step}")
        grad_norm_val = 0.0
        teleport_stats: dict[str, Any] | None = None
        if acc_grads is not None:
            use_cpu_opt = (
                not on_mlx_cuda()
                and not config.train_full_suffix
                and os.environ.get("LAYERSTREAM_CPU_OPTIM", "0").strip().lower() in ("1", "true", "yes", "on")
            )
            opt_stream = mx.cpu if use_cpu_opt else mx.default_device()
            b_gnorm = None
            e_gnorm = None
            clipped_blk = None
            with mx.stream(opt_stream):
                mean_grads = tree_map(lambda g: g / float(denom), acc_grads)
                # Separate gradient norm clipping & optimizer updates for LoRA/blocks vs WorkspaceEntry gates/mixer!
                blk_grads = mean_grads.get("blocks_group")
                if blk_grads and tree_flatten(blk_grads) and (lora_lr > 0.0 or config.objective == "dpo"):
                    clipped_blk, b_gnorm = optim.clip_grad_norm(blk_grads, max_norm=config.max_grad_norm)
                entry_grads = mean_grads.get("workspace_entry")
                clipped_ent = None
                if self.workspace_entry is not None and entry_grads:
                    clipped_ent, e_gnorm = optim.clip_grad_norm(entry_grads, max_norm=config.max_grad_norm)

                grad_norm_val = _validate_mlx_gradients(
                    mx, step, (clipped_blk, b_gnorm), (clipped_ent, e_gnorm)
                )

                self.lora_optimizer.learning_rate = lora_lr
                self.gate_optimizer.learning_rate = gate_lr
                self.mixer_optimizer.learning_rate = base_lr
                if clipped_blk is not None and lora_lr > 0.0:
                    self.lora_optimizer.update(self.container.blocks_group, clipped_blk)
                if clipped_ent is not None:
                    if "gates" in clipped_ent:
                        self.gate_optimizer.update(self.workspace_entry.gates, clipped_ent["gates"])
                    if "mixer" in clipped_ent:
                        self.mixer_optimizer.update(self.workspace_entry.mixer, clipped_ent["mixer"])

                mx.eval(
                    self.container.parameters(),
                    self.lora_optimizer.state,
                    self.gate_optimizer.state,
                    self.mixer_optimizer.state,
                )

                if self._geometry is not None and self._geometry.active:
                    if clipped_blk is not None:
                        self._geometry.record_lora_grads(clipped_blk, key_prefix="blocks_group")
                    teleport_stats = self._geometry.maybe_teleport_mlx(
                        mx,
                        self.container.blocks_group,
                        self.lora_optimizer,
                        step=step,
                        total_steps=total_steps,
                        config=config,
                        lora_lr=lora_lr,
                        key_prefix="blocks_group",
                    )
                    self._geometry.update_ema_mlx(self.container, step=step)

        self._check_memory_limit(f"train_step_{step}")
        if on_mlx_cuda():
            # MLX CUDA frees into the driver's async memory pool, which MLX's cache statistics and
            # limits do not see. With a new sequence length every row, the pool kept ~1 GiB per
            # shape until a 24 GiB GPU spilled to host memory (1.6 s -> 13-17 s steps). Trimming it
            # each step holds the device at ~8.4 GiB for about 8% step time.
            mx.clear_cache()
        out_stats: dict[str, Any] = {
            **({"native": native_stats} if native_stats else {}),
            **({"phone": phone_stats} if config.phone_gradient else {}),
            **(
                {"rank_teleport": teleport_stats}
                if teleport_stats and teleport_stats.get("teleported_sites", 0) > 0
                else {}
            ),
            **(
                {
                    "sft_ce_loss": round(sft_ce_acc, 6),
                    "sft_kl_loss": round(sft_kl_acc, 6),
                }
                if config.objective == "sft" and float(getattr(config, "sft_kl_weight", 0.0) or 0.0) > 0.0
                else {}
            ),
            "loss": round(total_loss, 6),
            "grad_norm": round(grad_norm_val, 6),
            "lr": base_lr,
            "lora_lr": lora_lr,
            "supervised_tokens": total_tokens,
            "active_memory_gb": self.active_memory_gb(),
            "peak_memory_gb": self.peak_memory_gb(),
            "process_rss_gb": self.process_rss_gb(),
            "memory_limit_gb": self.memory_limit_gb(),
        }
        if self.workspace_entry is not None:
            g = self.workspace_entry.gates
            gs_v = mx.tanh(g.gs + g.gs_pass[1:2] + g.gs_rem[0:1])
            gm_v = mx.tanh(g.gm + g.gm_pass[1:2] + g.gm_rem[0:1])
            mx.eval(gs_v, gm_v)
            out_stats["tanh_gs_t2"] = round(float(gs_v.item()), 5)
            out_stats["tanh_gm_t2"] = round(float(gm_v.item()), 5)
        return out_stats

    @_inference_mode
    def evaluate_multi_depth_nll(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        depths: list[int],
        *,
        chunk_tokens: int = 256,
        cached_stock_t1: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate multiple recurrence depths `T` with `anchor_only` `state_gain_t2` on MLX."""
        if self.inkling or self.workspace_entry is None or self.loop_core_range is None:
            return super().evaluate_multi_depth_nll(
                examples, cache, depths, chunk_tokens=chunk_tokens, cached_stock_t1=cached_stock_t1
            )

        mx = self.mx
        uniq = sorted(set(int(d) for d in depths))
        by_depth: dict[str, Any] = {}
        if 1 in uniq:
            by_depth["1"] = cached_stock_t1 if cached_stock_t1 is not None else self.evaluate_nll(
                examples, cache, chunk_tokens=chunk_tokens, adapter_enabled=False, loop_depth=1
            )

        # Only share within a row and a single model snapshot. LoRA updates can
        # change the first pass, and the remaining-pass gates change the second.
        trials = [(d, False) for d in uniq if d > 1]
        if 2 in uniq:
            trials.append((2, True))
        totals = dict.fromkeys(trials, 0.0)
        tokens = 0
        if trials:
            from mlx_lm.models.base import create_attention_mask

            self._set_adapters_enabled(True)
            use_pf = os.environ.get("LAYERSTREAM_PREFETCH_CACHE", "0").strip().lower() in ("1", "true", "yes", "on")
            pf = BoundaryCachePrefetcher(cache, [ex.cache_key for ex in examples]) if use_pf else None
            try:
                for ex in examples:
                    h = self._get_cached_mx(cache, ex.cache_key, prefetcher=pf)
                    mask = None if self._layer_kw_qwen4 else create_attention_mask(h)
                    start = self._loop_start(h, mask, use_ckpt=False)
                    mx.eval(*start)
                    for d, control in trials:
                        output = self._finish_loop(start, mask, d, anchor_only=control)
                        loss, count = mlx_chunked_supervised_nll_sum(
                            output, ex.labels, self.container.head, chunk_tokens=chunk_tokens
                        )
                        mx.eval(loss)
                        totals[d, control] += float(loss.item())
                    tokens += count
            finally:
                if pf is not None:
                    pf.close()

        anchor_only_t2 = None
        for (d, control), total in totals.items():
            mean = total / max(1, tokens)
            if control:
                anchor_only_t2 = round(mean, 6)
            else:
                by_depth[str(d)] = {
                    "nll": round(mean, 6),
                    "perplexity": round(math.exp(min(20.0, mean)), 4),
                    "supervised_tokens": tokens,
                    "adapter_enabled": True,
                    "loop_depth": d,
                }

        loop_gain_t2 = (
            round(by_depth["1"]["nll"] - by_depth["2"]["nll"], 6)
            if ("1" in by_depth and "2" in by_depth)
            else None
        )
        state_gain_t2 = (
            round(anchor_only_t2 - by_depth["2"]["nll"], 6)
            if (anchor_only_t2 is not None and "2" in by_depth)
            else None
        )
        return {
            "by_depth": by_depth,
            "anchor_only_t2": anchor_only_t2,
            "loop_gain_t2": loop_gain_t2,
            "state_gain_t2": state_gain_t2,
        }

    def _generation_cache(self, layer_obj: Any) -> Any:
        if self._layer_kw_qwen4:
            from mlx_lm.models.cache import ArraysCache

            from ..models.qwen4_moe_mlx import QSACache

            if not getattr(layer_obj, "is_linear", False):
                ratio = int(getattr(self._decoder_layer_args, "indexer_compress_ratio", 4) or 4)
                return QSACache(ratio, pos_offset=0)
            return ArraysCache(size=4 if "ple" in layer_obj else 2)
        from mlx_lm.models.cache import KVCache

        return KVCache()

    def generate_text(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        adapter_enabled: bool = True,
    ) -> list[int]:
        from mlx_lm.models.base import create_attention_mask

        if not self.streamer.has_local_prefix_shards(self.boundary_layer):
            return []

        mx = self.mx
        self._set_adapters_enabled(adapter_enabled)
        ids = list(prompt_ids)
        emb_mod = self._load_embedding_only()

        prefix_caches: list[Any] = [None] * self.boundary_layer
        suffix_caches = [self._generation_cache(blk) for blk in self.container.blocks]

        try:
            # Prefill prompt once layer-by-layer (`1` load per prefix layer for the whole prompt!)
            ids_mx = mx.array([ids], dtype=mx.int32)
            h = emb_mod(ids_mx)
            if self._has_hc_mixer and self._hc_count > 1:
                h = mx.tile(h, (1, 1, self._hc_count))
            mask = None if self._layer_kw_qwen4 else create_attention_mask(h)
            for lidx in range(self.boundary_layer):
                layer = self._load_single_layer(lidx)
                prefix_caches[lidx] = self._generation_cache(layer)
                h = self._call_decoder_layer(layer, h, mask, input_ids=ids_mx, cache=prefix_caches[lidx])
                mx.eval(h)
                del layer
            for s_idx, blk in enumerate(self.container.blocks):
                h = self._call_decoder_layer(blk, h, mask, input_ids=ids_mx, cache=suffix_caches[s_idx])
            h_final = self.container.norm(h)
            logits = self.container.head(h_final[:, -1, :]).astype(mx.float32)

            eos_cfg = self.streamer.config.get("eos_token_id")
            eos_set = set(eos_cfg) if isinstance(eos_cfg, list) else ({int(eos_cfg)} if eos_cfg is not None else set())

            for step_i in range(max_new_tokens):
                if temperature > 1e-5:
                    nxt = int(mx.random.categorical(logits / float(temperature)).item())
                else:
                    nxt = int(mx.argmax(logits, axis=-1).item())
                ids.append(nxt)
                if nxt in eos_set or step_i + 1 >= max_new_tokens:
                    break
                tok_mx = mx.array([[nxt]], dtype=mx.int32)
                h_tok = emb_mod(tok_mx)
                if self._has_hc_mixer and self._hc_count > 1:
                    h_tok = mx.tile(h_tok, (1, 1, self._hc_count))
                for lidx in range(self.boundary_layer):
                    layer = self._load_single_layer(lidx)
                    h_tok = self._call_decoder_layer(layer, h_tok, None, input_ids=tok_mx, cache=prefix_caches[lidx])
                    mx.eval(h_tok)
                    del layer
                for s_idx, blk in enumerate(self.container.blocks):
                    h_tok = self._call_decoder_layer(blk, h_tok, None, input_ids=tok_mx, cache=suffix_caches[s_idx])
                logits = self.container.head(self.container.norm(h_tok)[:, -1, :]).astype(mx.float32)
        finally:
            del emb_mod, prefix_caches, suffix_caches
            gc.collect()
            mx.clear_cache()
            self._set_adapters_enabled(True)
        return ids[len(prompt_ids) :]

    def warmstart_weights(self, donor_path: str | Path) -> dict[str, Any]:
        return warmstart_mlx_weights(self, donor_path, layout="mlx")

    def save_checkpoint(self, ckpt_dir: Path, metadata: dict[str, Any]) -> None:
        from mlx.utils import tree_flatten

        mx = self.mx
        parent = ckpt_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(dir=str(parent), prefix=f".{ckpt_dir.name}.tmp."))
        try:
            # 1. Persist ALL trainable parameters (covers LoRA, WorkspaceEntry, AND train_full_suffix=True!)
            trainable_flat = {k: v for k, v in tree_flatten(self.container.trainable_parameters())}
            if trainable_flat:
                mx.save_safetensors(str(tmp_dir / "trainable.safetensors"), trainable_flat,
                                    metadata=warmstart_metadata(self.boundary_layer))

            # 2. Also save canonical LoRA keys for direct inspection/compatibility
            lora_tensors: dict[str, Any] = {}
            for lidx, mpath, mod in self._iter_lora_wrappers():
                lora_tensors[f"model.layers.{lidx}.{mpath}.lora_a"] = mod.lora_a
                lora_tensors[f"model.layers.{lidx}.{mpath}.lora_b"] = mod.lora_b
            if lora_tensors:
                mx.save_safetensors(str(tmp_dir / "adapters.safetensors"), lora_tensors)

            self._save_checkpoint_state(tmp_dir, metadata)
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir)
            os.replace(tmp_dir, ckpt_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def export_adapters(self, export_dir: Path, config: RunConfig) -> dict[str, Any]:
        from mlx.utils import tree_flatten

        mx = self.mx
        export_dir.mkdir(parents=True, exist_ok=True)
        mlx_dir = export_dir / "mlx_adapter"
        peft_dir = export_dir / "peft"
        sushi_dir = export_dir / "sushi_adapter"
        for d in (mlx_dir, peft_dir, sushi_dir):
            d.mkdir(parents=True, exist_ok=True)

        mlx_t: dict[str, Any] = {}
        peft_t: dict[str, Any] = {}
        sushi_t: dict[str, Any] = {}
        layer_set: set[int] = set()

        for lidx, mpath, mod in self._iter_lora_wrappers():
            layer_set.add(lidx)
            key = f"model.layers.{lidx}.{mpath}"
            mlx_t[f"{key}.lora_a"] = mod.lora_a
            mlx_t[f"{key}.lora_b"] = mod.lora_b
            peft_t[f"base_model.model.{key}.lora_A.weight"] = mx.transpose(mod.lora_a)
            peft_t[f"base_model.model.{key}.lora_B.weight"] = mx.transpose(mod.lora_b)
            sushi_t[f"blocks.{lidx}.{mpath}.lora_a"] = mod.lora_a
            sushi_t[f"blocks.{lidx}.{mpath}.lora_b"] = mod.lora_b

        if mlx_t:
            mx.save_safetensors(str(mlx_dir / "adapters.safetensors"), mlx_t)
            mx.save_safetensors(str(peft_dir / "adapter_model.safetensors"), peft_t)
            mx.save_safetensors(str(sushi_dir / "adapter.safetensors"), sushi_t)

        scale_val = (config.lora_alpha / float(config.lora_rank)) if config.lora_rank > 0 else 0.0
        # mlx_lm wraps `model.layers[-num_layers:]`, so `num_layers` MUST span from `boundary_layer` to `N`!
        mlx_num_layers = int(self.spec.num_layers - self.boundary_layer)
        sorted_layers = sorted(layer_set)
        full_suffix_layers = list(range(self.boundary_layer, self.spec.num_layers))
        is_restricted_layers = bool(sorted_layers and sorted_layers != full_suffix_layers)

        (mlx_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "fine_tune_type": "lora",
                    "num_layers": mlx_num_layers,
                    "boundary_layer": self.boundary_layer,
                    **({"lora_layers": sorted_layers} if is_restricted_layers else {}),
                    "lora_parameters": {
                        "rank": config.lora_rank,
                        "alpha": config.lora_alpha,
                        "scale": scale_val,
                        "dropout": config.lora_dropout,
                        "keys": sorted({path for _, path in self.lora_paths}),
                    },
                },
                indent=2,
            )
        )
        (peft_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "task_type": "CAUSAL_LM",
                    "base_model_name_or_path": config.model,
                    "r": config.lora_rank,
                    "lora_alpha": config.lora_alpha,
                    "lora_dropout": config.lora_dropout,
                    # Bind the actual exported projections. Qwen4 may translate
                    # q/k/v into fused linear attention paths in some layers.
                    "target_modules": sorted({path for _, path in self.lora_paths}),
                    "bias": "none",
                    "layers_to_transform": sorted_layers,
                },
                indent=2,
            )
        )

        from ..config import build_sushi_lora_metadata

        exported_targets = sorted({mpath for _, mpath, _ in self._iter_lora_wrappers()})
        has_loop = (
            getattr(self, "workspace_entry", None) is not None
            and getattr(self, "loop_core_range", None) is not None
        )
        sushi_meta: dict[str, Any] = build_sushi_lora_metadata(
            base_model=config.model,
            boundary_layer=self.boundary_layer,
            rank=config.lora_rank,
            alpha=config.lora_alpha,
            scale=scale_val,
            adapter_layers=sorted_layers,
            is_restricted_layers=is_restricted_layers,
            targets=exported_targets,
            sushi_safetensors_path=sushi_dir / "adapter.safetensors",
            model_type=self.spec.model_type,
            objective=config.objective,
            train_full_suffix=config.train_full_suffix,
            has_loop=has_loop,
        )
        if has_loop:
            loop_flat = {k: v for k, v in tree_flatten(self.workspace_entry.parameters())}
            mx.save_safetensors(str(sushi_dir / "loop.safetensors"), loop_flat)
            sushi_meta["loop"] = {
                "core_start": self.loop_core_range[0],
                "core_end": self.loop_core_range[1],
                "max_train_passes": config.max_train_passes,
                "delta_rms_match": config.delta_rms_match,
                "freeze_readout_layers": config.freeze_readout_layers,
                "loop_cd_omega": 0.0,
                "loop_cd_ref": "first",
                "gates_pre_tanh": True,
            }
        (sushi_dir / "adapter_config.json").write_text(json.dumps(sushi_meta, indent=2))
        return {
            "peft_dir": str(peft_dir),
            "mlx_adapter_dir": str(mlx_dir),
            "sushi_adapter_dir": str(sushi_dir),
            "num_lora_tensors": len(peft_t),
            "native_text_adapter": self.inkling is not None or self._layer_kw_qwen4,
            "sushi_compatible": bool(sushi_meta["sushi_compatible"]),
        }

    def memory_limit_gb(self) -> float | None:
        return round(self.memory_limit_bytes / (1024**3), 3) if self.memory_limit_bytes is not None else None

    def peak_memory_gb(self) -> float:
        try:
            return round(self.mx.get_peak_memory() / (1024**3), 3)
        except Exception:
            return self.active_memory_gb()

    def process_rss_gb(self) -> float:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024**3), 3)

    def _check_memory_limit(self, stage: str) -> None:
        """Fail-gate against `memory_limit_bytes` so `--target-memory-gb 24` is strictly enforced on 64+ GB hosts."""
        if self.memory_limit_bytes is None:
            return
        try:
            peak_b = int(self.mx.get_peak_memory())
        except Exception:
            return
        if peak_b > self.memory_limit_bytes:
            raise MemoryError(
                f"MLX peak memory {peak_b / (1024**3):.3f} GiB exceeded hard limit "
                f"{self.memory_limit_bytes / (1024**3):.3f} GiB (target_memory_gb={self.target_memory_gb}) "
                f"at stage {stage!r}"
            )

    def active_memory_gb(self) -> float:
        try:
            return round(self.mx.get_active_memory() / (1024**3), 3)
        except Exception:
            import psutil

            return round(psutil.Process().memory_info().rss / (1024**3), 3)
