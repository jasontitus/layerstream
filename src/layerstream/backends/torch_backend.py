"""PyTorch + HuggingFace Transformers/Accelerate/PEFT streaming backend (Linux CUDA, MPS, & CPU).

Incorporates all cross-repo training & inference optimizations from `mlx-stq-trainer` (DeepSeek-V4.1),
`loopedqwen-next` (Qwen3.8-Flash-Next), and `loopedqwen` (Qwen3.8-27B & Qwen4-35B-A3B):
- Zero-byte `accelerate.init_empty_weights()` meta-skeleton + single-layer prefix streaming (`0..K-1`).
- Detached Per-Chunk Leaf Head + Pre-Backward Reference Eviction (`15-25%` lower T=3 peak VRAM,
  skipping pure-prompt chunks, Sequence-Mean Dual Progressive Margin, clamped `(K+1)`-bucket KL).
- Fused BF16 Tensor-Core `lora_addmm` in eval/decode (`4x` fewer kernels) + `fuse_lora_pair_at_bind`.
- Horizon-Conditioned `(pass_idx, rem_idx = T - 1 - p)` WorkspaceEntry, `delta_rms_match`,
  50%-span `partial_anchor_dropout`, Phase-A `freeze_lora_steps` (with `A1` non-negative LR guard),
  `lora_rank = 0` pure zero-LoRA recurrence bridge (Qwen4-35B mode), and separate LoRA vs Entry grad clipping.
- `evaluate_multi_depth_nll` (`final_states_multi` + `stock_t1_cache` + `anchor_only` `state_gain`).
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import os
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_torch
from safetensors.torch import save_file as st_save_torch
from torch.utils.checkpoint import checkpoint as torch_ckpt

from ..config import ModelSpec, RunConfig, resolve_model_spec, validate_optimizer_value
from ..data import TokenizedExample
from ..loss import (
    DpoScoringSpec,
    ordered_pairs,
    torch_chunked_supervised_nll_sum,
    torch_dpo_pair_loss,
    torch_dpo_scores,
    torch_evaluate_row,
)
from ..optimizations import (
    StepRNGStreams,
    fuse_lora_pair_at_bind,
    lora_addmm,
    torch_chunked_seq_nll_and_topk,
    torch_detached_chunked_head_backward,
)
from ..quant_cache import LayerPingPongBuffer, PackedBoundaryCache
from ..quants import (
    TensorSensitivitySpec,
    classify_tensor_sensitivity,
    solve_rco_bit_allocation,
)
from ..shards import SafetensorsShardStreamer, bf16_u16_to_f32, f32_to_bf16_u16
from .base import StreamingBackend, load_warmstart


def _pack_lowbit_weight_gpu(
    w_f32: torch.Tensor,
    bits: int,
    group_size: int,
    target_device: torch.device,
    scale_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Bit-pack a 2D `[out, in]` weight matrix into `{2, 4, 8}`-bit `uint8` storage on `target_device`."""
    eff_bits = 2 if bits <= 2 else (4 if bits <= 4 else 8)
    flat = w_f32.reshape(-1)
    pad = (-flat.numel()) % group_size
    if pad:
        flat = F.pad(flat, (0, pad))
    groups = flat.reshape(-1, group_size)
    g_min = groups.amin(dim=1, keepdim=True)
    g_max = groups.amax(dim=1, keepdim=True)
    levels = float((1 << eff_bits) - 1)
    scales = torch.clamp((g_max - g_min) / levels, min=1e-8)
    q = torch.clamp(torch.round((groups - g_min) / scales), 0, int(levels)).to(torch.uint8)

    if eff_bits == 2:
        packed = (q[:, 0::4] & 0x03) | ((q[:, 1::4] & 0x03) << 2) | ((q[:, 2::4] & 0x03) << 4) | ((q[:, 3::4] & 0x03) << 6)
    elif eff_bits == 4:
        packed = (q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)
    else:
        packed = q

    return (
        packed.contiguous().to(target_device),
        scales.squeeze(1).to(device=target_device, dtype=scale_dtype).contiguous(),
        g_min.squeeze(1).to(device=target_device, dtype=scale_dtype).contiguous(),
        eff_bits,
    )


def _unpack_lowbit_weight_gpu(
    q_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    eff_bits: int,
    group_size: int,
    out_features: int,
    in_features: int,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Transiently unpack `{2, 4, 8}`-bit `uint8` weight blocks on-device without retaining in autograd."""
    num_groups = q_packed.shape[0]
    if eff_bits == 2:
        q = torch.empty((num_groups, group_size), dtype=compute_dtype, device=q_packed.device)
        q[:, 0::4] = (q_packed & 0x03).to(compute_dtype)
        q[:, 1::4] = ((q_packed >> 2) & 0x03).to(compute_dtype)
        q[:, 2::4] = ((q_packed >> 4) & 0x03).to(compute_dtype)
        q[:, 3::4] = ((q_packed >> 6) & 0x03).to(compute_dtype)
    elif eff_bits == 4:
        q = torch.empty((num_groups, group_size), dtype=compute_dtype, device=q_packed.device)
        q[:, 0::2] = (q_packed & 0x0F).to(compute_dtype)
        q[:, 1::2] = ((q_packed >> 4) & 0x0F).to(compute_dtype)
    else:
        q = q_packed.to(compute_dtype)

    w = (zeros.to(compute_dtype).unsqueeze(1) + scales.to(compute_dtype).unsqueeze(1) * q).reshape(-1)
    return w[: out_features * in_features].reshape(out_features, in_features)


class _PackedQuantLinearFn(torch.autograd.Function):
    """Autograd Function saving ONLY bit-packed `uint8` weights (`0` unpacked 16-bit weight retention!)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        q_packed: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        bias: torch.Tensor | None,
        eff_bits: int,
        group_size: int,
        out_features: int,
        in_features: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(q_packed, scales, zeros)
        ctx.eff_bits = eff_bits
        ctx.group_size = group_size
        ctx.out_features = out_features
        ctx.in_features = in_features
        w = _unpack_lowbit_weight_gpu(
            q_packed, scales, zeros, eff_bits, group_size, out_features, in_features, x.dtype
        )
        return F.linear(x, w, bias)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        q_packed, scales, zeros = ctx.saved_tensors
        w = _unpack_lowbit_weight_gpu(
            q_packed,
            scales,
            zeros,
            ctx.eff_bits,
            ctx.group_size,
            ctx.out_features,
            ctx.in_features,
            grad_output.dtype,
        )
        grad_x = grad_output.matmul(w)
        return grad_x, None, None, None, None, None, None, None, None


class TorchPackedQuantLinear(nn.Module):
    """True bit-packed `{2, 4, 8}`-bit frozen linear module (`3.2x-5.3x` lower GPU VRAM than BF16)."""

    def __init__(
        self,
        w_f32: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        bits: int,
        group_size: int = 32,
        target_device: torch.device,
        compute_dtype: torch.dtype,
    ):
        super().__init__()
        self.out_features, self.in_features = int(w_f32.shape[0]), int(w_f32.shape[1])
        self.group_size = int(group_size)
        scale_dt = torch.bfloat16 if compute_dtype == torch.bfloat16 else torch.float32
        q_p, sc, zr, eff_b = _pack_lowbit_weight_gpu(w_f32, bits, group_size, target_device, scale_dt)
        self.eff_bits = eff_b
        self.register_buffer("q_packed", q_p)
        self.register_buffer("scales", sc)
        self.register_buffer("zeros", zr)
        if bias is not None:
            self.register_buffer("bias", bias.to(device=target_device, dtype=compute_dtype))
        else:
            self.bias = None

    @property
    def device(self) -> torch.device:
        return self.q_packed.device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _PackedQuantLinearFn.apply(
            x,
            self.q_packed,
            self.scales,
            self.zeros,
            self.bias,
            self.eff_bits,
            self.group_size,
            self.out_features,
            self.in_features,
        )


class _StreamedLayerAutogradFn(torch.autograd.Function):
    """True $O(1)$-VRAM Two-Tier Layer Streamer: runs forward under `no_grad` + immediate `meta` eviction,
    and recomputes + backpropagates + evicts to `meta` one layer at a time during `.backward()`.
    """

    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,
        backend: Any,
        lidx: int,
        *trainable_params: torch.Tensor,
    ) -> torch.Tensor:
        ctx.backend = backend
        ctx.lidx = lidx
        ctx.save_for_backward(h.detach(), *trainable_params)
        layer = backend._layers_list()[lidx]
        # Function.forward runs without a tape, but this is still a training
        # pass. Save the RNGs at the first decoder operation, not at eviction.
        backend._materialize_unpinned_layer(lidx)
        try:
            ctx.cpu_rng = torch.get_rng_state()
            device = h.device
            if device.type != "cpu":
                ctx.device_rng = getattr(torch, device.type).get_rng_state(device)
            ctx.amp_dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else None
            return backend._run_decoder_layer(layer, h.detach(), use_grad_ckpt=False)
        finally:
            backend._evict_unpinned_layer(lidx)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        saved = ctx.saved_tensors
        h_saved = saved[0]
        params = saved[1:]
        backend = ctx.backend
        lidx = ctx.lidx
        layer = backend._layers_list()[lidx]

        backend._materialize_unpinned_layer(lidx)
        try:
            device = h_saved.device
            devices = [] if device.type == "cpu" else [device]
            # Recreate this invocation's dropout mask without advancing the
            # caller's RNG or rewinding later layers / the other DPO branch.
            with torch.random.fork_rng(devices=devices, device_type=device.type), torch.enable_grad():
                torch.set_rng_state(ctx.cpu_rng)
                if devices:
                    getattr(torch, device.type).set_rng_state(ctx.device_rng, device)
                h_req = h_saved.detach().requires_grad_(True)
                amp = nullcontext()
                if ctx.amp_dtype is not None or torch.is_autocast_enabled(device.type):
                    amp = torch.autocast(device.type, dtype=ctx.amp_dtype, enabled=ctx.amp_dtype is not None)
                with amp:
                    out = backend._run_decoder_layer(layer, h_req, use_grad_ckpt=False)
            inputs_for_grad = [h_req] + [p for p in params if p.requires_grad]
            grads = torch.autograd.grad(out, inputs_for_grad, grad_outputs=grad_out, allow_unused=True)
        finally:
            backend._evict_unpinned_layer(lidx)

        grad_h = grads[0]
        param_grads_iter = iter(grads[1:])
        param_grads = [next(param_grads_iter) if p.requires_grad else None for p in params]
        return (grad_h, None, None, *param_grads)


class _BrowserProjection(torch.autograd.Function):
    """A dense LoRA B projection with one optional browser contribution to dB."""

    @staticmethod
    def forward(ctx, z, b, stats):
        ctx.save_for_backward(z, b)
        ctx.stats = stats
        return F.linear(z, b)

    @staticmethod
    def backward(ctx, dy):
        from ..phone import MAX_ROWS, WIDTH, compute_tile

        z, b = ctx.saved_tensors
        dz = dy.matmul(b) if ctx.needs_input_grad[0] else None
        x = z.reshape(-1, b.shape[1])
        y = dy.reshape(-1, b.shape[0])
        # Only dispatch during backward. Checkpointing and streamed layers may
        # both replay the forward operation before their gradients are available.
        answer = None
        if len(x) and not ctx.stats["attempts"]:
            answer = compute_tile(
                x[-MAX_ROWS:].detach().cpu().numpy(),
                y[-MAX_ROWS:, :WIDTH].detach().contiguous().cpu().numpy(),
                ctx.stats,
            )
        if answer is None:
            return dz, y.T @ x, None

        # Browser computes Z.T @ dY. Torch stores B as [output, rank].
        first = torch.from_numpy(answer).to(device=x.device).T
        if len(x) > MAX_ROWS:
            first = first + y[:-MAX_ROWS, :WIDTH].T @ x[:-MAX_ROWS]
        if len(b) > WIDTH:
            first = torch.cat((first, y[:, WIDTH:].T @ x), dim=0)
        return dz, first, None


class _NativeProjection(torch.autograd.Function):
    """Local forward, LAN-sharded adapter VJP. The base path stays in PyTorch."""

    @staticmethod
    def forward(ctx, x, a, b, scale, request):
        ctx.save_for_backward(x, a, b)
        ctx.scale, ctx.request = scale, request
        delta = F.linear(F.linear(x, a), b) * scale
        if delta.dtype != torch.float32:
            raise ValueError("Native LoRA jobs require FP32 adapter math")
        return delta

    @staticmethod
    def backward(ctx, dy):
        from ..native_compute import lora_microbatch

        # Only the backward path may submit. Checkpointing and streamed layers
        # both rerun forward during backward, possibly after a no-grad prepass.
        x, a, b = ctx.saved_tensors
        broker, config, stats = ctx.request
        _, _, layer, target = stats["site"].split(".", 3)
        rows = x.numel() // x.shape[-1]
        result = lora_microbatch(
            broker,
            model=config.native_model,
            layer=int(layer),
            target=target,
            x=x.detach().reshape(rows, -1).cpu().numpy(),
            dy=dy.detach().reshape(rows, -1).cpu().numpy(),
            a=a.detach().T.cpu().numpy(),
            b=b.detach().T.cpu().numpy(),
            scale=ctx.scale,
            rows_per_job=config.native_rows,
            timeout=config.native_timeout,
            verify=config.native_verify,
        )
        stats["rows"] += rows
        stats["jobs"] += math.ceil(rows / config.native_rows)
        dx = torch.from_numpy(result["dx"]).reshape_as(x).to(x.device)
        da = torch.from_numpy(result["da"]).T.to(a.device)
        db = torch.from_numpy(result["db"]).T.to(b.device)
        return dx, da, db, None, None


class TorchLoRALinear(nn.Module):
    """LoRA wrapper with training FP32 master params & pre-folded BF16 Tensor-Core `lora_addmm` eval fast-path."""

    def __init__(
        self,
        base_linear: nn.Module,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        seed: int = 42,
    ):
        super().__init__()
        self.base_layer = base_linear
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        in_features = int(base_linear.in_features)
        out_features = int(base_linear.out_features)
        self.in_features = in_features
        self.out_features = out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(max(1, self.rank))
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.adapter_enabled = True
        self._phone_stats: dict[str, Any] | None = None
        self._native_request = None
        self._eval_cache: tuple[torch.Tensor, torch.Tensor] | None = None

        dev = getattr(base_linear, "device", None)
        if dev is None:
            first_t = next(base_linear.parameters(), None)
            if first_t is None:
                first_t = next(base_linear.buffers(), None)
            dev = first_t.device if first_t is not None else torch.device("cpu")
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        bound = 1.0 / math.sqrt(in_features)
        a_init = (torch.rand((self.rank, in_features), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * bound
        self.lora_A = nn.Parameter(a_init.to(dev))
        self.lora_B = nn.Parameter(torch.zeros((out_features, self.rank), dtype=torch.float32, device=dev))

    def invalidate_eval_cache(self) -> None:
        self._eval_cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if not self.adapter_enabled or self.rank <= 0:
            return base_out
        if not self.training:
            # Fused BF16/compute-dtype out-of-place addmm fast-path (4x fewer GPU kernels!)
            if self._eval_cache is None or self._eval_cache[0].device != base_out.device:
                a_in_r = self.lora_A.detach().T.to(device=base_out.device, dtype=base_out.dtype).contiguous()
                b_scaled = (
                    (self.lora_B.detach().float().T * self.scaling)
                    .to(device=base_out.device, dtype=base_out.dtype)
                    .contiguous()
                )
                self._eval_cache = (a_in_r, b_scaled)
            return lora_addmm(base_out, x, self._eval_cache[0], self._eval_cache[1])

        self._eval_cache = None
        x_f32 = self.dropout(x.to(torch.float32))
        if self._native_request is not None:
            delta = _NativeProjection.apply(
                x_f32, self.lora_A, self.lora_B, self.scaling, self._native_request
            )
            return base_out + delta.to(base_out.dtype)
        z = F.linear(x_f32, self.lora_A)
        if self._phone_stats is not None and z.dtype == self.lora_B.dtype == torch.float32:
            projected = _BrowserProjection.apply(z, self.lora_B, self._phone_stats)
        else:
            projected = F.linear(z, self.lora_B)
        delta = projected * self.scaling
        return base_out + delta.to(base_out.dtype)


def _browser_site(modules, target, step):
    from ..phone import MAX_RANK, WIDTH

    candidates = [
        (name, module) for name, module in modules.items()
        if 1 <= module.rank <= MAX_RANK and module.out_features >= WIDTH
        and module.lora_B.requires_grad
        and "experts" not in name.split(".")
        and (not target or name == target or name.endswith("." + target))
    ]
    return candidates[(step - 1) % len(candidates)] if candidates else ("", None)


def _native_site(modules, target, step):
    candidates = [
        (name, module)
        for name, module in modules.items()
        if module.rank > 0 and module.lora_A.requires_grad and module.lora_B.requires_grad
        and "experts" not in name.split(".")
        and (not target or name == target or name.endswith("." + target))
    ]
    if not candidates:
        raise ValueError(f"No trainable dense LoRA layer matches native_target={target!r}")
    return candidates[(step - 1) % len(candidates)]


class TorchWorkspaceEntry(nn.Module):
    """Horizon-conditioned `(pass_idx, rem_idx = T - 1 - p)` gated workspace entry (`T=1 == T=2 == T=3` at Step 0)."""

    def __init__(
        self,
        hidden_size: int,
        entry_rank: int = 64,
        max_passes: int = 4,
        delta_rms_match: bool = True,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.entry_rank = int(entry_rank)
        self.max_slots = max(2, int(max_passes))
        self.delta_rms_match = bool(delta_rms_match)

        # Base + horizon-conditioned (pass_idx, rem_idx) gate offsets — all zero-init for bit-exact Step-0 identity!
        self.gs = nn.Parameter(torch.zeros((1, 1, self.hidden_size), dtype=torch.float32, device=device))
        self.gm = nn.Parameter(torch.zeros((1, 1, self.hidden_size), dtype=torch.float32, device=device))
        self.gs_pass = nn.Parameter(torch.zeros((self.max_slots, 1, 1, self.hidden_size), dtype=torch.float32, device=device))
        self.gs_rem = nn.Parameter(torch.zeros((self.max_slots, 1, 1, self.hidden_size), dtype=torch.float32, device=device))
        self.gm_pass = nn.Parameter(torch.zeros((self.max_slots, 1, 1, self.hidden_size), dtype=torch.float32, device=device))
        self.gm_rem = nn.Parameter(torch.zeros((self.max_slots, 1, 1, self.hidden_size), dtype=torch.float32, device=device))

        self.proj_a = nn.Linear(2 * self.hidden_size, self.entry_rank, bias=False, device=device, dtype=torch.float32)
        self.proj_b = nn.Linear(self.entry_rank, self.hidden_size, bias=False, device=device, dtype=torch.float32)
        nn.init.normal_(self.proj_a.weight, std=1.0 / math.sqrt(2 * self.hidden_size))
        nn.init.normal_(self.proj_b.weight, std=1.0 / math.sqrt(self.entry_rank))

    def gate_parameters(self) -> list[nn.Parameter]:
        return [self.gs, self.gm, self.gs_pass, self.gs_rem, self.gm_pass, self.gm_rem]

    def mixer_parameters(self) -> list[nn.Parameter]:
        return list(self.proj_a.parameters()) + list(self.proj_b.parameters())

    def forward(
        self,
        anchor: torch.Tensor,
        prev_state: torch.Tensor,
        *,
        pass_idx: int = 1,
        total_passes: int = 2,
        anchor_only: bool = False,
        carry_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if anchor_only:
            # Used for `state_gain = nll_anchor_only - nll_T` (`A2` under delta_rms_match: gates forced to 0)
            return anchor

        orig_shape = anchor.shape
        p_slot = min(self.max_slots - 1, max(0, int(pass_idx) - 1))
        rem_slot = min(self.max_slots - 1, max(0, int(total_passes) - 1 - int(pass_idx)))

        a = anchor.reshape(orig_shape[0], orig_shape[1], -1).float()
        s = prev_state.reshape(orig_shape[0], orig_shape[1], -1).float()
        a_rms = torch.sqrt(torch.mean(a * a, dim=-1, keepdim=True) + 1e-6)
        s_rms = torch.sqrt(torch.mean(s * s, dim=-1, keepdim=True) + 1e-6)
        s_matched = s * (a_rms / s_rms)

        cat = torch.cat([s / s_rms, a / a_rms], dim=-1)
        delta = self.proj_b(self.proj_a(cat))
        if self.delta_rms_match:
            d_rms = torch.sqrt(torch.mean(delta * delta, dim=-1, keepdim=True) + 1e-6)
            delta = delta * (a_rms.detach() / d_rms)

        gs_eff = torch.tanh(self.gs + self.gs_pass[p_slot] + self.gs_rem[rem_slot])
        gm_eff = torch.tanh(self.gm + self.gm_pass[p_slot] + self.gm_rem[rem_slot])

        if carry_mask is not None:
            # Partial-span anchor dropout (`50%` spans forced to 1.0 so gs keeps direct grad on the other 50%!)
            cm = carry_mask.reshape(1, -1, 1).to(dtype=torch.float32, device=a.device)
            gs_eff = gs_eff * (1.0 - cm) + cm

        out = a + gs_eff * (s_matched - a) + gm_eff * delta
        return out.to(anchor.dtype).reshape(orig_shape)


def _select_torch_device() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda:0"), dt
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32


class TorchStreamingBackend(StreamingBackend):
    """Universal HuggingFace safetensors layer-streaming backend on PyTorch (CUDA / MPS / CPU)."""

    name = "torch"

    def __init__(
        self,
        model_path_or_id: str,
        *,
        evict_page_cache: bool = True,
        local_cache_dir: str | None = None,
        target_memory_gb: float | None = None,
        reserve_memory_gb: float | None = None,
    ):
        self.model_source = model_path_or_id
        self.target_memory_gb = target_memory_gb
        self.reserve_memory_gb = reserve_memory_gb
        self.device, self.compute_dtype = _select_torch_device()
        self.streamer = SafetensorsShardStreamer(
            model_path_or_id,
            local_cache_dir=local_cache_dir,
            evict_page_cache=evict_page_cache,
        )
        self.spec: ModelSpec = resolve_model_spec(str(self.streamer.model_dir))
        self.causal_lm: Any = None
        self.backbone: Any = None
        self.rotary_emb: Any = None
        self.layer_sig_params: set[str] = set()
        self.boundary_layer: int = 0
        self.pinned_layer_ids: set[int] = set()
        self.streamed_layer_store: dict[int, dict[str, Any]] = {}
        self.rco_bit_map: dict[str, int] = {}
        self.workspace_entry: TorchWorkspaceEntry | None = None
        self.loop_core_range: tuple[int, int] | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.lora_modules: dict[str, TorchLoRALinear] = {}
        self._native_broker = None
        self._lora_params: list[nn.Parameter] = []
        self._entry_params: list[nn.Parameter] = []
        self._rng_streams = StepRNGStreams(42)
        self._geometry: Any = None
        self._init_meta_skeleton()

    def _init_meta_skeleton(self) -> None:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM

        hf_cfg = AutoConfig.from_pretrained(str(self.streamer.model_dir), trust_remote_code=False)
        if hasattr(hf_cfg, "_attn_implementation"):
            hf_cfg._attn_implementation = "sdpa"
        hf_cfg.use_cache = False
        self.hf_cfg = hf_cfg
        self.text_cfg = getattr(hf_cfg, "text_config", hf_cfg)

        with init_empty_weights():
            try:
                self.causal_lm = AutoModelForCausalLM.from_config(hf_cfg)
            except ValueError:
                # Fallback to eager attention for architectures with custom sparse/compressed attention (`DeepseekV4`, etc.)
                hf_cfg._attn_implementation = "eager"
                if hasattr(self.text_cfg, "_attn_implementation"):
                    self.text_cfg._attn_implementation = "eager"
                self.causal_lm = AutoModelForCausalLM.from_config(hf_cfg)

        # Frozen decoder dropout must not randomize cached stock or donor scores.
        # LoRA dropout belongs to the adapters attached later, on the grad path only.
        self.causal_lm.eval()
        self.backbone = getattr(self.causal_lm, "model", getattr(self.causal_lm, "transformer", self.causal_lm))
        self._rotary_takes_layer_type = False
        if hasattr(self.backbone, "rotary_emb"):
            rot_cls = type(self.backbone.rotary_emb)
            try:
                self.rotary_emb = rot_cls(config=self.text_cfg, device=self.device)
            except TypeError:
                self.rotary_emb = rot_cls(self.text_cfg).to(self.device)
            self.backbone.rotary_emb = self.rotary_emb
            rot_sig = inspect.signature(self.rotary_emb.forward).parameters
            self._rotary_takes_layer_type = "layer_type" in rot_sig

        self._hc_mult = int(getattr(self.text_cfg, "hc_mult", 1) or 1)
        self._hc_count = int(getattr(self.text_cfg, "hc_count", 1) or 1)
        self._ple_layer_ids: set[int] = set(getattr(self.text_cfg, "ple_layer_ids", []) or [])

        layers = self._layers_list()
        if layers:
            self.layer_sig_params = set(inspect.signature(layers[0].forward).parameters.keys())

    def _layers_list(self) -> nn.ModuleList:
        for attr in ("layers", "h", "blocks"):
            if hasattr(self.backbone, attr):
                return getattr(self.backbone, attr)
        raise AttributeError(f"Could not locate decoder layers list on {type(self.backbone)}")

    def _embed_module(self) -> nn.Module:
        for attr in ("embed_tokens", "wte", "embeddings"):
            if hasattr(self.backbone, attr):
                return getattr(self.backbone, attr)
        return self.causal_lm.get_input_embeddings()

    def _norm_module(self) -> nn.Module:
        # Support DeepSeek-V4 (`hc_head` + `norm`), Qwen4-MoE (`hyper_connection_mixer`), and standard `norm`
        if hasattr(self.backbone, "hc_head") and hasattr(self.backbone, "norm"):
            if not hasattr(self, "_combined_hc_norm"):
                class _CombinedHCNorm(nn.Module):
                    def __init__(self, hc_head: nn.Module, norm: nn.Module):
                        super().__init__()
                        self.hc_head = hc_head
                        self.norm = norm

                    def forward(self, x: torch.Tensor) -> torch.Tensor:
                        return self.norm(self.hc_head(x))

                self._combined_hc_norm = _CombinedHCNorm(self.backbone.hc_head, self.backbone.norm)
            return self._combined_hc_norm
        if hasattr(self.backbone, "hyper_connection_mixer"):
            return getattr(self.backbone, "hyper_connection_mixer")
        for attr in ("norm", "final_layernorm", "ln_f"):
            if hasattr(self.backbone, attr):
                return getattr(self.backbone, attr)
        raise AttributeError(f"Could not locate final norm on {type(self.backbone)}")

    def _u16_to_torch_f32(self, u16: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(bf16_u16_to_f32(u16))

    def _u16_to_torch_tensor(
        self,
        u16: np.ndarray,
        *,
        target_device: torch.device | None = None,
        target_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        dev = self.device if target_device is None else target_device
        dt = self.compute_dtype if target_dtype is None else target_dtype
        if dt == torch.float32 and dev.type == "cpu":
            return torch.from_numpy(bf16_u16_to_f32(u16))
        contig = np.ascontiguousarray(u16, dtype=np.uint16)
        if not contig.flags.writeable:
            contig = contig.copy()
        bf16_cpu = torch.from_numpy(contig.view(np.int16)).view(torch.bfloat16)
        return bf16_cpu.to(device=dev, dtype=dt)

    @staticmethod
    def _torch_to_bf16_u16(tensor: torch.Tensor) -> np.ndarray:
        """Convert a Torch tensor to compact `uint16` BF16 bit-patterns with exact RNE + `0x7FC0` NaN parity."""
        t_cpu = tensor.detach().cpu()
        if t_cpu.dtype == torch.bfloat16:
            bf = t_cpu.contiguous()
            raw_u16 = bf.view(torch.int16).numpy().view(np.uint16)
            out = raw_u16.copy()
            if bool(torch.isnan(bf).any()):
                out[(out & np.uint16(0x7FFF)) > np.uint16(0x7F80)] = np.uint16(0x7FC0)
            return out
        return f32_to_bf16_u16(t_cpu.to(torch.float32).contiguous().numpy())

    def _get_cached_torch(self, cache: PackedBoundaryCache, ckey: str) -> torch.Tensor:
        u16 = cache.get_bf16_u16(ckey)
        return self._u16_to_torch_tensor(u16, target_device=self.device, target_dtype=self.compute_dtype).unsqueeze(0)

    @staticmethod
    def _reset_wrapped_submodules(module: nn.Module) -> None:
        """Unwrap `TorchLoRALinear` and `TorchPackedQuantLinear` back to `meta` `nn.Linear` for clean reuse."""
        lora_unwraps: list[tuple[nn.Module, str, nn.Module]] = []
        for sub_name, sub_mod in list(module.named_modules()):
            if not sub_name or not isinstance(sub_mod, TorchLoRALinear):
                continue
            parts = sub_name.split(".")
            parent = module
            for p in parts[:-1]:
                parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
            lora_unwraps.append((parent, parts[-1], sub_mod.base_layer))
        for parent, attr, base_mod in lora_unwraps:
            if attr.isdigit():
                parent[int(attr)] = base_mod
            else:
                setattr(parent, attr, base_mod)

        quant_unwraps: list[tuple[nn.Module, str, nn.Linear]] = []
        for sub_name, sub_mod in list(module.named_modules()):
            if not sub_name or not isinstance(sub_mod, TorchPackedQuantLinear):
                continue
            parts = sub_name.split(".")
            parent = module
            for p in parts[:-1]:
                parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
            meta_lin = nn.Linear(
                sub_mod.in_features,
                sub_mod.out_features,
                bias=(sub_mod.bias is not None),
                device="meta",
            )
            quant_unwraps.append((parent, parts[-1], meta_lin))
        for parent, attr, meta_lin in quant_unwraps:
            if attr.isdigit():
                parent[int(attr)] = meta_lin
            else:
                setattr(parent, attr, meta_lin)

    def _materialize_submodule_from_tensors(
        self,
        module: nn.Module,
        prefix_candidates: list[str],
        loaded_tensors: dict[str, np.ndarray],
        *,
        target_device: torch.device,
        rco_bits_for_key: dict[str, int] | None = None,
    ) -> None:
        from accelerate.utils import set_module_tensor_to_device

        # First replace eligible frozen `nn.Linear` submodules with true bit-packed `TorchPackedQuantLinear`!
        if rco_bits_for_key and target_device.type != "meta":
            packed_replacements: list[tuple[nn.Module, str, TorchPackedQuantLinear]] = []
            for sub_name, sub_mod in list(module.named_modules()):
                # Only pack plain 2D `nn.Linear` (not custom subclasses like `DeepseekV4GroupedLinear` with 3D bmm)
                if type(sub_mod) is not nn.Linear:
                    continue
                w_rel = f"{sub_name}.weight" if sub_name else "weight"
                b_rel = f"{sub_name}.bias" if sub_name else "bias"
                w_arr = None
                w_full = None
                b_arr = None
                for pref in prefix_candidates:
                    cand_w = f"{pref}.{w_rel}" if pref else w_rel
                    if cand_w in loaded_tensors:
                        w_arr = loaded_tensors[cand_w]
                        w_full = cand_w
                        cand_b = f"{pref}.{b_rel}" if pref else b_rel
                        b_arr = loaded_tensors.get(cand_b)
                        break
                if w_arr is None or w_full not in rco_bits_for_key:
                    continue
                bits = int(rco_bits_for_key[w_full])
                if bits >= 16:
                    continue
                w_f32 = self._u16_to_torch_f32(w_arr) if w_arr.dtype == np.uint16 else torch.from_numpy(w_arr.astype(np.float32))
                b_t = (
                    (self._u16_to_torch_f32(b_arr) if b_arr.dtype == np.uint16 else torch.from_numpy(b_arr.astype(np.float32)))
                    if b_arr is not None
                    else None
                )
                q_lin = TorchPackedQuantLinear(
                    w_f32,
                    b_t,
                    bits=bits,
                    group_size=32,
                    target_device=target_device,
                    compute_dtype=self.compute_dtype,
                )
                del w_f32
                if sub_name:
                    parts = sub_name.split(".")
                    parent = module
                    for p in parts[:-1]:
                        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
                    packed_replacements.append((parent, parts[-1], q_lin))
            for parent, attr, q_lin in packed_replacements:
                if attr.isdigit():
                    parent[int(attr)] = q_lin
                else:
                    setattr(parent, attr, q_lin)

        for rel_name, old_param in list(module.named_parameters(recurse=True)):
            matched_arr = None
            for pref in prefix_candidates:
                cand = f"{pref}.{rel_name}" if pref else rel_name
                if cand in loaded_tensors:
                    matched_arr = loaded_tensors[cand]
                    break
            if matched_arr is None:
                raise KeyError(f"Missing checkpoint weight for {rel_name} (tried prefixes {prefix_candidates})")
            # Explicitly pass `dtype=target_dt` so `accelerate` never upcasts `compute_dtype` back to `meta` float32!
            target_dt = self.compute_dtype if old_param.is_floating_point() else old_param.dtype
            if matched_arr.dtype == np.uint16:
                t = self._u16_to_torch_tensor(matched_arr, target_device=target_device, target_dtype=target_dt)
            else:
                src_arr = matched_arr if matched_arr.flags.writeable else matched_arr.copy()
                t = torch.from_numpy(src_arr).to(device=target_device, dtype=target_dt)
            set_module_tensor_to_device(module, rel_name, target_device, value=t, dtype=target_dt)

        for bname, buf in list(module.named_buffers(recurse=True)):
            if bname in ("q_packed", "scales", "zeros") or bname.endswith((".q_packed", ".scales", ".zeros")):
                continue
            buf_dt = self.compute_dtype if buf.is_floating_point() else buf.dtype
            matched_buf = None
            for pref in prefix_candidates:
                cand = f"{pref}.{bname}" if pref else bname
                if cand in loaded_tensors:
                    matched_buf = loaded_tensors[cand]
                    break
            if matched_buf is not None:
                if matched_buf.dtype == np.uint16:
                    bt = self._u16_to_torch_tensor(matched_buf, target_device=target_device, target_dtype=buf_dt)
                else:
                    src_buf = matched_buf if matched_buf.flags.writeable else matched_buf.copy()
                    bt = torch.from_numpy(src_buf).to(device=target_device, dtype=buf_dt)
                set_module_tensor_to_device(module, bname, target_device, value=bt, dtype=buf_dt)
            elif buf.is_meta:
                zeros = torch.zeros(buf.shape, dtype=buf_dt, device=target_device)
                set_module_tensor_to_device(module, bname, target_device, value=zeros, dtype=buf_dt)
            elif buf.device != target_device or buf.dtype != buf_dt:
                moved = buf.to(device=target_device, dtype=buf_dt)
                set_module_tensor_to_device(module, bname, target_device, value=moved, dtype=buf_dt)

    def _load_compact_u16_dict(self, keys: list[str]) -> dict[str, np.ndarray]:
        """Load tensors in compact 2-byte `uint16` BF16 (`2 B/param`, half the RAM of `float32`)."""
        return dict(self.streamer.iter_tensors_bf16_u16(keys))

    def _evict_module_to_meta(self, module: nn.Module) -> None:
        module.to("meta")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _run_decoder_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        *,
        use_grad_ckpt: bool = False,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        batch_sz = hidden_states.shape[0]
        pos_ids_2d = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0)

        # Handle DeepSeek-V4 dual RoPE (`layer_type="main"|"compress"`) and Qwen4-MoE 3D MRoPE `(3, B, S)`
        pos_ids: torch.Tensor = pos_ids_2d
        pos_emb: Any = None
        if self.rotary_emb is not None:
            ref_h = hidden_states[:, :, 0, :] if hidden_states.ndim == 4 else hidden_states
            if self._rotary_takes_layer_type:
                pos_emb = {
                    "main": self.rotary_emb(ref_h, position_ids=pos_ids_2d, layer_type="main"),
                    "compress": self.rotary_emb(ref_h, position_ids=pos_ids_2d, layer_type="compress"),
                }
            elif self._hc_count > 1 or "ple_input_ids" in self.layer_sig_params:
                pos_ids = pos_ids_2d.unsqueeze(0).expand(3, batch_sz, -1)
                pos_emb = self.rotary_emb(ref_h[..., : self.spec.hidden_size], pos_ids)
            else:
                pos_emb = self.rotary_emb(ref_h, pos_ids_2d)

        def _invoke(h: torch.Tensor) -> torch.Tensor:
            kwargs: dict[str, Any] = {}
            if "attention_mask" in self.layer_sig_params:
                if self._rotary_takes_layer_type:
                    # DeepSeek-V4 expects `dict` causal_mask_mapping (`sliding_attention` / `compression`)
                    kwargs["attention_mask"] = {"sliding_attention": None, "compression": None}
                else:
                    kwargs["attention_mask"] = None
            if "conv_mask" in self.layer_sig_params:
                kwargs["conv_mask"] = None
            if "position_ids" in self.layer_sig_params:
                kwargs["position_ids"] = pos_ids
            if pos_emb is not None and "position_embeddings" in self.layer_sig_params:
                kwargs["position_embeddings"] = pos_emb
            if "input_ids" in self.layer_sig_params and input_ids is not None:
                kwargs["input_ids"] = input_ids
            if "ple_input_ids" in self.layer_sig_params:
                kwargs["ple_input_ids"] = input_ids
            if "use_cache" in self.layer_sig_params:
                kwargs["use_cache"] = False
            out = layer(h, **kwargs)
            return out[0] if isinstance(out, tuple) else out

        if use_grad_ckpt and torch.is_grad_enabled() and hidden_states.requires_grad:
            return torch_ckpt(_invoke, hidden_states, use_reentrant=False)
        return _invoke(hidden_states)

    def precache_prefix(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        boundary_layer: int,
        *,
        purge_during_stream: bool = False,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        uncached: dict[str, TokenizedExample] = {}
        for ex in examples:
            if not cache.has(ex.cache_key):
                uncached[ex.cache_key] = ex

        if not uncached:
            return {"newly_cached": 0, "reused": len(examples), "boundary_layer": boundary_layer, "purged_shards": []}

        work_buf = LayerPingPongBuffer(cache.dir / ".tmp_pingpong")
        layers = self._layers_list()
        total_stages = boundary_layer + 1
        purged_during: list[str] = []

        try:
            with torch.no_grad():
                emb_mod = self._embed_module()
                emb_tensors = self._load_compact_u16_dict(self.streamer.keys_for_non_layer("embed"))
                self._materialize_submodule_from_tensors(
                    emb_mod,
                    ["model.embed_tokens", "transformer.wte", "embed_tokens", ""],
                    emb_tensors,
                    target_device=self.device,
                )
                del emb_tensors

                for ckey, ex in uncached.items():
                    ids = torch.tensor([ex.input_ids], dtype=torch.long, device=self.device)
                    h0_t = emb_mod(ids)
                    if self._hc_mult > 1 and hasattr(self.backbone, "hc_head"):
                        h0_t = h0_t.unsqueeze(2).expand(-1, -1, self._hc_mult, -1).contiguous()
                    elif self._hc_count > 1 and hasattr(self.backbone, "hyper_connection_mixer"):
                        h0_t = h0_t.repeat(1, 1, self._hc_count)
                    work_buf.write_u16(ckey, self._torch_to_bf16_u16(h0_t.squeeze(0)))

                self._evict_module_to_meta(emb_mod)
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
                        }
                    )

                ids_map = {
                    ckey: torch.tensor([ex.input_ids], dtype=torch.long, device=self.device)
                    for ckey, ex in uncached.items()
                }
                for lidx in range(boundary_layer):
                    layer = layers[lidx]
                    ltensors = self._load_compact_u16_dict(self.streamer.keys_for_layer(lidx))
                    self._materialize_submodule_from_tensors(
                        layer,
                        [f"model.layers.{lidx}", f"transformer.h.{lidx}", f"layers.{lidx}", f"blocks.{lidx}"],
                        ltensors,
                        target_device=self.device,
                    )
                    del ltensors
                    layer.eval()

                    for ckey in uncached:
                        h_t = self._u16_to_torch_tensor(work_buf.read_u16(ckey)).unsqueeze(0)
                        h_out = self._run_decoder_layer(layer, h_t, use_grad_ckpt=False, input_ids=ids_map[ckey])
                        work_buf.write_u16(ckey, self._torch_to_bf16_u16(h_out.squeeze(0)))

                    self._evict_module_to_meta(layer)
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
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
                                "total_stages": total_stages,
                                "rows": len(uncached),
                                "active_memory_gb": self.active_memory_gb(),
                            }
                        )
                del ids_map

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
        }

    def setup_suffix(self, boundary_layer: int, config: RunConfig) -> dict[str, Any]:
        if config.objective == "dpo" and config.train_full_suffix:
            raise ValueError("Torch DPO cannot checkpoint train_full_suffix; use LoRA instead")
        self.boundary_layer = int(boundary_layer)
        self._rng_streams = StepRNGStreams(config.seed)
        layers = self._layers_list()
        n_layers = len(layers)
        suffix_ids = list(range(boundary_layer, n_layers))

        # Cleanly unwrap any previously attached TorchLoRALinear / TorchPackedQuantLinear so
        # back-to-back rapid-tuning trials can reuse this backend instance safely.
        self.lora_modules.clear()
        self._lora_params = []
        self._entry_params = []
        self.optimizer = None
        for idx, blk in enumerate(layers):
            self._reset_wrapped_submodules(blk)
            if idx < boundary_layer:
                self._evict_module_to_meta(blk)

        self.rco_bit_map = {}
        if config.quant_mode in ("gsq_rco", "nf4", "mxfp4", "fp8", "int8") and not config.train_full_suffix:
            if config.quant_mode == "gsq_rco":
                target_bpw, max_b = config.rco_target_bpw, 8
            elif config.quant_mode in ("fp8", "int8"):
                target_bpw, max_b = 8.0, 8
            else:
                target_bpw, max_b = 4.25, 4
            specs: list[TensorSensitivitySpec] = []
            for lidx in suffix_ids:
                for k in self.streamer.keys_for_layer(lidx):
                    if not k.endswith(".weight"):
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

        pin_count = config.pin_suffix_layers if config.pin_suffix_layers is not None else len(suffix_ids)
        pin_count = max(1, min(len(suffix_ids), int(pin_count)))
        self.pinned_layer_ids = set(suffix_ids[-pin_count:])
        self.streamed_layer_store.clear()

        for lidx in suffix_ids:
            # Load in compact 2-byte BF16 (`16 bpw`), never 4-byte float32 (`32 bpw`)!
            ltensors = self._load_compact_u16_dict(self.streamer.keys_for_layer(lidx))
            if lidx in self.pinned_layer_ids:
                self._materialize_submodule_from_tensors(
                    layers[lidx],
                    [f"model.layers.{lidx}", f"transformer.h.{lidx}", f"layers.{lidx}", f"blocks.{lidx}"],
                    ltensors,
                    target_device=self.device,
                    rco_bits_for_key=self.rco_bit_map or None,
                )
                del ltensors
            else:
                self.streamed_layer_store[lidx] = ltensors
                self._materialize_submodule_from_tensors(
                    layers[lidx],
                    [f"model.layers.{lidx}", f"transformer.h.{lidx}", f"layers.{lidx}", f"blocks.{lidx}"],
                    ltensors,
                    target_device=torch.device("cpu"),
                    rco_bits_for_key=None,
                )

        norm_mod = self._norm_module()
        norm_tensors = self._load_compact_u16_dict(self.streamer.keys_for_non_layer("norm"))
        if hasattr(self.backbone, "hc_head") and hasattr(self.backbone, "norm"):
            self._materialize_submodule_from_tensors(
                self.backbone.hc_head, ["model.hc_head", "hc_head", ""], norm_tensors, target_device=self.device
            )
            self._materialize_submodule_from_tensors(
                self.backbone.norm, ["model.norm", "norm", ""], norm_tensors, target_device=self.device
            )
        else:
            self._materialize_submodule_from_tensors(
                norm_mod,
                ["model.hyper_connection_mixer", "hyper_connection_mixer", "model.norm", "transformer.ln_f", "norm", ""],
                norm_tensors,
                target_device=self.device,
            )
        del norm_tensors

        head_keys = self.streamer.keys_for_non_layer("head")
        if head_keys:
            head_tensors = self._load_compact_u16_dict(head_keys)
            self._materialize_submodule_from_tensors(
                self.causal_lm.lm_head, ["lm_head", "head", ""], head_tensors, target_device=self.device
            )
            del head_tensors
        else:
            emb_tensors = self._load_compact_u16_dict(self.streamer.keys_for_non_layer("embed"))
            first_w = next(iter(emb_tensors.values()))
            self._materialize_submodule_from_tensors(
                self.causal_lm.lm_head, [""], {"weight": first_w}, target_device=self.device
            )
            del emb_tensors

        for p in self.causal_lm.parameters():
            p.requires_grad_(False)

        freeze_tail = max(0, int(config.freeze_readout_layers))
        adapt_end = max(boundary_layer + 1, n_layers - freeze_tail)
        adapt_ids = list(range(boundary_layer, adapt_end))
        requested_lora_layers = set(config.lora_layers) if config.lora_layers is not None else None
        if requested_lora_layers is not None:
            if any(i < boundary_layer or i >= adapt_end for i in requested_lora_layers):
                raise ValueError(
                    f"Requested lora_layers {sorted(requested_lora_layers)} must fall within trainable suffix "
                    f"[{boundary_layer}, {adapt_end - 1}]"
                )
            adapt_ids = [i for i in adapt_ids if i in requested_lora_layers]

        mixer_params: list[nn.Parameter] = []
        gate_params: list[nn.Parameter] = []

        if config.train_full_suffix:
            for lidx in adapt_ids:
                for p in layers[lidx].parameters():
                    p.requires_grad_(True)
                    self._lora_params.append(p)
            for lidx in suffix_ids:
                if lidx not in self.pinned_layer_ids and lidx not in adapt_ids:
                    layers[lidx].to("meta")
        elif config.lora_rank > 0:
            # Skip LoRA injection cleanly when lora_rank == 0 (Qwen4-35B pure zero-LoRA bridge mode!)
            targets = set(config.target_modules)
            adapted_layer_set: set[int] = set()
            for lidx in suffix_ids:
                layer = layers[lidx]
                if lidx in adapt_ids:
                    replacements: list[tuple[nn.Module, str, TorchLoRALinear, str]] = []
                    for sub_name, sub_mod in layer.named_modules():
                        if not isinstance(sub_mod, (nn.Linear, TorchPackedQuantLinear)):
                            continue
                        leaf = sub_name.split(".")[-1]
                        if targets and leaf not in targets and "all" not in targets:
                            continue
                        parent = layer
                        parts = sub_name.split(".")
                        for part in parts[:-1]:
                            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
                        full_key = f"model.layers.{lidx}.{sub_name}"
                        wrapped = TorchLoRALinear(
                            sub_mod,
                            rank=config.lora_rank,
                            alpha=config.lora_alpha,
                            dropout=config.lora_dropout,
                            seed=config.seed + lidx * 97 + len(replacements),
                        )
                        if lidx not in self.pinned_layer_ids:
                            wrapped.lora_A = nn.Parameter(wrapped.lora_A.data.to(self.device))
                            wrapped.lora_B = nn.Parameter(wrapped.lora_B.data.to(self.device))
                        replacements.append((parent, parts[-1], wrapped, full_key))

                    for parent, attr, wrapped, full_key in replacements:
                        if attr.isdigit():
                            parent[int(attr)] = wrapped
                        else:
                            setattr(parent, attr, wrapped)
                        self.lora_modules[full_key] = wrapped
                        self._lora_params.extend([wrapped.lora_A, wrapped.lora_B])
                        adapted_layer_set.add(lidx)

                if lidx not in self.pinned_layer_ids:
                    wrapped_bases = {
                        sub_mod.base_layer for sub_mod in layer.modules() if isinstance(sub_mod, TorchLoRALinear)
                    }
                    for sub_mod in layer.modules():
                        if isinstance(sub_mod, TorchLoRALinear):
                            sub_mod.base_layer.to("meta")
                        elif isinstance(sub_mod, (nn.Linear, TorchPackedQuantLinear)) and sub_mod not in wrapped_bases:
                            sub_mod.to("meta")
                    for p in layer.parameters():
                        if not p.is_meta and p.device != self.device:
                            p.data = p.data.to(self.device)

            if requested_lora_layers is not None and adapted_layer_set != requested_lora_layers:
                raise ValueError("Some requested layers have no matching LoRA projections")
            if config.objective == "sft" and not self.lora_modules:
                raise ValueError("No trainable LoRA sites matched the requested suffix and target modules")
        else:
            # Unpinned layers in zero-LoRA mode still need meta eviction on CPU copies
            for lidx in suffix_ids:
                if lidx not in self.pinned_layer_ids:
                    layers[lidx].to("meta")

        self.workspace_entry = None
        self.loop_core_range = None
        if config.objective == "looped_sft":
            if config.loop_core_span:
                c0, c1 = [int(x.strip()) for x in config.loop_core_span.split("-")]
            else:
                span = max(1, (n_layers - boundary_layer - freeze_tail) // 2)
                c0 = boundary_layer
                c1 = min(n_layers - 1, boundary_layer + span - 1)
            self.loop_core_range = (max(boundary_layer, c0), min(n_layers - 1, c1))
            entry_r = max(32, config.lora_rank * 4) if config.lora_rank > 0 else 128
            entry_width = self.spec.boundary_width
            self.workspace_entry = TorchWorkspaceEntry(
                entry_width,
                entry_rank=entry_r,
                max_passes=max(4, config.max_train_passes + 1),
                delta_rms_match=config.delta_rms_match,
                device=self.device,
            )
            gate_params.extend(self.workspace_entry.gate_parameters())
            mixer_params.extend(self.workspace_entry.mixer_parameters())
            self._entry_params.extend(gate_params + mixer_params)

        param_groups: list[dict[str, Any]] = []
        if self._lora_params:
            param_groups.append(
                {
                    "name": "lora",
                    "params": self._lora_params,
                    "lr": config.learning_rate,
                    "weight_decay": config.weight_decay,
                }
            )
        if mixer_params:
            param_groups.append(
                {
                    "name": "entry_mixer",
                    "params": mixer_params,
                    "lr": config.learning_rate,
                    "weight_decay": config.weight_decay,
                }
            )
        if gate_params:
            param_groups.append(
                {
                    "name": "entry_gates",
                    "params": gate_params,
                    "lr": config.learning_rate * config.gate_lr_mult,
                    "weight_decay": 0.0,  # Zero weight decay on gates!
                }
            )

        self.optimizer = torch.optim.AdamW(param_groups)
        self.reset_geometry_state(config)
        total_trainable = sum(p.numel() for g in param_groups for p in g["params"])
        return {
            "backend": "torch",
            "device": str(self.device),
            "dtype": str(self.compute_dtype),
            "boundary_layer": boundary_layer,
            "pinned_suffix_layers": len(self.pinned_layer_ids),
            "streamed_suffix_layers": len(self.streamed_layer_store),
            "trainable_params": int(total_trainable),
            "lora_sites": len(self.lora_modules),
            "zero_lora_bridge": (config.objective == "looped_sft" and config.lora_rank == 0),
            "rco_allocated_tensors": len(self.rco_bit_map),
            "loop_core_range": self.loop_core_range,
        }

    def warmstart_weights(self, donor_path: str | Path) -> dict[str, Any]:
        """Load matching LoRA (PEFT/Torch or transposed MLX/Sushi) and WorkspaceEntry tensors, failing closed on 0 copies."""
        dp = Path(donor_path).expanduser()
        tensors = load_warmstart(dp, "torch", st_load_torch, include_workspace=self.workspace_entry is not None)
        copied = 0
        skipped_missing: list[str] = []
        skipped_shape: list[str] = []
        updates = []
        for key, mod in self.lora_modules.items():
            ta, tb = tensors.get(f"{key}.lora_a"), tensors.get(f"{key}.lora_b")
            if ta is None or tb is None:
                skipped_missing.append(key)
            elif ta.shape != mod.lora_A.shape or tb.shape != mod.lora_B.shape:
                skipped_shape.append(f"{key}: donor {(ta.shape, tb.shape)} != target {(mod.lora_A.shape, mod.lora_B.shape)}")
            else:
                updates.append((mod, ta, tb))
        if skipped_missing or skipped_shape:
            detail = "matched 0 trainable tensors" if not updates else "incomplete layer mapping"
            raise ValueError(f"Warmstart donor {dp} {detail}: missing={skipped_missing[:4]}, shape mismatches={skipped_shape[:4]}")
        with torch.no_grad():
            for mod, ta, tb in updates:
                mod.lora_A.copy_(ta.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(tb.to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
                mod.invalidate_eval_cache()
                copied += 2

            if self.workspace_entry is not None:
                entry_sd = dict(self.workspace_entry.named_parameters())
                entry_sd.update(dict(self.workspace_entry.named_buffers()))
                mlx_to_torch_entry = {
                    "gates.gs": "gs",
                    "gates.gm": "gm",
                    "gates.gs_pass": "gs_pass",
                    "gates.gm_pass": "gm_pass",
                    "gates.gs_rem": "gs_rem",
                    "gates.gm_rem": "gm_rem",
                    "mixer.norm_anchor.weight": "norm_anchor.weight",
                    "mixer.norm_state.weight": "norm_state.weight",
                    "mixer.down_proj.weight": "down_proj.weight",
                    "mixer.up_proj.weight": "up_proj.weight",
                }
                normalized_entry: dict[str, torch.Tensor] = {}
                for tk, tv in tensors.items():
                    short = tk[len("workspace_entry.") :] if tk.startswith("workspace_entry.") else tk
                    mapped = mlx_to_torch_entry.get(short, short)
                    if mapped in entry_sd:
                        normalized_entry.setdefault(mapped, tv)
                for p_name, target_p in self.workspace_entry.named_parameters():
                    cand_t = normalized_entry.get(p_name)
                    if cand_t is None:
                        skipped_missing.append(f"workspace_entry.{p_name}")
                        continue
                    if tuple(cand_t.shape) != tuple(target_p.shape):
                        skipped_shape.append(
                            f"workspace_entry.{p_name}: donor {tuple(cand_t.shape)} != target {tuple(target_p.shape)}"
                        )
                        continue
                    target_p.copy_(cand_t.to(device=target_p.device, dtype=target_p.dtype))
                    copied += 1

        has_trainable_targets = bool(self.lora_modules) or (self.workspace_entry is not None)
        if has_trainable_targets and copied == 0:
            raise ValueError(
                f"Warmstart donor {dp} matched 0 trainable tensors "
                f"(missing={len(skipped_missing)}, shape_mismatches={skipped_shape[:4]})"
            )
        return {
            "donor": str(dp),
            "copied": copied,
            "copied_tensors": copied,
            "skipped_missing": len(skipped_missing),
            "skipped_missing_sites": len(skipped_missing),
            "skipped_shape_mismatch": skipped_shape,
        }

    def _set_adapters_enabled(self, enabled: bool) -> None:
        for mod in self.lora_modules.values():
            mod.adapter_enabled = enabled

    @contextmanager
    def _adapter_inference(self):
        # Only switch LoRA sites: the frozen backbone stays in eval mode.
        training = [m for m in self.lora_modules.values() if m.training]
        try:
            for module in training:
                module.training = False
            with torch.no_grad():
                yield
        finally:
            for module in training:
                module.training = True

    def _materialize_unpinned_layer(self, lidx: int) -> None:
        layer = self._layers_list()[lidx]
        ltensors = self.streamed_layer_store[lidx]
        if self.lora_modules:
            wrapped_bases = {m.base_layer for m in layer.modules() if isinstance(m, TorchLoRALinear)}
            for sub_name, sub_mod in layer.named_modules():
                if isinstance(sub_mod, TorchLoRALinear):
                    self._materialize_submodule_from_tensors(
                        sub_mod.base_layer,
                        [f"model.layers.{lidx}.{sub_name}", f"layers.{lidx}.{sub_name}"],
                        ltensors,
                        target_device=self.device,
                        rco_bits_for_key=None,
                    )
                elif isinstance(sub_mod, nn.Linear) and sub_mod not in wrapped_bases:
                    self._materialize_submodule_from_tensors(
                        sub_mod,
                        [f"model.layers.{lidx}.{sub_name}", f"layers.{lidx}.{sub_name}"],
                        ltensors,
                        target_device=self.device,
                        rco_bits_for_key=None,
                    )
        else:
            self._materialize_submodule_from_tensors(
                layer,
                [f"model.layers.{lidx}", f"transformer.h.{lidx}", f"layers.{lidx}", f"blocks.{lidx}"],
                ltensors,
                target_device=self.device,
                rco_bits_for_key=None,
            )

    def _evict_unpinned_layer(self, lidx: int) -> None:
        layer = self._layers_list()[lidx]
        if self.lora_modules:
            wrapped_bases = {m.base_layer for m in layer.modules() if isinstance(m, TorchLoRALinear)}
            for sub_mod in layer.modules():
                if isinstance(sub_mod, TorchLoRALinear):
                    sub_mod.base_layer.to("meta")
                elif isinstance(sub_mod, nn.Linear) and sub_mod not in wrapped_bases:
                    sub_mod.to("meta")
        else:
            layer.to("meta")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _forward_single_layer_suffix(self, lidx: int, h: torch.Tensor, *, use_ckpt: bool) -> torch.Tensor:
        layer = self._layers_list()[lidx]
        if lidx in self.pinned_layer_ids:
            return self._run_decoder_layer(layer, h, use_grad_ckpt=use_ckpt)

        if torch.is_grad_enabled() and (h.requires_grad or any(p.requires_grad for p in layer.parameters())):
            layer_trainable = [p for p in layer.parameters() if not p.is_meta and p.requires_grad]
            h_in = h if h.requires_grad else h.detach().requires_grad_(True)
            return _StreamedLayerAutogradFn.apply(h_in, self, lidx, *layer_trainable)

        self._materialize_unpinned_layer(lidx)
        try:
            return self._run_decoder_layer(layer, h, use_grad_ckpt=False)
        finally:
            self._evict_unpinned_layer(lidx)

    def _forward_suffix_pre_norm(
        self,
        h_boundary: torch.Tensor,
        *,
        use_ckpt: bool = True,
        loop_passes: int = 1,
        anchor_only: bool = False,
        carry_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward through suffix layers `K..N-1` returning hidden state BEFORE `final_norm`."""
        layers = self._layers_list()
        n_layers = len(layers)

        if self.loop_core_range is None or loop_passes <= 1 or self.workspace_entry is None:
            h = h_boundary
            for lidx in range(self.boundary_layer, n_layers):
                h = self._forward_single_layer_suffix(lidx, h, use_ckpt=use_ckpt)
            return h

        c0, c1 = self.loop_core_range
        h = h_boundary
        for lidx in range(self.boundary_layer, c0):
            h = self._forward_single_layer_suffix(lidx, h, use_ckpt=use_ckpt)
        anchor = h
        state = anchor
        for p in range(loop_passes):
            if p >= 1:
                orig_shape = state.shape
                a_flat = anchor.reshape(orig_shape[0], orig_shape[1], -1)
                s_flat = state.reshape(orig_shape[0], orig_shape[1], -1)
                mixed_flat = self.workspace_entry(
                    a_flat,
                    s_flat,
                    pass_idx=p,
                    total_passes=loop_passes,
                    anchor_only=anchor_only,
                    carry_mask=carry_mask,
                )
                state = mixed_flat.reshape(orig_shape)
            for lidx in range(c0, c1 + 1):
                state = self._forward_single_layer_suffix(lidx, state, use_ckpt=use_ckpt)
        for lidx in range(c1 + 1, n_layers):
            state = self._forward_single_layer_suffix(lidx, state, use_ckpt=use_ckpt)
        return state

    def _build_partial_carry_mask(self, seq_len: int, step: int, row_idx: int, config: RunConfig) -> torch.Tensor | None:
        if config.anchor_dropout <= 0.0:
            return None
        drng = self._rng_streams.dropout_rng(step * 31 + row_idx)
        if drng.random() >= config.anchor_dropout:
            return None
        if not config.partial_anchor_dropout or seq_len < 4:
            return torch.ones((seq_len,), dtype=torch.float32, device=self.device)
        # Force state carry on a contiguous 50% token span so gs retains direct gradient on the other 50%!
        span_len = max(1, seq_len // 2)
        start = drng.randint(0, seq_len - span_len)
        mask = torch.zeros((seq_len,), dtype=torch.float32, device=self.device)
        mask[start : start + span_len] = 1.0
        return mask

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
        assert self.optimizer is not None
        lr, lora_lr, gate_lr = config.optimizer_rates(step, total_steps)
        rates = {"lora": lora_lr, "entry_gates": gate_lr}
        for group in self.optimizer.param_groups:
            # Restored AdamW groups carry their own decay independent of config.
            decay = group.get("weight_decay", 0.0)
            group_lr = rates.get(group.get("name"), lr)
            validate_optimizer_value("optimizer weight_decay", decay)
            validate_optimizer_value("effective learning_rate * weight_decay", group_lr * decay)
        norm_mod = self._norm_module()
        self._set_adapters_enabled(True)
        self.optimizer.zero_grad(set_to_none=True)

        phone_stats = {"attempts": 0, "accepted": 0, "site": ""}
        phone_module = None
        native_module = native_stats = None
        if getattr(config, "native_workspace", None):
            from ..native_hub import Broker

            if (config.backend != "torch" or config.objective != "sft" or config.phone_gradient
                    or config.train_full_suffix or config.lora_dropout):
                raise ValueError("Native gradients require ordinary Torch LoRA SFT without dropout or browser tiles")
            site, selected = _native_site(self.lora_modules, config.native_target, step)
            native_stats = dict(site=site, rows=0, jobs=0, verified=config.native_verify)
            if lr > 0 and step > config.freeze_lora_steps:
                workspace = Path(config.native_workspace).expanduser().resolve()
                if self._native_broker is None or self._native_broker.workspace != workspace:
                    self._native_broker = Broker(workspace)
                native_module = selected
        if (config.phone_gradient and config.objective == "sft" and lr > 0
                and step > config.freeze_lora_steps):
            phone_stats["site"], phone_module = _browser_site(
                self.lora_modules, config.phone_target, step
            )

        total_loss_val = 0.0
        total_kl_val = 0.0
        total_margin_val = 0.0
        total_tokens = 0

        if config.objective == "dpo":
            pairs = ordered_pairs(batch)
            if not pairs:
                raise ValueError("DPO training requires at least one complete pair")
            spec = DpoScoringSpec.from_config(config)
            denom = len(pairs)

            def score(ex: TokenizedExample) -> tuple[torch.Tensor, torch.Tensor]:
                h = self._get_cached_torch(cache, ex.cache_key).requires_grad_(True)
                hidden = norm_mod(self._forward_suffix_pre_norm(h, use_ckpt=config.grad_checkpoint))
                return torch_dpo_scores(
                    hidden, ex, self.causal_lm.lm_head, spec, chunk_tokens=config.ce_chunk_tokens
                )

            for ex_c, ex_r in pairs:
                ref_c, ref_r = self.reference_scores([ex_c, ex_r], cache, chunk_tokens=config.ce_chunk_tokens)
                score_c, anchor_c = score(ex_c)
                score_r, _ = score(ex_r)
                loss, margin = torch_dpo_pair_loss(spec, score_c, score_r, ref_c, ref_r, anchor_c)
                (loss / denom).backward()
                total_loss_val += loss.detach().item() / denom
                total_margin_val += margin / denom
                total_tokens += ex_c.supervised_tokens + ex_r.supervised_tokens
        else:
            denom = max(1, len(batch))
            depth = int(sampled_depth) if sampled_depth is not None else (2 if config.objective == "looped_sft" else 1)

            for r_idx, ex in enumerate(batch):
                h_in = self._get_cached_torch(cache, ex.cache_key)
                lbl = torch.tensor([ex.labels], dtype=torch.long, device=self.device)
                targets = lbl[:, 1:]

                L_d1 = None
                L_prev = None
                tk_vals_d1 = None
                tk_idx_d1 = None

                # Pre-Backward Reference Eviction (`LOOP_VRAM` §1): compute compact reference targets
                # in `no_grad` and delete `h_d1` / `h_prev` BEFORE running Pass `T` with autograd!
                if config.objective == "looped_sft" and depth >= 2 and (config.kl_weight > 0.0 or config.prog_margin_w > 0.0):
                    with self._adapter_inference():
                        self._set_adapters_enabled(False)
                        h_d1_pre = self._forward_suffix_pre_norm(h_in, use_ckpt=False, loop_passes=1)
                        self._set_adapters_enabled(True)
                        L_d1, tk_vals_d1, tk_idx_d1, _ = torch_chunked_seq_nll_and_topk(
                            h_d1_pre[:, :-1],
                            targets,
                            self.causal_lm.lm_head,
                            norm_mod,
                            chunk_size=config.ce_chunk_tokens,
                            topk=config.kl_topk if config.kl_weight > 0.0 else 0,
                        )
                        del h_d1_pre
                        if depth >= 3 and config.prog_margin_w > 0.0:
                            h_prev_pre = self._forward_suffix_pre_norm(h_in, use_ckpt=False, loop_passes=depth - 1)
                            L_prev, _, _, _ = torch_chunked_seq_nll_and_topk(
                                h_prev_pre[:, :-1],
                                targets,
                                self.causal_lm.lm_head,
                                norm_mod,
                                chunk_size=config.ce_chunk_tokens,
                                topk=0,
                            )
                            del h_prev_pre

                h_in.requires_grad_(True)
                cmask = self._build_partial_carry_mask(ex.seq_len, step, r_idx, config) if depth >= 2 else None
                if phone_module is not None:
                    phone_module._phone_stats = phone_stats
                if native_module is not None:
                    native_module._native_request = (self._native_broker, config, native_stats)
                try:
                    h_pre_norm = self._forward_suffix_pre_norm(
                        h_in, use_ckpt=config.grad_checkpoint, loop_passes=depth, carry_mask=cmask
                    )
                    head_stats = torch_detached_chunked_head_backward(
                        h_pre_norm,
                        lbl,
                        self.causal_lm.lm_head,
                        norm_mod,
                        chunk_size=config.ce_chunk_tokens,
                        loss_scale=1.0 / float(denom),
                        per_doc_ce_mode=config.per_doc_ce,
                        L_d1=L_d1,
                        L_prev=L_prev,
                        tk_vals_d1=tk_vals_d1,
                        tk_idx_d1=tk_idx_d1,
                        kl_weight=config.kl_weight if config.objective == "looped_sft" else 0.0,
                        prog_margin_w=config.prog_margin_w if config.objective == "looped_sft" else 0.0,
                        prog_margin_d1=config.prog_margin_d1,
                        prog_margin_prev=config.prog_margin_prev,
                    )
                finally:
                    if native_module is not None:
                        native_module._native_request = None
                    if phone_module is not None:
                        phone_module._phone_stats = None
                        if phone_stats["attempts"]:
                            phone_module = None
                del L_d1, L_prev, tk_vals_d1, tk_idx_d1, h_pre_norm
                total_loss_val += head_stats["ce_loss"] / float(denom)
                total_kl_val += head_stats["kl_loss"] / float(denom)
                total_tokens += max(1, int(head_stats["supervised_tokens"]))

        if native_module is not None and not native_stats["jobs"]:
            raise RuntimeError("Selected native projection did not participate in backward")

        # Separate gradient-norm clipping between LoRA and WorkspaceEntry (`LOOP_B20` / `LOOP_SFT`)
        lora_active = [p for p in self._lora_params if p.grad is not None]
        entry_active = [p for p in self._entry_params if p.grad is not None]
        gn_lora = float(torch.nn.utils.clip_grad_norm_(lora_active, config.max_grad_norm).item()) if lora_active else 0.0
        gn_entry = float(torch.nn.utils.clip_grad_norm_(entry_active, config.max_grad_norm).item()) if entry_active else 0.0
        grad_norm = math.hypot(gn_lora, gn_entry)
        if not math.isfinite(grad_norm):
            raise ValueError("Non-finite gradient norm. No optimizer update applied.")
        # clip_grad_norm_ returns the *incoming* norm, not the optimizer input.
        finite = [torch.isfinite(p.grad).all() for group in (lora_active, entry_active) for p in group]
        if finite and not torch.stack(finite).all().item():
            raise ValueError("Non-finite gradient after clipping. No optimizer update applied.")
        if not all(map(math.isfinite, (total_loss_val, total_kl_val, total_margin_val))):
            raise ValueError("Non-finite loss or margin. No optimizer update applied.")

        if self._geometry is not None and self._geometry.active:
            self._geometry.record_lora_grads(self.lora_modules)
        for group in self.optimizer.param_groups:
            group["lr"] = rates.get(group.get("name"), lr)
        self.optimizer.step()
        for mod in self.lora_modules.values():
            mod.invalidate_eval_cache()
        teleport_stats = None
        if self._geometry is not None and self._geometry.active:
            teleport_stats = self._geometry.maybe_teleport_torch(
                torch,
                self.lora_modules,
                self.optimizer,
                step=step,
                total_steps=total_steps,
                config=config,
                lora_lr=lora_lr,
            )
            self._geometry.update_ema_torch(self._named_trainable_params(), step=step)

        metrics: dict[str, Any] = {
            "loss": total_loss_val,
            "grad_norm": grad_norm,
            "lr": lr,
            "supervised_tokens": total_tokens,
            "active_memory_gb": self.active_memory_gb(),
        }
        if config.objective == "dpo":
            metrics["reward_margin"] = total_margin_val
        if config.objective == "looped_sft" and self.workspace_entry is not None:
            metrics["kl_loss"] = round(total_kl_val, 6)
            metrics["grad_norm_lora"] = round(gn_lora, 6)
            metrics["grad_norm_entry"] = round(gn_entry, 6)
            metrics["gate_gs_absmax"] = round(
                float(torch.tanh(self.workspace_entry.gs).abs().max().item()), 5
            )
        if config.phone_gradient:
            metrics["phone"] = phone_stats
        if native_stats is not None:
            metrics["native"] = native_stats
        if teleport_stats is not None and teleport_stats.get("teleported_sites", 0) > 0:
            metrics["rank_teleport"] = teleport_stats
        return metrics

    def evaluate_nll(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        chunk_tokens: int = 256,
        adapter_enabled: bool = True,
        track_questions: bool = False,
        loop_depth: int | None = None,
        anchor_only: bool = False,
        return_per_example: bool = False,
        scoring_spec: DpoScoringSpec | None = None,
    ) -> dict[str, Any]:
        norm_mod = self._norm_module()
        self._set_adapters_enabled(adapter_enabled)
        passes = int(loop_depth) if loop_depth is not None else (2 if self.workspace_entry is not None and adapter_enabled else 1)
        total_nll = 0.0
        total_sup = 0
        questions = []
        row_nlls: list[dict[str, Any]] | None = [] if return_per_example else None
        try:
            with self._adapter_inference():
                for ex in examples:
                    h_t = self._get_cached_torch(cache, ex.cache_key)
                    h_out = norm_mod(
                        self._forward_suffix_pre_norm(
                            h_t, use_ckpt=False, loop_passes=passes, anchor_only=anchor_only
                        )
                    )
                    row = torch_evaluate_row(
                        h_out, ex, self.causal_lm.lm_head, chunk_tokens=chunk_tokens, scoring_spec=scoring_spec
                    )
                    total_nll += row["nll_sum"]
                    total_sup += row["supervised_tokens"]
                    if track_questions and len(questions) < 32:
                        questions.append(row)
                    if row_nlls is not None:
                        row_nlls.append(row)
        finally:
            self._set_adapters_enabled(True)

        mean_nll = total_nll / max(1, total_sup)
        return {
            **({"questions": questions} if questions else {}),
            **({"row_nlls": row_nlls} if row_nlls is not None else {}),
            "nll": mean_nll,
            "perplexity": math.exp(min(20.0, mean_nll)),
            "supervised_tokens": total_sup,
            "adapter_enabled": adapter_enabled,
            "loop_depth": passes,
        }

    def evaluate_multi_depth_nll(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        depths: list[int],
        *,
        chunk_tokens: int = 256,
        cached_stock_t1: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """`final_states_multi` + `stock_t1_cache` + `anchor_only` (`state_gain`) in one shared pass chain!"""
        sorted_depths = sorted(set(int(d) for d in depths))
        if self.loop_core_range is None or self.workspace_entry is None:
            return super().evaluate_multi_depth_nll(
                examples, cache, sorted_depths, chunk_tokens=chunk_tokens, cached_stock_t1=cached_stock_t1
            )

        norm_mod = self._norm_module()
        layers = self._layers_list()
        n_layers = len(layers)
        c0, c1 = self.loop_core_range

        by_depth_sum: dict[int, float] = {d: 0.0 for d in sorted_depths if not (d == 1 and cached_stock_t1)}
        anc_t2_sum = 0.0
        total_sup = 0
        max_d = max((d for d in sorted_depths if d > 1), default=1)

        with self._adapter_inference():
            for ex in examples:
                h_t = self._get_cached_torch(cache, ex.cache_key)
                lbl = torch.tensor([ex.labels], dtype=torch.long, device=self.device)

                # Compute Stock T=1 only if not already cached in `stock_t1_cache`!
                if 1 in by_depth_sum:
                    self._set_adapters_enabled(False)
                    h1 = norm_mod(self._forward_suffix_pre_norm(h_t, use_ckpt=False, loop_passes=1))
                    nll1, _ = torch_chunked_supervised_nll_sum(
                        h1, lbl, self.causal_lm.lm_head, chunk_tokens=chunk_tokens, use_checkpoint=False
                    )
                    by_depth_sum[1] += float(nll1.item())

                self._set_adapters_enabled(True)
                # Shared prelude + pass 0 (`anchor` and `s_0` computed ONCE for all depths T=2,3,... and anchor_only!)
                h_pre = h_t
                for lidx in range(self.boundary_layer, c0):
                    h_pre = self._forward_single_layer_suffix(lidx, h_pre, use_ckpt=False)
                anchor = h_pre
                s_0 = anchor
                for lidx in range(c0, c1 + 1):
                    s_0 = self._forward_single_layer_suffix(lidx, s_0, use_ckpt=False)

                # Anchor-only T=2 (`gates = 0`, honoring delta_rms_match) reuses `s_0` -> single coda pass!
                h_anc = s_0
                for lidx in range(c1 + 1, n_layers):
                    h_anc = self._forward_single_layer_suffix(lidx, h_anc, use_ckpt=False)
                nll_anc, n_sup_ex = torch_chunked_supervised_nll_sum(
                    norm_mod(h_anc), lbl, self.causal_lm.lm_head, chunk_tokens=chunk_tokens, use_checkpoint=False
                )
                total_sup += n_sup_ex
                anc_t2_sum += float(nll_anc.item())

                # Shared adapted pass chain `p = 1 .. max_d - 1`
                state = s_0
                for p in range(1, max_d):
                    state = self.workspace_entry(anchor, state, pass_idx=p, total_passes=max_d)
                    for lidx in range(c0, c1 + 1):
                        state = self._forward_single_layer_suffix(lidx, state, use_ckpt=False)
                    cur_T = p + 1
                    if cur_T in by_depth_sum:
                        h_coda = state
                        for lidx in range(c1 + 1, n_layers):
                            h_coda = self._forward_single_layer_suffix(lidx, h_coda, use_ckpt=False)
                        nll_d, _ = torch_chunked_supervised_nll_sum(
                            norm_mod(h_coda), lbl, self.causal_lm.lm_head, chunk_tokens=chunk_tokens, use_checkpoint=False
                        )
                        by_depth_sum[cur_T] += float(nll_d.item())

        by_depth: dict[str, Any] = {}
        if cached_stock_t1 is not None and 1 in sorted_depths:
            by_depth["1"] = cached_stock_t1
        for d, nll_tot in by_depth_sum.items():
            mn = nll_tot / max(1, total_sup)
            by_depth[str(d)] = {
                "nll": round(mn, 6),
                "perplexity": round(math.exp(min(20.0, mn)), 4),
                "supervised_tokens": total_sup,
                "loop_depth": d,
            }

        anc_mean = round(anc_t2_sum / max(1, total_sup), 6)
        t1_nll = by_depth.get("1", {}).get("nll")
        t2_nll = by_depth.get("2", {}).get("nll")
        return {
            "by_depth": by_depth,
            "anchor_only_t2": anc_mean,
            "loop_gain_t2": round(t1_nll - t2_nll, 6) if (t1_nll is not None and t2_nll is not None) else None,
            "state_gain_t2": round(anc_mean - t2_nll, 6) if t2_nll is not None else None,
        }

    def generate_text(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        adapter_enabled: bool = True,
    ) -> list[int]:
        if not self.streamer.has_local_prefix_shards(self.boundary_layer):
            return []

        norm_mod = self._norm_module()
        self._set_adapters_enabled(adapter_enabled)
        layers = self._layers_list()
        ids = list(prompt_ids)
        passes = 2 if (self.workspace_entry is not None and adapter_enabled) else 1

        emb_mod = self._embed_module()
        emb_tensors = self._load_compact_u16_dict(self.streamer.keys_for_non_layer("embed"))
        self._materialize_submodule_from_tensors(
            emb_mod, ["model.embed_tokens", "transformer.wte", "embed_tokens", ""], emb_tensors, target_device=self.device
        )
        del emb_tensors

        try:
            with self._adapter_inference():
                for _ in range(max_new_tokens):
                    t_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
                    h = emb_mod(t_ids)
                    if self._hc_mult > 1 and hasattr(self.backbone, "hc_head"):
                        h = h.unsqueeze(2).expand(-1, -1, self._hc_mult, -1).contiguous()
                    elif self._hc_count > 1 and hasattr(self.backbone, "hyper_connection_mixer"):
                        h = h.repeat(1, 1, self._hc_count)
                    for lidx in range(self.boundary_layer):
                        layer = layers[lidx]
                        ltensors = self._load_compact_u16_dict(self.streamer.keys_for_layer(lidx))
                        self._materialize_submodule_from_tensors(
                            layer,
                            [f"model.layers.{lidx}", f"transformer.h.{lidx}", f"layers.{lidx}", f"blocks.{lidx}"],
                            ltensors,
                            target_device=self.device,
                        )
                        del ltensors
                        h = self._run_decoder_layer(layer, h, use_grad_ckpt=False, input_ids=t_ids)
                        self._evict_module_to_meta(layer)

                    h_final = norm_mod(self._forward_suffix_pre_norm(h, use_ckpt=False, loop_passes=passes))
                    logits = self.causal_lm.lm_head(h_final[:, -1, :]).float()
                    if temperature > 1e-5:
                        probs = torch.softmax(logits / float(temperature), dim=-1)
                        nxt = int(torch.multinomial(probs, num_samples=1).item())
                    else:
                        nxt = int(torch.argmax(logits, dim=-1).item())
                    ids.append(nxt)
                    eos_cfg = self.streamer.config.get("eos_token_id")
                    eos_set = set(eos_cfg) if isinstance(eos_cfg, list) else ({int(eos_cfg)} if eos_cfg is not None else set())
                    if nxt in eos_set:
                        break
        finally:
            self._evict_module_to_meta(emb_mod)
            self._set_adapters_enabled(True)
        return ids[len(prompt_ids) :]

    def scoring_fingerprint(self, cfg):
        precision = hashlib.sha256()
        for i, layer in enumerate(self._layers_list()):
            if i < self.boundary_layer:
                continue
            packed = [(name.removesuffix(".base_layer"), mod.eff_bits, mod.group_size)
                      for name, mod in layer.named_modules() if isinstance(mod, TorchPackedQuantLinear)]
            precision.update(json.dumps([i, i in self.pinned_layer_ids, packed]).encode())
        return dict(backend=self.name, compute_dtype=str(self.compute_dtype),
                    precision_sha256=precision.hexdigest(), train_full_suffix=cfg.train_full_suffix)

    def checkpoint_tensors(self):
        if not self.lora_modules:
            return self._named_trainable_params()
        tensors = {}
        for key, mod in self.lora_modules.items():
            tensors[f"{key}.lora_A.weight"] = mod.lora_A
            tensors[f"{key}.lora_B.weight"] = mod.lora_B
        if self.workspace_entry is not None:
            tensors.update((f"workspace_entry.{k}", v) for k, v in self.workspace_entry.state_dict().items())
        return tensors

    def _optimizer_layout(self):
        if self.optimizer is None:
            return None
        names = {id(p): name for name, p in self._named_trainable_params().items()}
        return [[names[id(p)] for p in group["params"]] for group in self.optimizer.param_groups]

    def _save_optimizer(self, directory: Path) -> None:
        if self.optimizer is not None:
            torch.save(self.optimizer.state_dict(), directory / "optimizer.pt")

    def _read_optimizer(self, path: Path, state: dict[str, Any]):
        from pickle import UnpicklingError

        step = state.get("step")
        try:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            groups, slots = saved["param_groups"], saved["state"]
            if not isinstance(groups, list) or not isinstance(slots, dict):
                raise ValueError("Invalid AdamW state")
            # AdamW maps integer slots to live parameters by position, not name.
            params = {}
            for src, live in zip(groups, self.optimizer.param_groups, strict=True):
                for key in ("name", "betas", "eps", "weight_decay", "amsgrad"):
                    if src[key] != live[key]:
                        raise ValueError(f"Changed AdamW group {key}")
                for key in ("maximize", "capturable", "differentiable", "foreach", "fused", "decoupled_weight_decay"):
                    if key in src and src[key] != live.get(key):
                        raise ValueError(f"Changed AdamW option {key}")
                validate_optimizer_value("optimizer lr", src["lr"])
                if src["params"] != list(range(len(params), len(params) + len(live["params"]))):
                    raise ValueError("Changed AdamW parameter order")
                params.update(zip(src["params"], live["params"], strict=True))
            # AdamW creates slots only for parameters reached by backward (e.g.
            # routed experts). The manifest binds the exact sparse set on disk.
            require_all = step and "checkpoint_components" not in state
            if (require_all and slots.keys() != params.keys()) or not slots.keys() <= params.keys():
                raise ValueError("Incomplete AdamW parameter state")
            for index, slot in slots.items():
                if set(slot) != {"step", "exp_avg", "exp_avg_sq"}:
                    raise ValueError(f"Invalid AdamW slot {index}")
                count = slot["step"]
                if (not isinstance(count, torch.Tensor) or count.ndim or count.dtype not in (torch.float32, torch.float64)
                        or not count.item().is_integer() or count.item() < 1 or (step is not None and count.item() > step)):
                    raise ValueError(f"Invalid AdamW step for parameter {index}")
                param = params[index]
                for key in ("exp_avg", "exp_avg_sq"):
                    m = slot[key]
                    if (not isinstance(m, torch.Tensor) or m.layout != torch.strided or m.shape != param.shape
                            or m.dtype != param.dtype or not torch.isfinite(m).all()
                            or (key == "exp_avg_sq" and (m < 0).any())):
                        raise ValueError(f"Invalid AdamW {key} for parameter {index}")
        except (EOFError, OSError, UnpicklingError, RuntimeError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid checkpoint optimizer: {path}: {exc}") from exc
        return saved

    def save_checkpoint(self, ckpt_dir: Path, metadata: dict[str, Any]) -> None:
        parent = ckpt_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(dir=str(parent), prefix=f".{ckpt_dir.name}.tmp."))
        try:
            tensors = {k: v.detach().cpu().contiguous() for k, v in self.checkpoint_tensors().items()}
            if tensors:
                st_save_torch(tensors, str(tmp_dir / "adapter.safetensors"))
            self._save_checkpoint_state(tmp_dir, metadata)
            if ckpt_dir.exists():
                import shutil

                shutil.rmtree(ckpt_dir)
            os.replace(tmp_dir, ckpt_dir)
        except Exception:
            import shutil

            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def load_checkpoint(self, ckpt_dir: Path) -> dict[str, Any]:
        path, state, optimizer, geometry = self._read_checkpoint(ckpt_dir)
        tensors = st_load_torch(str(path))
        if optimizer is not None:
            self.optimizer.load_state_dict(optimizer)
        with torch.no_grad():
            for key, tensor in self.checkpoint_tensors().items():
                tensor.copy_(tensors[key])
            for mod in self.lora_modules.values():
                mod.invalidate_eval_cache()
        if geometry is not None:
            self._geometry = geometry
        return state

    def _named_trainable_params(self) -> dict[str, nn.Parameter]:
        named: dict[str, nn.Parameter] = {}
        for site, mod in self.lora_modules.items():
            named[f"{site}.lora_A"] = mod.lora_A
            named[f"{site}.lora_B"] = mod.lora_B
        if self.workspace_entry is not None:
            for k, p in self.workspace_entry.named_parameters():
                if p.requires_grad and not getattr(p, "is_meta", False):
                    named[f"workspace_entry.{k}"] = p
        if not self.lora_modules and self.causal_lm is not None:
            for k, p in self.causal_lm.named_parameters():
                if p.requires_grad and not getattr(p, "is_meta", False):
                    named[k] = p
        return named

    def reset_geometry_state(self, config: RunConfig) -> None:
        from ..eigen_swa import TorchLoRAGeometryController

        self._geometry = TorchLoRAGeometryController(config)

    def eigen_swa_ready(self) -> bool:
        return bool(self._geometry is not None and self._geometry.eigen_swa_ready)

    def snapshot_trainable_weights(self) -> dict[str, Any]:
        return {k: p.detach().to(device="cpu", copy=True) for k, p in self._named_trainable_params().items()}

    def restore_trainable_weights(self, snapshot: dict[str, Any]) -> None:
        params = self._named_trainable_params()
        if params.keys() != snapshot.keys() or any(p.shape != snapshot[k].shape for k, p in params.items()):
            raise ValueError("Trainable snapshot does not match Torch model")
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(snapshot[k])
            for mod in self.lora_modules.values():
                mod.invalidate_eval_cache()

    def apply_eigen_swa(self) -> dict[str, Any]:
        if not self.eigen_swa_ready():
            return {"applied": False}
        stats = self._geometry.apply_eigen_swa_torch(
            torch,
            self._named_trainable_params(),
            self.lora_modules,
            self.optimizer,
        )
        return {"applied": True, **stats}

    def export_adapters(self, export_dir: Path, config: RunConfig) -> dict[str, Any]:
        """Export trained weights to HF PEFT, MLX-LM, and Sushi STQ (+ pre-fused BF16 dual-projection pairs)."""
        export_dir.mkdir(parents=True, exist_ok=True)
        peft_dir = export_dir / "peft"
        mlx_dir = export_dir / "mlx_adapter"
        sushi_dir = export_dir / "sushi_adapter"
        for d in (peft_dir, mlx_dir, sushi_dir):
            d.mkdir(parents=True, exist_ok=True)

        peft_tensors: dict[str, torch.Tensor] = {}
        mlx_tensors: dict[str, torch.Tensor] = {}
        sushi_tensors: dict[str, torch.Tensor] = {}
        fused_tensors: dict[str, torch.Tensor] = {}
        scale = config.lora_alpha / float(max(1, config.lora_rank))

        for key, mod in self.lora_modules.items():
            a_cpu = mod.lora_A.detach().cpu().contiguous()
            b_cpu = mod.lora_B.detach().cpu().contiguous()
            peft_tensors[f"base_model.model.{key}.lora_A.weight"] = a_cpu
            peft_tensors[f"base_model.model.{key}.lora_B.weight"] = b_cpu
            mlx_tensors[f"{key}.lora_a"] = a_cpu.T.contiguous()
            mlx_tensors[f"{key}.lora_b"] = b_cpu.T.contiguous()
            sushi_key = key.replace("model.layers.", "blocks.")
            sushi_tensors[f"{sushi_key}.lora_a"] = a_cpu.T.contiguous()
            sushi_tensors[f"{sushi_key}.lora_b"] = b_cpu.T.contiguous()

        # Dual-Projection Rank Concatenation (`fuse_lora_pair_at_bind` from `LOOP_VRAM` §2.4)
        for key in sorted(self.lora_modules):
            if key.endswith(".q_proj"):
                mate = key[:-7] + ".k_proj"
                if mate in self.lora_modules:
                    m1, m2 = self.lora_modules[key], self.lora_modules[mate]
                    ac, bb = fuse_lora_pair_at_bind(
                        m1.lora_A, m1.lora_B, m2.lora_A, m2.lora_B, scale, "cpu", torch.bfloat16
                    )
                    base_p = key[:-7]
                    fused_tensors[f"{base_p}.fused_qk.lora_a_cat"] = ac
                    fused_tensors[f"{base_p}.fused_qk.lora_b_blk_scaled"] = bb

        if peft_tensors:
            st_save_torch(peft_tensors, str(peft_dir / "adapter_model.safetensors"))
            st_save_torch(mlx_tensors, str(mlx_dir / "adapters.safetensors"))
            st_save_torch(sushi_tensors, str(sushi_dir / "adapter.safetensors"))
        if fused_tensors:
            st_save_torch(fused_tensors, str(sushi_dir / "fused_pairs_bf16.safetensors"))

        layers_transformed = sorted(
            {int(k.split(".")[2]) for k in self.lora_modules if k.startswith("model.layers.")}
        )
        # Resolve aliases such as "all" and leaf names to the actual module paths.
        projection_paths = sorted({key.split(".", 3)[3] for key in self.lora_modules})
        peft_cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": config.model,
            "r": config.lora_rank,
            "lora_alpha": config.lora_alpha,
            "lora_dropout": config.lora_dropout,
            "target_modules": projection_paths,
            "bias": "none",
            "layers_to_transform": layers_transformed,
        }
        (peft_dir / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2))
        total_layers = len(self._layers_list())
        mlx_num_layers = int(total_layers - self.boundary_layer)
        full_suffix_layers = list(range(self.boundary_layer, total_layers))
        is_restricted_layers = bool(layers_transformed and layers_transformed != full_suffix_layers)
        mlx_cfg_payload: dict[str, Any] = {
            "fine_tune_type": "lora",
            "num_layers": mlx_num_layers,
            "boundary_layer": self.boundary_layer,
            **({"lora_layers": layers_transformed} if is_restricted_layers else {}),
            "lora_parameters": {
                "rank": config.lora_rank,
                "alpha": config.lora_alpha,
                "scale": scale,
                "dropout": config.lora_dropout,
                "keys": projection_paths,
            },
        }
        (mlx_dir / "adapter_config.json").write_text(json.dumps(mlx_cfg_payload, indent=2))

        from ..config import build_sushi_lora_metadata

        has_loop = (
            getattr(self, "workspace_entry", None) is not None
            and getattr(self, "loop_core_range", None) is not None
        )
        text_cfg = getattr(self, "text_cfg", None)
        hf_cfg = getattr(self, "hf_cfg", None)
        streamer = getattr(self, "streamer", None)
        streamer_cfg = getattr(streamer, "config", {}) if streamer is not None else {}
        spec_obj = getattr(self, "spec", None)
        model_type = str(
            getattr(text_cfg, "model_type", None)
            or getattr(hf_cfg, "model_type", None)
            or (streamer_cfg.get("model_type") if isinstance(streamer_cfg, dict) else None)
            or getattr(spec_obj, "model_type", "")
            or ""
        )
        # Sushi / vLLM sidecar metadata: explicitly serialize `loop_cd_ref="first"`, `cd_omega=0.0`,
        # `delta_rms_match`, and raw `gs`/`gm` WITHOUT double-`tanh` (`REVIEW` §4.3, §4.6, `A4`, `A7`)!
        sushi_meta: dict[str, Any] = build_sushi_lora_metadata(
            base_model=config.model,
            boundary_layer=self.boundary_layer,
            rank=config.lora_rank,
            alpha=config.lora_alpha,
            scale=scale if config.lora_rank > 0 else 0.0,
            adapter_layers=layers_transformed,
            is_restricted_layers=is_restricted_layers,
            targets=projection_paths,
            sushi_safetensors_path=sushi_dir / "adapter.safetensors",
            model_type=model_type,
            objective=config.objective,
            train_full_suffix=config.train_full_suffix,
            has_loop=has_loop,
        )
        if has_loop:
            loop_tensors = {
                k: v.detach().cpu().contiguous() for k, v in self.workspace_entry.state_dict().items()
            }
            st_save_torch(loop_tensors, str(sushi_dir / "loop.safetensors"))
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
            "num_lora_tensors": len(peft_tensors),
            "num_fused_pair_tensors": len(fused_tensors),
            "native_text_adapter": model_type.strip().lower().startswith(("inkling2", "qwen4")),
            "sushi_compatible": bool(sushi_meta["sushi_compatible"]),
        }

    def active_memory_gb(self) -> float:
        if self.device.type == "cuda":
            return round(torch.cuda.memory_allocated(self.device) / (1024**3), 3)
        import psutil

        return round(psutil.Process().memory_info().rss / (1024**3), 3)
