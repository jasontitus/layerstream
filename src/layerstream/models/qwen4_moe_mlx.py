"""Self-contained MLX implementation of `qwen4_moe` (`Qwen4-35B-A3B`) and `qwen4_exp` (`Qwen3.8-Flash-Next`).

Supports all on-disk checkpoint variants with zero full-model RAM spikes:
- 4-stream Hyper-Connections (`GatedResidual`), including both unmerged (`block_inject_weight`)
  and `mlx-lm` merged (`input_mix_weight_down` with `hc_lowrank + hc_count` rows) packs.
- Hybrid 3:1 `GatedDeltaNet` + `QSA` (`QSAIndexer` + gated GQA `Attention`).
- Autograd-safe `SparseMoeBlock` & `SafeSwitchGLU` (`stop_gradient` on top-k & sort/unsort indices).
- Zero-GPU-RAM lazy SSD-mmapped `PLELayer` n-gram lookup supporting BOTH:
  1. Embedded per-head prime tables (`model.layers.{i}.ple.ple_embedding.ngram_embedding.{0..H-1}.{weight,scales,biases}`)
  2. External `ngram-table.safetensors` / `ngram_table.bin` sidecars.
"""

from __future__ import annotations

import copy
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx_lm.models.gated_delta as gd
import numpy as np
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import (
    BaseModelArgs,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.switch_layers import SwitchGLU, SwitchLinear

from ..backends.mlx_device import on_mlx_cuda

_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007
_MASK64 = (1 << 64) - 1

ZERO_CENTERED_NORM_SUFFIXES: tuple[str, ...] = (
    ".q_norm.weight",
    ".k_norm.weight",
    ".q_layernorm.weight",
    ".k_layernorm.weight",
    ".hc_norm.weight",
    ".norm_key.weight",
    ".norm_query.weight",
    ".norm_conv.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)


def needs_zero_centered_norm_shift(
    name: str,
    w: mx.array,
    *,
    norm_convention: str | None = None,
) -> bool:
    """Detect zero-centered `(1 + w)` HF RMSNorm weights without double-shifting folded MLX packs."""
    if w.ndim != 1 or not any(name.endswith(s) for s in ZERO_CENTERED_NORM_SUFFIXES):
        return False
    if norm_convention == "folded":
        return False
    if norm_convention == "delta":
        return True
    wf = w.astype(mx.float32)
    mean_v = float(wf.mean().item())
    max_v = float(wf.max().item())
    return bool(abs(mean_v) < 0.35 and max_v < 0.75)


def split_merged_qwen4_hc_arrays(
    raw_tensors: dict[str, tuple[Any, str]],
    hc_lowrank: int,
    hc_count: int,
) -> dict[str, tuple[Any, str]]:
    """Split `mlx-lm` merged `input_mix_weight_down` (`[hc_lowrank + hc_count, ...]`) into `down` + `block_inject_weight`."""
    target_rows = int(hc_lowrank) + int(hc_count)
    out = dict(raw_tensors)
    down_bases = [
        k[: -len(".input_mix_weight_down.weight")]
        for k, (arr, _) in raw_tensors.items()
        if k.endswith(".input_mix_weight_down.weight")
        and getattr(arr, "ndim", 0) == 2
        and int(arr.shape[0]) == target_rows
    ]
    # Also check top-level `input_mix_weight_down.weight` (when loading a standalone GatedResidual module)
    if (
        "input_mix_weight_down.weight" in raw_tensors
        and getattr(raw_tensors["input_mix_weight_down.weight"][0], "ndim", 0) == 2
        and int(raw_tensors["input_mix_weight_down.weight"][0].shape[0]) == target_rows
    ):
        down_bases.append("")

    for base in down_bases:
        pref = f"{base}." if base else ""
        if f"{pref}block_inject_weight.weight" in out:
            continue
        for part in ("weight", "scales", "biases"):
            src_k = f"{pref}input_mix_weight_down.{part}"
            if src_k not in out:
                continue
            arr, dt = out[src_k]
            out[f"{pref}input_mix_weight_down.{part}"] = (arr[:hc_lowrank], dt)
            out[f"{pref}block_inject_weight.{part}"] = (arr[hc_lowrank:target_rows], dt)
    return out


@dataclass
class TextArgs(BaseModelArgs):
    model_type: str = "qwen4_moe_text"
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    layer_types: list[str] | None = None
    full_attention_interval: int = 4

    # GatedDeltaNet
    linear_num_value_heads: int = 32
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"

    # MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    decoder_sparse_step: int = 1

    # Hyper-Connections
    hc_count: int = 4
    hc_lowrank: int = 256

    # QSA indexer
    indexer_n_heads: int | None = 4
    indexer_kv_heads: int | None = 1
    indexer_head_dim: int | None = 128
    indexer_budget: int | None = 2048
    indexer_compress_ratio: int | None = 4

    # PLE / N-gram embedding
    ple_layer_ids: list[int] | None = None  # 1-indexed per HF config
    ple_embed_dim: int | None = None
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    seed: int = 1234
    eos_token_id: int | list[int] | None = 248044
    ngram_sidecar: bool = True

    # MTP overrides
    mtp: dict[str, Any] | None = None
    mtp_num_hidden_layers: int = 1
    mtp_num_experts: int | None = None
    mtp_num_experts_per_tok: int | None = None

    # RoPE
    rope_parameters: dict[str, Any] | None = None
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    mrope_section: list[int] | None = None
    mrope_interleaved: bool = False

    def __post_init__(self):
        if self.rope_parameters:
            self.partial_rotary_factor = float(
                self.rope_parameters.get("partial_rotary_factor", self.partial_rotary_factor)
            )
            self.rope_theta = float(self.rope_parameters.get("rope_theta", self.rope_theta))
            sec = self.rope_parameters.get("mrope_section")
            if isinstance(sec, (list, tuple)) and sec:
                self.mrope_section = [int(x) for x in sec]
            self.mrope_interleaved = bool(
                self.rope_parameters.get("mrope_interleaved", self.mrope_interleaved)
            )
        if isinstance(self.mtp, dict):
            if self.mtp_num_experts is None and self.mtp.get("num_experts"):
                self.mtp_num_experts = int(self.mtp["num_experts"])
            if self.mtp_num_experts_per_tok is None and self.mtp.get("num_experts_per_tok"):
                self.mtp_num_experts_per_tok = int(self.mtp["num_experts_per_tok"])
        if self.layer_types is None:
            self.layer_types = [
                "linear_attention" if (i + 1) % self.full_attention_interval else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        self.ple_layer_ids = sorted(set(self.ple_layer_ids or []))
        if self.ple_embed_dim is None:
            self.ple_embed_dim = self.hidden_size

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @property
    def eos_id(self) -> int:
        eos = self.eos_token_id
        if isinstance(eos, list):
            return int(eos[0]) if eos else 0
        return int(eos if eos is not None else 0)


def _rope_inv_freq_and_scaling(args: TextArgs) -> tuple[mx.array, float]:
    rotary_dim = int(args.rotary_dim)
    if rotary_dim <= 0 or rotary_dim % 2:
        raise ValueError(f"rotary_dim must be positive even, got {rotary_dim}")
    params = args.rope_parameters or {}
    rope_type = str(params.get("rope_type") or "default").strip().lower()
    base = float(params.get("rope_theta", args.rope_theta))
    pos = mx.arange(0, rotary_dim, 2, dtype=mx.float32)
    pos_freq = base ** (pos / rotary_dim)
    if rope_type == "default":
        return 1.0 / pos_freq, 1.0
    if rope_type != "yarn":
        raise ValueError(f"Unsupported rope_type {rope_type!r}")

    factor = float(params["factor"])
    orig_max = int(params["original_max_position_embeddings"])

    def _mscale(scale: float, mult: float = 1.0) -> float:
        return 1.0 if scale <= 1.0 else (0.1 * mult * math.log(scale) + 1.0)

    attn_scale = params.get("attention_factor")
    if attn_scale is None:
        ms = params.get("mscale")
        ms_all = params.get("mscale_all_dim")
        if ms and ms_all:
            attn_scale = _mscale(factor, float(ms)) / _mscale(factor, float(ms_all))
        else:
            attn_scale = _mscale(factor)
    else:
        attn_scale = float(attn_scale)

    beta_fast = float(params.get("beta_fast") or 32.0)
    beta_slow = float(params.get("beta_slow") or 1.0)

    def _corr_dim(rot: float) -> float:
        return rotary_dim * math.log(orig_max / (rot * 2.0 * math.pi)) / (2.0 * math.log(base))

    low = _corr_dim(beta_fast)
    high = _corr_dim(beta_slow)
    if bool(params.get("truncate", True)):
        low = math.floor(low)
        high = math.ceil(high)
    low = max(low, 0.0)
    high = min(high, float(rotary_dim - 1))
    if low == high:
        high += 0.001

    ramp = mx.clip((mx.arange(rotary_dim // 2, dtype=mx.float32) - low) / (high - low), 0.0, 1.0)
    inv_extrap = 1.0 / pos_freq
    inv_interp = inv_extrap / factor
    extrap_f = 1.0 - ramp
    inv_freq = inv_interp * (1.0 - extrap_f) + inv_extrap * extrap_f
    return inv_freq.astype(mx.float32), float(attn_scale)


def _rope_cos_sin(
    positions: mx.array, inv_freq: mx.array, attention_scaling: float = 1.0
) -> tuple[mx.array, mx.array]:
    angles = positions.astype(mx.float32)[:, None] * inv_freq[None, :]
    emb = mx.concatenate([angles, angles], axis=-1)
    cos = mx.cos(emb)
    sin = mx.sin(emb)
    if attention_scaling != 1.0:
        s = mx.array(attention_scaling, dtype=mx.float32)
        cos = cos * s
        sin = sin * s
    return cos, sin


def _apply_partial_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    rot = int(cos.shape[-1])
    x_rope = x[..., :rot]
    x_pass = x[..., rot:]
    half = rot // 2
    x1 = x_rope[..., :half]
    x2 = x_rope[..., half:]
    rotated = mx.concatenate([-x2, x1], axis=-1)
    c = cos[:, None, :]
    s = sin[:, None, :]
    out_rope = (x_rope.astype(mx.float32) * c + rotated.astype(mx.float32) * s).astype(x.dtype)
    if x_pass.shape[-1] == 0:
        return out_rope
    return mx.concatenate([out_rope, x_pass], axis=-1)


class GroupedRMSNorm(nn.Module):
    """Per-stream RMSNorm over `dims = hc_count * group_size` preserving fused `RMSNorm::vjp`."""

    def __init__(self, dims: int, group_size: int, eps: float = 1e-6):
        super().__init__()
        if dims % group_size:
            raise ValueError(f"dims ({dims}) not divisible by group_size ({group_size})")
        self.weight = mx.ones((dims,))
        self.group_size = int(group_size)
        self.eps = float(eps)

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape
        grouped = x.reshape(*shape[:-1], -1, self.group_size)
        normed = mx.fast.rms_norm(grouped, None, self.eps)
        w = self.weight if self.weight.dtype == x.dtype else self.weight.astype(x.dtype)
        return normed.reshape(shape) * w


class SigmoidRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((hidden_size,))
        self.eps = float(eps)

    def __call__(self, hidden_states: mx.array, gate: mx.array | None = None) -> mx.array:
        x = mx.fast.rms_norm(hidden_states, self.weight, self.eps)
        if gate is None:
            return x.astype(hidden_states.dtype)
        g = mx.sigmoid(gate.astype(mx.float32))
        return (g * x.astype(mx.float32)).astype(hidden_states.dtype)


@mx.custom_function
def _qkv_gradient_boundary(x):
    return x


@_qkv_gradient_boundary.vjp
def _qkv_backward(primals, cotangent, output):
    # The convolution history is concatenated along time. Its backward slice
    # can have gaps between rows that the quantized Metal VJP reads as data.
    return (mx.contiguous(cotangent),)


def _chunked_differentiable_gated_delta_update(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    state: mx.array | None,
    mask: mx.array | None,
    *,
    chunk_steps: int = 64,
) -> tuple[mx.array, mx.array]:
    """Sub-chunked `mx.checkpoint` differentiable GatedDeltaNet scan (`~50-90x` lower backward RAM).

    `mlx_lm.models.gated_delta.gated_delta_ops` unrolls a Python `for t in range(S)` loop where
    each step allocates `[B, Hv=32, Dv=128, Dk=128]` FP32 state tensors (~8.4 MB/step -> ~34 GB/layer at S=4096).
    Checkpointing 64-token Markov state segments preserves 0-ULP bit-exact forward & exact VJP gradients
    while bounding live autograd memory to a single 64-token window (~0.6 GB/layer even at S=12288).
    """
    B, S, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    beta = mx.sigmoid(b)
    g = gd.compute_g(A_log, a, dt_bias)
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    if S <= chunk_steps:
        return gd.gated_delta_ops(q, k, v, g, beta, state, mask)

    if (repeat_factor := Hv // Hk) > 1:
        q_rep = mx.repeat(q, repeat_factor, -2)
        k_rep = mx.repeat(k, repeat_factor, -2)
    else:
        q_rep, k_rep = q, k

    ys: list[mx.array] = []
    if mask is None:
        def _seg_nomask(qc: mx.array, kc: mx.array, vc: mx.array, gc: mx.array, bc: mx.array, st_in: mx.array):
            return gd.gated_delta_ops(qc, kc, vc, gc, bc, st_in, None)

        ckpt_fn = mx.checkpoint(_seg_nomask)
        for t0 in range(0, S, chunk_steps):
            t1 = min(S, t0 + chunk_steps)
            y_c, state = ckpt_fn(
                q_rep[:, t0:t1], k_rep[:, t0:t1], v[:, t0:t1], g[:, t0:t1], beta[:, t0:t1], state
            )
            ys.append(y_c)
    else:
        def _seg_mask(
            qc: mx.array, kc: mx.array, vc: mx.array, gc: mx.array, bc: mx.array, st_in: mx.array, mc: mx.array
        ):
            return gd.gated_delta_ops(qc, kc, vc, gc, bc, st_in, mc)

        ckpt_fn_m = mx.checkpoint(_seg_mask)
        for t0 in range(0, S, chunk_steps):
            t1 = min(S, t0 + chunk_steps)
            y_c, state = ckpt_fn_m(
                q_rep[:, t0:t1], k_rep[:, t0:t1], v[:, t0:t1], g[:, t0:t1], beta[:, t0:t1], state, mask[:, t0:t1]
            )
            ys.append(y_c)

    return mx.concatenate(ys, axis=1), state


class GatedDeltaNet(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.num_v_heads = args.linear_num_value_heads
        self.num_k_heads = args.linear_num_key_heads
        self.head_k_dim = args.linear_key_head_dim
        self.head_v_dim = args.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        if self.num_v_heads % self.num_k_heads != 0:
            raise ValueError(
                f"num_v_heads ({self.num_v_heads}) not divisible by num_k_heads ({self.num_k_heads})"
            )
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.layer_norm_epsilon = args.rms_norm_eps
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

        self.dt_bias = mx.ones((self.num_v_heads,))
        a_init = mx.random.uniform(low=0.1, high=16.0, shape=(self.num_v_heads,))
        self.A_log = mx.log(a_init).astype(mx.float32)

        if getattr(args, "output_gate_type", "sigmoid") == "sigmoid":
            self.norm = SigmoidRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        else:
            from mlx_lm.models.qwen3_next import Qwen3NextRMSNormGated

            self.norm = Qwen3NextRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)

        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    @staticmethod
    def _l2norm(x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        return (xf * mx.rsqrt((xf * xf).sum(-1, keepdims=True) + 1e-6)).astype(x.dtype)

    def __call__(
        self,
        inputs: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        B, S, _ = inputs.shape
        qkv = self.in_proj_qkv(inputs)
        if self.training and B > 1:
            qkv = _qkv_gradient_boundary(qkv)
        z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
            )

        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)

        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if getattr(cache, "lengths", None) is not None:
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]

        state = cache[1] if cache is not None else None
        inv_scale = k.shape[-1] ** -0.5
        q = inv_scale * self._l2norm(q)
        k = self._l2norm(k)

        # Match the differentiable recurrence for full-sequence scoring. The
        # incremental Metal kernel has different BF16 rounding at this boundary.
        use_kernel = bool(
            cache is not None and not self.training
            and mx.default_device() == mx.gpu and mx.metal.is_available()
        )
        if not use_kernel and S > 64:
            out, state = _chunked_differentiable_gated_delta_update(
                q,
                k,
                v,
                a,
                b,
                self.A_log,
                self.dt_bias,
                state,
                mask,
                chunk_steps=64,
            )
        else:
            out, state = gd.gated_delta_update(
                q,
                k,
                v,
                a,
                b,
                self.A_log,
                self.dt_bias,
                state,
                mask,
                use_kernel=use_kernel,
            )
        if cache is not None:
            cache[1] = state
            cache.advance(S)

        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))


def hyper_residual_write(hyper: mx.array, block_out: mx.array, inject: mx.array) -> mx.array:
    grouped = hyper.reshape(*hyper.shape[:-1], inject.shape[-1], block_out.shape[-1])
    return (grouped + block_out[..., None, :] * inject[..., :, None]).reshape(hyper.shape)


class GatedResidual(nn.Module):
    """Hyper-Connection multi-stream gated residual read/write mixer."""

    def __init__(self, args: TextArgs, use_combine: bool = True):
        super().__init__()
        self.hc_count = args.hc_count
        self.hidden_size = args.hidden_size
        hc_hidden = self.hc_count * self.hidden_size
        self.hc_norm = GroupedRMSNorm(hc_hidden, args.hidden_size, eps=args.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_hidden, args.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(args.hc_lowrank, hc_hidden, bias=False)
        if use_combine:
            self.block_inject_weight = nn.Linear(hc_hidden, self.hc_count, bias=False)

    def __call__(self, hyper_input: mx.array, pending: tuple[mx.array, mx.array] | None = None):
        if pending is not None:
            hyper_input = hyper_residual_write(hyper_input, *pending)
        normed = self.hc_norm(hyper_input)
        mix = nn.silu(self.input_mix_weight_down(normed) / self.hc_count)
        mix = mx.sigmoid(self.input_mix_weight_up(mix))
        mix = mix.reshape(*mix.shape[:-1], self.hc_count, self.hidden_size)
        grouped = normed.reshape(*normed.shape[:-1], self.hc_count, self.hidden_size)
        mixed_input = mx.mean(mix * grouped, axis=-2)
        if "block_inject_weight" not in self:
            return mixed_input
        logits = self.block_inject_weight(normed)
        inject = (2.0 * mx.sigmoid(logits.astype(mx.float32) / self.hc_count)).astype(
            hyper_input.dtype
        )
        return mixed_input, hyper_input, inject


def _cuda_unquantized_gather(proj) -> bool:
    """True for unquantized experts on MLX CUDA, whose gather_mm needs dtype-specific sorting."""
    return isinstance(proj, SwitchLinear) and on_mlx_cuda()


class SafeSwitchGLU(SwitchGLU):
    """`SwitchGLU` with `stop_gradient` on both routing AND token-sort/unsort indices (`S * top_k >= 64`)."""

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        indices = mx.stop_gradient(indices)
        on_cpu_nonf32 = (
            mx.default_device() == mx.cpu
            and x.dtype != mx.float32
            and isinstance(self.gate_proj, SwitchLinear)
        )
        if on_cpu_nonf32:
            orig_dtype = x.dtype
            xf = mx.expand_dims(x.astype(mx.float32), (-2, -3))
            x_up = mx.gather_mm(
                xf, self.up_proj["weight"].astype(mx.float32).swapaxes(-1, -2), rhs_indices=indices
            )
            x_gate = mx.gather_mm(
                xf, self.gate_proj["weight"].astype(mx.float32).swapaxes(-1, -2), rhs_indices=indices
            )
            out = mx.gather_mm(
                self.activation(x_up, x_gate),
                self.down_proj["weight"].astype(mx.float32).swapaxes(-1, -2),
                rhs_indices=indices,
            )
            return out.squeeze(-2).astype(orig_dtype)

        x_exp = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64
        hint = True
        if _cuda_unquantized_gather(self.gate_proj):
            # MLX 0.32.5 CUDA (sm_86): unquantized gather_mm fails for FP32 with the sorted hint
            # and for unsorted FP16 (and BF16 with transposed weights).
            # Always sort half precision; sort FP32 for the deterministic backward without the hint.
            do_sort = do_sort or x.dtype != mx.float32
            hint = x.dtype != mx.float32
        idx = indices
        inv_order = None
        if do_sort:
            M = int(indices.shape[-1])
            flat_idx = indices.flatten()
            order = mx.stop_gradient(mx.argsort(flat_idx))
            inv_order = mx.stop_gradient(mx.argsort(order))
            # Gather a permutation, so its backward pass writes each slot once.
            # Indexing directly by order // M instead scatters M BF16 gradients
            # to each token in a device-dependent order.
            tokens = x_exp.flatten(0, -3)
            repeated = mx.broadcast_to(tokens[:, None], (tokens.shape[0], M, *tokens.shape[1:]))
            x_exp = repeated.flatten(0, 1)[order]
            idx = mx.stop_gradient(flat_idx[order])

        sorted_hint = do_sort and hint
        x_up = self.up_proj(x_exp, idx, sorted_indices=sorted_hint)
        x_gate = self.gate_proj(x_exp, idx, sorted_indices=sorted_hint)
        out = self.down_proj(self.activation(x_up, x_gate), idx, sorted_indices=sorted_hint)
        if do_sort and inv_order is not None:
            out = mx.unflatten(out[inv_order], 0, indices.shape)
        return out.squeeze(-2)


class SharedExpertMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


def expanded_routes(gates: mx.array, trained: int, active: int, scale=1.0):
    """Expand routing while preserving the original top-k mass and tie choices."""
    if not 0 < trained < active <= gates.shape[-1]:
        raise ValueError("Expected 0 < trained < active <= expert count")
    frozen = mx.stop_gradient(gates)
    core = mx.argpartition(frozen, kth=-trained, axis=-1)[..., -trained:]
    # Remove the actual core indices rather than partitioning twice and assuming
    # compatible tie breaking. Zero is a possible probability, so mask with -1.
    remaining = mx.put_along_axis(frozen, core, mx.full(core.shape, -1, gates.dtype), axis=-1)
    extra = active - trained
    tail = mx.argpartition(remaining, kth=-extra, axis=-1)[..., -extra:]
    indices = mx.stop_gradient(mx.concatenate([core, tail], axis=-1))
    scores = mx.take_along_axis(gates, indices, axis=-1)
    denom = mx.maximum(scores[..., :trained].sum(axis=-1, keepdims=True), 1e-12)
    weights = scores / denom
    return indices, mx.concatenate(
        [weights[..., :trained], (weights[..., trained:] * scale).astype(weights.dtype)], axis=-1
    )


class SparseMoeBlock(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.num_experts = args.num_experts
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob

        self.gate = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.switch_mlp = SafeSwitchGLU(
            args.hidden_size, args.moe_intermediate_size, args.num_experts
        )
        self.shared_expert = SharedExpertMLP(
            args.hidden_size, args.shared_expert_intermediate_size
        )
        self.shared_expert_gate = nn.Linear(args.hidden_size, 1, bias=False)

    def routes(self, gates: mx.array):
        k = self.top_k
        active = getattr(self, "expanded_k", k)
        if active != k:
            if not self.norm_topk_prob:
                raise ValueError("Expanded routing requires normalized top-k probabilities")
            scale = 1.0
            if "extra_logit" in self:
                scale = 2 * mx.sigmoid(self.extra_logit)
            indices, weights = expanded_routes(gates, k, active, scale)
            if "tail_policy" in self:
                weights = self.tail_policy(indices, weights, k)
            return indices, weights
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.maximum(scores.sum(axis=-1, keepdims=True), 1e-12)
        return inds, scores

    def __call__(self, x: mx.array) -> mx.array:
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        inds, scores = self.routes(gates)
        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)
        shared_y = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return (y + shared_y).astype(x.dtype)


class QSACache:
    step = 256

    def __init__(self, compress_ratio: int = 4, pos_offset: int = 0):
        self.kv = KVCache()
        self.ratio = max(1, int(compress_ratio))
        self.pos_offset = int(pos_offset)
        self.raw_keys: mx.array | None = None
        self.pooled: mx.array | None = None
        self.pooled_len: int = 0
        self.pooled_f32_t: mx.array | None = None

    @property
    def offset(self) -> int:
        return int(self.kv.offset)

    @property
    def rope_offset(self) -> int:
        return self.pos_offset + int(self.kv.offset)

    @staticmethod
    def _grown_cap(end: int, current: int, step: int) -> int:
        cap = ((end + step - 1) // step) * step
        return max(cap, 2 * current)

    def write_raw(self, keys: mx.array) -> None:
        B, S, D = keys.shape
        start = int(self.kv.offset)
        end = start + S
        if self.raw_keys is None or end > self.raw_keys.shape[1]:
            cur = 0 if self.raw_keys is None else int(self.raw_keys.shape[1])
            cap = self._grown_cap(end, cur, self.step)
            grown = mx.zeros((B, cap, D), dtype=keys.dtype)
            if self.raw_keys is not None:
                grown[:, : self.raw_keys.shape[1], :] = self.raw_keys
            self.raw_keys = grown
        self.raw_keys[:, start:end, :] = keys

    def write_pooled(self, blocks: mx.array, nb_start: int, nb_total: int) -> None:
        B, _, D = blocks.shape
        if self.pooled is None or nb_total > self.pooled.shape[1]:
            cur = 0 if self.pooled is None else int(self.pooled.shape[1])
            cap = self._grown_cap(nb_total, cur, max(1, self.step // self.ratio))
            grown = mx.zeros((B, cap, D), dtype=blocks.dtype)
            if self.pooled is not None:
                grown[:, : self.pooled.shape[1], :] = self.pooled
            self.pooled = grown
        self.pooled[:, nb_start:nb_total, :] = blocks
        self.pooled_f32_t = mx.swapaxes(self.pooled.astype(mx.float32), 1, 2)[:, None]
        self.pooled_len = nb_total

    def pooled_f32_view(self, nb: int) -> mx.array:
        if self.pooled_f32_t is None or self.pooled_f32_t.shape[3] < nb:
            self.pooled_f32_t = mx.swapaxes(self.pooled.astype(mx.float32), 1, 2)[:, None]
        return self.pooled_f32_t[..., :nb]


class QSAIndexer(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = int(args.indexer_n_heads or 4)
        self.kv_heads = int(args.indexer_kv_heads or 1)
        self.head_dim = int(args.indexer_head_dim or 128)
        self.budget = int(args.indexer_budget or 2048)
        self.ratio = max(1, int(args.indexer_compress_ratio or 4))
        self.block_topk = max(1, self.budget // self.ratio)
        self.rms_norm_eps = float(args.rms_norm_eps)
        self.index_qk_proj = nn.Linear(
            args.hidden_size, (self.n_heads + self.kv_heads) * self.head_dim, bias=False
        )
        self.q_layernorm = nn.RMSNorm(self.head_dim, eps=self.rms_norm_eps)
        self.k_layernorm = nn.RMSNorm(self.head_dim, eps=self.rms_norm_eps)
        self._inv_freq, self._rope_scaling = _rope_inv_freq_and_scaling(args)

    def _pool_blocks(self, raw_k: mx.array, nb_old: int, nb_total: int, pos_offset: int) -> mx.array:
        B = raw_k.shape[0]
        fresh = raw_k.reshape(B, nb_total - nb_old, self.ratio, self.head_dim)
        pooled = mx.mean(fresh.astype(mx.float32), axis=2).astype(raw_k.dtype)
        pooled = self.k_layernorm(pooled)
        starts = mx.arange(nb_old, nb_total, dtype=mx.int32) * self.ratio + int(pos_offset)
        cos, sin = _rope_cos_sin(starts, self._inv_freq, self._rope_scaling)
        return _apply_partial_rope(pooled[:, :, None, :], cos, sin)[:, :, 0, :]

    def _select_mask(
        self,
        q: mx.array,
        pooled_t: mx.array,
        kv_start: int,
        total_tokens: int,
    ) -> mx.array:
        B, S, _, _ = q.shape
        nb_total = int(pooled_t.shape[3])
        qpos = kv_start + mx.arange(S, dtype=mx.int32)
        nb_q = (qpos + 1) // self.ratio
        blk = mx.arange(nb_total, dtype=mx.int32)
        valid = blk[None, :] < nb_q[:, None]
        k_eff = min(self.block_topk, nb_total)

        div = mx.array(math.sqrt(self.head_dim), dtype=mx.float32)
        scores = mx.matmul(q.astype(mx.float32), pooled_t)
        scores = mx.maximum(scores, 0.0).sum(axis=2) / div
        neg = mx.array(-mx.inf, dtype=mx.float32)
        masked = mx.where(valid[None, :, :], scores, neg)
        masked = masked - blk.astype(mx.float32)[None, None, :] * 1e-12
        top_idx = mx.argpartition(masked, kth=nb_total - k_eff, axis=-1)[..., nb_total - k_eff :]

        selected = mx.zeros((B, S, nb_total), dtype=mx.bool_)
        selected = mx.put_along_axis(selected, top_idx.astype(mx.int64), mx.array(True), axis=-1)
        selected = selected & valid[None, :, :]

        tok_sel = mx.repeat(selected, self.ratio, axis=2)
        if nb_total * self.ratio < total_tokens:
            pad = mx.zeros((B, S, total_tokens - nb_total * self.ratio), dtype=mx.bool_)
            tok_sel = mx.concatenate([tok_sel, pad], axis=2)

        tpos = mx.arange(total_tokens, dtype=mx.int32)
        tail = tpos[None, :] >= (nb_q[:, None] * self.ratio)
        causal = tpos[None, :] <= qpos[:, None]
        mask = (tok_sel | tail[None, :, :]) & causal[None, :, :]
        return mask[:, None, :, :]

    def __call__(
        self,
        hidden: mx.array,
        cache: QSACache | None = None,
        *,
        pos_offset: int = 0,
    ) -> mx.array | None:
        B, S, _ = hidden.shape
        if cache is None:
            last_nb = S // self.ratio
            if last_nb <= self.block_topk:
                return None
            h_ng = mx.stop_gradient(hidden)
            qk = self.index_qk_proj(h_ng)
            q, k = mx.split(qk, [self.n_heads * self.head_dim], axis=-1)
            q = self.q_layernorm(q.reshape(B, S, self.n_heads, self.head_dim))
            q_pos = int(pos_offset) + mx.arange(S, dtype=mx.int32)
            cos, sin = _rope_cos_sin(q_pos, self._inv_freq, self._rope_scaling)
            q = _apply_partial_rope(q, cos, sin)
            k = k.reshape(B, S, self.head_dim)
            pooled = self._pool_blocks(k[:, : last_nb * self.ratio, :], 0, last_nb, pos_offset)
            pooled_t = mx.swapaxes(pooled.astype(mx.float32), 1, 2)[:, None]
            return mx.stop_gradient(self._select_mask(q, pooled_t, 0, S))

        kv_start = cache.offset
        eff_pos_offset = cache.pos_offset
        total = kv_start + S
        last_nb = total // self.ratio

        qk = self.index_qk_proj(hidden)
        q, k = mx.split(qk, [self.n_heads * self.head_dim], axis=-1)
        q = self.q_layernorm(q.reshape(B, S, self.n_heads, self.head_dim))
        q_pos = (eff_pos_offset + kv_start) + mx.arange(S, dtype=mx.int32)
        cos, sin = _rope_cos_sin(q_pos, self._inv_freq, self._rope_scaling)
        q = _apply_partial_rope(q, cos, sin)
        k = k.reshape(B, S, self.head_dim)

        cache.write_raw(k)
        nb_old = min(cache.pooled_len, last_nb)
        if last_nb > nb_old:
            fresh = cache.raw_keys[:, nb_old * self.ratio : last_nb * self.ratio, :]
            new_pooled = self._pool_blocks(fresh, nb_old, last_nb, eff_pos_offset)
            cache.write_pooled(new_pooled, nb_old, last_nb)

        if last_nb <= self.block_topk:
            return None
        pooled_t = cache.pooled_f32_view(last_nb)
        return self._select_mask(q, pooled_t, kv_start, total)


class Attention(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            args.hidden_size, self.n_heads * self.head_dim * 2, bias=args.attention_bias
        )
        self.k_proj = nn.Linear(
            args.hidden_size, self.n_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.v_proj = nn.Linear(
            args.hidden_size, self.n_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, args.hidden_size, bias=args.attention_bias
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.indexer = QSAIndexer(args) if args.indexer_n_heads else None
        self._inv_freq, self._rope_scaling = _rope_inv_freq_and_scaling(args)

    def __call__(
        self,
        x: mx.array,
        cache: QSACache | None = None,
        *,
        pos_offset: int = 0,
    ) -> mx.array:
        B, S, _ = x.shape
        kv_start = cache.offset if cache is not None else 0
        rope_start = cache.rope_offset if cache is not None else int(pos_offset)

        # A batched one-token replay can have a different RoPE position per
        # example. Only bypass index selection below its first sparse block.
        replay = getattr(cache, "replay_lengths", None)
        if replay is not None:
            if S != 1 or replay.shape != (B,) or (
                self.indexer is not None and (kv_start + S) // self.indexer.ratio > self.indexer.block_topk
            ):
                raise ValueError("Replay requires one token per short, dense history")
            sel_mask = cache.replay_mask()
        else:
            sel_mask = self.indexer(x, cache, pos_offset=pos_offset) if self.indexer is not None else None
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q, gate = mx.split(q.reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, S, -1)
        k = k.reshape(B, S, self.n_kv_heads, -1)
        v = v.reshape(B, S, self.n_kv_heads, -1)

        q = self.q_norm(q)
        k = self.k_norm(k)
        positions = replay if replay is not None else rope_start + mx.arange(S, dtype=mx.int32)
        cos, sin = _rope_cos_sin(positions, self._inv_freq, self._rope_scaling)
        if replay is not None:
            cos, sin = cos[:, None, :], sin[:, None, :]
        q = _apply_partial_rope(q, cos, sin).transpose(0, 2, 1, 3)
        k = _apply_partial_rope(k, cos, sin).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        if cache is not None:
            k, v = cache.kv.update_and_fetch(k, v)
        T = int(k.shape[2])

        if sel_mask is not None:
            mask: Any = sel_mask
        elif S > 1:
            if kv_start == 0 and T == S:
                mask = "causal"
            else:
                qpos = kv_start + mx.arange(S, dtype=mx.int32)
                tpos = mx.arange(T, dtype=mx.int32)
                mask = (tpos[None, :] <= qpos[:, None])[None, None]
        else:
            mask = None

        out = scaled_dot_product_attention(q, k, v, cache=None, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        gated = (out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)
        return self.o_proj(gated)


def _splitmix64(value: int) -> int:
    v = (value + _SPLITMIX_GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _SPLITMIX_M1) & _MASK64
    v = ((v ^ (v >> 27)) * _SPLITMIX_M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _build_layer_multipliers(vocab: int, ngram_size: int, ple_index: int, seed: int) -> list[int]:
    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // max(vocab, 1)) // 2)
    base_seed = (seed + _PRIME_1 * ple_index) & _MASK64
    out = []
    for i in range(ngram_size):
        v = (base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64
        out.append(int(2 * (_splitmix64(v) % half_bound) + 1))
    return out


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def _head_vocab_layout(base: int, heads: int, ple_index: int) -> tuple[list[int], list[int], int]:
    p = max(1, base - 1)
    target_first = ple_index * heads + 1
    sizes: list[int] = []
    offsets: list[int] = []
    total = 0
    seen = 0
    while len(sizes) < heads:
        p += 1
        while not _is_prime(p):
            p += 1
        seen += 1
        if seen >= target_first:
            sizes.append(p)
            offsets.append(total)
            total += p
    return sizes, offsets, total


def resolve_ngram_sidecar(model_dir: str | Path, cfg_dict: dict | None = None) -> Path | None:
    d = Path(model_dir)
    candidates: list[str] = []
    if isinstance(cfg_dict, dict):
        nt = cfg_dict.get("ngram_table")
        if isinstance(nt, dict) and nt.get("file"):
            candidates.append(str(nt["file"]))
        extra = cfg_dict.get("mlx_lm_extra_tensors")
        if isinstance(extra, dict) and extra.get("ngram_file"):
            candidates.append(str(extra["ngram_file"]))
    candidates.extend(("ngram-table.safetensors", "ngram_table.bin"))
    for rel in candidates:
        p = d / rel
        if p.is_file():
            return p
    return None


class _MmapSidecarTable:
    """Lazy numpy-memmap reader for `ngram-table.safetensors` / `ngram_table.bin` (`0 MB` GPU residency)."""

    def __init__(self, path: Path, head_dim: int, ple_index: int = 0):
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        data_off = 8 + hlen
        meta = hdr.get("__metadata__", {})
        self.bits = int(meta.get("bits", meta.get("ngram_bits", 0)) or 0)
        self.group_size = int(meta.get("group_size", meta.get("ngram_group_size", 0)) or 0)
        self._maps: dict[str, tuple[np.memmap, str]] = {}
        dt_map = {"U32": np.uint32, "BF16": np.uint16, "F16": np.uint16, "F32": np.float32}
        for name in ("weight", "scales", "biases"):
            hdr_key = next(
                (c for c in (f"ngram.{ple_index}.{name}", f"ngram.{name}", name) if c in hdr),
                None,
            )
            if hdr_key is None:
                continue
            info = hdr[hdr_key]
            b, _ = info["data_offsets"]
            mm = np.memmap(
                path,
                dtype=dt_map[info["dtype"]],
                mode="r",
                offset=data_off + b,
                shape=tuple(info["shape"]),
            )
            self._maps[name] = (mm, info["dtype"])
        if "scales" in self._maps:
            w_cols = int(self._maps["weight"][0].shape[-1])
            s_cols = int(self._maps["scales"][0].shape[-1])
            if self.group_size == 0:
                self.group_size = int(head_dim) // s_cols
            if self.bits == 0:
                self.bits = (w_cols * 32) // int(head_dim)

    def lookup_global_ids(self, ids: mx.array) -> mx.array:
        flat = np.asarray(mx.stop_gradient(ids).reshape(-1), dtype=np.int64)
        if "scales" not in self._maps:
            w_mm, w_dt = self._maps["weight"]
            arr = mx.array(np.asarray(w_mm[flat]))
            if w_dt == "BF16":
                arr = mx.view(arr, mx.bfloat16)
            elif w_dt == "F16":
                arr = mx.view(arr, mx.float16)
            return arr.reshape(*ids.shape, -1)
        parts = []
        for name in ("weight", "scales", "biases"):
            mm, dt = self._maps[name]
            arr = mx.array(np.asarray(mm[flat]))
            if dt == "BF16":
                arr = mx.view(arr, mx.bfloat16)
            elif dt == "F16":
                arr = mx.view(arr, mx.float16)
            parts.append(arr)
        deq = mx.dequantize(parts[0], parts[1], parts[2], group_size=self.group_size, bits=self.bits)
        return deq.reshape(*ids.shape, -1)


class _MmapEmbeddedPerHeadTable:
    """Zero-GPU-RAM SSD-mmapped reader for embedded `mlx-lm` per-head `ngram_embedding.{0..H-1}` tables."""

    def __init__(
        self,
        model_dir: Path,
        weight_map: dict[str, str],
        layer_idx: int,
        num_heads: int,
        head_dim: int,
    ):
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self._headers: dict[Path, tuple[dict[str, Any], int]] = {}
        self._heads: list[dict[str, tuple[np.memmap, str]]] = []
        self.bits = 0
        self.group_size = 0
        dt_map = {"U32": np.uint32, "BF16": np.uint16, "F16": np.uint16, "F32": np.float32}

        for h in range(self.num_heads):
            h_maps: dict[str, tuple[np.memmap, str]] = {}
            for part in ("weight", "scales", "biases"):
                cand_keys = (
                    f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.{h}.{part}",
                    f"language_model.model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.{h}.{part}",
                    f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.{h}.{part}",
                )
                key = next((ck for ck in cand_keys if ck in weight_map), None)
                if key is None:
                    continue
                sf_path = model_dir / weight_map[key]
                if sf_path not in self._headers:
                    with open(sf_path, "rb") as f:
                        hlen = struct.unpack("<Q", f.read(8))[0]
                        self._headers[sf_path] = (json.loads(f.read(hlen)), 8 + hlen)
                hdr, data_off = self._headers[sf_path]
                info = hdr[key]
                mm = np.memmap(
                    sf_path,
                    dtype=dt_map[info["dtype"]],
                    mode="r",
                    offset=data_off + int(info["data_offsets"][0]),
                    shape=tuple(int(x) for x in info["shape"]),
                )
                h_maps[part] = (mm, info["dtype"])
            if "weight" not in h_maps:
                raise KeyError(f"Missing embedded per-head n-gram weight for layer {layer_idx} head {h}")
            if self.bits == 0 and "scales" in h_maps:
                w_cols = int(h_maps["weight"][0].shape[-1])
                s_cols = int(h_maps["scales"][0].shape[-1])
                self.group_size = self.head_dim // s_cols
                self.bits = (w_cols * 32) // self.head_dim
            self._heads.append(h_maps)

    def lookup_per_head_ids(self, local_head_ids: mx.array) -> mx.array:
        """Gather `[B, S, H]` per-head prime IDs directly from SSD memmaps (`~1 KB/token`, `0 MB` table residency)."""
        ids_np = np.asarray(mx.stop_gradient(local_head_ids), dtype=np.int64)  # [B, S, H]
        B, S, H = ids_np.shape
        head_outs: list[mx.array] = []
        for h in range(H):
            flat_h = ids_np[:, :, h].reshape(-1)
            h_maps = self._heads[h]
            if "scales" not in h_maps:
                w_mm, w_dt = h_maps["weight"]
                arr = mx.array(np.asarray(w_mm[flat_h]))
                if w_dt == "BF16":
                    arr = mx.view(arr, mx.bfloat16)
                elif w_dt == "F16":
                    arr = mx.view(arr, mx.float16)
                head_outs.append(arr.reshape(B, S, self.head_dim))
            else:
                parts = []
                for name in ("weight", "scales", "biases"):
                    mm, dt = h_maps[name]
                    arr = mx.array(np.asarray(mm[flat_h]))
                    if dt == "BF16":
                        arr = mx.view(arr, mx.bfloat16)
                    elif dt == "F16":
                        arr = mx.view(arr, mx.float16)
                    parts.append(arr)
                deq = mx.dequantize(
                    parts[0], parts[1], parts[2], group_size=self.group_size, bits=self.bits
                )
                head_outs.append(deq.reshape(B, S, self.head_dim))
        return mx.concatenate(head_outs, axis=-1)


class NGramTable(nn.Module):
    """Zero-allocation-on-init PLE table supporting sidecar or embedded per-head SSD memmaps."""

    def __init__(self, rows: int, head_dim: int, ple_index: int = 0):
        super().__init__()
        self.rows = int(rows)
        self.head_dim = int(head_dim)
        self.ple_index = int(ple_index)
        self._sidecar: _MmapSidecarTable | None = None
        self._per_head: _MmapEmbeddedPerHeadTable | None = None

    @property
    def uses_per_head_ids(self) -> bool:
        return self._per_head is not None

    def attach_model_dir(
        self,
        model_dir: str | Path,
        weight_map: dict[str, str],
        *,
        layer_idx: int,
        num_heads: int,
        cfg_dict: dict | None = None,
    ) -> bool:
        d = Path(model_dir)
        sidecar = resolve_ngram_sidecar(d, cfg_dict)
        if sidecar is not None:
            self._sidecar = _MmapSidecarTable(sidecar, head_dim=self.head_dim, ple_index=self.ple_index)
            return True
        probe_keys = (
            f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.0.weight",
            f"language_model.model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.0.weight",
            f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.0.weight",
        )
        from .ngram_shards import ShardedNgrams

        for probe in probe_keys:
            prefix = probe.removesuffix("0.weight") + "shard_"
            if any(k.startswith(prefix) for k in weight_map):
                self._sidecar = ShardedNgrams(d, weight_map, prefix, self.head_dim, self.rows)
                return True
        if any(pk in weight_map for pk in probe_keys):
            self._per_head = _MmapEmbeddedPerHeadTable(
                d, weight_map, layer_idx=layer_idx, num_heads=num_heads, head_dim=self.head_dim
            )
            return True
        return False

    def __call__(self, ids: mx.array) -> mx.array:
        ids = mx.stop_gradient(ids)
        if self._per_head is not None:
            return mx.stop_gradient(self._per_head.lookup_per_head_ids(ids))
        if self._sidecar is not None:
            return mx.stop_gradient(self._sidecar.lookup_global_ids(ids))
        if "scales" in self:
            w = mx.take(self["weight"], ids, axis=0)
            s = mx.take(self["scales"], ids, axis=0)
            b = mx.take(self["biases"], ids, axis=0) if "biases" in self else None
            return mx.stop_gradient(
                mx.dequantize(w, s, b, group_size=self.group_size, bits=self.bits)
            )
        if "weight" in self:
            return mx.stop_gradient(mx.take(self["weight"], ids, axis=0))
        raise RuntimeError("PLE NGramTable has neither attached mmap tables nor loaded weights")


class NGramEmbedding(nn.Module):
    def __init__(self, args: TextArgs, ple_index: int):
        super().__init__()
        self.ngram_size = args.ngram_size
        self.context_len = args.ngram_size - 1
        self.heads_per_ngram = args.heads_per_ngram
        self.ngram_heads = (args.ngram_size - 1) * args.heads_per_ngram
        self.eos_id = args.eos_id
        head_dim = args.ple_embed_dim // self.ngram_heads

        sizes, offsets, total = _head_vocab_layout(
            args.ngram_vocab_size_base, self.ngram_heads, ple_index
        )
        div = args.make_ngram_vocab_size_divisible_by
        padded = math.ceil(total / div) * div
        self.layer_multipliers = mx.array(
            _build_layer_multipliers(args.vocab_size, args.ngram_size, ple_index, args.seed),
            dtype=mx.int64,
        )
        self.ngram_heads_vocab_sizes = mx.array(sizes, dtype=mx.int64)
        self.ngram_heads_offsets = mx.array(offsets, dtype=mx.int64)
        self.ngram_embedding = NGramTable(padded, head_dim, ple_index=ple_index)

    def _shift_ignore_eos(self, ids: mx.array, shift: int) -> mx.array:
        if shift == 0:
            return ids
        B, L = ids.shape
        pos = mx.arange(L, dtype=mx.int64)[None, :]
        eos_pos = mx.where(ids == self.eos_id, pos, mx.array(-1, dtype=mx.int64))
        prev_incl = mx.cummax(eos_pos, axis=1)
        prev = mx.concatenate(
            [mx.full((B, 1), -1, dtype=mx.int64), prev_incl[:, :-1]], axis=1
        )
        pos_in_seg = pos - (prev + 1)
        src = pos - shift
        shifted = mx.take_along_axis(ids, mx.maximum(src, 0), axis=1)
        valid = (pos_in_seg >= shift) & (src >= 0)
        return mx.where(valid, shifted, mx.array(self.eos_id, dtype=mx.int64))

    def __call__(
        self, input_ids: mx.array, cache: ArraysCache | None, state_idx: int
    ) -> mx.array:
        ids = mx.stop_gradient(input_ids).astype(mx.int64)
        B, S = ids.shape
        if cache is not None and cache[state_idx] is not None:
            prev = cache[state_idx]
        else:
            prev = mx.full((B, self.context_len), self.eos_id, dtype=mx.int64)
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[state_idx] = mx.contiguous(history[:, -self.context_len :])

        shifted = [self._shift_ignore_eos(history, s) for s in range(self.ngram_size)]
        blocks = []
        mult = mx.stop_gradient(self.layer_multipliers)
        v_sizes = mx.stop_gradient(self.ngram_heads_vocab_sizes)
        v_offs = mx.stop_gradient(self.ngram_heads_offsets)
        use_local = self.ngram_embedding.uses_per_head_ids
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * mult[0]
            for p in range(1, ngram):
                mixed = mx.bitwise_xor(mixed, shifted[p] * mult[p])
            head_ids = mx.remainder(mixed[..., None], v_sizes[start:end].reshape(1, 1, -1))
            if not use_local:
                head_ids = head_ids + v_offs[start:end].reshape(1, 1, -1)
            blocks.append(head_ids)
        ngram_ids = mx.concatenate(blocks, axis=-1)[:, -S:]
        emb = self.ngram_embedding(ngram_ids)
        return emb.reshape(B, S, -1)


class PLELayer(nn.Module):
    CONV_IDX = 2
    NGRAM_IDX = 3

    def __init__(self, args: TextArgs, ple_index: int):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.hc_count = args.hc_count
        hc_hidden = args.hidden_size * args.hc_count
        self.ple_embedding = NGramEmbedding(args, ple_index)
        self.conv_kernel_size = args.ple_conv_kernel_size
        self.conv_dilation = args.ngram_size
        self.conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation
        self.key_proj = nn.Linear(args.ple_embed_dim, hc_hidden, bias=False)
        self.value_proj = nn.Linear(args.ple_embed_dim, args.hidden_size, bias=False)
        self.norm_key = GroupedRMSNorm(hc_hidden, args.hidden_size, eps=args.rms_norm_eps)
        self.norm_query = GroupedRMSNorm(hc_hidden, args.hidden_size, eps=args.rms_norm_eps)
        self.norm_conv = GroupedRMSNorm(hc_hidden, args.hidden_size, eps=args.rms_norm_eps)
        self.conv_weight = mx.zeros((hc_hidden, self.conv_kernel_size, 1))

    def _short_conv(self, x: mx.array, cache: ArraysCache | None) -> mx.array:
        B, S, C = x.shape
        if cache is not None and cache[self.CONV_IDX] is not None:
            state = cache[self.CONV_IDX]
        else:
            state = mx.zeros((B, self.conv_state_len, C), dtype=x.dtype)
        window = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache[self.CONV_IDX] = mx.contiguous(window[:, -self.conv_state_len :, :])
        out = mx.conv1d(
            window,
            self.conv_weight.astype(window.dtype),
            stride=1,
            padding=0,
            dilation=self.conv_dilation,
            groups=C,
        )
        return nn.silu(out[:, -S:, :])

    def __call__(
        self, hidden: mx.array, input_ids: mx.array | None, cache: ArraysCache | None
    ) -> mx.array:
        if input_ids is None:
            raise ValueError("PLELayer requires non-None input_ids for n-gram hashing")
        emb = self.ple_embedding(input_ids, cache, self.NGRAM_IDX).astype(hidden.dtype)
        key = self.norm_key(self.key_proj(emb)).reshape(
            *hidden.shape[:-1], self.hc_count, self.hidden_size
        )
        value = self.value_proj(emb)
        query = self.norm_query(hidden).reshape(
            *hidden.shape[:-1], self.hc_count, self.hidden_size
        )
        gate = (key.astype(mx.float32) * query.astype(mx.float32)).sum(
            axis=-1, keepdims=True
        ) / math.sqrt(self.hidden_size)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = (value[..., None, :].astype(mx.float32) * mx.sigmoid(gate)).astype(
            hidden.dtype
        )
        gated = gated.reshape(hidden.shape)
        return gated + self._short_conv(self.norm_conv(gated), cache)


class DecoderLayer(nn.Module):
    def __init__(self, args: TextArgs, layer_idx: int):
        super().__init__()
        self.layer_type = args.layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = Attention(args)
        self.mlp = SparseMoeBlock(args)
        self.attn_hyper_connection = GatedResidual(args)
        self.mlp_hyper_connection = GatedResidual(args)
        if (layer_idx + 1) in args.ple_layer_ids:
            self.ple = PLELayer(args, args.ple_layer_ids.index(layer_idx + 1))

    def __call__(
        self,
        hidden: mx.array,
        *,
        input_ids: mx.array | None = None,
        ssm_mask: mx.array | None = None,
        cache: Any | None = None,
        pos_offset: int = 0,
    ) -> mx.array:
        if "ple" in self:
            hidden = hidden + self.ple(hidden, input_ids, cache)
        mixed, hyper, inject = self.attn_hyper_connection(hidden)
        if self.is_linear:
            block_out = self.linear_attn(mixed, ssm_mask, cache)
        else:
            block_out = self.self_attn(mixed, cache, pos_offset=pos_offset)
        mixed, hyper, inject = self.mlp_hyper_connection(
            hyper, pending=(block_out, inject)
        )
        block_out = self.mlp(mixed)
        return hyper_residual_write(hyper, block_out, inject)


class Qwen4TextTrunk(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self.ssm_idx = (
            args.layer_types.index("linear_attention")
            if "linear_attention" in args.layer_types
            else 0
        )

    def __call__(
        self,
        inputs: mx.array | None,
        cache: Sequence[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        ssm_mask = create_ssm_mask(h, cache[self.ssm_idx]) if self.layers else None
        h = mx.tile(h, (1, 1, self.args.hc_count))
        for layer, c in zip(self.layers, cache):
            h = layer(h, input_ids=inputs, ssm_mask=ssm_mask, cache=c)
        return self.hyper_connection_mixer(h)


class TextModel(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.model = Qwen4TextTrunk(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array | None,
        cache: Sequence[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ):
        out = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "qwen4_moe"
    text_config: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, params: dict) -> ModelArgs:
        tc = dict(params.get("text_config") or params)
        # Propagate top-level num_hidden_layers / vocab_size overrides (e.g. 1-layer factory probe!)
        if "num_hidden_layers" in params and "text_config" in params:
            tc["num_hidden_layers"] = params["num_hidden_layers"]
        if "vocab_size" in params and "text_config" in params:
            tc["vocab_size"] = params["vocab_size"]
        return cls(model_type=str(params.get("model_type", "qwen4_moe")), text_config=tc)


class Model(nn.Module):
    """Top-level `qwen4_moe` / `qwen4_exp` wrapper compatible with `MLXStreamingBackend`."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        tc = copy.deepcopy(args.text_config)
        self.language_model = TextModel(TextArgs.from_dict(tc))

    @property
    def model(self) -> Qwen4TextTrunk:
        return self.language_model.model

    def __call__(
        self,
        inputs: mx.array | None,
        cache: Sequence[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ):
        return self.language_model(inputs, cache=cache, input_embeddings=input_embeddings)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        out: dict[str, mx.array] = {}
        hid = self.language_model.args.hidden_size
        hc_lr = self.language_model.args.hc_lowrank
        hc_cnt = self.language_model.args.hc_count
        explicit_conv = self.args.text_config.get("qwen4_norm_convention")
        is_raw_hf = any(
            k.startswith("model.language_model.") or ".mlp.experts.gate_up_proj" in k
            for k in weights
        )
        norm_conv = explicit_conv or ("delta" if is_raw_hf else None)

        for k, v in weights.items():
            if k.startswith(("model.visual.", "model.vision_tower.", "vision_tower.", "mtp.", "language_model.mtp.")):
                continue
            if k.startswith("model.language_model."):
                k = k.replace("model.language_model.", "model.", 1)
            elif k.startswith("language_model.model."):
                k = k.replace("language_model.model.", "model.", 1)

            if ".mlp.experts." in k and k.endswith(("gate_up_proj", "down_proj")):
                prefix = k.split(".mlp.experts.", 1)[0]
                if k.endswith("gate_up_proj"):
                    if v.shape[1] == hid:
                        gate, up = mx.split(v, 2, axis=-1)
                        gate, up = gate.swapaxes(1, 2), up.swapaxes(1, 2)
                    else:
                        gate, up = mx.split(v, 2, axis=1)
                    out[f"{prefix}.mlp.switch_mlp.gate_proj.weight"] = gate
                    out[f"{prefix}.mlp.switch_mlp.up_proj.weight"] = up
                else:
                    if v.shape[2] == hid:
                        v = v.swapaxes(1, 2)
                    out[f"{prefix}.mlp.switch_mlp.down_proj.weight"] = v
                continue

            if k.endswith("ple.conv1d.weight"):
                k = k.replace("ple.conv1d.weight", "ple.conv_weight")
                if v.ndim == 3 and v.shape[-1] != 1:
                    v = v.moveaxis(2, 1)
            elif k.endswith("linear_attn.conv1d.weight") and v.ndim == 3 and v.shape[-1] != 1:
                v = v.moveaxis(2, 1)

            if needs_zero_centered_norm_shift(k, v, norm_convention=norm_conv):
                v = (v.astype(mx.float32) + 1.0).astype(v.dtype)

            if k.endswith(".input_mix_weight_down.weight") and v.ndim == 2 and int(v.shape[0]) == hc_lr + hc_cnt:
                base = k[: -len(".input_mix_weight_down.weight")]
                out[f"{base}.input_mix_weight_down.weight"] = v[:hc_lr]
                out[f"{base}.block_inject_weight.weight"] = v[hc_lr : hc_lr + hc_cnt]
                continue

            out[k] = v
        return out
