"""Differentiable MLX implementation of the 72-sublayer hybrid `mistral5` architecture.

Matches `sushi v1.11.0` (`src/mistral5/*.zig`) in mathematical semantics, dtype/rounding
boundaries, Megatron sublayer-to-block ownership, and LoRA adapter injection:

- `Mistral5Params` & `valid_dsa_cut_layers`:
  Parses `params.json` (`NemoChonk-Nano-95B` 72 sublayers / 40 hybrid blocks,
  `NemoChonk-Flash-422B` 92 sublayers / 52 hybrid blocks, and synthetic configs),
  resolving Megatron sublayer ownership where:
    * `'M'` -> `Mistral5GDP` mixer (`layers.{i}.attention.*`)
    * `'*'` -> `Mistral5DSA` mixer (`layers.{i}.attention.*`)
    * `'-'` -> `Mistral5DenseFFN` (`layers.{i}.ffn.ffn.{w1,w2}` on its own sublayer `i`)
    * `'E'` -> `Mistral5MoE` absorbed into its parent mixer sublayer `i - 1`
      (`layers.{i-1}.{shortcut_moe_*,ffn_*,gate,router_biases,routed_expert_*,shared_experts.*,experts.*}`),
      leaving sublayer `i` (`'E'`) as a zero-parameter identity pass-through so
      `shortcut_moe_pos1` reads pre-mixer wide streams before the mixer writes.
- 3-Stream Wide Residual (`WideResidualConnect` / `WideResidualConnection`,
  `init_wide_streams`, `readout_wide_streams`):
  FP32 residual streams `[B, S, 3, dim]`; sigmoid-weighted read mix rounded to BF16
  before RMSNorm; `2 * sigmoid(write_logit)` write gate and
  `1 - max_forget * sigmoid(-retention_logit)` stream retention in FP32.
- `Mistral5Linear` & `Mistral5LoRALinear` + `collect_lora_tensors`:
  Frozen `mx.bfloat16` `[out_features, in_features]` base weights with optional
  trainable `mx.float32` `lora_a` (`[in_features, rank]`) and `lora_b`
  (`([rank, out_features]`, zero-init) keyed by canonical checkpoint prefix.
- `Mistral5GDP`:
  4-tap causal depthwise conv1d + SiLU, L2-normalized Q (`scale = 1/sqrt(dk)`,
  `eps = 1e-6`) and K (`scale = 1`, `eps = 1e-6`), softplus log-decay with optional
  floor (`lower_bound`), 3-Householder head-major delta recurrence via numerically
  stable 2x2 block-triangular-doubling WY chunks in pure MLX ops, and Mamba2 gated
  per-head RMSNorm (`norm_before_gate=False`, SiLU gate) before `wo`.
- `Mistral5DSA`:
  NoPE MQA/GQA attention (`scale = 1/sqrt(head_dim)`) with causal LayerNorm+ReLU
  multi-head sparse indexer (`topk = 2048`, `wscale = 1/sqrt(n_idx_heads * idx_head_dim)`,
  `mx.stop_gradient` on selected indices) and optional producer -> consumer shared
  DSA `(picks, k, v)` state when `dsa.sharing` uses `"full"` -> `"shared"`.
- `Mistral5DenseFFN` & `Mistral5MoE`:
  Tanh-clamped squared-ReLU (`c = s * tanh(x / s)`, `max(c, 0)^2`, `s = 16.0`),
  `shortcut_moe_pos1` dual stream reads, `NORMALIZED_SIGMOID` top-10 load-balanced
  routing (`score`-space bias on Nano, `logit`-space bias on Flash, weighted by raw
  sigmoid * `routed_scale = 3.16`), 768-d latent bottleneck + BF16-rounded latent
  RMSNorm, shared expert on post-mixer streams, and combined FP32 wide-residual write.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# ---------------------------------------------------------------------------
# Configuration & Hybrid Sublayer Discovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Mistral5GDPConfig:
    n_qk_heads: int = 24
    n_v_heads: int = 24
    qk_head_dim: int = 128
    v_head_dim: int = 64
    conv_kernel_size: int = 4
    num_householder: int = 3
    output_gate: str = "mamba2"
    decay_activation: str = "softplus"
    lower_bound: float | None = None

    @property
    def qk_dim(self) -> int:
        return self.n_qk_heads * self.qk_head_dim

    @property
    def k_proj_dim(self) -> int:
        return self.num_householder * self.qk_dim

    @property
    def v_dim(self) -> int:
        return self.n_v_heads * self.v_head_dim

    @property
    def v_proj_dim(self) -> int:
        return self.num_householder * self.v_dim

    @property
    def conv_channels(self) -> int:
        return self.qk_dim + self.k_proj_dim + self.v_proj_dim

    @property
    def beta_dim(self) -> int:
        return self.num_householder * self.n_v_heads


@dataclass(frozen=True)
class Mistral5DSAConfig:
    topk: int = 2048
    n_heads: int = 4
    head_dim: int = 128
    rope_head_dim: int = 0
    match_nope: bool = True
    ssmax_scaling: bool = False
    norm_eps: float = 1e-6
    fp8_indexer: bool = True
    fp8_kv_cache: bool = True
    sharing: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Mistral5MoEConfig:
    num_experts: int = 512
    num_experts_per_tok: int = 10
    routed_scale: float = 3.16
    expert_hidden_dim: int = 4096
    num_shared_experts: int = 1
    expert_latent_dim: int = 768
    expert_latent_rms_norm: bool = True
    shortcut_moe_pos1: bool = True
    use_load_balancing_bias: bool = True
    router_bias_space: str = "score"  # "score" (Nano) or "logit" (Flash)
    renorm_strategy: str = "NORMALIZED_SIGMOID"
    experts_fake_quant: str | None = "mxfp4"

    @property
    def top_k(self) -> int:
        return self.num_experts_per_tok

    @property
    def latent_dim(self) -> int:
        return self.expert_latent_dim

    @property
    def shared_hidden_dim(self) -> int:
        return self.num_shared_experts * self.expert_hidden_dim

    @property
    def bias_on_score(self) -> bool:
        return bool(self.use_load_balancing_bias and self.router_bias_space == "score")


@dataclass(frozen=True)
class Mistral5WideResidualConfig:
    num_residuals: int = 3
    wide_embedding: bool = False
    write_init_scale: float = 0.01
    retention_init: float = 0.999
    max_forget: float = 0.1


@dataclass(frozen=True)
class Mistral5BlockSpec:
    """One hybrid block (`0..n_blocks-1`) matching `mistral5_config.zig:LayerSpec`."""

    block_idx: int
    mixer: str  # "gdp" or "dsa"
    ffn: str  # "none", "dense", or "moe"
    mixer_sublayer: int
    ffn_sublayer: int | None
    dsa_sharing_mode: str = "off"  # "off", "full", or "shared"
    has_indexer: bool = False
    use_sparse: bool = False
    dsa_producer_sublayer: int | None = None


@dataclass(frozen=True)
class Mistral5SublayerSpec:
    """Exact execution & checkpoint contract for sublayer `layer_idx` (`0..n_layers-1`).

    In Megatron `mistral5` checkpoints (`mistral5_weights.zig:describe`):
    - `'M'` followed by `'-'` (e.g. `layers.0`, `layers.1`):
      `layers.0` runs GDP only; `layers.1` (`'-'`) owns `layers.1.ffn.*` and runs Dense FFN only.
    - `'M'` or `'*'` followed by `'M'`, `'*'`, or end-of-pattern (e.g. `layers.4`):
      runs mixer (GDP or DSA) only with no FFN.
    - `'M'` or `'*'` followed by `'E'` (e.g. `layers.5` + `layers.6`, `layers.50` + `layers.51`):
      Megatron attaches ALL MoE tensors (`shortcut_moe_*`, `ffn_*`, `gate`, `router_biases`,
      `routed_expert_*`, `shared_experts.*`, `experts.*`) to the mixer sublayer `layers.{i}.*`,
      and `layers.{i+1}.*` (`'E'`) has ZERO tensors in `consolidated.safetensors.index.json`.
      Executing both the mixer and shortcut-MoE inside `Mistral5Layer(i)` allows `shortcut_moe_pos1`
      to read pre-mixer wide streams before the mixer writes, while `Mistral5Layer(i+1)` acts as an
      exact zero-parameter identity pass-through on `streams`.
    """

    layer_idx: int
    pattern_char: str
    block_idx: int
    attention_type: str | None  # "gdp", "dsa", or None
    ffn_type: str | None  # "dense", "moe", or None
    is_absorbed_moe: bool = False
    partner_sublayer: int | None = None
    dsa_sharing_mode: str = "off"
    has_indexer: bool = False
    use_sparse: bool = False
    dsa_producer_sublayer: int | None = None

    @property
    def is_noop(self) -> bool:
        return self.attention_type is None and self.ffn_type is None


def _parse_hybrid_layout(
    pattern: str,
    sharing_raw: str | Sequence[str] | None,
) -> tuple[tuple[Mistral5BlockSpec, ...], tuple[Mistral5SublayerSpec, ...], tuple[int, ...]]:
    if not pattern or len(pattern) > 65536:
        raise ValueError(f"Invalid hybrid_layer_pattern length: {len(pattern)}")

    modes: list[str] | None = None
    if sharing_raw is not None:
        if isinstance(sharing_raw, str):
            modes = [m.strip() for m in sharing_raw.split(",")]
        else:
            modes = [str(m).strip() for m in sharing_raw]
        if len(modes) != len(pattern):
            raise ValueError(
                f"dsa.sharing length ({len(modes)}) must equal hybrid_layer_pattern length ({len(pattern)})"
            )

    raw_blocks: list[dict[str, Any]] = []
    sublayer_to_block: list[int] = []
    for i, ch in enumerate(pattern):
        if ch in ("M", "*"):
            is_dsa = ch == "*"
            raw_blocks.append(
                {
                    "block_idx": len(raw_blocks),
                    "mixer": "dsa" if is_dsa else "gdp",
                    "ffn": "none",
                    "mixer_sublayer": i,
                    "ffn_sublayer": None,
                    "dsa_sharing_mode": "full" if is_dsa else "off",
                    "has_indexer": is_dsa,
                    "use_sparse": is_dsa,
                    "dsa_producer_sublayer": i if is_dsa else None,
                }
            )
        elif ch in ("-", "E"):
            if not raw_blocks or raw_blocks[-1]["ffn"] != "none":
                raise ValueError(f"Invalid hybrid_layer_pattern {pattern!r} at sublayer {i} ({ch!r})")
            raw_blocks[-1]["ffn"] = "dense" if ch == "-" else "moe"
            raw_blocks[-1]["ffn_sublayer"] = i
        else:
            raise ValueError(f"Unexpected character {ch!r} in hybrid_layer_pattern at index {i}")
        sublayer_to_block.append(len(raw_blocks) - 1)

    if modes is not None:
        current_producer: int | None = None
        for i, mode in enumerate(modes):
            blk = raw_blocks[sublayer_to_block[i]]
            if blk["mixer"] != "dsa" or blk["mixer_sublayer"] != i:
                if mode != "off":
                    raise ValueError(
                        f"Invalid dsa.sharing mode {mode!r} on non-DSA sublayer {i} (char={pattern[i]!r})"
                    )
                continue
            if mode == "full":
                current_producer = i
                blk["dsa_sharing_mode"] = "full"
                blk["has_indexer"] = True
                blk["use_sparse"] = True
                blk["dsa_producer_sublayer"] = i
            elif mode == "shared":
                if current_producer is None:
                    raise ValueError(
                        f"Invalid dsa.sharing: sublayer {i} is 'shared' without an earlier 'full' provider"
                    )
                blk["dsa_sharing_mode"] = "shared"
                blk["has_indexer"] = False
                blk["use_sparse"] = True
                blk["dsa_producer_sublayer"] = current_producer
            elif mode == "off":
                blk["dsa_sharing_mode"] = "off"
                blk["has_indexer"] = False
                blk["use_sparse"] = False
                blk["dsa_producer_sublayer"] = None
            else:
                raise ValueError(f"Unknown dsa.sharing mode {mode!r} at sublayer {i}")

    blocks = tuple(Mistral5BlockSpec(**b) for b in raw_blocks)

    sublayers: list[Mistral5SublayerSpec] = []
    for i, ch in enumerate(pattern):
        b = blocks[sublayer_to_block[i]]
        if ch in ("M", "*"):
            attaches_moe = b.ffn == "moe" and b.ffn_sublayer is not None
            sublayers.append(
                Mistral5SublayerSpec(
                    layer_idx=i,
                    pattern_char=ch,
                    block_idx=b.block_idx,
                    attention_type=b.mixer,
                    ffn_type="moe" if attaches_moe else None,
                    is_absorbed_moe=False,
                    partner_sublayer=b.ffn_sublayer if attaches_moe else None,
                    dsa_sharing_mode=b.dsa_sharing_mode if ch == "*" else "off",
                    has_indexer=b.has_indexer if ch == "*" else False,
                    use_sparse=b.use_sparse if ch == "*" else False,
                    dsa_producer_sublayer=b.dsa_producer_sublayer if ch == "*" else None,
                )
            )
        elif ch == "-":
            sublayers.append(
                Mistral5SublayerSpec(
                    layer_idx=i,
                    pattern_char=ch,
                    block_idx=b.block_idx,
                    attention_type=None,
                    ffn_type="dense",
                    is_absorbed_moe=False,
                    partner_sublayer=b.mixer_sublayer,
                )
            )
        elif ch == "E":
            sublayers.append(
                Mistral5SublayerSpec(
                    layer_idx=i,
                    pattern_char=ch,
                    block_idx=b.block_idx,
                    attention_type=None,
                    ffn_type=None,
                    is_absorbed_moe=True,
                    partner_sublayer=b.mixer_sublayer,
                )
            )
    return blocks, tuple(sublayers), tuple(sublayer_to_block)


@dataclass
class Mistral5Params:
    """Authoritative Mistral 5 architectural configuration matching `mistral5_config.zig`."""

    dim: int = 3072
    n_layers: int = 72
    head_dim: int = 256
    hidden_dim: int = 12288
    n_heads: int = 16
    n_kv_heads: int = 1
    norm_eps: float = 1e-5
    vocab_size: int = 262144
    max_position_embeddings: int = 1048576
    squared_relu_tanh_clamp_scale: float = 16.0
    unemb_logits_in_fp32: bool = True
    tied_embeddings: bool = False
    hybrid_layer_pattern: str = (
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    )
    layer_naming_convention: str = "megatron"
    ffn_type: str = "squared_relu"
    nope: str = "nope"
    gdp: Mistral5GDPConfig = field(default_factory=Mistral5GDPConfig)
    dsa: Mistral5DSAConfig = field(default_factory=Mistral5DSAConfig)
    moe: Mistral5MoEConfig = field(default_factory=Mistral5MoEConfig)
    wide_residual: Mistral5WideResidualConfig = field(
        default_factory=Mistral5WideResidualConfig
    )
    pack_meta: dict[str, Any] | None = None
    quantization: dict[str, Any] | None = None
    mtp: dict[str, Any] | None = None
    vision_encoder: dict[str, Any] | None = None

    blocks: tuple[Mistral5BlockSpec, ...] = field(init=False, repr=False)
    sublayers: tuple[Mistral5SublayerSpec, ...] = field(init=False, repr=False)
    sublayer_to_block: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_layers != len(self.hybrid_layer_pattern):
            raise ValueError(
                f"n_layers ({self.n_layers}) != len(hybrid_layer_pattern) ({len(self.hybrid_layer_pattern)})"
            )
        if self.dim <= 0 or self.head_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("Model dimensions must be positive")
        if self.n_heads <= 0 or self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be a positive multiple of n_kv_heads ({self.n_kv_heads})"
            )
        if self.gdp.n_qk_heads <= 0 or self.gdp.n_v_heads <= 0 or self.gdp.n_v_heads % self.gdp.n_qk_heads != 0:
            raise ValueError(
                f"gdp.n_v_heads ({self.gdp.n_v_heads}) must be a positive multiple of gdp.n_qk_heads ({self.gdp.n_qk_heads})"
            )
        if self.gdp.lower_bound is not None and (
            not math.isfinite(self.gdp.lower_bound) or self.gdp.lower_bound > 0.0
        ):
            raise ValueError(f"gdp.lower_bound must be finite and <= 0, got {self.gdp.lower_bound}")
        if not (0.0 <= self.wide_residual.max_forget <= 1.0):
            raise ValueError(f"wide_residual.max_forget out of [0, 1]: {self.wide_residual.max_forget}")

        self.blocks, self.sublayers, self.sublayer_to_block = _parse_hybrid_layout(
            self.hybrid_layer_pattern,
            self.dsa.sharing,
        )

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    @property
    def num_residuals(self) -> int:
        return self.wide_residual.num_residuals

    @property
    def num_gdp_layers(self) -> int:
        return sum(1 for b in self.blocks if b.mixer == "gdp")

    @property
    def num_dsa_layers(self) -> int:
        return sum(1 for b in self.blocks if b.mixer == "dsa")

    @property
    def num_moe_layers(self) -> int:
        return sum(1 for b in self.blocks if b.ffn == "moe")

    @property
    def num_dense_ffn_layers(self) -> int:
        return sum(1 for b in self.blocks if b.ffn == "dense")

    @property
    def dsa_sublayers(self) -> tuple[int, ...]:
        return tuple(s.layer_idx for s in self.sublayers if s.attention_type == "dsa")

    @property
    def gdp_sublayers(self) -> tuple[int, ...]:
        return tuple(s.layer_idx for s in self.sublayers if s.attention_type == "gdp")

    @property
    def moe_sublayers(self) -> tuple[int, ...]:
        return tuple(s.layer_idx for s in self.sublayers if s.ffn_type == "moe")

    @property
    def dense_ffn_sublayers(self) -> tuple[int, ...]:
        return tuple(s.layer_idx for s in self.sublayers if s.ffn_type == "dense")

    @property
    def absorbed_moe_sublayers(self) -> tuple[int, ...]:
        return tuple(s.layer_idx for s in self.sublayers if s.is_absorbed_moe)

    @property
    def active_sublayers(self) -> tuple[int, ...]:
        return tuple(s.layer_idx for s in self.sublayers if not s.is_noop)

    def sublayer_spec(self, layer_idx: int) -> Mistral5SublayerSpec:
        if layer_idx < 0 or layer_idx >= self.n_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.n_layers})")
        return self.sublayers[layer_idx]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Mistral5Params:
        gdp_raw = raw.get("gdp") or {}
        decay_raw = gdp_raw.get("decay") or {}
        gdp_cfg = Mistral5GDPConfig(
            n_qk_heads=int(gdp_raw.get("n_qk_heads", 24)),
            n_v_heads=int(gdp_raw.get("n_v_heads", 24)),
            qk_head_dim=int(gdp_raw.get("qk_head_dim", 128)),
            v_head_dim=int(gdp_raw.get("v_head_dim", 64)),
            conv_kernel_size=int(gdp_raw.get("conv_kernel_size", 4)),
            num_householder=int(gdp_raw.get("num_householder", 3)),
            output_gate=str(gdp_raw.get("output_gate") or "mamba2"),
            decay_activation=str(decay_raw.get("activation") or "softplus"),
            lower_bound=(
                float(decay_raw["lower_bound"])
                if decay_raw.get("lower_bound") is not None
                else None
            ),
        )

        dsa_raw = raw.get("dsa") or {}
        sharing_val = dsa_raw.get("sharing")
        sharing_tuple: tuple[str, ...] | None
        if isinstance(sharing_val, str):
            sharing_tuple = tuple(s.strip() for s in sharing_val.split(","))
        elif isinstance(sharing_val, (list, tuple)):
            sharing_tuple = tuple(str(s).strip() for s in sharing_val)
        else:
            sharing_tuple = None
        dsa_cfg = Mistral5DSAConfig(
            topk=int(dsa_raw.get("topk", 2048)),
            n_heads=int(dsa_raw.get("n_heads", 4)),
            head_dim=int(dsa_raw.get("head_dim", 128)),
            rope_head_dim=int(dsa_raw.get("rope_head_dim", 0) or 0),
            match_nope=bool(dsa_raw.get("match_nope", True)),
            ssmax_scaling=bool(dsa_raw.get("ssmax_scaling", False)),
            norm_eps=float(dsa_raw.get("norm_eps", 1e-6)),
            fp8_indexer=bool(dsa_raw.get("fp8_indexer", True)),
            fp8_kv_cache=bool(dsa_raw.get("fp8_kv_cache", True)),
            sharing=sharing_tuple,
        )

        moe_raw = raw.get("moe") or {}
        moe_cfg = Mistral5MoEConfig(
            num_experts=int(moe_raw.get("num_experts", 512)),
            num_experts_per_tok=int(
                moe_raw.get("num_experts_per_tok", moe_raw.get("top_k", 10))
            ),
            routed_scale=float(moe_raw.get("routed_scale", 3.16)),
            expert_hidden_dim=int(moe_raw.get("expert_hidden_dim", 4096)),
            num_shared_experts=int(moe_raw.get("num_shared_experts", 1)),
            expert_latent_dim=int(
                moe_raw.get("expert_latent_dim", moe_raw.get("latent_dim", 768))
            ),
            expert_latent_rms_norm=bool(moe_raw.get("expert_latent_rms_norm", True)),
            shortcut_moe_pos1=bool(moe_raw.get("shortcut_moe_pos1", True)),
            use_load_balancing_bias=bool(moe_raw.get("use_load_balancing_bias", True)),
            router_bias_space=str(moe_raw.get("router_bias_space", "score")),
            renorm_strategy=str(moe_raw.get("renorm_strategy", "NORMALIZED_SIGMOID")),
            experts_fake_quant=(
                str(moe_raw["experts_fake_quant"])
                if moe_raw.get("experts_fake_quant") is not None
                else None
            ),
        )

        res_raw = (raw.get("residual") or {}).get("wide_residual") or {}
        ret_raw = res_raw.get("retention") or {}
        wide_cfg = Mistral5WideResidualConfig(
            num_residuals=int(res_raw.get("num_residuals", 3)),
            wide_embedding=bool(res_raw.get("wide_embedding", False)),
            write_init_scale=float(res_raw.get("write_init_scale", 0.01)),
            retention_init=float(ret_raw.get("init", 0.999)),
            max_forget=float(ret_raw.get("max_forget", 0.1)),
        )

        pattern = str(raw["hybrid_layer_pattern"])
        n_layers = int(raw.get("n_layers", len(pattern)))
        return cls(
            dim=int(raw["dim"]),
            n_layers=n_layers,
            head_dim=int(raw.get("head_dim", 256)),
            hidden_dim=int(raw["hidden_dim"]),
            n_heads=int(raw["n_heads"]),
            n_kv_heads=int(raw.get("n_kv_heads", 1)),
            norm_eps=float(raw.get("norm_eps", 1e-5)),
            vocab_size=int(raw.get("vocab_size", 262144)),
            max_position_embeddings=int(
                raw.get("max_position_embeddings", raw.get("max_seq_len", 1048576))
            ),
            squared_relu_tanh_clamp_scale=float(
                raw.get("squared_relu_tanh_clamp_scale", 16.0)
            ),
            unemb_logits_in_fp32=bool(raw.get("unemb_logits_in_fp32", True)),
            tied_embeddings=bool(raw.get("tied_embeddings", False)),
            hybrid_layer_pattern=pattern,
            layer_naming_convention=str(raw.get("layer_naming_convention", "megatron")),
            ffn_type=str(raw.get("ffn_type", "squared_relu")),
            nope=str(raw.get("nope", "nope")),
            gdp=gdp_cfg,
            dsa=dsa_cfg,
            moe=moe_cfg,
            wide_residual=wide_cfg,
            pack_meta=(
                dict(raw["sushi_mistral5_pack"])
                if isinstance(raw.get("sushi_mistral5_pack"), Mapping)
                else None
            ),
            quantization=(
                dict(raw["quantization"])
                if isinstance(raw.get("quantization"), Mapping)
                else None
            ),
            mtp=dict(raw["mtp"]) if isinstance(raw.get("mtp"), Mapping) else None,
            vision_encoder=(
                dict(raw["vision_encoder"])
                if isinstance(raw.get("vision_encoder"), Mapping)
                else None
            ),
        )

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> Mistral5Params:
        params_path = Path(model_dir) / "params.json"
        if not params_path.is_file():
            raise FileNotFoundError(f"Missing Mistral 5 params.json at {params_path}")
        raw = json.loads(params_path.read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def valid_dsa_cut_layers(
    params: Mistral5Params,
    *,
    exclude_absorbed_moe_slots: bool = False,
) -> list[int]:
    """Return all suffix boundary sublayer indices `K` (`0 <= K < params.n_layers`)
    where suffix `K..N-1` does NOT depend on any prefix (`0..K-1`) DSA shared state.

    DSA Sharing Semantics (`mistral5_config.zig:applySharing`):
    - Each `'*'` (`Mistral5DSA`) sublayer has a `dsa.sharing` mode in `{"full", "shared", "off"}`:
      * `"full"` (producer): owns its own causal sparse indexer (`attention.indexer.*`) and
        KV projections (`attention.{wk,wv}`), producing `(picks, k, v)` where `picks` has
        shape `[B, S, topk]` (`mx.int32`, or empty `[0]` sentinel when `S <= topk`), and
        `k, v` have shape `[B, S, n_kv_heads, head_dim]` (`mx.bfloat16`).
      * `"shared"` (consumer): has `has_indexer=False, use_sparse=True` and consumes the
        `(picks, k, v)` tuple produced by the most recent preceding `"full"` DSA sublayer
        `p = spec.dsa_producer_sublayer`.
      * `"off"`: dense causal NoPE MQA with no sparse indexer dependency.
    - A cut at `boundary_layer = K` requires ZERO DSA sidecar cache iff every `"shared"` DSA
      sublayer `c >= K` has its producer `p >= K` (i.e. `K` never splits `p < K <= c`).
    - In `NemoChonk-Nano-95B` (DSA sublayers `[5, 12, 21, 30, 39, 48, 57, 64]`) and
      `NemoChonk-Flash-422B`, EVERY DSA sublayer is `"full"` and `kv_sharing` is `null`, so
      there are zero cross-layer DSA consumers and every sublayer boundary is zero-sidecar.
    - When `exclude_absorbed_moe_slots=True`, absorbed `'E'` sublayers (whose MoE weights
      live on `layer_idx - 1` and whose `Mistral5Layer(K)` is a 0-parameter identity pass-through)
      are additionally filtered out.
    """
    valid: list[int] = []
    for k in range(params.n_layers):
        if exclude_absorbed_moe_slots and params.sublayers[k].is_absorbed_moe:
            continue
        needs_prefix_dsa = any(
            s.attention_type == "dsa"
            and s.dsa_sharing_mode == "shared"
            and (s.dsa_producer_sublayer is None or s.dsa_producer_sublayer < k)
            for s in params.sublayers[k:]
        )
        if not needs_prefix_dsa:
            valid.append(k)
    return valid


# ---------------------------------------------------------------------------
# 3-Stream Wide Residual Connections (`mistral5_wide_res.zig`)
# ---------------------------------------------------------------------------


def _default_write_logit(write_init_scale: float = 0.01) -> float:
    # 2 * sigmoid(w) = write_init_scale  =>  sigmoid(w) = write_init_scale / 2
    p = min(max(write_init_scale * 0.5, 1e-7), 1.0 - 1e-7)
    return math.log(p / (1.0 - p))


def _default_retention_logit(retention_init: float = 0.999, max_forget: float = 0.1) -> float:
    # keep = 1 - max_forget * sigmoid(-r) = retention_init
    # => sigmoid(-r) = (1 - retention_init) / max_forget
    if max_forget <= 0.0:
        return 0.0
    q = min(max((1.0 - retention_init) / max_forget, 1e-7), 1.0 - 1e-7)
    return -math.log(q / (1.0 - q))


def wide_stream_read(
    streams: mx.array,
    read_logit: mx.array,
    norm_weight: mx.array,
    eps: float = 1e-5,
) -> mx.array:
    """Mix `num_residuals` FP32 streams with `sigmoid(read_logit)`, round to BF16, then RMSNorm.

    Matches `mistral5_wide_res.zig:readCpu` and `sushi_mistral5_wide_read`:
      1. `g[s] = sigmoid(float32(read_logit[s]))` (independent gates, NOT softmax)
      2. `mixed_bf16 = bfloat16(sum_s g[s] * float32(streams[..., s, :]))`
      3. `inv = rsqrt(mean(float32(mixed_bf16)^2) + eps)`
      4. `out = bfloat16(float32(mixed_bf16) * inv * float32(bfloat16(norm_weight)))`
    """
    streams_f32 = streams if streams.dtype == mx.float32 else streams.astype(mx.float32)
    gates = mx.sigmoid(read_logit.astype(mx.float32))
    gate_shape = (*([1] * (streams_f32.ndim - 2)), int(gates.shape[0]), 1)
    mixed_f32 = mx.sum(streams_f32 * gates.reshape(gate_shape), axis=-2)
    mixed_bf16 = mixed_f32.astype(mx.bfloat16)
    xf = mixed_bf16.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + float(eps))
    wf = norm_weight.astype(mx.bfloat16).astype(mx.float32)
    return (xf * inv * wf).astype(mx.bfloat16)


def wide_stream_write(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float = 0.1,
    extra: mx.array | None = None,
) -> mx.array:
    """Apply `sushi_mistral5_wide_write` out-of-place in FP32 for MLX autograd.

    Matches `mistral5_wide_res.zig:writeCpuWithForget`:
      - `u = float32(update) + (float32(extra) if extra is not None else 0)`
      - `w[s] = 2 * sigmoid(float32(write_logit[s]))`
      - `keep[s] = 1 - max_forget * sigmoid(-float32(retention_logit[s]))`
      - `new_streams[..., s, :] = streams[..., s, :] * keep[s] + u * w[s]`
    """
    streams_f32 = streams if streams.dtype == mx.float32 else streams.astype(mx.float32)
    u = update.astype(mx.float32)
    if extra is not None:
        u = u + extra.astype(mx.float32)

    w = 2.0 * mx.sigmoid(write_logit.astype(mx.float32))
    keep = 1.0 - float(max_forget) * mx.sigmoid(-retention_logit.astype(mx.float32))

    num_res = int(w.shape[0])
    coeff_shape = (*([1] * (streams_f32.ndim - 2)), num_res, 1)
    return streams_f32 * keep.reshape(coeff_shape) + mx.expand_dims(u, axis=-2) * w.reshape(
        coeff_shape
    )


def init_wide_streams(tok_emb: mx.array, params: Mistral5Params) -> mx.array:
    """Initialize `[B, S, num_residuals, dim]` FP32 residual streams from `[B, S, dim]` embeddings.

    Matches `mistral5_forward.zig:run`: `x = astype(embeddings, float32); concat([x, x, x])`
    (`wide_embedding = false`).
    """
    x = tok_emb.astype(mx.float32)
    n_res = int(params.wide_residual.num_residuals)
    if params.wide_residual.wide_embedding:
        if x.shape[-1] != n_res * params.dim:
            raise ValueError(
                f"wide_embedding=True expects last dim {n_res * params.dim}, got {x.shape[-1]}"
            )
        return x.reshape(*x.shape[:-1], n_res, params.dim)
    return mx.stack([x] * n_res, axis=-2)


def readout_wide_streams(
    streams: mx.array,
    norm_weight: mx.array,
    params: Mistral5Params,
    read_logit: mx.array | None = None,
) -> mx.array:
    """Final trunk wide-residual readout (`wide_residual_readout.read_logit` + `norm.weight`)."""
    if read_logit is None:
        read_logit = getattr(params, "readout_read_logit", None)
    if read_logit is None:
        read_logit = mx.zeros((params.wide_residual.num_residuals,), dtype=mx.float32)
    return wide_stream_read(streams, read_logit, norm_weight, eps=params.norm_eps)


class WideResidualReader(nn.Module):
    """Read-only wide-residual stream mixer + RMSNorm (used for `shortcut_moe_reader`)."""

    def __init__(
        self,
        dim: int,
        num_residuals: int = 3,
        eps: float = 1e-5,
        *,
        read_logit: mx.array | None = None,
        norm_weight: mx.array | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_residuals = int(num_residuals)
        self.eps = float(eps)
        self.read_logit = (
            read_logit.astype(mx.float32)
            if read_logit is not None
            else mx.zeros((self.num_residuals,), dtype=mx.float32)
        )
        self.norm_weight = (
            norm_weight.astype(mx.bfloat16)
            if norm_weight is not None
            else mx.ones((self.dim,), dtype=mx.bfloat16)
        )

    def __call__(self, streams: mx.array) -> mx.array:
        return wide_stream_read(streams, self.read_logit, self.norm_weight, eps=self.eps)


class WideResidualConnect(nn.Module):
    """3-stream gated wide-residual reader + discounted writer (`mistral5_wide_res.zig`)."""

    def __init__(
        self,
        dim: int,
        num_residuals: int = 3,
        eps: float = 1e-5,
        max_forget: float = 0.1,
        *,
        write_init_scale: float = 0.01,
        retention_init: float = 0.999,
        read_logit: mx.array | None = None,
        norm_weight: mx.array | None = None,
        write_logit: mx.array | None = None,
        retention_logit: mx.array | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_residuals = int(num_residuals)
        self.eps = float(eps)
        self.max_forget = float(max_forget)

        self.read_logit = (
            read_logit.astype(mx.float32)
            if read_logit is not None
            else mx.zeros((self.num_residuals,), dtype=mx.float32)
        )
        self.norm_weight = (
            norm_weight.astype(mx.bfloat16)
            if norm_weight is not None
            else mx.ones((self.dim,), dtype=mx.bfloat16)
        )
        self.write_logit = (
            write_logit.astype(mx.float32)
            if write_logit is not None
            else mx.full(
                (self.num_residuals,),
                _default_write_logit(write_init_scale),
                dtype=mx.float32,
            )
        )
        self.retention_logit = (
            retention_logit.astype(mx.float32)
            if retention_logit is not None
            else mx.full(
                (self.num_residuals,),
                _default_retention_logit(retention_init, self.max_forget),
                dtype=mx.float32,
            )
        )

    def read(self, streams: mx.array) -> mx.array:
        return wide_stream_read(streams, self.read_logit, self.norm_weight, eps=self.eps)

    def write(
        self,
        streams: mx.array,
        update: mx.array,
        extra: mx.array | None = None,
    ) -> mx.array:
        return wide_stream_write(
            streams,
            update,
            self.write_logit,
            self.retention_logit,
            max_forget=self.max_forget,
            extra=extra,
        )

    def __call__(
        self,
        streams: mx.array,
        update_or_fn: mx.array | Callable[[mx.array], mx.array] | None = None,
        extra: mx.array | None = None,
    ) -> mx.array:
        if update_or_fn is None:
            return self.read(streams)
        if callable(update_or_fn):
            x = self.read(streams)
            y = update_or_fn(x)
            return self.write(streams, y, extra=extra)
        return self.write(streams, update_or_fn, extra=extra)


WideResidualConnection = WideResidualConnect


# ---------------------------------------------------------------------------
# Linear & LoRA Linear Projections
# ---------------------------------------------------------------------------


class Mistral5Linear(nn.Module):
    """Frozen BF16 linear projection (`weight` shape `[out_features, in_features]`)."""

    def __init__(
        self,
        weight: mx.array,
        canonical_prefix: str = "",
        *,
        out_dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        if weight.ndim != 2:
            raise ValueError(f"Mistral5Linear expects 2D weight, got shape {weight.shape}")
        self.weight = weight if weight.dtype == mx.bfloat16 else weight.astype(mx.bfloat16)
        self.out_features = int(self.weight.shape[0])
        self.in_features = int(self.weight.shape[1])
        self.canonical_prefix = str(canonical_prefix)
        self.out_dtype = out_dtype
        self.adapter_enabled: bool = False
        self.freeze(keys=["weight"], strict=False)

    def __call__(self, x: mx.array) -> mx.array:
        x_bf16 = x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16)
        if self.out_dtype == mx.float32:
            return x_bf16.astype(mx.float32) @ self.weight.astype(mx.float32).T
        y = x_bf16 @ self.weight.T
        return y if y.dtype == self.out_dtype else y.astype(self.out_dtype)


class Mistral5LoRALinear(Mistral5Linear):
    """Frozen BF16 base weight + trainable FP32 `lora_a` `[in, r]` & `lora_b` `[r, out]`."""

    def __init__(
        self,
        weight: mx.array,
        canonical_prefix: str,
        rank: int,
        alpha: float = 32.0,
        *,
        seed: int = 42,
        out_dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__(weight, canonical_prefix=canonical_prefix, out_dtype=out_dtype)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = (self.alpha / float(self.rank)) if self.rank > 0 else 0.0
        self.adapter_enabled: bool = self.rank > 0

        if self.rank > 0:
            rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
            bound = 1.0 / math.sqrt(self.in_features)
            a_np = rng.uniform(-bound, bound, size=(self.in_features, self.rank)).astype(
                np.float32
            )
            self.lora_a = mx.array(a_np)
            self.lora_b = mx.zeros((self.rank, self.out_features), dtype=mx.float32)
            self.freeze(keys=["weight"], strict=False)
            self.unfreeze(keys=["lora_a", "lora_b"], strict=False)

    def __call__(self, x: mx.array) -> mx.array:
        x_bf16 = x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16)
        if self.out_dtype == mx.float32:
            base = x_bf16.astype(mx.float32) @ self.weight.astype(mx.float32).T
        else:
            base = x_bf16 @ self.weight.T
        if not self.adapter_enabled or self.rank <= 0 or self.scale == 0.0:
            return base if base.dtype == self.out_dtype else base.astype(self.out_dtype)
        x_f32 = x_bf16.astype(mx.float32)
        delta = ((x_f32 @ self.lora_a) @ self.lora_b) * self.scale
        if self.out_dtype == mx.float32:
            return base.astype(mx.float32) + delta
        return (base.astype(mx.float32) + delta).astype(self.out_dtype)


def _iter_lora_modules(root: Any) -> list[Mistral5LoRALinear]:
    found: list[Mistral5LoRALinear] = []
    seen: set[int] = set()

    def _walk(obj: Any) -> None:
        oid = id(obj)
        if oid in seen:
            return
        if isinstance(obj, Mistral5LoRALinear):
            seen.add(oid)
            if obj.rank > 0 and "lora_a" in obj and "lora_b" in obj:
                found.append(obj)
            return
        if isinstance(obj, nn.Module):
            seen.add(oid)
            for val in obj.values():
                _walk(val)
            return
        if isinstance(obj, Mapping):
            seen.add(oid)
            for val in obj.values():
                _walk(val)
            return
        if isinstance(obj, (list, tuple)):
            seen.add(oid)
            for item in obj:
                _walk(item)

    _walk(root)
    return found


def collect_lora_tensors(layers_dict_or_list: Any) -> dict[str, mx.array]:
    """Export trainable LoRA tensors keyed as `{canonical_prefix}.lora_{a,b}`."""
    out: dict[str, mx.array] = {}
    for mod in _iter_lora_modules(layers_dict_or_list):
        if not mod.canonical_prefix:
            raise ValueError("Mistral5LoRALinear has empty canonical_prefix")
        out[f"{mod.canonical_prefix}.lora_a"] = mod.lora_a
        out[f"{mod.canonical_prefix}.lora_b"] = mod.lora_b
    return out


def restore_lora_tensors(
    layers_dict_or_list: Any,
    tensors: Mapping[str, mx.array],
    *,
    strict: bool = False,
) -> int:
    """Restore `{canonical_prefix}.lora_{a,b}` (or `model.layers.*` / `blocks.*`) tensors onto `Mistral5LoRALinear` modules."""
    restored = 0
    for mod in _iter_lora_modules(layers_dict_or_list):
        base = mod.canonical_prefix
        prefixes = [base, f"model.{base}"]
        if base.startswith("layers."):
            prefixes.append("blocks." + base[len("layers.") :])
        matched = False
        for pfx in prefixes:
            ka = f"{pfx}.lora_a"
            kb = f"{pfx}.lora_b"
            if ka in tensors and kb in tensors:
                mod.lora_a = tensors[ka].astype(mx.float32)
                mod.lora_b = tensors[kb].astype(mx.float32)
                restored += 1
                matched = True
                break
        if not matched and strict:
            raise KeyError(f"Missing LoRA pair ({base}.lora_a, {base}.lora_b) in tensors")
    return restored


_HF_TARGET_ALIASES: dict[str, tuple[str, ...]] = {
    "q_proj": ("attention.wq",),
    "k_proj": ("attention.wk",),
    "v_proj": ("attention.wv",),
    "o_proj": ("attention.wo",),
    "gate_proj": ("attention.wo_gate", "ffn.ffn.w1", "shared_experts.w1"),
    "up_proj": ("ffn.ffn.w1", "routed_expert_up_proj", "shared_experts.w1"),
    "down_proj": ("ffn.ffn.w2", "routed_expert_down_proj", "shared_experts.w2"),
}

_DEFAULT_LORA_REL_PATHS: frozenset[str] = frozenset(
    {
        "attention.wq",
        "attention.wk",
        "attention.wv",
        "attention.wo",
        "attention.wo_gate",
        "attention.w_beta",
        "attention.w_decay",
        "ffn.ffn.w1",
        "ffn.ffn.w2",
        "routed_expert_down_proj",
        "routed_expert_up_proj",
        "shared_experts.w1",
        "shared_experts.w2",
    }
)


def _should_apply_lora(
    canonical_prefix: str,
    rel_path: str,
    lora_rank: int,
    lora_targets: Sequence[str] | None,
) -> bool:
    if lora_rank <= 0:
        return False
    if lora_targets is None:
        return rel_path in _DEFAULT_LORA_REL_PATHS
    leaf = rel_path.split(".")[-1]
    is_indexer = rel_path.startswith("attention.indexer.")
    for raw_t in lora_targets:
        t = raw_t.strip()
        if not t:
            continue
        if t in ("all", "*"):
            return not is_indexer
        if t == canonical_prefix or t == rel_path:
            return True
        if t in _HF_TARGET_ALIASES and rel_path in _HF_TARGET_ALIASES[t]:
            return True
        # Avoid matching non-differentiable `attention.indexer.wk` when user specifies `"wk"`
        if not is_indexer and (leaf == t or rel_path.endswith(f".{t}")):
            return True
        if is_indexer and (t.startswith("indexer.") and rel_path == f"attention.{t}"):
            return True
    return False


def _make_projection(
    weight: mx.array,
    canonical_prefix: str,
    rel_path: str,
    *,
    lora_rank: int = 0,
    lora_alpha: float = 32.0,
    lora_targets: Sequence[str] | None = None,
    seed: int = 42,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> Mistral5Linear:
    if _should_apply_lora(canonical_prefix, rel_path, lora_rank, lora_targets):
        # Mix canonical_prefix deterministically into seed so projections don't share identical A
        proj_seed = int(seed)
        for ch in canonical_prefix.encode("utf-8"):
            proj_seed = ((proj_seed * 1315423911) ^ ch) & 0x7FFFFFFF
        return Mistral5LoRALinear(
            weight,
            canonical_prefix=canonical_prefix,
            rank=lora_rank,
            alpha=lora_alpha,
            seed=proj_seed,
            out_dtype=out_dtype,
        )
    return Mistral5Linear(weight, canonical_prefix=canonical_prefix, out_dtype=out_dtype)


# ---------------------------------------------------------------------------
# Activations & Normalization Helpers
# ---------------------------------------------------------------------------


def mistral5_squared_relu(
    x: mx.array,
    clamp_scale: float = 16.0,
    *,
    routed: bool = False,
) -> mx.array:
    """Tanh-clamped squared-ReLU (`mistral5_mlp.zig:sushi_m5_relu2` / `activationRefScaled`).

    - `c = clamp_scale * tanh(float32(bfloat16(x)) / clamp_scale)`
    - `r = max(c, 0)`
    - `routed=False` (dense FFN & shared expert): `bfloat16(r * r)`
    - `routed=True` (routed MXFP4 experts): `rb = float32(bfloat16(r)); bfloat16(rb * rb)`
    """
    in_dtype = x.dtype
    xf = x.astype(mx.bfloat16).astype(mx.float32)
    sc = float(clamp_scale)
    c = mx.maximum(sc * mx.tanh(xf / sc), 0.0)
    if routed:
        cb = c.astype(mx.bfloat16).astype(mx.float32)
        out_bf16 = (cb * cb).astype(mx.bfloat16)
        return out_bf16 if in_dtype == mx.bfloat16 else out_bf16.astype(in_dtype)
    return (c * c).astype(mx.bfloat16)


def mistral5_layer_norm_bf16(
    x: mx.array,
    weight: mx.array,
    bias: mx.array,
    eps: float = 1e-6,
) -> mx.array:
    """Full LayerNorm (mean + variance + scale + shift) rounded to BF16 (`mistral5_index.zig:normRef`)."""
    xf = x.astype(mx.bfloat16).astype(mx.float32)
    mean = mx.mean(xf, axis=-1, keepdims=True)
    diff = xf - mean
    inv = mx.rsqrt(mx.mean(diff * diff, axis=-1, keepdims=True) + float(eps))
    wf = weight.astype(mx.bfloat16).astype(mx.float32)
    bf = bias.astype(mx.bfloat16).astype(mx.float32)
    return (diff * inv * wf + bf).astype(mx.bfloat16)


# ---------------------------------------------------------------------------
# Sub-block 1: `Mistral5GDP` (3-Householder Gated Delta Product, `mistral5_gdp.zig`)
# ---------------------------------------------------------------------------


def _invert_unit_lower_tri_pow2(L: mx.array, m_pow2: int) -> mx.array:
    """Invert `(I + L)` for strictly lower-triangular `L` `[B, H, M, M]` (`M = 2^p`).

    Uses 2x2 block-triangular doubling (`b = 1, 2, 4, ..., M/2`). For L2-normalized keys
    and `beta in (0, 1)`, every sub-block inverse `(I + L_ii)^{-1}` has entries bounded by
    `O(1)` (contraction products `prod (I - beta k k^T)`), avoiding Neumann-series overflow
    even for collinear `beta -> 1` keys while remaining 100% pure MLX matmul ops.
    """
    bsz, heads, _, _ = L.shape
    T = mx.ones((bsz, heads, m_pow2, 1, 1), dtype=mx.float32)
    b = 1
    while b < m_pow2:
        nb = m_pow2 // (2 * b)
        T_pairs = T.reshape(bsz, heads, nb, 2, b, b)
        T0 = T_pairs[:, :, :, 0, :, :]
        T1 = T_pairs[:, :, :, 1, :, :]

        row1 = L.reshape(bsz, heads, nb, 2, b, m_pow2)[:, :, :, 1, :, :]
        cols = (
            mx.arange(nb, dtype=mx.int32)[:, None, None] * (2 * b)
            + mx.arange(b, dtype=mx.int32)[None, None, :]
        )
        A10 = mx.take_along_axis(row1, cols[None, None, :, :, :], axis=-1)

        BL = -mx.matmul(T1, mx.matmul(A10, T0))
        zeros = mx.zeros_like(T0)
        top = mx.concatenate([T0, zeros], axis=-1)
        bot = mx.concatenate([BL, T1], axis=-1)
        T = mx.concatenate([top, bot], axis=-2)
        b *= 2
    return T.reshape(bsz, heads, m_pow2, m_pow2)


def gdp_sequential_scan(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_decay: mx.array,
    beta: mx.array,
    initial_state: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Reference token-by-token 3-Householder recurrence matching `mistral5_gdp.zig:stepCpu`.

    Shapes:
      - `q`: `[B, S, H, dk]` (`float32`, already L2-normalized * `1/sqrt(dk)`)
      - `k`: `[B, S, H, U, dk]` (`float32`, already L2-normalized)
      - `v`: `[B, S, H, U, dv]` (`float32`)
      - `log_decay`: `[B, S, H]` (`float32`, `<= 0`)
      - `beta`: `[B, S, H, U]` (`float32`, `sigmoid(beta_proj)`)
      - `initial_state`: optional `[B, H, dv, dk]` (`float32`)
    Returns `(y, final_state)` with `y` `[B, S, H, dv]` (`float32`).
    """
    bsz, seq_len, heads, num_u, dk = k.shape
    dv = int(v.shape[-1])
    state = (
        initial_state.astype(mx.float32)
        if initial_state is not None
        else mx.zeros((bsz, heads, dv, dk), dtype=mx.float32)
    )
    decay = mx.exp(log_decay)
    ys: list[mx.array] = []
    for t in range(seq_len):
        state = state * decay[:, t, :, None, None]
        for h in range(num_u):
            kh = k[:, t, :, h, :]
            vh = v[:, t, :, h, :]
            bh = beta[:, t, :, h]
            proj = mx.sum(state * kh[:, :, None, :], axis=-1)
            delta = bh[:, :, None] * (vh - proj)
            state = state + delta[:, :, :, None] * kh[:, :, None, :]
        yt = mx.sum(state * q[:, t, :, None, :], axis=-1)
        ys.append(yt)
    return mx.stack(ys, axis=1), state


def _gdp_chunked_inner(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_decay: mx.array,
    beta: mx.array,
    state: mx.array,
    chunk_tokens: int,
) -> tuple[mx.array, mx.array]:
    """Inner chunkwise WY recurrence over a short token window (e.g. `<= 336` tokens)."""
    bsz, seq_len, heads, num_u, dk = k.shape
    dv = int(v.shape[-1])
    ys: list[mx.array] = []

    for t0 in range(0, seq_len, chunk_tokens):
        tc = min(chunk_tokens, seq_len - t0)
        m = tc * num_u

        m_pow2 = 2
        while m_pow2 < m:
            m_pow2 *= 2

        kc = k[:, t0 : t0 + tc].transpose(0, 2, 1, 3, 4).reshape(bsz, heads, m, dk)
        vc = v[:, t0 : t0 + tc].transpose(0, 2, 1, 3, 4).reshape(bsz, heads, m, dv)
        bc = beta[:, t0 : t0 + tc].transpose(0, 2, 1, 3).reshape(bsz, heads, m)
        qc = q[:, t0 : t0 + tc].transpose(0, 2, 1, 3)

        g_tok = log_decay[:, t0 : t0 + tc].transpose(0, 2, 1)[..., None]
        if num_u > 1:
            g_rest = mx.zeros((bsz, heads, tc, num_u - 1), dtype=mx.float32)
            g_micro = mx.concatenate([g_tok, g_rest], axis=-1).reshape(bsz, heads, m)
        else:
            g_micro = g_tok.reshape(bsz, heads, m)
        gamma = mx.cumsum(g_micro, axis=-1)

        if m < m_pow2:
            pad = m_pow2 - m
            kc_p = mx.pad(kc, [(0, 0), (0, 0), (0, pad), (0, 0)])
            vc_p = mx.pad(vc, [(0, 0), (0, 0), (0, pad), (0, 0)])
            bc_p = mx.pad(bc, [(0, 0), (0, 0), (0, pad)])
            gamma_tail = mx.repeat(gamma[:, :, -1:], pad, axis=-1)
            gamma_p = mx.concatenate([gamma, gamma_tail], axis=-1)
        else:
            kc_p, vc_p, bc_p, gamma_p = kc, vc, bc, gamma

        idx_m = mx.arange(m_pow2, dtype=mx.int32)
        strict_mask = (idx_m[:, None] > idx_m[None, :])[None, None, :, :]
        diff = mx.where(strict_mask, gamma_p[:, :, :, None] - gamma_p[:, :, None, :], 0.0)
        decay_mat = mx.where(strict_mask, mx.exp(diff), 0.0)
        kk = mx.matmul(kc_p, kc_p.swapaxes(-1, -2))
        L = bc_p[:, :, :, None] * decay_mat * kk

        T_inv = _invert_unit_lower_tri_pow2(L, m_pow2)
        sk = mx.matmul(kc_p, state.swapaxes(-1, -2))
        R = bc_p[:, :, :, None] * (vc_p - mx.exp(gamma_p)[:, :, :, None] * sk)
        U_mat = mx.matmul(T_inv, R)[:, :, :m, :]

        tau_c = mx.arange(tc, dtype=mx.int32) * num_u + (num_u - 1)
        gamma_q = mx.take(gamma, tau_c, axis=-1)
        read_mask = (tau_c[:, None] >= mx.arange(m, dtype=mx.int32)[None, :])[None, None, :, :]
        q_diff = mx.where(read_mask, gamma_q[:, :, :, None] - gamma[:, :, None, :], 0.0)
        q_decay = mx.where(read_mask, mx.exp(q_diff), 0.0)
        qk_mat = mx.matmul(qc, kc.swapaxes(-1, -2))
        sq = mx.matmul(qc, state.swapaxes(-1, -2))
        yc = mx.exp(gamma_q)[:, :, :, None] * sq + mx.matmul(q_decay * qk_mat, U_mat)
        ys.append(yc.transpose(0, 2, 1, 3))

        gamma_end = gamma[:, :, m - 1 : m]
        end_decay = mx.exp(gamma_end - gamma)
        state = mx.exp(gamma_end)[:, :, :, None] * state + mx.matmul(
            U_mat.swapaxes(-1, -2),
            end_decay[:, :, :, None] * kc,
        )

    return mx.concatenate(ys, axis=1), state


def _detach_f32_leaf(arr: mx.array) -> mx.array:
    sg = mx.stop_gradient(arr.astype(mx.float32))
    mx.eval(sg)
    return mx.array(np.array(sg, dtype=np.float32))


def gdp_chunked_recurrence(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_decay: mx.array,
    beta: mx.array,
    initial_state: mx.array | None = None,
    *,
    max_chunk_micro_steps: int = 64,
    macro_chunks: int = 16,
) -> tuple[mx.array, mx.array]:
    """Chunkwise parallel WY recurrence for `U`-Householder GDP in pure MLX ops.

    For long sequences (`S > macro_chunks * chunk_tokens`), evaluates and backpropagates
    macro-segments of `~336` tokens sequentially via `@mx.custom_function`, saving only
    the `[B, H, dv, dk]` (`0.75 MiB`) Markov state per segment so backward memory stays
    `< 250 MiB` even at `S = 20,480` instead of growing `O(S)` across hundreds of WY chunks.
    """
    bsz, seq_len, heads, num_u, dk = k.shape
    dv = int(v.shape[-1])
    state0 = (
        initial_state.astype(mx.float32)
        if initial_state is not None
        else mx.zeros((bsz, heads, dv, dk), dtype=mx.float32)
    )
    if seq_len == 0:
        return mx.zeros((bsz, 0, heads, dv), dtype=mx.float32), state0

    from .mistral5_gdp_metal import can_use_gdp_metal, gdp_metal_recurrence

    if can_use_gdp_metal(q, k, v, log_decay, beta, initial_state):
        return gdp_metal_recurrence(q, k, v, log_decay, beta, initial_state=initial_state)

    chunk_tokens = max(1, int(max_chunk_micro_steps) // max(1, num_u))
    seg_tokens = max(chunk_tokens, int(macro_chunks) * chunk_tokens)
    if seq_len <= seg_tokens or initial_state is not None:
        return _gdp_chunked_inner(q, k, v, log_decay, beta, state0, chunk_tokens)

    saved_seg_states: list[mx.array] = []
    final_state_box: list[mx.array] = []

    @mx.custom_function
    def _gdp_segmented_fn(
        q_in: mx.array,
        k_in: mx.array,
        v_in: mx.array,
        g_in: mx.array,
        b_in: mx.array,
    ) -> mx.array:
        q_l = _detach_f32_leaf(q_in)
        k_l = _detach_f32_leaf(k_in)
        v_l = _detach_f32_leaf(v_in)
        g_l = _detach_f32_leaf(g_in)
        b_l = _detach_f32_leaf(b_in)

        saved_seg_states.clear()
        final_state_box.clear()
        cur_st = mx.zeros((bsz, heads, dv, dk), dtype=mx.float32)
        y_parts: list[mx.array] = []

        for s0 in range(0, seq_len, seg_tokens):
            s1 = min(seq_len, s0 + seg_tokens)
            saved_seg_states.append(cur_st)
            y_s, cur_st = _gdp_chunked_inner(
                q_l[:, s0:s1],
                k_l[:, s0:s1],
                v_l[:, s0:s1],
                g_l[:, s0:s1],
                b_l[:, s0:s1],
                cur_st,
                chunk_tokens,
            )
            mx.eval(y_s, cur_st)
            y_parts.append(y_s)

        final_state_box.append(cur_st)
        y_all = mx.concatenate(y_parts, axis=1)
        mx.eval(y_all)
        return y_all

    @_gdp_segmented_fn.vjp
    def _gdp_segmented_vjp(
        primals: Any,
        cotangent: mx.array,
        output: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        del output
        q_in, k_in, v_in, g_in, b_in = primals
        q_l = _detach_f32_leaf(q_in)
        k_l = _detach_f32_leaf(k_in)
        v_l = _detach_f32_leaf(v_in)
        g_l = _detach_f32_leaf(g_in)
        b_l = _detach_f32_leaf(b_in)
        dy_l = _detach_f32_leaf(cotangent)

        bounds = [(s0, min(seq_len, s0 + seg_tokens)) for s0 in range(0, seq_len, seg_tokens)]
        n_segs = len(bounds)
        if len(saved_seg_states) != n_segs:
            # Re-populate boundary states if VJP was invoked without cached forward states
            saved_seg_states.clear()
            tmp_st = mx.zeros((bsz, heads, dv, dk), dtype=mx.float32)
            for s0, s1 in bounds:
                saved_seg_states.append(tmp_st)
                _, tmp_st = _gdp_chunked_inner(
                    q_l[:, s0:s1],
                    k_l[:, s0:s1],
                    v_l[:, s0:s1],
                    g_l[:, s0:s1],
                    b_l[:, s0:s1],
                    tmp_st,
                    chunk_tokens,
                )
                mx.eval(tmp_st)

        dq_parts: list[Any] = [None] * n_segs
        dk_parts: list[Any] = [None] * n_segs
        dv_parts: list[Any] = [None] * n_segs
        dg_parts: list[Any] = [None] * n_segs
        db_parts: list[Any] = [None] * n_segs
        d_state_next = mx.zeros((bsz, heads, dv, dk), dtype=mx.float32)

        for idx in range(n_segs - 1, -1, -1):
            s0, s1 = bounds[idx]
            st_in = saved_seg_states[idx]

            def _seg_fn(
                qs: mx.array,
                ks: mx.array,
                vs: mx.array,
                gs: mx.array,
                bs: mx.array,
                sts: mx.array,
            ) -> tuple[mx.array, mx.array]:
                return _gdp_chunked_inner(qs, ks, vs, gs, bs, sts, chunk_tokens)

            _, (dqs, dks, dvs, dgs, dbs, d_state_prev) = mx.vjp(
                _seg_fn,
                [
                    q_l[:, s0:s1],
                    k_l[:, s0:s1],
                    v_l[:, s0:s1],
                    g_l[:, s0:s1],
                    b_l[:, s0:s1],
                    st_in,
                ],
                [dy_l[:, s0:s1], d_state_next],
            )
            dq_parts[idx] = _detach_f32_leaf(dqs)
            dk_parts[idx] = _detach_f32_leaf(dks)
            dv_parts[idx] = _detach_f32_leaf(dvs)
            dg_parts[idx] = _detach_f32_leaf(dgs)
            db_parts[idx] = _detach_f32_leaf(dbs)
            d_state_next = _detach_f32_leaf(d_state_prev)
            if idx % 8 == 0:
                mx.clear_cache()

        saved_seg_states.clear()
        dq_out = mx.concatenate(dq_parts, axis=1).astype(q_in.dtype)
        dk_out = mx.concatenate(dk_parts, axis=1).astype(k_in.dtype)
        dv_out = mx.concatenate(dv_parts, axis=1).astype(v_in.dtype)
        dg_out = mx.concatenate(dg_parts, axis=1).astype(g_in.dtype)
        db_out = mx.concatenate(db_parts, axis=1).astype(b_in.dtype)
        mx.eval(dq_out, dk_out, dv_out, dg_out, db_out)
        mx.clear_cache()
        return dq_out, dk_out, dv_out, dg_out, db_out

    y_res = _gdp_segmented_fn(q, k, v, log_decay, beta)
    end_st = final_state_box[0] if final_state_box else state0
    return y_res, end_st


class Mistral5GDP(nn.Module):
    """Differentiable Mistral 5 Gated Delta Product (`mistral5_gdp.zig`)."""

    L2_EPS: float = 1e-6

    def __init__(
        self,
        *,
        wq: Mistral5Linear,
        wk: Mistral5Linear,
        wv: Mistral5Linear,
        wo: Mistral5Linear,
        wo_gate: Mistral5Linear,
        w_beta: Mistral5Linear,
        w_decay: Mistral5Linear,
        q_conv1d_weight: mx.array,
        k_conv1d_weight: mx.array,
        v_conv1d_weight: mx.array,
        o_norm_weight: mx.array,
        A_log: mx.array,
        dt_bias: mx.array,
        n_qk_heads: int = 24,
        n_v_heads: int = 24,
        qk_head_dim: int = 128,
        v_head_dim: int = 64,
        conv_kernel_size: int = 4,
        num_householder: int = 3,
        norm_eps: float = 1e-5,
        lower_bound: float | None = None,
        norm_before_gate: bool = False,
        max_chunk_micro_steps: int = 64,
    ) -> None:
        super().__init__()
        self.n_qk_heads = int(n_qk_heads)
        self.n_v_heads = int(n_v_heads)
        self.qk_head_dim = int(qk_head_dim)
        self.v_head_dim = int(v_head_dim)
        self.conv_kernel_size = int(conv_kernel_size)
        self.num_householder = int(num_householder)
        self.norm_eps = float(norm_eps)
        self.lower_bound = float(lower_bound) if lower_bound is not None else None
        self.norm_before_gate = bool(norm_before_gate)
        self.max_chunk_micro_steps = int(max_chunk_micro_steps)

        if self.n_v_heads % self.n_qk_heads != 0:
            raise ValueError(
                f"n_v_heads ({self.n_v_heads}) must be divisible by n_qk_heads ({self.n_qk_heads})"
            )

        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        self.wo_gate = wo_gate
        self.w_beta = w_beta
        self.w_decay = w_decay

        self.q_conv1d_weight = q_conv1d_weight.astype(mx.bfloat16)
        self.k_conv1d_weight = k_conv1d_weight.astype(mx.bfloat16)
        self.v_conv1d_weight = v_conv1d_weight.astype(mx.bfloat16)
        self.o_norm_weight = o_norm_weight.astype(mx.bfloat16)
        self.A_log = A_log.astype(mx.float32)
        self.dt_bias = dt_bias.astype(mx.float32)

        self.freeze(
            keys=[
                "q_conv1d_weight",
                "k_conv1d_weight",
                "v_conv1d_weight",
                "o_norm_weight",
                "A_log",
                "dt_bias",
            ],
            strict=False,
        )

    def _causal_conv_silu(self, x_bf16: mx.array, filter_bf16: mx.array) -> mx.array:
        """Causal depthwise conv1d + SiLU in FP32 (`w[:, 0]` = oldest tap `t-(K-1)`, `w[:, K-1]` = `t`)."""
        bsz, seq_len, channels = x_bf16.shape
        k_size = self.conv_kernel_size
        wf = filter_bf16.astype(mx.float32)
        win = 4096
        if seq_len > win + k_size:
            out_parts: list[mx.array] = []
            halo_max = max(0, k_size - 1)
            for s0 in range(0, seq_len, win):
                s1 = min(seq_len, s0 + win)
                c_len = s1 - s0
                h0 = max(0, s0 - halo_max)
                xf_w = x_bf16[:, h0:s1, :].astype(mx.float32)
                need_pad = halo_max - (s0 - h0)
                if need_pad > 0:
                    pad = mx.zeros((bsz, need_pad, channels), dtype=mx.float32)
                    x_pad = mx.concatenate([pad, xf_w], axis=1)
                else:
                    x_pad = xf_w
                acc = x_pad[:, :c_len, :] * wf[None, None, :, 0]
                for tap in range(1, k_size):
                    acc = acc + x_pad[:, tap : tap + c_len, :] * wf[None, None, :, tap]
                out_parts.append(acc * mx.sigmoid(acc))
            return mx.concatenate(out_parts, axis=1)
        xf = x_bf16.astype(mx.float32)
        if k_size > 1:
            pad = mx.zeros((bsz, k_size - 1, channels), dtype=mx.float32)
            x_pad = mx.concatenate([pad, xf], axis=1)
        else:
            x_pad = xf
        acc = x_pad[:, :seq_len, :] * wf[None, None, :, 0]
        for tap in range(1, k_size):
            acc = acc + x_pad[:, tap : tap + seq_len, :] * wf[None, None, :, tap]
        return acc * mx.sigmoid(acc)

    def compute_log_decay(self, decay_proj: mx.array) -> mx.array:
        """Softplus decay rate `-exp(A_log) * softplus(decay + dt_bias)` with optional floor."""
        x = decay_proj.astype(mx.float32) + self.dt_bias.astype(mx.float32)
        # Clamp inner exp input to 20.0 so the unselected `mx.where` branch never overflows in VJP
        softplus = mx.where(x > 20.0, x, mx.log1p(mx.exp(mx.minimum(x, 20.0))))
        g = -mx.exp(self.A_log.astype(mx.float32)) * softplus
        if self.lower_bound is not None:
            g = mx.maximum(g, self.lower_bound)
        return g

    def _apply_mamba2_gate_norm(self, y_f32: mx.array, gate_bf16: mx.array) -> mx.array:
        """Per-head Mamba2 gated RMSNorm (`norm_before_gate=False`, SiLU gate, BF16 output)."""
        bsz, seq_len, hv, dv = y_f32.shape
        g_raw = gate_bf16.astype(mx.float32).reshape(bsz, seq_len, hv, dv)
        g_silu = g_raw * mx.sigmoid(g_raw)
        w = self.o_norm_weight.astype(mx.bfloat16).astype(mx.float32).reshape(1, 1, hv, dv)
        if not self.norm_before_gate:
            yg = y_f32 * g_silu
            inv = mx.rsqrt(mx.mean(yg * yg, axis=-1, keepdims=True) + self.norm_eps)
            out = yg * inv * w
        else:
            inv = mx.rsqrt(mx.mean(y_f32 * y_f32, axis=-1, keepdims=True) + self.norm_eps)
            out = y_f32 * inv * w * g_silu
        return out.reshape(bsz, seq_len, hv * dv).astype(mx.bfloat16)

    def forward_pre_recurrence(
        self,
        x: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        bsz, seq_len, _ = x.shape
        q_proj = self.wq(x)
        k_proj = self.wk(x)
        v_proj = self.wv(x)
        gate_proj = self.wo_gate(x)
        decay_proj = self.w_decay(x)
        beta_proj = self.w_beta(x)

        q_ch = int(q_proj.shape[-1])
        k_ch = int(k_proj.shape[-1])
        qkv_in = mx.concatenate([q_proj, k_proj, v_proj], axis=-1)
        qkv_filter = mx.concatenate(
            [self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight],
            axis=0,
        )
        z = self._causal_conv_silu(qkv_in, qkv_filter)
        z_q = z[:, :, :q_ch].reshape(bsz, seq_len, self.n_qk_heads, self.qk_head_dim)
        z_k = z[:, :, q_ch : q_ch + k_ch].reshape(
            bsz, seq_len, self.n_qk_heads, self.num_householder, self.qk_head_dim
        )
        z_v = z[:, :, q_ch + k_ch :].reshape(
            bsz, seq_len, self.n_v_heads, self.num_householder, self.v_head_dim
        )

        q_scale = 1.0 / math.sqrt(self.qk_head_dim)
        q_norm = z_q * (q_scale * mx.rsqrt(mx.sum(z_q * z_q, axis=-1, keepdims=True) + self.L2_EPS))
        k_norm = z_k * mx.rsqrt(mx.sum(z_k * z_k, axis=-1, keepdims=True) + self.L2_EPS)

        repeat_kv = self.n_v_heads // self.n_qk_heads
        if repeat_kv > 1:
            q_norm = mx.repeat(q_norm, repeat_kv, axis=2)
            k_norm = mx.repeat(k_norm, repeat_kv, axis=2)

        log_decay = self.compute_log_decay(decay_proj)
        beta = mx.sigmoid(
            beta_proj.astype(mx.float32).reshape(
                bsz, seq_len, self.n_v_heads, self.num_householder
            )
        )
        return q_norm, k_norm, z_v, log_decay, beta, gate_proj

    def forward_post_recurrence(self, y_rec: mx.array, gate_proj: mx.array) -> mx.array:
        gated = self._apply_mamba2_gate_norm(y_rec, gate_proj)
        return self.wo(gated)

    def eager_recurrence_fwd_bwd(
        self,
        q_norm: mx.array,
        k_norm: mx.array,
        z_v: mx.array,
        log_decay: mx.array,
        beta: mx.array,
        *,
        macro_chunks: int = 16,
    ) -> tuple[mx.array, Callable[[mx.array], tuple[mx.array, mx.array, mx.array, mx.array, mx.array]]]:
        """Top-level (`in_tracing() == false`) segmented GDP recurrence + backward closure."""
        from .mistral5_gdp_metal import can_use_gdp_metal, gdp_metal_fwd_with_tape

        if can_use_gdp_metal(q_norm, k_norm, z_v, log_decay, beta):
            y_metal, _, bwd_metal = gdp_metal_fwd_with_tape(q_norm, k_norm, z_v, log_decay, beta)
            return y_metal, bwd_metal

        bsz, seq_len, heads, num_u, dk = k_norm.shape
        dv = int(z_v.shape[-1])
        chunk_tokens = max(1, int(self.max_chunk_micro_steps) // max(1, num_u))
        seg_tokens = max(chunk_tokens, int(macro_chunks) * chunk_tokens)
        bounds = [(s0, min(seq_len, s0 + seg_tokens)) for s0 in range(0, seq_len, seg_tokens)]

        saved_states: list[mx.array] = []
        cur_st = mx.zeros((bsz, heads, dv, dk), dtype=mx.float32)
        y_parts: list[mx.array] = []
        for s0, s1 in bounds:
            saved_states.append(cur_st)
            y_s, cur_st = _gdp_chunked_inner(
                q_norm[:, s0:s1],
                k_norm[:, s0:s1],
                z_v[:, s0:s1],
                log_decay[:, s0:s1],
                beta[:, s0:s1],
                cur_st,
                chunk_tokens,
            )
            y_s = mx.stop_gradient(y_s)
            cur_st = mx.stop_gradient(cur_st)
            mx.eval(y_s, cur_st)
            y_parts.append(y_s)

        y_all = mx.concatenate(y_parts, axis=1)
        mx.eval(y_all)

        def _bwd(dy_all: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
            n_segs = len(bounds)
            dq_p: list[Any] = [None] * n_segs
            dk_p: list[Any] = [None] * n_segs
            dv_p: list[Any] = [None] * n_segs
            dg_p: list[Any] = [None] * n_segs
            db_p: list[Any] = [None] * n_segs
            d_st = mx.zeros((bsz, heads, dv, dk), dtype=mx.float32)

            for idx in range(n_segs - 1, -1, -1):
                s0, s1 = bounds[idx]
                st_in = saved_states[idx]

                def _seg_fn(
                    qs: mx.array,
                    ks: mx.array,
                    vs: mx.array,
                    gs: mx.array,
                    bs: mx.array,
                    sts: mx.array,
                ) -> tuple[mx.array, mx.array]:
                    return _gdp_chunked_inner(qs, ks, vs, gs, bs, sts, chunk_tokens)

                _, (dqs, dks, dvs, dgs, dbs, d_st_prev) = mx.vjp(
                    _seg_fn,
                    [
                        q_norm[:, s0:s1],
                        k_norm[:, s0:s1],
                        z_v[:, s0:s1],
                        log_decay[:, s0:s1],
                        beta[:, s0:s1],
                        st_in,
                    ],
                    [dy_all[:, s0:s1].astype(mx.float32), d_st],
                )
                mx.eval(dqs, dks, dvs, dgs, dbs, d_st_prev)
                dq_p[idx] = dqs
                dk_p[idx] = dks
                dv_p[idx] = dvs
                dg_p[idx] = dgs
                db_p[idx] = dbs
                d_st = d_st_prev
                if idx % 4 == 0:
                    mx.clear_cache()

            saved_states.clear()
            res = (
                mx.concatenate(dq_p, axis=1),
                mx.concatenate(dk_p, axis=1),
                mx.concatenate(dv_p, axis=1),
                mx.concatenate(dg_p, axis=1),
                mx.concatenate(db_p, axis=1),
            )
            mx.eval(*res)
            mx.clear_cache()
            return res

        return y_all, _bwd

    def __call__(self, x: mx.array, *, sequential_ref: bool = False) -> mx.array:
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x[None, :, :]
        bsz, seq_len, _ = x.shape

        q_proj = self.wq(x)
        k_proj = self.wk(x)
        v_proj = self.wv(x)
        gate_proj = self.wo_gate(x)
        decay_proj = self.w_decay(x)
        beta_proj = self.w_beta(x)

        # Fuse causal conv1d across concatenated [Q, K, V] channels for fewer launches
        q_ch = int(q_proj.shape[-1])
        k_ch = int(k_proj.shape[-1])
        qkv_in = mx.concatenate([q_proj, k_proj, v_proj], axis=-1)
        qkv_filter = mx.concatenate(
            [self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight],
            axis=0,
        )
        z = self._causal_conv_silu(qkv_in, qkv_filter)
        z_q = z[:, :, :q_ch].reshape(bsz, seq_len, self.n_qk_heads, self.qk_head_dim)
        z_k = z[:, :, q_ch : q_ch + k_ch].reshape(
            bsz, seq_len, self.n_qk_heads, self.num_householder, self.qk_head_dim
        )
        z_v = z[:, :, q_ch + k_ch :].reshape(
            bsz, seq_len, self.n_v_heads, self.num_householder, self.v_head_dim
        )

        # L2 normalize Q (with 1/sqrt(dk)) and K (with 1.0) using l2_eps = 1e-6
        q_scale = 1.0 / math.sqrt(self.qk_head_dim)
        q_norm = z_q * (q_scale * mx.rsqrt(mx.sum(z_q * z_q, axis=-1, keepdims=True) + self.L2_EPS))
        k_norm = z_k * mx.rsqrt(mx.sum(z_k * z_k, axis=-1, keepdims=True) + self.L2_EPS)

        repeat_kv = self.n_v_heads // self.n_qk_heads
        if repeat_kv > 1:
            q_norm = mx.repeat(q_norm, repeat_kv, axis=2)
            k_norm = mx.repeat(k_norm, repeat_kv, axis=2)

        log_decay = self.compute_log_decay(decay_proj)
        beta = mx.sigmoid(
            beta_proj.astype(mx.float32).reshape(
                bsz, seq_len, self.n_v_heads, self.num_householder
            )
        )

        if sequential_ref:
            y_rec, _ = gdp_sequential_scan(q_norm, k_norm, z_v, log_decay, beta)
        else:
            y_rec, _ = gdp_chunked_recurrence(
                q_norm,
                k_norm,
                z_v,
                log_decay,
                beta,
                max_chunk_micro_steps=self.max_chunk_micro_steps,
            )

        gated = self._apply_mamba2_gate_norm(y_rec, gate_proj)
        out = self.wo(gated)
        return out[0] if squeeze_batch else out


# ---------------------------------------------------------------------------
# Sub-block 2: `Mistral5DSA` (Dynamic Sparse NoPE Attention, `mistral5_attn.zig` & `mistral5_index.zig`)
# ---------------------------------------------------------------------------


Mistral5SharedDSAState = tuple[mx.array, mx.array, mx.array]


class Mistral5DSAIndexer(nn.Module):
    """Causal multi-head LayerNorm + ReLU top-`k` sparse key selector (`mistral5_index.zig`)."""

    def __init__(
        self,
        *,
        wq_b: Mistral5Linear,
        wk: Mistral5Linear,
        weights_proj: Mistral5Linear,
        q_input_norm_weight: mx.array,
        q_input_norm_bias: mx.array,
        k_norm_weight: mx.array,
        k_norm_bias: mx.array,
        n_heads: int = 4,
        head_dim: int = 128,
        topk: int = 2048,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.topk = int(topk)
        self.norm_eps = float(norm_eps)
        self.wscale = 1.0 / math.sqrt(self.n_heads * self.head_dim)

        self.wq_b = wq_b
        self.wk = wk
        self.weights_proj = weights_proj
        self.q_input_norm_weight = q_input_norm_weight.astype(mx.bfloat16)
        self.q_input_norm_bias = q_input_norm_bias.astype(mx.bfloat16)
        self.k_norm_weight = k_norm_weight.astype(mx.bfloat16)
        self.k_norm_bias = k_norm_bias.astype(mx.bfloat16)

        self.freeze(
            keys=[
                "q_input_norm_weight",
                "q_input_norm_bias",
                "k_norm_weight",
                "k_norm_bias",
            ],
            strict=False,
        )

    def compute_scores(self, x: mx.array) -> mx.array:
        """Compute `[B, S, S]` causal DSA scores (`-inf` on future positions `j > t`)."""
        bsz, seq_len, _ = x.shape
        k_raw = self.wk(x)
        kn = mistral5_layer_norm_bf16(
            k_raw, self.k_norm_weight, self.k_norm_bias, eps=self.norm_eps
        )  # [B, S, idx_dim]

        xn = mistral5_layer_norm_bf16(
            x, self.q_input_norm_weight, self.q_input_norm_bias, eps=self.norm_eps
        )
        q = self.wq_b(xn).reshape(bsz, seq_len, self.n_heads, self.head_dim)
        weights = self.weights_proj(x)  # [B, S, n_heads], signed BF16

        # score[b, t, j] = sum_h float(weights[b, t, h]) * wscale * max(dot(q[b, t, h], kn[b, j]), 0)
        qf = q.astype(mx.float32).transpose(0, 2, 1, 3)  # [B, H_idx, S, D_idx]
        kf = kn.astype(mx.float32)  # [B, S, D_idx]
        dots = mx.matmul(qf, kf[:, None, :, :].swapaxes(-1, -2))  # [B, H_idx, S, S]
        relu_dots = mx.maximum(dots, 0.0)
        wf = weights.astype(mx.float32).transpose(0, 2, 1)[:, :, :, None] * self.wscale
        scores = mx.sum(wf * relu_dots, axis=1)  # [B, S, S]

        pos = mx.arange(seq_len, dtype=mx.int32)
        causal = (pos[:, None] >= pos[None, :])[None, :, :]
        return mx.where(causal, scores, -float("inf"))

    def __call__(self, x: mx.array, *, q_tile: int = 256) -> mx.array:
        """Return `mx.stop_gradient` int32 top-`k` indices `[B, S, topk]`, or empty `[0]` when `S <= topk`."""
        seq_len = int(x.shape[1])
        if seq_len <= self.topk:
            return mx.zeros((0,), dtype=mx.int32)

        x_sg = mx.stop_gradient(x)
        bsz = int(x_sg.shape[0])
        if seq_len <= max(int(q_tile), 512):
            scores = self.compute_scores(x_sg)
            picks = mx.argpartition(-scores, kth=self.topk - 1, axis=-1)[..., : self.topk]
            return mx.stop_gradient(picks.astype(mx.int32))

        # Query-tiled causal top-k indexer (matches `mistral5_index.zig:281`), keeping peak RAM < 100 MiB at S=20k.
        k_raw = self.wk(x_sg)
        kn = mistral5_layer_norm_bf16(
            k_raw, self.k_norm_weight, self.k_norm_bias, eps=self.norm_eps
        )
        xn = mistral5_layer_norm_bf16(
            x_sg, self.q_input_norm_weight, self.q_input_norm_bias, eps=self.norm_eps
        )
        q = self.wq_b(xn).reshape(bsz, seq_len, self.n_heads, self.head_dim)
        weights = self.weights_proj(x_sg)

        qf_all = q.astype(mx.float32).transpose(0, 2, 1, 3)  # [B, H_idx, S, D_idx]
        kf_all = kn.astype(mx.float32)  # [B, S, D_idx]
        wf_all = weights.astype(mx.float32).transpose(0, 2, 1) * self.wscale  # [B, H_idx, S]

        step = max(64, int(q_tile))
        tile_picks: list[mx.array] = []
        for idx_step, t0 in enumerate(range(0, seq_len, step), 1):
            t1 = min(seq_len, t0 + step)
            k_lim = max(t1, self.topk)
            qf_t = qf_all[:, :, t0:t1, :]  # [B, H_idx, q_len, D_idx]
            kf_t = kf_all[:, :k_lim, :]  # [B, k_lim, D_idx]
            dots_t = mx.matmul(qf_t, kf_t[:, None, :, :].swapaxes(-1, -2))  # [B, H_idx, q_len, k_lim]
            relu_t = mx.maximum(dots_t, 0.0)
            wf_t = wf_all[:, :, t0:t1, None]
            scores_t = mx.sum(wf_t * relu_t, axis=1)  # [B, q_len, k_lim]
            q_pos = mx.arange(t0, t1, dtype=mx.int32)[:, None]
            k_pos = mx.arange(k_lim, dtype=mx.int32)[None, :]
            causal_t = (q_pos >= k_pos)[None, :, :]
            masked_t = mx.where(causal_t, scores_t, -float("inf"))
            p_t = mx.stop_gradient(
                mx.argpartition(-masked_t, kth=self.topk - 1, axis=-1)[..., : self.topk].astype(mx.int32)
            )
            tile_picks.append(p_t)
            if idx_step % 4 == 0:
                mx.eval(*tile_picks[-4:])

        out_picks = mx.stop_gradient(mx.concatenate(tile_picks, axis=1))
        mx.eval(out_picks)
        return out_picks


class Mistral5DSA(nn.Module):
    """Differentiable Mistral 5 NoPE MQA/GQA with causal sparse top-`k` DSA selection.

    Supports all three `dsa.sharing` modes (`mistral5_config.zig:applySharing`):
      - `"full"` (`has_indexer=True, use_sparse=True`): computes its own `picks` via `indexer`
        and its own `(k, v)` projections; when `return_shared=True`, returns `(out, (picks, k, v))`.
      - `"shared"` (`has_indexer=False, use_sparse=True`): consumes `shared_dsa = (picks, k, v)`
        from an earlier `"full"` producer, reusing `picks` (and `(k, v)` as well if `wk`/`wv`
        are omitted / shared).
      - `"off"` (`has_indexer=False, use_sparse=False`): dense causal NoPE MQA/GQA.

    Note on `mlx.nn.utils.checkpoint`: MLX's `mx.checkpoint` C++ VJP expects every tensor
    returned directly across a checkpoint boundary to lie on the differentiable graph
    (do not return `stop_gradient` `picks` as a raw checkpoint output tuple leaf; keep
    `picks` in a Python closure/sidecar and pass only differentiable `(streams, k, v)`
    leaves across `mx.checkpoint`).
    """

    def __init__(
        self,
        *,
        wq: Mistral5Linear,
        wo: Mistral5Linear,
        wk: Mistral5Linear | None = None,
        wv: Mistral5Linear | None = None,
        indexer: Mistral5DSAIndexer | None = None,
        n_heads: int = 16,
        n_kv_heads: int = 1,
        head_dim: int = 256,
        topk: int = 2048,
        use_sparse: bool = True,
    ) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.topk = int(topk)
        self.use_sparse = bool(use_sparse)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )

        self.wq = wq
        self.wo = wo
        if wk is not None:
            self.wk = wk
        if wv is not None:
            self.wv = wv
        if indexer is not None:
            self.indexer = indexer

    @property
    def has_indexer(self) -> bool:
        return "indexer" in self

    @property
    def owns_kv(self) -> bool:
        return "wk" in self and "wv" in self

    def _dense_causal_attention(self, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        # q: [B, S, H_q, D], k/v: [B, S, H_kv, D], NoPE causal
        qh = q.transpose(0, 2, 1, 3)
        kh = k.transpose(0, 2, 1, 3)
        vh = v.transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(
            qh, kh, vh, scale=self.scale, mask="causal"
        )
        return out.transpose(0, 2, 1, 3).astype(mx.bfloat16)

    def _sparse_causal_attention(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        picks: mx.array,
        *,
        q_tile: int = 64,
    ) -> mx.array:
        # q: [B, S, H_q, D], k/v: [B, S, H_kv, D], picks: [B, S, K_sel]
        bsz, seq_len, h_q, d = q.shape
        h_kv = self.n_kv_heads
        k_sel_cnt = int(picks.shape[-1])
        picks = mx.stop_gradient(picks.astype(mx.int32))
        scale = self.scale

        # Cast K/V to float32 BEFORE tiled gather so `mx.take` VJP accumulates scatter-add gradients
        # in IEEE float32 rather than non-deterministic 7-bit-mantissa bfloat16!
        k_flat = k.reshape(bsz * seq_len, h_kv, d).astype(mx.float32)
        v_flat = v.reshape(bsz * seq_len, h_kv, d).astype(mx.float32)
        batch_offsets = mx.arange(bsz, dtype=mx.int32)[:, None, None] * seq_len

        def _attend_gathered(
            q_sub: mx.array,
            k_g: mx.array,
            v_g: mx.array,
            valid_sub: mx.array,
        ) -> mx.array:
            q_len = int(q_sub.shape[1])
            if h_kv == 1:
                kf = k_g.squeeze(-2)
                vf = v_g.squeeze(-2)
                qf = q_sub.astype(mx.float32)
                logits = mx.matmul(qf, kf.swapaxes(-1, -2)) * scale
                logits = mx.where(valid_sub[:, :, None, :], logits, -float("inf"))
                weights = mx.softmax(logits, axis=-1)
                return mx.matmul(weights, vf).astype(mx.bfloat16)

            groups = h_q // h_kv
            qf_g = q_sub.astype(mx.float32).reshape(bsz, q_len, h_kv, groups, d)
            kf_g = k_g.transpose(0, 1, 3, 4, 2)
            vf_g = v_g.transpose(0, 1, 3, 2, 4)
            logits = mx.matmul(qf_g, kf_g) * scale
            logits = mx.where(valid_sub[:, :, None, None, :], logits, -float("inf"))
            weights = mx.softmax(logits, axis=-1)
            return mx.matmul(weights, vf_g).reshape(bsz, q_len, h_q, d).astype(mx.bfloat16)

        step = max(16, int(q_tile))
        if seq_len <= step:
            t_pos = mx.arange(seq_len, dtype=mx.int32)[None, :, None]
            valid = mx.stop_gradient((picks >= 0) & (picks <= t_pos))
            safe_picks = mx.clip(picks, 0, seq_len - 1)
            flat_idx = mx.stop_gradient((batch_offsets + safe_picks).reshape(-1))
            k_g0 = mx.take(k_flat, flat_idx, axis=0).reshape(bsz, seq_len, k_sel_cnt, h_kv, d)
            v_g0 = mx.take(v_flat, flat_idx, axis=0).reshape(bsz, seq_len, k_sel_cnt, h_kv, d)
            return _attend_gathered(q, k_g0, v_g0, valid)

        # Eager tile-by-tile forward + custom VJP: evaluates and frees ONE `q_tile` (~128-256 MiB) at a time
        # instead of letting MLX expand all `S / q_tile` checkpointed tiles simultaneously during backward!
        tile_specs: list[tuple[int, int, mx.array, mx.array]] = []
        for t0 in range(0, seq_len, step):
            t1 = min(seq_len, t0 + step)
            picks_sub = picks[:, t0:t1, :]
            t_pos_sub = mx.arange(t0, t1, dtype=mx.int32)[None, :, None]
            valid_sub = mx.stop_gradient((picks_sub >= 0) & (picks_sub <= t_pos_sub))
            safe_sub = mx.clip(picks_sub, 0, seq_len - 1)
            flat_idx_sub = mx.stop_gradient((batch_offsets + safe_sub).reshape(-1))
            mx.eval(valid_sub, flat_idx_sub)
            tile_specs.append((t0, t1, flat_idx_sub, valid_sub))

        @mx.custom_function
        def _sparse_tiled_fn(q_in: mx.array, kf_in: mx.array, vf_in: mx.array) -> mx.array:
            q_l = _detach_f32_leaf(q_in).astype(q_in.dtype)
            kf_l = _detach_f32_leaf(kf_in)
            vf_l = _detach_f32_leaf(vf_in)
            outs: list[mx.array] = []
            for idx_t, (t0, t1, fidx, val_m) in enumerate(tile_specs, 1):
                q_len = t1 - t0
                kg = mx.take(kf_l, fidx, axis=0).reshape(bsz, q_len, k_sel_cnt, h_kv, d)
                vg = mx.take(vf_l, fidx, axis=0).reshape(bsz, q_len, k_sel_cnt, h_kv, d)
                o_t = _attend_gathered(q_l[:, t0:t1], kg, vg, val_m)
                mx.eval(o_t)
                outs.append(o_t)
                if idx_t % 8 == 0:
                    mx.clear_cache()
            res = mx.concatenate(outs, axis=1)
            mx.eval(res)
            mx.clear_cache()
            return res

        @_sparse_tiled_fn.vjp
        def _sparse_tiled_vjp(
            primals: Any,
            cotangent: mx.array,
            output: mx.array,
        ) -> tuple[mx.array, mx.array, mx.array]:
            # Analytic softmax-SDPA VJP per query tile (zero nested `mx.vjp` calls -> zero higher-order graph retention!)
            del output
            q_in, kf_in, vf_in = primals
            q_l = _detach_f32_leaf(q_in)
            kf_l = _detach_f32_leaf(kf_in)
            vf_l = _detach_f32_leaf(vf_in)
            do_l = _detach_f32_leaf(cotangent.astype(mx.bfloat16))

            dk_acc = mx.zeros_like(kf_l)
            dv_acc = mx.zeros_like(vf_l)
            dq_parts: list[mx.array] = []
            groups = h_q // h_kv

            for idx_t, (t0, t1, fidx, val_m) in enumerate(tile_specs, 1):
                q_len = t1 - t0
                kg = mx.take(kf_l, fidx, axis=0).reshape(bsz, q_len, k_sel_cnt, h_kv, d)
                vg = mx.take(vf_l, fidx, axis=0).reshape(bsz, q_len, k_sel_cnt, h_kv, d)
                q_sub = q_l[:, t0:t1]
                do_sub = do_l[:, t0:t1]

                if h_kv == 1:
                    kf = kg.squeeze(-2)  # [B, q_len, K_sel, D]
                    vf = vg.squeeze(-2)  # [B, q_len, K_sel, D]
                    logits = mx.matmul(q_sub, kf.swapaxes(-1, -2)) * scale
                    logits = mx.where(val_m[:, :, None, :], logits, -float("inf"))
                    p = mx.softmax(logits, axis=-1)  # [B, q_len, H_q, K_sel]
                    dp = mx.matmul(do_sub, vf.swapaxes(-1, -2))
                    dv_t = mx.matmul(p.swapaxes(-1, -2), do_sub)  # [B, q_len, K_sel, D]
                    dlogits = p * (dp - mx.sum(p * dp, axis=-1, keepdims=True)) * scale
                    dq_t = mx.matmul(dlogits, kf)  # [B, q_len, H_q, D]
                    dk_t = mx.matmul(dlogits.swapaxes(-1, -2), q_sub)  # [B, q_len, K_sel, D]
                    dkg_flat = dk_t.reshape(-1, 1, d)
                    dvg_flat = dv_t.reshape(-1, 1, d)
                else:
                    qf_g = q_sub.reshape(bsz, q_len, h_kv, groups, d)
                    dof_g = do_sub.reshape(bsz, q_len, h_kv, groups, d)
                    kf_g = kg.transpose(0, 1, 3, 4, 2)  # [B, q_len, H_kv, D, K_sel]
                    vf_g = vg.transpose(0, 1, 3, 2, 4)  # [B, q_len, H_kv, K_sel, D]
                    logits = mx.matmul(qf_g, kf_g) * scale
                    logits = mx.where(val_m[:, :, None, None, :], logits, -float("inf"))
                    p = mx.softmax(logits, axis=-1)  # [B, q_len, H_kv, groups, K_sel]
                    dp = mx.matmul(dof_g, vf_g.swapaxes(-1, -2))
                    dv_g = mx.matmul(p.swapaxes(-1, -2), dof_g)  # [B, q_len, H_kv, K_sel, D]
                    dlogits = p * (dp - mx.sum(p * dp, axis=-1, keepdims=True)) * scale
                    dq_t = mx.matmul(dlogits, vf_g * 0.0 + kf_g.swapaxes(-1, -2)).reshape(
                        bsz, q_len, h_q, d
                    )
                    dk_g = mx.matmul(dlogits.swapaxes(-1, -2), qf_g)  # [B, q_len, H_kv, K_sel, D]
                    dkg_flat = dk_g.transpose(0, 1, 3, 2, 4).reshape(-1, h_kv, d)
                    dvg_flat = dv_g.transpose(0, 1, 3, 2, 4).reshape(-1, h_kv, d)

                dk_acc = dk_acc.at[fidx].add(dkg_flat)
                dv_acc = dv_acc.at[fidx].add(dvg_flat)
                mx.eval(dq_t, dk_acc, dv_acc)
                dq_parts.append(dq_t)
                if idx_t % 8 == 0:
                    mx.clear_cache()

            dq_out = mx.concatenate(dq_parts, axis=1).astype(q_in.dtype)
            dk_out = dk_acc.astype(kf_in.dtype)
            dv_out = dv_acc.astype(vf_in.dtype)
            mx.eval(dq_out, dk_out, dv_out)
            mx.clear_cache()
            return dq_out, dk_out, dv_out

        return _sparse_tiled_fn(q, k_flat, v_flat)

    def backward_sparse_causal_eager(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        picks: mx.array,
        do_attn: mx.array,
        *,
        q_tile: int = 64,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Top-level (`in_tracing() == false`) analytic backward for `_sparse_causal_attention`."""
        bsz, seq_len, h_q, d = q.shape
        h_kv = self.n_kv_heads
        k_sel_cnt = int(picks.shape[-1])
        scale = self.scale
        groups = h_q // h_kv
        step = max(16, int(q_tile))

        qf_all = mx.stop_gradient(q.astype(mx.float32))
        kf_flat = mx.stop_gradient(k.reshape(bsz * seq_len, h_kv, d).astype(mx.float32))
        vf_flat = mx.stop_gradient(v.reshape(bsz * seq_len, h_kv, d).astype(mx.float32))
        dof_all = mx.stop_gradient(do_attn.astype(mx.bfloat16).astype(mx.float32))
        picks_sg = mx.stop_gradient(picks.astype(mx.int32))
        mx.eval(qf_all, kf_flat, vf_flat, dof_all, picks_sg)

        batch_offsets = mx.arange(bsz, dtype=mx.int32)[:, None, None] * seq_len
        dk_acc = mx.zeros_like(kf_flat)
        dv_acc = mx.zeros_like(vf_flat)
        dq_parts: list[mx.array] = []

        for idx_t, t0 in enumerate(range(0, seq_len, step), 1):
            t1 = min(seq_len, t0 + step)
            q_len = t1 - t0
            picks_sub = picks_sg[:, t0:t1, :]
            t_pos_sub = mx.arange(t0, t1, dtype=mx.int32)[None, :, None]
            val_m = (picks_sub >= 0) & (picks_sub <= t_pos_sub)
            safe_sub = mx.clip(picks_sub, 0, seq_len - 1)
            fidx = (batch_offsets + safe_sub).reshape(-1)

            kg = mx.take(kf_flat, fidx, axis=0).reshape(bsz, q_len, k_sel_cnt, h_kv, d)
            vg = mx.take(vf_flat, fidx, axis=0).reshape(bsz, q_len, k_sel_cnt, h_kv, d)
            q_sub = qf_all[:, t0:t1]
            do_sub = dof_all[:, t0:t1]

            if h_kv == 1:
                kf = kg.squeeze(-2)
                vf = vg.squeeze(-2)
                logits = mx.matmul(q_sub, kf.swapaxes(-1, -2)) * scale
                logits = mx.where(val_m[:, :, None, :], logits, -float("inf"))
                p = mx.softmax(logits, axis=-1)
                dp = mx.matmul(do_sub, vf.swapaxes(-1, -2))
                dv_t = mx.matmul(p.swapaxes(-1, -2), do_sub)
                dlogits = p * (dp - mx.sum(p * dp, axis=-1, keepdims=True)) * scale
                dq_t = mx.matmul(dlogits, kf)
                dk_t = mx.matmul(dlogits.swapaxes(-1, -2), q_sub)
                dkg_flat = dk_t.reshape(-1, 1, d)
                dvg_flat = dv_t.reshape(-1, 1, d)
            else:
                qf_g = q_sub.reshape(bsz, q_len, h_kv, groups, d)
                dof_g = do_sub.reshape(bsz, q_len, h_kv, groups, d)
                kf_g = kg.transpose(0, 1, 3, 4, 2)
                vf_g = vg.transpose(0, 1, 3, 2, 4)
                logits = mx.matmul(qf_g, kf_g) * scale
                logits = mx.where(val_m[:, :, None, None, :], logits, -float("inf"))
                p = mx.softmax(logits, axis=-1)
                dp = mx.matmul(dof_g, vf_g.swapaxes(-1, -2))
                dv_g = mx.matmul(p.swapaxes(-1, -2), dof_g)
                dlogits = p * (dp - mx.sum(p * dp, axis=-1, keepdims=True)) * scale
                dq_t = mx.matmul(dlogits, kf_g.swapaxes(-1, -2)).reshape(bsz, q_len, h_q, d)
                dk_g = mx.matmul(dlogits.swapaxes(-1, -2), qf_g)
                dkg_flat = dk_g.transpose(0, 1, 3, 2, 4).reshape(-1, h_kv, d)
                dvg_flat = dv_g.transpose(0, 1, 3, 2, 4).reshape(-1, h_kv, d)

            dk_acc = dk_acc.at[fidx].add(dkg_flat)
            dv_acc = dv_acc.at[fidx].add(dvg_flat)
            mx.eval(dq_t, dk_acc, dv_acc)
            dq_parts.append(dq_t)
            if idx_t % 8 == 0:
                mx.clear_cache()

        dq_out = mx.concatenate(dq_parts, axis=1).astype(q.dtype)
        dk_out = dk_acc.reshape(bsz, seq_len, h_kv, d).astype(k.dtype)
        dv_out = dv_acc.reshape(bsz, seq_len, h_kv, d).astype(v.dtype)
        mx.eval(dq_out, dk_out, dv_out)
        mx.clear_cache()
        return dq_out, dk_out, dv_out

    def __call__(
        self,
        x: mx.array,
        shared_dsa: Mistral5SharedDSAState | None = None,
        *,
        return_shared: bool = False,
    ) -> mx.array | tuple[mx.array, Mistral5SharedDSAState]:
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x[None, :, :]
        bsz, seq_len, _ = x.shape

        q = self.wq(x).reshape(bsz, seq_len, self.n_heads, self.head_dim)
        if self.owns_kv:
            k = self.wk(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
            v = self.wv(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
        else:
            if shared_dsa is None:
                raise ValueError("Mistral5DSA consumer with shared KV requires `shared_dsa`")
            k = shared_dsa[1]
            v = shared_dsa[2]

        if not self.use_sparse:
            picks = mx.zeros((0,), dtype=mx.int32)
        elif self.has_indexer:
            picks = self.indexer(x)
        else:
            if shared_dsa is None:
                raise ValueError(
                    "Mistral5DSA with dsa_sharing='shared' (has_indexer=False) requires `shared_dsa`"
                )
            picks = shared_dsa[0]

        if not self.use_sparse or picks is None or picks.size == 0 or seq_len <= self.topk:
            attn_out = self._dense_causal_attention(q, k, v)
        else:
            attn_out = self._sparse_causal_attention(q, k, v, picks)

        out = self.wo(attn_out.reshape(bsz, seq_len, self.n_heads * self.head_dim))
        if squeeze_batch:
            out = out[0]
        if return_shared:
            out_picks = mx.zeros((0,), dtype=mx.int32) if picks is None else picks
            return out, (out_picks, k, v)
        return out


# ---------------------------------------------------------------------------
# Sub-block 3: `Mistral5DenseFFN` (`mistral5_mlp.zig`)
# ---------------------------------------------------------------------------


class Mistral5DenseFFN(nn.Module):
    """Two-matrix Dense MLP with tanh-clamped squared-ReLU (`ffn.ffn.{w1,w2}`)."""

    def __init__(
        self,
        w1: Mistral5Linear,
        w2: Mistral5Linear,
        *,
        clamp_scale: float = 16.0,
    ) -> None:
        super().__init__()
        self.w1 = w1
        self.w2 = w2
        self.clamp_scale = float(clamp_scale)

    def __call__(self, x: mx.array) -> mx.array:
        up = self.w1(x)
        act = mistral5_squared_relu(up, self.clamp_scale, routed=False)
        return self.w2(act)


# ---------------------------------------------------------------------------
# Sub-block 4: `Mistral5MoE` (Latent 768 + Top-10 Sigmoid + Shared + Shortcut, `mistral5_moe.zig`)
# ---------------------------------------------------------------------------


class DenseBF16MoEExperts(nn.Module):
    """Lightweight differentiable expert bank implementing `.forward_topk(...)` via `mx.gather_mm`.

    Used by synthetic unit tests and BF16 fallback banks while matching the exact
    `CompactMXFP4MoEWeights.forward_topk(x_in, topk_ids, topk_weights, activation_fn=...)`
    protocol from `layerstream.models.mistral5_codecs`.
    """

    def __init__(self, w1: mx.array, w2: mx.array) -> None:
        super().__init__()
        if w1.ndim != 3 or w2.ndim != 3:
            raise ValueError(f"Expected 3D expert banks, got w1={w1.shape}, w2={w2.shape}")
        self.w1 = w1.astype(mx.bfloat16)  # [E, hidden, latent]
        self.w2 = w2.astype(mx.bfloat16)  # [E, latent, hidden]
        self.freeze()

    def forward_topk(
        self,
        x_in: mx.array,
        topk_ids: mx.array,
        topk_weights: mx.array,
        activation_fn: Callable[[mx.array], mx.array] | None = None,
    ) -> mx.array:
        ids = mx.stop_gradient(topk_ids.astype(mx.int32))
        x_bf16 = x_in if x_in.dtype == mx.bfloat16 else x_in.astype(mx.bfloat16)
        # Match `mistral5_moe.zig:299-304`: BF16 input barrier, FP32 expert accumulation & VJP
        x_exp = mx.expand_dims(x_bf16.astype(mx.float32), (-2, -3))  # [N, 1, 1, D_lat]
        h = mx.gather_mm(
            x_exp, self.w1.astype(mx.float32).swapaxes(-1, -2), rhs_indices=ids
        )  # [N, K, 1, H_exp]
        if activation_fn is not None:
            h = activation_fn(h)
        else:
            h = mistral5_squared_relu(h, 16.0, routed=True)
        h_f32 = h.astype(mx.bfloat16).astype(mx.float32)
        y = mx.gather_mm(
            h_f32, self.w2.astype(mx.float32).swapaxes(-1, -2), rhs_indices=ids
        ).squeeze(-2)
        return mx.sum(
            y * topk_weights.astype(mx.float32)[..., None],
            axis=-2,
        )


class Mistral5MoE(nn.Module):
    """Differentiable Mistral 5 Latent-Bottleneck MoE (`mistral5_moe.zig`).

    - Routed branch consumes `shortcut_input` (pre-mixer wide-stream read when
      `shortcut_moe_pos1=True`, or `ffn_input` when `shortcut_moe_pos1=False`):
        1. `logits = gate(shortcut_input)` in `float32`
        2. `scores = sigmoid(logits)`; `keys = (scores if bias_on_score else logits) + router_biases`
        3. `topk_ids = stop_gradient(top_k(keys))`
        4. `topk_weights = (scores[topk_ids] / sum(scores[topk_ids])) * routed_scale`
        5. `latent = routed_expert_down_proj(shortcut_input)` -> `[B, S, 768]`
        6. `mixed = experts.forward_topk(latent, topk_ids, topk_weights, activation_fn=...)`
        7. Round `mixed` to BF16 -> `routed_expert_norm` RMSNorm -> `routed_expert_up_proj`
    - Shared branch consumes `ffn_input` (post-mixer wide-stream read):
        `shared_out = shared_w2(squared_relu(shared_w1(ffn_input)))`
    - Returns `float32(routed_out_bf16) + float32(shared_out_bf16)` so `wide_stream_write`
      matches `sushi_mistral5_wide_write`'s dual-input FP32 sum bit-for-bit while keeping
      `__call__` single-tensor for `mlx.nn.checkpoint`.
    """

    def __init__(
        self,
        *,
        gate: Mistral5Linear,
        router_biases: mx.array,
        routed_expert_down_proj: Mistral5Linear,
        routed_expert_norm: mx.array | None,
        routed_expert_up_proj: Mistral5Linear,
        shared_w1: Mistral5Linear,
        shared_w2: Mistral5Linear,
        experts: Any,
        top_k: int = 10,
        routed_scale: float = 3.16,
        clamp_scale: float = 16.0,
        norm_eps: float = 1e-5,
        latent_rms_norm: bool = True,
        use_load_balancing_bias: bool = True,
        bias_on_score: bool = True,
    ) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.routed_scale = float(routed_scale)
        self.clamp_scale = float(clamp_scale)
        self.norm_eps = float(norm_eps)
        self.latent_rms_norm = bool(latent_rms_norm)
        self.use_load_balancing_bias = bool(use_load_balancing_bias)
        self.bias_on_score = bool(bias_on_score)

        self.gate = gate
        self.router_biases = router_biases.astype(mx.float32)
        self.routed_expert_down_proj = routed_expert_down_proj
        self.routed_expert_up_proj = routed_expert_up_proj
        self.shared_w1 = shared_w1
        self.shared_w2 = shared_w2
        self.latent_dim = int(routed_expert_down_proj.out_features)
        self.num_experts = int(gate.out_features)

        if routed_expert_norm is not None:
            self.routed_expert_norm = routed_expert_norm.astype(mx.bfloat16)
        else:
            self.routed_expert_norm = mx.ones((self.latent_dim,), dtype=mx.bfloat16)

        if isinstance(experts, nn.Module):
            experts.freeze()
        if os.environ.get("LAYERSTREAM_FAST_MOE", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        ):
            from .mistral5_moe_fast import ensure_packed_expert_bank

            packed_bank = ensure_packed_expert_bank(experts, release_source=True)
            if packed_bank is not None:
                experts = packed_bank
        # Store non-trainable expert bank outside parameter dict if non-Module, or frozen if Module
        self.experts = experts
        self.freeze(keys=["router_biases", "routed_expert_norm"], strict=False)
        if isinstance(self.experts, nn.Module):
            self.experts.freeze()

    def route(self, logits: mx.array) -> tuple[mx.array, mx.array]:
        """Compute `(topk_ids, topk_weights)` matching `mistral5_moe.zig:routeRefOpts`."""
        logits_f32 = logits if logits.dtype == mx.float32 else logits.astype(mx.float32)
        scores = mx.sigmoid(logits_f32)
        if self.use_load_balancing_bias:
            bias = self.router_biases.astype(mx.float32)
            keys = (scores + bias) if self.bias_on_score else (logits_f32 + bias)
        else:
            keys = scores

        k = self.top_k
        if k > self.num_experts or k <= 0:
            raise ValueError(f"Invalid top_k={k} for num_experts={self.num_experts}")
        if k == self.num_experts:
            topk_ids = mx.stop_gradient(
                mx.broadcast_to(
                    mx.arange(self.num_experts, dtype=mx.int32),
                    keys.shape,
                )
            )
        else:
            # Exact bit-for-bit match to `sushi_m5_router` (`mistral5_moe.zig:91-125`):
            # NaN sorts as +inf, already-picked experts are excluded via explicit `used` mask
            # (even when remaining keys are -inf), and exact ties pick lowest expert index.
            # Entire discrete top-k loop is under `stop_gradient` so backward has zero loop cost.
            work_keys = mx.stop_gradient(mx.where(mx.isnan(keys), float("inf"), keys))
            expert_ids = mx.arange(self.num_experts, dtype=mx.int32)
            used = mx.zeros(work_keys.shape, dtype=mx.bool_)
            picked: list[mx.array] = []
            for _ in range(k):
                masked = mx.where(used, -float("inf"), work_keys)
                row_max = mx.max(masked, axis=-1, keepdims=True)
                is_winner_tie = (~used) & (masked == row_max)
                winner = mx.argmax(
                    is_winner_tie.astype(mx.int8), axis=-1, keepdims=True
                ).astype(mx.int32)
                picked.append(winner)
                used = used | (expert_ids == winner)
            topk_ids = mx.stop_gradient(mx.concatenate(picked, axis=-1))
        selected_scores = mx.take_along_axis(scores, topk_ids, axis=-1)
        denom = mx.maximum(mx.sum(selected_scores, axis=-1, keepdims=True), 1e-20)
        topk_weights = (selected_scores / denom) * self.routed_scale
        return topk_ids, topk_weights

    def _apply_latent_rms_norm(self, mixed: mx.array) -> mx.array:
        """Matches `sushi_m5_mix_norm`: round weighted sum to BF16 before RMSNorm + BF16 inner step."""
        mixed_bf16 = mixed.astype(mx.bfloat16)
        if not self.latent_rms_norm:
            return mixed_bf16
        xf = mixed_bf16.astype(mx.float32)
        inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.norm_eps)
        normed_bf16 = (xf * inv).astype(mx.bfloat16)
        wf = self.routed_expert_norm.astype(mx.bfloat16).astype(mx.float32)
        return (normed_bf16.astype(mx.float32) * wf).astype(mx.bfloat16)

    def _forward_shared(self, ffn_input: mx.array) -> mx.array:
        shared_up = self.shared_w1(ffn_input)
        shared_act = mistral5_squared_relu(shared_up, self.clamp_scale, routed=False)
        return self.shared_w2(shared_act)

    def forward_branches(
        self,
        ffn_input: mx.array,
        shortcut_input: mx.array | None = None,
        *,
        use_ckpt: bool = False,
    ) -> tuple[mx.array, mx.array]:
        """Return `(routed_out_bf16, shared_out_bf16)`."""
        sc = shortcut_input if shortcut_input is not None else ffn_input
        lead_shape = sc.shape[:-1]
        n_tokens = int(math.prod(lead_shape))

        logits = self.gate(sc)
        topk_ids, topk_weights = self.route(logits)
        latent = self.routed_expert_down_proj(sc)

        clamp = self.clamp_scale

        def _routed_act(h: mx.array) -> mx.array:
            return mistral5_squared_relu(h, clamp, routed=True)

        _routed_act._mistral5_routed_bf16 = True  # type: ignore[attr-defined]

        mixed_flat = self.experts.forward_topk(
            latent.reshape(n_tokens, self.latent_dim),
            topk_ids.reshape(n_tokens, self.top_k),
            topk_weights.reshape(n_tokens, self.top_k),
            activation_fn=_routed_act,
        )
        mixed = mixed_flat.reshape(*lead_shape, self.latent_dim)
        latent_normed = self._apply_latent_rms_norm(mixed)
        routed_out = self.routed_expert_up_proj(latent_normed)

        if use_ckpt:
            mlx_ckpt = getattr(nn, "checkpoint", None)
            if mlx_ckpt is None:
                from mlx.nn.utils import checkpoint as mlx_ckpt
            shared_out = mlx_ckpt(self, lambda x_in: self._forward_shared(x_in))(ffn_input)
        else:
            shared_out = self._forward_shared(ffn_input)
        return routed_out, shared_out

    def __call__(
        self,
        ffn_input: mx.array,
        shortcut_input: mx.array | None = None,
    ) -> mx.array:
        routed_out, shared_out = self.forward_branches(ffn_input, shortcut_input)
        return routed_out.astype(mx.float32) + shared_out.astype(mx.float32)


# ---------------------------------------------------------------------------
# Unified `Mistral5Layer` & `build_mistral5_layer`
# ---------------------------------------------------------------------------


class Mistral5Layer(nn.Module):
    """One sublayer `0..params.n_layers-1` operating on `[B, S, num_residuals, dim]` FP32 streams."""

    def __init__(
        self,
        layer_idx: int,
        spec: Mistral5SublayerSpec,
        *,
        attention_connection: WideResidualConnect | None = None,
        attention: Mistral5GDP | Mistral5DSA | None = None,
        ffn_connection: WideResidualConnect | None = None,
        ffn: Mistral5DenseFFN | Mistral5MoE | None = None,
        shortcut_reader: WideResidualReader | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.spec = spec

        if attention_connection is not None:
            attention_connection.freeze()
            self.attention_connection = attention_connection
        if attention is not None:
            self.attention = attention
        if ffn_connection is not None:
            ffn_connection.freeze()
            self.ffn_connection = ffn_connection
        if ffn is not None:
            self.ffn = ffn
        if shortcut_reader is not None:
            shortcut_reader.freeze()
            self.shortcut_reader = shortcut_reader

    @property
    def is_noop(self) -> bool:
        return "attention" not in self and "ffn" not in self

    def __call__(
        self,
        streams: mx.array,
        shared_dsa: Mistral5SharedDSAState | None = None,
        *,
        return_shared_dsa: bool = False,
        use_ckpt: bool = False,
    ) -> mx.array | tuple[mx.array, Mistral5SharedDSAState | None]:
        out_shared = shared_dsa
        mlx_ckpt = None
        if use_ckpt:
            mlx_ckpt = getattr(nn, "checkpoint", None)
            if mlx_ckpt is None:
                from mlx.nn.utils import checkpoint as mlx_ckpt

        # 1. Pre-mixer shortcut read for shortcut_moe_pos1 MUST happen before mixer writes!
        shortcut_input: mx.array | None = None
        if "shortcut_reader" in self:
            shortcut_input = self.shortcut_reader(streams)

        # 2. Mixer (GDP or DSA) read -> forward -> wide-residual write
        if "attention" in self:
            x_attn = self.attention_connection.read(streams)
            if isinstance(self.attention, Mistral5DSA):
                if return_shared_dsa or self.spec.dsa_sharing_mode == "full":
                    y_attn, produced = self.attention(
                        x_attn,
                        shared_dsa=shared_dsa,
                        return_shared=True,
                    )
                    if self.spec.dsa_sharing_mode == "full":
                        out_shared = produced
                else:
                    y_attn = self.attention(x_attn, shared_dsa=shared_dsa)
            else:
                if mlx_ckpt is not None:
                    y_attn = mlx_ckpt(self.attention)(x_attn)
                else:
                    y_attn = self.attention(x_attn)
            streams = self.attention_connection.write(streams, y_attn)

        # 3. FFN (Dense or MoE) read on post-mixer streams -> forward -> wide-residual write
        if "ffn" in self:
            x_ffn = self.ffn_connection.read(streams)
            if isinstance(self.ffn, Mistral5MoE):
                routed_out, shared_out = self.ffn.forward_branches(
                    x_ffn,
                    shortcut_input=shortcut_input,
                    use_ckpt=use_ckpt,
                )
                streams = self.ffn_connection.write(streams, routed_out, extra=shared_out)
            else:
                if mlx_ckpt is not None:
                    y_ffn = mlx_ckpt(self.ffn)(x_ffn)
                else:
                    y_ffn = self.ffn(x_ffn)
                streams = self.ffn_connection.write(streams, y_ffn)

        if return_shared_dsa:
            return streams, out_shared
        return streams

    def eager_backward_from_input(
        self,
        streams_in: mx.array,
        cotangent_out: mx.array,
        shared_dsa: Mistral5SharedDSAState | None = None,
        *,
        vjp_win_tokens: int = 4096,
    ) -> tuple[mx.array, dict[str, Any]]:
        """Decomposed top-level (`in_tracing() == false`) layer backward.

        Splits `mx.vjp` around the 3 large loops (`512`-expert MXFP4 MoE, `64`-query sparse DSA,
        and `336`-token segmented GDP) so every loop executes at top level with `in_tracing() == false`,
        bounding peak memory to `< 4.5 GiB` regardless of sequence length or layer count!
        """
        from mlx.utils import tree_flatten, tree_unflatten

        if self.is_noop:
            return cotangent_out, {}

        grad_accum: dict[str, mx.array] = {}

        def _vjp_sub(
            mod: nn.Module | None,
            fn: Callable[..., Any],
            t_inputs: list[mx.array],
            cots: list[mx.array],
            prefix: str = "",
        ) -> list[mx.array]:
            flat_tr = tree_flatten(mod.trainable_parameters()) if mod is not None else []
            n_t = len(t_inputs)
            if flat_tr:
                assert mod is not None
                p_keys = [k for k, _ in flat_tr]
                p_vals = [v for _, v in flat_tr]

                def _wrapped(*all_in: mx.array) -> Any:
                    t_args = all_in[:n_t]
                    p_tree = tree_unflatten(list(zip(p_keys, all_in[n_t:])))
                    mod.update(p_tree)
                    res = fn(*t_args)
                    return list(res) if isinstance(res, tuple) else res

                _, all_g = mx.vjp(_wrapped, [*t_inputs, *p_vals], cots)
                mx.eval(*all_g)
                for k, gv in zip(p_keys, all_g[n_t:]):
                    full_k = f"{prefix}{k}"
                    grad_accum[full_k] = (grad_accum[full_k] + gv) if full_k in grad_accum else gv
                if grad_accum:
                    mx.eval(*grad_accum.values())
                return list(all_g[:n_t])

            def _wrapped_notr(*t_args: mx.array) -> Any:
                res = fn(*t_args)
                return list(res) if isinstance(res, tuple) else res

            _, t_grads = mx.vjp(_wrapped_notr, t_inputs, cots)
            mx.eval(*t_grads)
            return list(t_grads)

        st_in = mx.stop_gradient(streams_in)
        cot = mx.stop_gradient(cotangent_out.astype(mx.float32))
        mx.eval(st_in, cot)

        has_sc = "shortcut_reader" in self
        sc_in: mx.array | None = None
        if has_sc:
            sc_in = mx.stop_gradient(self.shortcut_reader(st_in))
            mx.eval(sc_in)

        # Recompute mixer forward intermediates at top level (`in_tracing() == false`)
        vjp_win_tokens = max(16, int(vjp_win_tokens))
        gdp_tape: Any = None
        dsa_sparse_tape: Any = None
        y_attn: mx.array | None = None
        if "attention" in self:
            x_attn = mx.stop_gradient(self.attention_connection.read(st_in))
            mx.eval(x_attn)
            if isinstance(self.attention, Mistral5GDP):
                q_n, k_n, z_v, l_dec, beta, g_proj = [
                    mx.stop_gradient(t) for t in self.attention.forward_pre_recurrence(x_attn)
                ]
                mx.eval(q_n, k_n, z_v, l_dec, beta, g_proj)
                del x_attn
                y_rec, gdp_bwd_fn = self.attention.eager_recurrence_fwd_bwd(
                    q_n, k_n, z_v, l_dec, beta
                )
                # Drop outer refs so `gdp_bwd_fn` popping its internal `tape_box` immediately frees 1.3 GiB
                del q_n, k_n, z_v, l_dec, beta
                y_attn = mx.stop_gradient(self.attention.forward_post_recurrence(y_rec, g_proj))
                mx.eval(y_attn)
                gdp_tape = (y_rec, g_proj, gdp_bwd_fn)
                del y_rec, g_proj, gdp_bwd_fn
            elif (
                isinstance(self.attention, Mistral5DSA)
                and self.attention.use_sparse
                and self.attention.owns_kv
                and int(x_attn.shape[1]) > self.attention.topk
            ):
                bsz, seq_l, _ = x_attn.shape
                q_d = mx.stop_gradient(
                    self.attention.wq(x_attn).reshape(
                        bsz, seq_l, self.attention.n_heads, self.attention.head_dim
                    )
                )
                k_d = mx.stop_gradient(
                    self.attention.wk(x_attn).reshape(
                        bsz, seq_l, self.attention.n_kv_heads, self.attention.head_dim
                    )
                )
                v_d = mx.stop_gradient(
                    self.attention.wv(x_attn).reshape(
                        bsz, seq_l, self.attention.n_kv_heads, self.attention.head_dim
                    )
                )
                picks_d = (
                    self.attention.indexer(x_attn)
                    if self.attention.has_indexer
                    else (shared_dsa[0] if shared_dsa is not None else mx.zeros((0,), dtype=mx.int32))
                )
                mx.eval(q_d, k_d, v_d, picks_d)
                del x_attn
                attn_out = mx.stop_gradient(
                    self.attention._sparse_causal_attention(q_d, k_d, v_d, picks_d)
                )
                mx.eval(attn_out)
                y_attn = mx.stop_gradient(
                    self.attention.wo(
                        attn_out.reshape(bsz, seq_l, self.attention.n_heads * self.attention.head_dim)
                    )
                )
                mx.eval(y_attn)
                dsa_sparse_tape = (q_d, k_d, v_d, picks_d, attn_out)
                del q_d, k_d, v_d, picks_d, attn_out
            else:
                if isinstance(self.attention, Mistral5DSA):
                    y_attn = mx.stop_gradient(self.attention(x_attn, shared_dsa=shared_dsa))
                else:
                    y_attn = mx.stop_gradient(self.attention(x_attn))
                mx.eval(y_attn)
                del x_attn
            streams_mid = mx.stop_gradient(self.attention_connection.write(st_in, y_attn))
            mx.eval(streams_mid)
        else:
            streams_mid = st_in

        # --- Stage 3 Backward: FFN ---
        d_streams_from_sc: mx.array | None = None
        if "ffn" not in self:
            d_streams_mid = cot
            del streams_mid, cot
        elif isinstance(self.ffn, Mistral5MoE) and hasattr(self.ffn.experts, "backward_topk_eager"):
            ffn_mod = self.ffn
            x_ffn = mx.stop_gradient(self.ffn_connection.read(streams_mid))
            mx.eval(x_ffn)
            sc_eff = sc_in if sc_in is not None else x_ffn
            lead_shape = sc_eff.shape[:-1]
            n_tok = int(math.prod(lead_shape))
            topk_ids, topk_w = ffn_mod.route(ffn_mod.gate(sc_eff))
            topk_ids = mx.stop_gradient(topk_ids)
            topk_w_sg = mx.stop_gradient(topk_w)
            del topk_w
            latent_sg = mx.stop_gradient(ffn_mod.routed_expert_down_proj(sc_eff))
            mx.eval(topk_ids, topk_w_sg, latent_sg)
            del x_ffn, sc_eff, sc_in

            # Top-level (`in_tracing() == false`) 512-expert MXFP4 forward!
            moe_tape: Any = None
            if hasattr(ffn_mod.experts, "forward_topk_with_tape") and os.environ.get(
                "LAYERSTREAM_FAST_MOE", "1"
            ).strip().lower() not in ("0", "false", "no", "off"):
                mixed_flat, moe_tape = ffn_mod.experts.forward_topk_with_tape(
                    latent_sg.reshape(n_tok, ffn_mod.latent_dim),
                    topk_ids.reshape(n_tok, ffn_mod.top_k),
                    topk_w_sg.reshape(n_tok, ffn_mod.top_k),
                    routed_bf16_act=True,
                )
                mixed_sg = mx.stop_gradient(mixed_flat.reshape(*lead_shape, ffn_mod.latent_dim))
            else:
                mixed_flat = mx.stop_gradient(
                    ffn_mod.experts.forward_topk(
                        latent_sg.reshape(n_tok, ffn_mod.latent_dim),
                        topk_ids.reshape(n_tok, ffn_mod.top_k),
                        topk_w_sg.reshape(n_tok, ffn_mod.top_k),
                        routed_bf16_act=True,
                    )
                )
                mixed_sg = mixed_flat.reshape(*lead_shape, ffn_mod.latent_dim)
            mx.eval(mixed_sg)
            del mixed_flat

            def _post_and_shared(st_m: mx.array, mix_arg: mx.array) -> mx.array:
                r_out = ffn_mod.routed_expert_up_proj(ffn_mod._apply_latent_rms_norm(mix_arg))
                s_out = ffn_mod._forward_shared(self.ffn_connection.read(st_m))
                return self.ffn_connection.write(st_m, r_out, extra=s_out).astype(mx.float32)

            if streams_mid.ndim == 4 and int(streams_mid.shape[1]) > vjp_win_tokens:
                seq_m = int(streams_mid.shape[1])
                dst_parts: list[mx.array] = []
                dmix_parts: list[mx.array] = []
                for s0 in range(0, seq_m, vjp_win_tokens):
                    s1 = min(seq_m, s0 + vjp_win_tokens)
                    ds_p, dm_p = _vjp_sub(
                        ffn_mod,
                        _post_and_shared,
                        [streams_mid[:, s0:s1], mixed_sg[:, s0:s1]],
                        [cot[:, s0:s1]],
                        prefix="ffn.",
                    )
                    dst_parts.append(ds_p)
                    dmix_parts.append(dm_p)
                    mx.clear_cache()
                d_streams_mid = mx.concatenate(dst_parts, axis=1)
                d_mixed = mx.concatenate(dmix_parts, axis=1)
                mx.eval(d_streams_mid, d_mixed)
                del dst_parts, dmix_parts
            else:
                d_streams_mid, d_mixed = _vjp_sub(
                    ffn_mod, _post_and_shared, [streams_mid, mixed_sg], [cot], prefix="ffn."
                )
            del mixed_sg, cot
            mx.clear_cache()

            # Top-level (`in_tracing() == false`) 512-expert MXFP4 backward!
            latent_shape = latent_sg.shape
            topk_w_shape = topk_w_sg.shape
            if moe_tape is not None and hasattr(ffn_mod.experts, "backward_topk_from_tape"):
                del latent_sg, topk_ids, topk_w_sg
                d_lat_flat, d_tw_flat = ffn_mod.experts.backward_topk_from_tape(
                    moe_tape,
                    d_mixed.reshape(n_tok, ffn_mod.latent_dim),
                )
                moe_tape = None
            else:
                d_lat_flat, d_tw_flat = ffn_mod.experts.backward_topk_eager(
                    latent_sg.reshape(n_tok, ffn_mod.latent_dim),
                    topk_ids.reshape(n_tok, ffn_mod.top_k),
                    topk_w_sg.reshape(n_tok, ffn_mod.top_k),
                    d_mixed.reshape(n_tok, ffn_mod.latent_dim),
                    routed_bf16_act=True,
                )
                del latent_sg, topk_ids, topk_w_sg
            del d_mixed
            d_lat = d_lat_flat.reshape(latent_shape).astype(mx.float32)
            d_tw = d_tw_flat.reshape(topk_w_shape).astype(mx.float32)
            del d_lat_flat, d_tw_flat
            mx.eval(d_lat, d_tw)
            mx.clear_cache()

            if has_sc:
                del streams_mid

                def _pre_moe_sc(st_pre: mx.array) -> tuple[mx.array, mx.array]:
                    sc_v = self.shortcut_reader(st_pre)
                    _, tw_v = ffn_mod.route(ffn_mod.gate(sc_v))
                    lat_v = ffn_mod.routed_expert_down_proj(sc_v)
                    return lat_v.astype(mx.float32), tw_v.astype(mx.float32)

                (d_streams_from_sc,) = _vjp_sub(
                    ffn_mod, _pre_moe_sc, [st_in], [d_lat, d_tw], prefix="ffn."
                )
            else:

                def _pre_moe_nosc(st_m: mx.array) -> tuple[mx.array, mx.array]:
                    sc_v = self.ffn_connection.read(st_m)
                    _, tw_v = ffn_mod.route(ffn_mod.gate(sc_v))
                    lat_v = ffn_mod.routed_expert_down_proj(sc_v)
                    return lat_v.astype(mx.float32), tw_v.astype(mx.float32)

                (d_pre_mid,) = _vjp_sub(
                    ffn_mod, _pre_moe_nosc, [streams_mid], [d_lat, d_tw], prefix="ffn."
                )
                del streams_mid
                d_streams_mid = d_streams_mid + d_pre_mid
                del d_pre_mid
            del d_lat, d_tw
            mx.clear_cache()
        else:
            ffn_other = self.ffn

            def _ffn_full(st_m: mx.array) -> mx.array:
                xf = self.ffn_connection.read(st_m)
                if isinstance(ffn_other, Mistral5MoE):
                    sc_v = self.shortcut_reader(st_in) if has_sc else xf
                    ro, so = ffn_other.forward_branches(xf, shortcut_input=sc_v)
                    return self.ffn_connection.write(st_m, ro, extra=so).astype(mx.float32)
                return self.ffn_connection.write(st_m, ffn_other(xf)).astype(mx.float32)

            if (
                not isinstance(ffn_other, Mistral5MoE)
                and streams_mid.ndim == 4
                and int(streams_mid.shape[1]) > vjp_win_tokens
            ):
                seq_f = int(streams_mid.shape[1])
                df_parts: list[mx.array] = []
                for s0 in range(0, seq_f, vjp_win_tokens):
                    s1 = min(seq_f, s0 + vjp_win_tokens)
                    (df_p,) = _vjp_sub(
                        ffn_other,
                        _ffn_full,
                        [streams_mid[:, s0:s1]],
                        [cot[:, s0:s1]],
                        prefix="ffn.",
                    )
                    df_parts.append(df_p)
                    mx.clear_cache()
                d_streams_mid = mx.concatenate(df_parts, axis=1)
                mx.eval(d_streams_mid)
                del df_parts
            else:
                (d_streams_mid,) = _vjp_sub(ffn_other, _ffn_full, [streams_mid], [cot], prefix="ffn.")
            del streams_mid, cot, sc_in
            mx.clear_cache()

        # --- Stage 2 Backward: Attention / Mixer ---
        if "attention" not in self:
            d_in = d_streams_mid
            if d_streams_from_sc is not None:
                d_in = d_in + d_streams_from_sc
            mx.eval(d_in)
            return d_in, tree_unflatten(list(grad_accum.items())) if grad_accum else {}

        assert y_attn is not None
        d_st_write, d_y_attn = _vjp_sub(
            None,
            lambda s_a, ya: self.attention_connection.write(s_a, ya).astype(mx.float32),
            [st_in, y_attn],
            [d_streams_mid.astype(mx.float32)],
        )
        del y_attn, d_streams_mid
        mx.clear_cache()

        if gdp_tape is not None and isinstance(self.attention, Mistral5GDP):
            gdp_mod = self.attention
            y_rec, g_proj, gdp_bwd_fn = gdp_tape
            gdp_tape = None
            d_y_rec, d_g_proj = _vjp_sub(
                gdp_mod,
                lambda yr, gp: gdp_mod.forward_post_recurrence(yr, gp).astype(mx.float32),
                [y_rec, g_proj],
                [d_y_attn.astype(mx.float32)],
                prefix="attention.",
            )
            del y_rec, g_proj, d_y_attn
            mx.clear_cache()
            dq_n, dk_n, dz_v, dl_dec, d_beta = gdp_bwd_fn(d_y_rec)
            del d_y_rec, gdp_bwd_fn
            mx.clear_cache()

            k_halo = max(0, int(gdp_mod.conv_kernel_size) - 1)
            gdp_win = max(vjp_win_tokens, k_halo + 1)
            if st_in.ndim == 4 and int(st_in.shape[1]) > gdp_win:
                seq_g = int(st_in.shape[1])
                st_pieces: list[mx.array] = []
                for s0 in range(0, seq_g, gdp_win):
                    s1 = min(seq_g, s0 + gdp_win)
                    h0 = max(0, s0 - k_halo)
                    halo = s0 - h0
                    (g_win,) = _vjp_sub(
                        gdp_mod,
                        lambda s_a, _h=halo: tuple(
                            t[:, _h:].astype(mx.float32)
                            for t in gdp_mod.forward_pre_recurrence(self.attention_connection.read(s_a))
                        ),
                        [st_in[:, h0:s1]],
                        [
                            dq_n[:, s0:s1].astype(mx.float32),
                            dk_n[:, s0:s1].astype(mx.float32),
                            dz_v[:, s0:s1].astype(mx.float32),
                            dl_dec[:, s0:s1].astype(mx.float32),
                            d_beta[:, s0:s1].astype(mx.float32),
                            d_g_proj[:, s0:s1].astype(mx.float32),
                        ],
                        prefix="attention.",
                    )
                    if halo > 0 and st_pieces:
                        prev = st_pieces[-1]
                        p_len = int(prev.shape[1])
                        st_pieces[-1] = mx.concatenate(
                            [prev[:, : p_len - halo], prev[:, p_len - halo :] + g_win[:, :halo]],
                            axis=1,
                        )
                        st_pieces.append(g_win[:, halo:])
                        mx.eval(st_pieces[-2], st_pieces[-1])
                    else:
                        st_pieces.append(g_win)
                        mx.eval(st_pieces[-1])
                    del g_win
                    mx.clear_cache()
                d_st_attn = mx.concatenate(st_pieces, axis=1)
                mx.eval(d_st_attn)
                del st_pieces
            else:
                (d_st_attn,) = _vjp_sub(
                    gdp_mod,
                    lambda s_a: tuple(
                        t.astype(mx.float32)
                        for t in gdp_mod.forward_pre_recurrence(self.attention_connection.read(s_a))
                    ),
                    [st_in],
                    [
                        dq_n.astype(mx.float32),
                        dk_n.astype(mx.float32),
                        dz_v.astype(mx.float32),
                        dl_dec.astype(mx.float32),
                        d_beta.astype(mx.float32),
                        d_g_proj.astype(mx.float32),
                    ],
                    prefix="attention.",
                )
            del dq_n, dk_n, dz_v, dl_dec, d_beta, d_g_proj
            mx.clear_cache()
        elif dsa_sparse_tape is not None and isinstance(self.attention, Mistral5DSA):
            dsa_mod = self.attention
            q_d, k_d, v_d, picks_d, attn_out = dsa_sparse_tape
            dsa_sparse_tape = None
            bsz, seq_l = int(q_d.shape[0]), int(q_d.shape[1])
            (d_attn_out,) = _vjp_sub(
                dsa_mod,
                lambda ao: dsa_mod.wo(
                    ao.reshape(bsz, seq_l, dsa_mod.n_heads * dsa_mod.head_dim)
                ).astype(mx.float32),
                [attn_out],
                [d_y_attn.astype(mx.float32)],
                prefix="attention.",
            )
            del attn_out, d_y_attn
            mx.clear_cache()
            dq_d, dk_d, dv_d = dsa_mod.backward_sparse_causal_eager(
                q_d, k_d, v_d, picks_d, d_attn_out
            )
            del q_d, k_d, v_d, picks_d, d_attn_out
            mx.clear_cache()

            def _dsa_qkv(s_a: mx.array) -> tuple[mx.array, mx.array, mx.array]:
                s_len = int(s_a.shape[1])
                xa = self.attention_connection.read(s_a)
                qq = dsa_mod.wq(xa).reshape(bsz, s_len, dsa_mod.n_heads, dsa_mod.head_dim)
                kk = dsa_mod.wk(xa).reshape(bsz, s_len, dsa_mod.n_kv_heads, dsa_mod.head_dim)
                vv = dsa_mod.wv(xa).reshape(bsz, s_len, dsa_mod.n_kv_heads, dsa_mod.head_dim)
                return qq.astype(mx.float32), kk.astype(mx.float32), vv.astype(mx.float32)

            if st_in.ndim == 4 and seq_l > vjp_win_tokens:
                dsa_parts: list[mx.array] = []
                for s0 in range(0, seq_l, vjp_win_tokens):
                    s1 = min(seq_l, s0 + vjp_win_tokens)
                    (dp_w,) = _vjp_sub(
                        dsa_mod,
                        _dsa_qkv,
                        [st_in[:, s0:s1]],
                        [
                            dq_d[:, s0:s1].astype(mx.float32),
                            dk_d[:, s0:s1].astype(mx.float32),
                            dv_d[:, s0:s1].astype(mx.float32),
                        ],
                        prefix="attention.",
                    )
                    dsa_parts.append(dp_w)
                    mx.clear_cache()
                d_st_attn = mx.concatenate(dsa_parts, axis=1)
                mx.eval(d_st_attn)
                del dsa_parts
            else:
                (d_st_attn,) = _vjp_sub(
                    dsa_mod,
                    _dsa_qkv,
                    [st_in],
                    [dq_d.astype(mx.float32), dk_d.astype(mx.float32), dv_d.astype(mx.float32)],
                    prefix="attention.",
                )
            del dq_d, dk_d, dv_d
            mx.clear_cache()
        else:
            attn_mod = self.attention

            def _attn_direct(s_a: mx.array) -> mx.array:
                xa = self.attention_connection.read(s_a)
                if isinstance(attn_mod, Mistral5DSA):
                    return attn_mod(xa, shared_dsa=shared_dsa).astype(mx.float32)
                return attn_mod(xa).astype(mx.float32)

            (d_st_attn,) = _vjp_sub(
                attn_mod, _attn_direct, [st_in], [d_y_attn.astype(mx.float32)], prefix="attention."
            )

        d_total = d_st_write.astype(st_in.dtype) + d_st_attn.astype(st_in.dtype)
        if d_streams_from_sc is not None:
            d_total = d_total + d_streams_from_sc.astype(st_in.dtype)
        mx.eval(d_total)
        mx.clear_cache()
        return d_total, tree_unflatten(list(grad_accum.items())) if grad_accum else {}


class DictMistral5Loader:
    """Lightweight duck-typed loader backed by in-memory dicts for unit tests & synthetic models."""

    def __init__(
        self,
        tensors: Mapping[str, mx.array],
        moe_experts: Mapping[int, Any] | None = None,
    ) -> None:
        self.tensors = dict(tensors)
        self.moe_experts = dict(moe_experts or {})

    def has_tensor(self, key: str) -> bool:
        return key in self.tensors

    def load_bf16(self, key: str, as_f32: bool = False) -> mx.array:
        if key not in self.tensors:
            raise KeyError(f"Missing tensor {key!r}")
        arr = self.tensors[key]
        return arr.astype(mx.float32) if as_f32 else arr.astype(mx.bfloat16)

    def load_linear_bf16(self, prefix: str) -> mx.array:
        w_key = f"{prefix}.weight"
        if w_key in self.tensors:
            return self.tensors[w_key].astype(mx.bfloat16)
        if prefix in self.tensors:
            return self.tensors[prefix].astype(mx.bfloat16)
        raise KeyError(f"Missing linear weight for prefix {prefix!r}")

    def load_moe_experts(self, layer_idx: int) -> Any:
        if layer_idx in self.moe_experts:
            return self.moe_experts[layer_idx]
        w1_k = f"layers.{layer_idx}.experts.w1.weight"
        w2_k = f"layers.{layer_idx}.experts.w2.weight"
        if w1_k in self.tensors and w2_k in self.tensors:
            return DenseBF16MoEExperts(self.tensors[w1_k], self.tensors[w2_k])
        raise KeyError(f"Missing MoE expert bank for layer_idx={layer_idx}")


def _load_wide_connection(
    loader: Any,
    layer_prefix: str,
    branch: str,
    params: Mistral5Params,
) -> WideResidualConnect:
    read_k = f"{layer_prefix}.{branch}_connection.reader.read_logit"
    if not loader.has_tensor(read_k):
        alt_k = f"{layer_prefix}.{branch}_reader.read_logit"
        if loader.has_tensor(alt_k):
            read_k = alt_k
    write_k = f"{layer_prefix}.{branch}_connection.writer.write_logit"
    ret_k = f"{layer_prefix}.{branch}_connection.writer.discount.retention_logit"
    norm_k = f"{layer_prefix}.{branch}_norm.weight"

    conn = WideResidualConnect(
        dim=params.dim,
        num_residuals=params.wide_residual.num_residuals,
        eps=params.norm_eps,
        max_forget=params.wide_residual.max_forget,
        write_init_scale=params.wide_residual.write_init_scale,
        retention_init=params.wide_residual.retention_init,
        read_logit=loader.load_bf16(read_k, as_f32=True),
        norm_weight=loader.load_bf16(norm_k, as_f32=False),
        write_logit=loader.load_bf16(write_k, as_f32=True),
        retention_logit=loader.load_bf16(ret_k, as_f32=True),
    )
    conn.freeze()
    return conn


def build_mistral5_layer(
    layer_idx: int,
    params: Mistral5Params,
    loader: Any,
    *,
    lora_rank: int = 0,
    lora_alpha: float = 32.0,
    lora_targets: Sequence[str] | None = None,
    seed: int = 42,
) -> Mistral5Layer:
    """Construct `Mistral5Layer(layer_idx)` from any duck-typed `Mistral5PackLoader`."""
    spec = params.sublayer_spec(layer_idx)
    if spec.is_noop:
        return Mistral5Layer(layer_idx=layer_idx, spec=spec)

    p = f"layers.{layer_idx}"
    layer_seed = (int(seed) * 1009 + int(layer_idx) * 9176) & 0x7FFFFFFF

    def _proj(rel_path: str, *, out_dtype: mx.Dtype = mx.bfloat16) -> Mistral5Linear:
        full_prefix = f"{p}.{rel_path}"
        w = loader.load_linear_bf16(full_prefix)
        return _make_projection(
            w,
            canonical_prefix=full_prefix,
            rel_path=rel_path,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_targets=lora_targets,
            seed=layer_seed,
            out_dtype=out_dtype,
        )

    attention_conn: WideResidualConnect | None = None
    attention_mod: Mistral5GDP | Mistral5DSA | None = None

    if spec.attention_type == "gdp":
        attention_conn = _load_wide_connection(loader, p, "attention", params)
        g = params.gdp
        if loader.has_tensor(f"{p}.attention.q_conv1d.weight"):
            q_conv = loader.load_bf16(f"{p}.attention.q_conv1d.weight", as_f32=False)
            k_conv = loader.load_bf16(f"{p}.attention.k_conv1d.weight", as_f32=False)
            v_conv = loader.load_bf16(f"{p}.attention.v_conv1d.weight", as_f32=False)
        else:
            conv_all = loader.load_bf16(f"{p}.attention.conv", as_f32=False)
            q_end = g.qk_dim
            k_end = q_end + g.k_proj_dim
            q_conv = conv_all[:q_end]
            k_conv = conv_all[q_end:k_end]
            v_conv = conv_all[k_end:]

        attention_mod = Mistral5GDP(
            wq=_proj("attention.wq"),
            wk=_proj("attention.wk"),
            wv=_proj("attention.wv"),
            wo=_proj("attention.wo"),
            wo_gate=_proj("attention.wo_gate"),
            w_beta=_proj("attention.w_beta"),
            w_decay=_proj("attention.w_decay"),
            q_conv1d_weight=q_conv,
            k_conv1d_weight=k_conv,
            v_conv1d_weight=v_conv,
            o_norm_weight=loader.load_bf16(f"{p}.attention.o_norm.weight", as_f32=False),
            A_log=loader.load_bf16(f"{p}.attention.decay.A_log", as_f32=True),
            dt_bias=loader.load_bf16(f"{p}.attention.decay.dt_bias", as_f32=True),
            n_qk_heads=g.n_qk_heads,
            n_v_heads=g.n_v_heads,
            qk_head_dim=g.qk_head_dim,
            v_head_dim=g.v_head_dim,
            conv_kernel_size=g.conv_kernel_size,
            num_householder=g.num_householder,
            norm_eps=params.norm_eps,
            lower_bound=g.lower_bound,
        )
    elif spec.attention_type == "dsa":
        attention_conn = _load_wide_connection(loader, p, "attention", params)
        d = params.dsa
        indexer_mod: Mistral5DSAIndexer | None = None
        if spec.has_indexer:
            indexer_mod = Mistral5DSAIndexer(
                wq_b=_proj("attention.indexer.wq_b"),
                wk=_proj("attention.indexer.wk"),
                weights_proj=_proj("attention.indexer.weights_proj"),
                q_input_norm_weight=loader.load_bf16(
                    f"{p}.attention.indexer.q_input_norm.weight", as_f32=False
                ),
                q_input_norm_bias=loader.load_bf16(
                    f"{p}.attention.indexer.q_input_norm.bias", as_f32=False
                ),
                k_norm_weight=loader.load_bf16(
                    f"{p}.attention.indexer.k_norm.weight", as_f32=False
                ),
                k_norm_bias=loader.load_bf16(
                    f"{p}.attention.indexer.k_norm.bias", as_f32=False
                ),
                n_heads=d.n_heads,
                head_dim=d.head_dim,
                topk=d.topk,
                norm_eps=d.norm_eps,
            )

        has_own_kv = (
            spec.dsa_sharing_mode != "shared"
            or loader.has_tensor(f"{p}.attention.wk.weight")
            or loader.has_tensor(f"{p}.attention.wk")
        )
        wk_proj = _proj("attention.wk") if has_own_kv else None
        wv_proj = _proj("attention.wv") if has_own_kv else None

        attention_mod = Mistral5DSA(
            wq=_proj("attention.wq"),
            wk=wk_proj,
            wv=wv_proj,
            wo=_proj("attention.wo"),
            indexer=indexer_mod,
            n_heads=params.n_heads,
            n_kv_heads=params.n_kv_heads,
            head_dim=params.head_dim,
            topk=d.topk,
            use_sparse=spec.use_sparse,
        )

    ffn_conn: WideResidualConnect | None = None
    ffn_mod: Mistral5DenseFFN | Mistral5MoE | None = None
    shortcut_reader: WideResidualReader | None = None

    if spec.ffn_type == "dense":
        ffn_conn = _load_wide_connection(loader, p, "ffn", params)
        w1_rel = (
            "ffn.ffn.w1"
            if (
                loader.has_tensor(f"{p}.ffn.ffn.w1.weight")
                or loader.has_tensor(f"{p}.ffn.ffn.w1")
            )
            else "feed_forward.w1"
        )
        w2_rel = "ffn.ffn.w2" if w1_rel == "ffn.ffn.w1" else "feed_forward.w2"
        ffn_mod = Mistral5DenseFFN(
            w1=_proj(w1_rel),
            w2=_proj(w2_rel),
            clamp_scale=params.squared_relu_tanh_clamp_scale,
        )
    elif spec.ffn_type == "moe":
        ffn_conn = _load_wide_connection(loader, p, "ffn", params)
        m = params.moe
        if m.shortcut_moe_pos1:
            sc_logit_k = f"{p}.shortcut_moe_reader.read_logit"
            if not loader.has_tensor(sc_logit_k):
                sc_logit_k = f"{p}.shortcut_moe_connection.reader.read_logit"
            shortcut_reader = WideResidualReader(
                dim=params.dim,
                num_residuals=params.wide_residual.num_residuals,
                eps=params.norm_eps,
                read_logit=loader.load_bf16(sc_logit_k, as_f32=True),
                norm_weight=loader.load_bf16(
                    f"{p}.shortcut_moe_pre_norm.weight", as_f32=False
                ),
            )
            shortcut_reader.freeze()

        routed_norm = (
            loader.load_bf16(f"{p}.routed_expert_norm.weight", as_f32=False)
            if m.expert_latent_rms_norm
            else None
        )
        ffn_mod = Mistral5MoE(
            gate=_proj("gate", out_dtype=mx.float32),
            router_biases=loader.load_bf16(f"{p}.router_biases", as_f32=True),
            routed_expert_down_proj=_proj("routed_expert_down_proj"),
            routed_expert_norm=routed_norm,
            routed_expert_up_proj=_proj("routed_expert_up_proj"),
            shared_w1=_proj("shared_experts.w1"),
            shared_w2=_proj("shared_experts.w2"),
            experts=loader.load_moe_experts(layer_idx),
            top_k=m.top_k,
            routed_scale=m.routed_scale,
            clamp_scale=params.squared_relu_tanh_clamp_scale,
            norm_eps=params.norm_eps,
            latent_rms_norm=m.expert_latent_rms_norm,
            use_load_balancing_bias=m.use_load_balancing_bias,
            bias_on_score=m.bias_on_score,
        )

    return Mistral5Layer(
        layer_idx=layer_idx,
        spec=spec,
        attention_connection=attention_conn,
        attention=attention_mod,
        ffn_connection=ffn_conn,
        ffn=ffn_mod,
        shortcut_reader=shortcut_reader,
    )


__all__ = [
    "DenseBF16MoEExperts",
    "DictMistral5Loader",
    "Mistral5BlockSpec",
    "Mistral5DSA",
    "Mistral5DSAConfig",
    "Mistral5DSAIndexer",
    "Mistral5DenseFFN",
    "Mistral5GDP",
    "Mistral5GDPConfig",
    "Mistral5Layer",
    "Mistral5Linear",
    "Mistral5LoRALinear",
    "Mistral5MoE",
    "Mistral5MoEConfig",
    "Mistral5Params",
    "Mistral5SharedDSAState",
    "Mistral5SublayerSpec",
    "Mistral5WideResidualConfig",
    "WideResidualConnect",
    "WideResidualConnection",
    "WideResidualReader",
    "build_mistral5_layer",
    "collect_lora_tensors",
    "gdp_chunked_recurrence",
    "gdp_sequential_scan",
    "init_wide_streams",
    "mistral5_layer_norm_bf16",
    "mistral5_squared_relu",
    "readout_wide_streams",
    "restore_lora_tensors",
    "valid_dsa_cut_layers",
    "wide_stream_read",
    "wide_stream_write",
]
