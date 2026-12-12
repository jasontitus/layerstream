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
import inspect
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import ModelSpec, RunConfig, resolve_model_spec
from ..data import TokenizedExample
from ..loss import mlx_chunked_ce_loss, mlx_chunked_supervised_nll_sum
from ..optimizations import StepRNGStreams
from ..quant_cache import LayerPingPongBuffer, PackedBoundaryCache
from ..quants import TensorSensitivitySpec, classify_tensor_sensitivity, solve_rco_bit_allocation
from ..shards import SafetensorsShardStreamer, bf16_u16_to_f32, f32_to_bf16_u16
from .base import StreamingBackend

_EXPERT_PROJ_RE = re.compile(r"^(.*mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def _u16_to_mlx_bf16(mx: Any, u16_arr: np.ndarray) -> Any:
    """Zero-`float32` conversion from raw IEEE BF16 `uint16` bit-patterns into `mx.bfloat16`."""
    contig = np.ascontiguousarray(u16_arr, dtype=np.uint16)
    if hasattr(mx, "view"):
        return mx.view(mx.array(contig), mx.bfloat16)
    return mx.array(bf16_u16_to_f32(contig), dtype=mx.bfloat16)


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
            self.is_switch = hasattr(base, "num_experts") and base.weight.ndim == 3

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
            if self.dropout is not None:
                x_in = self.dropout(x_in)
            delta = ((x_in @ self.lora_a) @ self.lora_b) * self.scale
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
            # Zero-init up_proj so pass >= 1 starts as exact pass-0 identity
            self.up_proj.weight = mx.zeros((hidden_size, entry_rank), dtype=mx.float32)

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


class MLXStreamingBackend(StreamingBackend):
    """Apple Silicon Unified Memory layer-streaming trainer powered by MLX & MLX-LM."""

    name = "mlx"

    def __init__(self, model_path_or_id: str, *, evict_page_cache: bool = True, local_cache_dir: str | None = None):
        import mlx.core as mx
        import psutil

        self.mx = mx
        ram_gb = psutil.virtual_memory().total / (1024**3)
        cache_cap = (512 * 1024 * 1024) if ram_gb <= 36.0 else (2 * 1024 * 1024 * 1024)
        try:
            mx.set_cache_limit(cache_cap)
        except Exception:
            pass

        self.streamer = SafetensorsShardStreamer(
            model_path_or_id,
            local_cache_dir=local_cache_dir,
            evict_page_cache=evict_page_cache,
        )
        self.spec: ModelSpec = resolve_model_spec(str(self.streamer.model_dir))
        self._mlx_cfg = self._normalize_mlx_config(self.streamer.config)
        self.model_cls, self.args_cls = self._resolve_mlx_classes()
        self.model_args = self.args_cls.from_dict(self._mlx_cfg)
        self._prequant_mlx, self._prequant_cfg = self.streamer.is_mlx_prequantized()

        # Discover single DecoderLayer class once using a 1-layer tiny-vocab probe (`~0 MB` vs 40-layer skeleton!)
        self._sanitize_helper, self._decoder_layer_cls, self._layer_takes_idx = self._init_single_layer_factory()

        self.boundary_layer: int = 0
        self.suffix_layers: dict[int, Any] = {}
        self.norm_mod: Any = None
        self.lm_head_mod: Any = None
        self.tie_word_embeddings: bool = bool(
            self.streamer.config.get("tie_word_embeddings", getattr(self.model_args, "tie_word_embeddings", False))
        )
        self.lora_paths: list[tuple[int, str]] = []
        self.container: Any = None
        self.workspace_entry: Any = None
        self.loop_core_range: tuple[int, int] | None = None
        self.lora_optimizer: Any = None
        self.gate_optimizer: Any = None
        self.mixer_optimizer: Any = None
        self.rco_bit_map: dict[str, int] = {}
        self._rng_streams = StepRNGStreams(42)

    @staticmethod
    def _normalize_mlx_config(raw_cfg: dict[str, Any]) -> dict[str, Any]:
        """Bridge HuggingFace `transformers>=5.0` nested config schemas to `mlx_lm` `ModelArgs.from_dict`."""
        cfg = dict(raw_cfg)
        if isinstance(cfg.get("text_config"), dict):
            tc = dict(cfg["text_config"])
            for k, v in tc.items():
                cfg.setdefault(k, v)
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
        from mlx_lm.utils import _get_classes

        return _get_classes(config=self._mlx_cfg)

    def _init_single_layer_factory(self) -> tuple[Any, Any, bool]:
        probe_args = copy.copy(self.model_args)
        if hasattr(probe_args, "num_hidden_layers"):
            probe_args.num_hidden_layers = 1
        if hasattr(probe_args, "vocab_size"):
            probe_args.vocab_size = min(32, int(probe_args.vocab_size))
        try:
            probe = self.model_cls(probe_args)
        except Exception:
            probe = self.model_cls(self.model_args)
        layer0 = probe.model.layers[0]
        layer_cls = type(layer0)
        # Strip all weights off the sanitize helper so it holds 0 bytes
        probe.model.layers = []
        probe.model.embed_tokens = None
        if hasattr(probe, "lm_head"):
            probe.lm_head = None
        # Keep true model_args on sanitize helper so `num_experts` etc. match during sanitize()
        if hasattr(probe, "args"):
            probe.args = self.model_args

        sig_params = [p for p in inspect.signature(layer_cls.__init__).parameters.values() if p.name != "self"]
        takes_idx = len(sig_params) >= 2
        return probe, layer_cls, takes_idx

    def _build_single_decoder_layer(self, layer_idx: int) -> Any:
        if self._layer_takes_idx:
            return self._decoder_layer_cls(self.model_args, layer_idx)
        return self._decoder_layer_cls(self.model_args)

    def _build_embed_module(self) -> Any:
        import mlx.nn as nn

        emb = nn.Embedding(self.spec.vocab_size, self.spec.hidden_size)
        if self._prequant_mlx:
            nn.quantize(
                emb,
                group_size=self._prequant_cfg["group_size"],
                bits=self._prequant_cfg["bits"],
                mode=self._prequant_cfg["mode"],
            )
        return emb

    def _build_norm_module(self) -> Any:
        import mlx.nn as nn

        eps = float(getattr(self.model_args, "rms_norm_eps", self.streamer.config.get("rms_norm_eps", 1e-6)))
        return nn.RMSNorm(self.spec.hidden_size, eps=eps)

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

    def _load_single_layer(self, layer_idx: int, rco_bits: dict[str, int] | None = None) -> Any:
        """Stream a single decoder block into Unified Memory WITHOUT full-layer `float32` expansion."""
        import mlx.nn as nn

        mx = self.mx
        layer = self._build_single_decoder_layer(layer_idx)
        prefix = f"model.layers.{layer_idx}."
        layer_keys = self.streamer.keys_for_layer(layer_idx)

        # Fast-path 1: Native MLX pre-quantized checkpoint (`U32` + `.scales`) -> 0 dequantization!
        if self._prequant_mlx:
            nn.quantize(
                layer,
                group_size=self._prequant_cfg["group_size"],
                bits=self._prequant_cfg["bits"],
                mode=self._prequant_cfg["mode"],
            )
            for tname, arr, dt in self.streamer.iter_tensors_raw(layer_keys):
                rel = tname[len(prefix) :] if tname.startswith(prefix) else tname
                mx_val = _u16_to_mlx_bf16(mx, arr) if dt == "BF16" else mx.array(arr)
                layer.load_weights([(rel, mx_val)], strict=False)
            mx.eval(layer.parameters())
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
        if hasattr(self._sanitize_helper, "sanitize") and not expert_groups:
            try:
                reg_mx = self._sanitize_helper.sanitize(reg_mx)
            except KeyError:
                pass
        rel_items = [(k[len(prefix) :], v) for k, v in reg_mx.items() if k.startswith(prefix)]
        if rel_items:
            layer.load_weights(rel_items, strict=False)
        del reg_mx, rel_items

        # Stream routed MoE expert projections one projection (`gate_proj` -> `up_proj` -> `down_proj`) at a time!
        for (mlp_pref, proj_name), indexed_keys in expert_groups.items():
            indexed_keys.sort(key=lambda pair: pair[0])
            stacked_bf16 = mx.stack(
                [_u16_to_mlx_bf16(mx, u16) for _, u16 in self.streamer.iter_tensors_bf16_u16([k for _, k in indexed_keys])]
            )
            rel_mlp = mlp_pref[len(prefix) :] if mlp_pref.startswith(prefix) else mlp_pref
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
        return layer

    def _load_embedding_only(self) -> Any:
        mx = self.mx
        emb_mod = self._build_embed_module()
        if self._prequant_mlx:
            for tname, arr, dt in self.streamer.iter_tensors_raw(self.streamer.keys_for_non_layer("embed")):
                rel = tname.split("embed_tokens.")[-1] if "embed_tokens." in tname else tname
                mx_val = _u16_to_mlx_bf16(mx, arr) if dt == "BF16" else mx.array(arr)
                emb_mod.load_weights([(rel, mx_val)], strict=False)
        else:
            for tname, u16 in self.streamer.iter_tensors_bf16_u16(self.streamer.keys_for_non_layer("embed")):
                rel = tname.split("embed_tokens.")[-1] if "embed_tokens." in tname else "weight"
                emb_mod.load_weights([(rel, _u16_to_mlx_bf16(mx, u16))], strict=False)
        mx.eval(emb_mod.parameters())
        return emb_mod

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
        uncached = {ex.cache_key: ex for ex in examples if not cache.has(ex.cache_key)}
        if not uncached:
            return {"newly_cached": 0, "reused": len(examples), "boundary_layer": boundary_layer, "purged_shards": []}

        work_buf = LayerPingPongBuffer(cache.dir / ".tmp_mlx_pingpong")
        total_stages = boundary_layer + 1
        purged_during: list[str] = []

        try:
            # Stage 0: Stream embed_tokens ONLY in 2-byte BF16 -> write compact BF16 ping-pong -> free!
            emb_mod = self._load_embedding_only()
            for ckey, ex in uncached.items():
                ids = mx.array([ex.input_ids], dtype=mx.int32)
                h0 = emb_mod(ids)
                work_buf.write(ckey, _mlx_bf16_to_u16(mx, h0[0]))

            del emb_mod
            gc.collect()
            mx.clear_cache()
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

            # Stages 1..K: Stream 1 frozen transformer block at a time (zero N-layer skeleton, zero float32 dict)!
            for lidx in range(boundary_layer):
                layer = self._load_single_layer(lidx)
                for ckey in uncached:
                    h_u16 = work_buf.read_u16(ckey)
                    h_mx = _u16_to_mlx_bf16(mx, h_u16[None, :, :])
                    mask = create_attention_mask(h_mx)
                    h_out = layer(h_mx, mask, cache=None)
                    work_buf.write(ckey, _mlx_bf16_to_u16(mx, h_out[0]))

                del layer
                gc.collect()
                mx.clear_cache()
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

            for ckey in uncached:
                cache.put(ckey, work_buf.read(ckey), flush=False)
            cache.flush_index()
        finally:
            work_buf.cleanup()

        return {
            "newly_cached": len(uncached),
            "reused": len(examples) - len(uncached),
            "boundary_layer": boundary_layer,
            "purged_shards": purged_during,
        }

    def setup_suffix(self, boundary_layer: int, config: RunConfig) -> dict[str, Any]:
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten

        mx = self.mx
        self.boundary_layer = int(boundary_layer)
        self._rng_streams = StepRNGStreams(config.seed)
        n_layers = self.spec.num_layers
        suffix_ids = list(range(boundary_layer, n_layers))

        self.rco_bit_map = {}
        if not self._prequant_mlx and config.quant_mode in ("gsq_rco", "nf4", "mxfp4", "fp8", "int8"):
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
            layer = self._load_single_layer(lidx, rco_bits=self.rco_bit_map or None)
            layer.freeze()
            self.suffix_layers[lidx] = layer

        # Load norm + lm_head ONLY without instantiating a full-model skeleton!
        self.norm_mod = self._build_norm_module()
        for tname, u16 in self.streamer.iter_tensors_bf16_u16(self.streamer.keys_for_non_layer("norm")):
            if tname.endswith("norm.weight") or tname.endswith("ln_f.weight") or tname == "weight":
                self.norm_mod.weight = _u16_to_mlx_bf16(mx, u16)
        self.norm_mod.freeze()

        head_keys = self.streamer.keys_for_non_layer("head")
        source_keys = head_keys if head_keys else self.streamer.keys_for_non_layer("embed")
        self.lm_head_mod = None
        if self._prequant_mlx:
            raw_h = dict(
                (k, (arr, dt)) for k, arr, dt in self.streamer.iter_tensors_raw(source_keys)
            )
            w_key = next(k for k in raw_h if k.endswith(".weight"))
            s_key = w_key[: -len(".weight")] + ".scales"
            b_key = w_key[: -len(".weight")] + ".biases"
            if s_key in raw_h:
                q_head = nn.QuantizedLinear(
                    self.spec.hidden_size,
                    self.spec.vocab_size,
                    bias=False,
                    group_size=self._prequant_cfg["group_size"],
                    bits=self._prequant_cfg["bits"],
                    mode=self._prequant_cfg["mode"],
                )
                q_head.weight = mx.array(raw_h[w_key][0])
                q_head.scales = _u16_to_mlx_bf16(mx, raw_h[s_key][0]) if raw_h[s_key][1] == "BF16" else mx.array(raw_h[s_key][0])
                if b_key in raw_h:
                    q_head.biases = _u16_to_mlx_bf16(mx, raw_h[b_key][0]) if raw_h[b_key][1] == "BF16" else mx.array(raw_h[b_key][0])
                self.lm_head_mod = q_head
        if self.lm_head_mod is None:
            _, head_u16 = next(self.streamer.iter_tensors_bf16_u16(source_keys))
            head_lin = nn.Linear(int(head_u16.shape[1]), int(head_u16.shape[0]), bias=False)
            head_lin.weight = _u16_to_mlx_bf16(mx, head_u16)
            del head_u16
            if config.quant_mode in ("gsq_rco", "nf4", "mxfp4", "fp8", "int8") and int(head_lin.weight.shape[-1]) % 32 == 0:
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
        self.lora_paths.clear()

        for lidx in range(boundary_layer, adapt_end):
            layer = self.suffix_layers[lidx]
            if config.train_full_suffix:
                layer.unfreeze()
                continue
            if config.lora_rank <= 0:
                continue
            flat_modules = list(layer.named_modules())
            idx_counter = 0
            for mpath, mod in flat_modules:
                if not mpath:
                    continue
                is_lin = isinstance(mod, (nn.Linear, nn.QuantizedLinear)) or type(mod).__name__ in (
                    "SwitchLinear",
                    "QuantizedSwitchLinear",
                )
                if not is_lin:
                    continue
                leaf = mpath.split(".")[-1]
                if targets and leaf not in targets and "all" not in targets:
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

        # Optional Horizon-Conditioned MLXWorkspaceEntry for `looped_sft`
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
            self.workspace_entry = MLXWorkspaceEntry(
                self.spec.hidden_size,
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

        self.lora_optimizer = optim.AdamW(
            learning_rate=config.learning_rate, weight_decay=config.weight_decay
        )
        self.gate_optimizer = optim.AdamW(
            learning_rate=config.learning_rate * config.gate_lr_mult, weight_decay=0.0
        )
        self.mixer_optimizer = optim.AdamW(
            learning_rate=config.learning_rate, weight_decay=config.weight_decay
        )

        n_trainable = sum(int(v.size) for _, v in tree_flatten(self.container.trainable_parameters()))
        return {
            "backend": "mlx",
            "device": str(mx.default_device()),
            "boundary_layer": boundary_layer,
            "trainable_params": n_trainable,
            "lora_sites": len(self.lora_paths),
            "loop_core_range": list(self.loop_core_range) if self.loop_core_range else None,
            "rco_allocated_tensors": len(self.rco_bit_map),
        }

    def _iter_lora_wrappers(self):
        for lidx, mpath in self.lora_paths:
            yield lidx, mpath, self._get_nested_attr(self.suffix_layers[lidx], mpath)

    def _set_adapters_enabled(self, enabled: bool) -> None:
        for _, _, mod in self._iter_lora_wrappers():
            mod.adapter_enabled = enabled

    def _get_cached_mx(self, cache: PackedBoundaryCache, ckey: str) -> Any:
        u16 = cache.get_bf16_u16(ckey)
        return _u16_to_mlx_bf16(self.mx, u16[None, :, :])

    def _run_block(self, blk: Any, h: Any, mask: Any, *, use_ckpt: bool) -> Any:
        from mlx.nn.utils import checkpoint as mlx_checkpoint

        if use_ckpt:
            def _step_fn(x_in: Any) -> Any:
                return blk(x_in, mask, cache=None)

            return mlx_checkpoint(blk, _step_fn)(h)
        return blk(h, mask, cache=None)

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

        mask = create_attention_mask(h_mx)
        blocks = self.container.blocks

        if self.loop_core_range is None or loop_passes <= 1 or self.workspace_entry is None:
            h = h_mx
            for blk in blocks:
                h = self._run_block(blk, h, mask, use_ckpt=use_ckpt)
            return self.container.norm(h)

        b_base = self.boundary_layer
        c0, c1 = self.loop_core_range
        h = h_mx
        for lidx in range(b_base, c0):
            h = self._run_block(blocks[lidx - b_base], h, mask, use_ckpt=use_ckpt)
        anchor = h
        state = anchor
        for p in range(loop_passes):
            if p >= 1:
                state = self.workspace_entry(
                    anchor,
                    state,
                    pass_idx=p,
                    total_passes=loop_passes,
                    anchor_only=anchor_only,
                    carry_mask=carry_mask,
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

    def cache_reference_logprobs(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        chunk_tokens: int = 256,
    ) -> int:
        mx = self.mx
        computed = 0
        self._set_adapters_enabled(False)
        try:
            for ex in examples:
                if cache.get_ref_logprob(ex.cache_key) is not None:
                    continue
                h_mx = self._get_cached_mx(cache, ex.cache_key)
                h_out = self._forward_container(h_mx, use_ckpt=False, loop_passes=1)
                nll_sum, _ = mlx_chunked_supervised_nll_sum(
                    h_out, ex.labels, self.container.head, chunk_tokens=chunk_tokens
                )
                mx.eval(nll_sum)
                cache.set_ref_logprob(ex.cache_key, -float(nll_sum.item()))
                computed += 1
            if computed > 0:
                cache.flush_index()
        finally:
            self._set_adapters_enabled(True)
        return computed

    def _compute_lrs(self, step: int, total_steps: int, config: RunConfig) -> tuple[float, float, float]:
        warmup = max(1, int(round(total_steps * config.warmup_ratio)))
        if step <= warmup:
            mult = float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            mult = max(0.0, 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
        base_lr = max(0.0, config.learning_rate * mult)
        lora_lr = 0.0 if step <= int(config.freeze_lora_steps) else base_lr
        gate_lr = base_lr * float(config.gate_lr_mult)
        return base_lr, lora_lr, gate_lr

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
        self._set_adapters_enabled(True)
        base_lr, lora_lr, gate_lr = self._compute_lrs(step, total_steps, config)
        self.lora_optimizer.learning_rate = lora_lr
        self.gate_optimizer.learning_rate = gate_lr
        self.mixer_optimizer.learning_rate = base_lr

        use_ckpt = bool(config.grad_checkpoint)
        acc_grads = None
        total_loss = 0.0
        total_tokens = 0

        if config.objective == "dpo":
            pairs: dict[str, dict[str, TokenizedExample]] = {}
            for ex in batch:
                pairs.setdefault(ex.pair_id or ex.example_id, {})["chosen" if ex.is_chosen else "rejected"] = ex
            valid = [p for p in pairs.values() if "chosen" in p and "rejected" in p]
            denom = max(1, len(valid))

            def _dpo_fn(model: Any, hc_mx: Any, yc: list[int], hr_mx: Any, yr: list[int], rc: float, rr: float):
                nll_c, _ = mlx_chunked_supervised_nll_sum(
                    self._forward_container(hc_mx, use_ckpt=use_ckpt, loop_passes=1),
                    yc,
                    model.head,
                    chunk_tokens=config.ce_chunk_tokens,
                )
                nll_r, _ = mlx_chunked_supervised_nll_sum(
                    self._forward_container(hr_mx, use_ckpt=use_ckpt, loop_passes=1),
                    yr,
                    model.head,
                    chunk_tokens=config.ce_chunk_tokens,
                )
                logits = float(config.dpo_beta) * (((-nll_c) - (-nll_r)) - (rc - rr))
                return mx.logaddexp(mx.array(0.0, dtype=mx.float32), -logits)

            vg = nn.value_and_grad(self.container, _dpo_fn)
            for pair in valid:
                ec, er = pair["chosen"], pair["rejected"]
                hc = self._get_cached_mx(cache, ec.cache_key)
                hr = self._get_cached_mx(cache, er.cache_key)
                rc_opt = cache.get_ref_logprob(ec.cache_key)
                rr_opt = cache.get_ref_logprob(er.cache_key)
                if rc_opt is None or rr_opt is None:
                    self.cache_reference_logprobs([ec, er], cache, chunk_tokens=config.ce_chunk_tokens)
                    rc_opt = cache.get_ref_logprob(ec.cache_key) or 0.0
                    rr_opt = cache.get_ref_logprob(er.cache_key) or 0.0
                loss_mx, grads = vg(self.container, hc, ec.labels, hr, er.labels, rc_opt, rr_opt)
                mx.eval(loss_mx, grads)
                total_loss += float(loss_mx.item()) / float(denom)
                total_tokens += ec.supervised_tokens + er.supervised_tokens
                acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)

        elif config.objective == "looped_sft":
            depth = sampled_depth
            if depth is None:
                srng = self._rng_streams.schedule_rng(step)
                depth = 2 if (config.max_train_passes <= 2 or srng.random() < config.t2_prob) else config.max_train_passes
            active_batch = [ex for ex in batch if ex.supervised_tokens > 0]
            denom = max(1, len(active_batch))

            def _looped_fn(
                model: Any,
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
                    h_out, labels, model.head, chunk_tokens=config.ce_chunk_tokens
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

            vg = nn.value_and_grad(self.container, _looped_fn)
            for r_idx, ex in enumerate(active_batch):
                row_depth = (
                    min(depth, config.long_row_max_passes)
                    if (config.long_row_tokens > 0 and ex.seq_len > config.long_row_tokens)
                    else depth
                )
                h_mx = self._get_cached_mx(cache, ex.cache_key)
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
                loss_mx, grads = vg(self.container, h_mx, ex.labels, row_depth, cmask, ref_d1, ref_prev, doc_w)
                mx.eval(loss_mx, grads)
                total_loss += float(loss_mx.item()) / float(denom)
                total_tokens += ex.supervised_tokens
                acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)

        else:
            active_batch = [ex for ex in batch if ex.supervised_tokens > 0]
            denom = max(1, len(active_batch))

            def _ce_fn(model: Any, h_in: Any, labels: list[int], doc_weight: float):
                h_out = self._forward_container(h_in, use_ckpt=use_ckpt, loop_passes=1)
                loss, _ = mlx_chunked_ce_loss(
                    h_out, labels, model.head, chunk_tokens=config.ce_chunk_tokens
                )
                return loss * doc_weight

            vg = nn.value_and_grad(self.container, _ce_fn)
            for ex in active_batch:
                h_mx = self._get_cached_mx(cache, ex.cache_key)
                doc_w = (1.0 / math.sqrt(max(1, ex.supervised_tokens))) * 16.0 if config.per_doc_ce == "sqrt" else 1.0
                loss_mx, grads = vg(self.container, h_mx, ex.labels, doc_w)
                mx.eval(loss_mx, grads)
                total_loss += float(loss_mx.item()) / float(denom)
                total_tokens += ex.supervised_tokens
                acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)

        grad_norm_val = 0.0
        if acc_grads is not None:
            mean_grads = tree_map(lambda g: g / float(denom), acc_grads)
            # Separate gradient norm clipping & optimizer updates for LoRA/blocks vs WorkspaceEntry gates/mixer!
            blk_grads = mean_grads.get("blocks_group")
            if blk_grads and tree_flatten(blk_grads) and lora_lr > 0.0:
                clipped_blk, b_gnorm = optim.clip_grad_norm(blk_grads, max_norm=config.max_grad_norm)
                self.lora_optimizer.update(self.container.blocks_group, clipped_blk)
                mx.eval(b_gnorm)
                grad_norm_val = float(b_gnorm.item())

            entry_grads = mean_grads.get("workspace_entry")
            if self.workspace_entry is not None and entry_grads:
                clipped_ent, e_gnorm = optim.clip_grad_norm(entry_grads, max_norm=config.max_grad_norm)
                if "gates" in clipped_ent:
                    self.gate_optimizer.update(self.workspace_entry.gates, clipped_ent["gates"])
                if "mixer" in clipped_ent:
                    self.mixer_optimizer.update(self.workspace_entry.mixer, clipped_ent["mixer"])
                mx.eval(e_gnorm)
                grad_norm_val = math.hypot(grad_norm_val, float(e_gnorm.item()))

            mx.eval(
                self.container.parameters(),
                self.lora_optimizer.state,
                self.gate_optimizer.state,
                self.mixer_optimizer.state,
            )

        out_stats: dict[str, Any] = {
            "loss": round(total_loss, 6),
            "grad_norm": round(grad_norm_val, 6),
            "lr": base_lr,
            "lora_lr": lora_lr,
            "supervised_tokens": total_tokens,
            "active_memory_gb": self.active_memory_gb(),
        }
        if self.workspace_entry is not None:
            g = self.workspace_entry.gates
            gs_v = mx.tanh(g.gs + g.gs_pass[1:2] + g.gs_rem[0:1])
            gm_v = mx.tanh(g.gm + g.gm_pass[1:2] + g.gm_rem[0:1])
            mx.eval(gs_v, gm_v)
            out_stats["tanh_gs_t2"] = round(float(gs_v.item()), 5)
            out_stats["tanh_gm_t2"] = round(float(gm_v.item()), 5)
        return out_stats

    def evaluate_nll(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        chunk_tokens: int = 256,
        adapter_enabled: bool = True,
        loop_depth: int | None = None,
    ) -> dict[str, Any]:
        mx = self.mx
        self._set_adapters_enabled(adapter_enabled)
        passes = max(1, int(loop_depth or 1)) if adapter_enabled else 1
        total_nll = 0.0
        total_sup = 0
        try:
            for ex in examples:
                h_mx = self._get_cached_mx(cache, ex.cache_key)
                h_out = self._forward_container(h_mx, use_ckpt=False, loop_passes=passes)
                nll_sum, n_sup = mlx_chunked_supervised_nll_sum(
                    h_out, ex.labels, self.container.head, chunk_tokens=chunk_tokens
                )
                mx.eval(nll_sum)
                total_nll += float(nll_sum.item())
                total_sup += n_sup
        finally:
            self._set_adapters_enabled(True)

        mean_nll = total_nll / max(1, total_sup)
        return {
            "nll": round(mean_nll, 6),
            "perplexity": round(math.exp(min(20.0, mean_nll)), 4),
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
        """Evaluate multiple recurrence depths `T` with `anchor_only` `state_gain_t2` on MLX."""
        if self.workspace_entry is None or self.loop_core_range is None:
            return super().evaluate_multi_depth_nll(
                examples, cache, depths, chunk_tokens=chunk_tokens, cached_stock_t1=cached_stock_t1
            )

        mx = self.mx
        uniq = sorted(set(int(d) for d in depths))
        by_depth: dict[str, Any] = {}
        for d in uniq:
            if d == 1 and cached_stock_t1 is not None:
                by_depth["1"] = cached_stock_t1
            elif d == 1:
                by_depth["1"] = self.evaluate_nll(
                    examples, cache, chunk_tokens=chunk_tokens, adapter_enabled=False, loop_depth=1
                )
            else:
                by_depth[str(d)] = self.evaluate_nll(
                    examples, cache, chunk_tokens=chunk_tokens, adapter_enabled=True, loop_depth=d
                )

        anchor_only_t2: float | None = None
        if 2 in uniq:
            self._set_adapters_enabled(True)
            tot_a, sup_a = 0.0, 0
            for ex in examples:
                h_mx = self._get_cached_mx(cache, ex.cache_key)
                h_ao = self._forward_container(h_mx, use_ckpt=False, loop_passes=2, anchor_only=True)
                nll_s, n_s = mlx_chunked_supervised_nll_sum(
                    h_ao, ex.labels, self.container.head, chunk_tokens=chunk_tokens
                )
                mx.eval(nll_s)
                tot_a += float(nll_s.item())
                sup_a += n_s
            anchor_only_t2 = round(tot_a / max(1, sup_a), 6)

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

    def generate_text(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        adapter_enabled: bool = True,
    ) -> list[int]:
        from mlx_lm.models.base import create_attention_mask
        from mlx_lm.models.cache import KVCache

        if not self.streamer.has_local_prefix_shards(self.boundary_layer):
            return []

        mx = self.mx
        self._set_adapters_enabled(adapter_enabled)
        ids = list(prompt_ids)
        emb_mod = self._load_embedding_only()

        # Layer-major prompt prefill with KV caches for suffix layers + cached prefix KV when boundary_layer <= 16
        # (avoids reloading prefix layers on prompt tokens!)
        prefix_caches = [KVCache() for _ in range(self.boundary_layer)]
        suffix_caches = [KVCache() for _ in self.container.blocks]

        try:
            # Prefill prompt once layer-by-layer (`1` load per prefix layer for the whole prompt!)
            h = emb_mod(mx.array([ids], dtype=mx.int32))
            mask = create_attention_mask(h)
            for lidx in range(self.boundary_layer):
                layer = self._load_single_layer(lidx)
                h = layer(h, mask, cache=prefix_caches[lidx])
                mx.eval(h)
                del layer
            for s_idx, blk in enumerate(self.container.blocks):
                h = blk(h, mask, cache=suffix_caches[s_idx])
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
                h_tok = emb_mod(mx.array([[nxt]], dtype=mx.int32))
                for lidx in range(self.boundary_layer):
                    layer = self._load_single_layer(lidx)
                    h_tok = layer(h_tok, mask=None, cache=prefix_caches[lidx])
                    mx.eval(h_tok)
                    del layer
                for s_idx, blk in enumerate(self.container.blocks):
                    h_tok = blk(h_tok, mask=None, cache=suffix_caches[s_idx])
                logits = self.container.head(self.container.norm(h_tok)[:, -1, :]).astype(mx.float32)
        finally:
            del emb_mod, prefix_caches, suffix_caches
            gc.collect()
            mx.clear_cache()
            self._set_adapters_enabled(True)
        return ids[len(prompt_ids) :]

    def warmstart_weights(self, donor_path: str | Path) -> dict[str, Any]:
        """Load matching LoRA / WorkspaceEntry / suffix tensors from a donor checkpoint on MLX."""
        from mlx.utils import tree_flatten, tree_unflatten

        mx = self.mx
        dp = Path(donor_path).expanduser()
        cand_files: list[Path] = []
        if dp.is_file():
            cand_files.append(dp)
        elif dp.is_dir():
            for name in ("trainable.safetensors", "adapters.safetensors", "loop.safetensors", "adapter_model.safetensors"):
                if (dp / name).is_file():
                    cand_files.append(dp / name)

        donor_tensors: dict[str, Any] = {}
        for cf in cand_files:
            loaded = mx.load(str(os.path.abspath(str(cf))))
            donor_tensors.update(loaded)

        cur_flat = dict(tree_flatten(self.container.trainable_parameters()))
        updates: list[tuple[str, Any]] = []
        skipped_mismatch: list[str] = []
        for k, cur_v in cur_flat.items():
            cand_v = donor_tensors.get(k)
            if cand_v is None:
                continue
            if tuple(cand_v.shape) != tuple(cur_v.shape):
                skipped_mismatch.append(f"{k}: donor={tuple(cand_v.shape)} vs model={tuple(cur_v.shape)}")
                continue
            updates.append((k, cand_v.astype(cur_v.dtype)))

        if updates:
            self.container.update(tree_unflatten(updates))
            mx.eval(self.container.parameters())

        return {
            "copied": len(updates),
            "skipped_missing": len(cur_flat) - len(updates) - len(skipped_mismatch),
            "skipped_shape_mismatch": skipped_mismatch,
        }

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
                mx.save_safetensors(str(tmp_dir / "trainable.safetensors"), trainable_flat)

            # 2. Also save canonical LoRA keys for direct inspection/compatibility
            lora_tensors: dict[str, Any] = {}
            for lidx, mpath, mod in self._iter_lora_wrappers():
                lora_tensors[f"model.layers.{lidx}.{mpath}.lora_a"] = mod.lora_a
                lora_tensors[f"model.layers.{lidx}.{mpath}.lora_b"] = mod.lora_b
            if lora_tensors:
                mx.save_safetensors(str(tmp_dir / "adapters.safetensors"), lora_tensors)

            # 3. Persist exact AdamW optimizer moment states so `--resume` never spikes loss!
            opt_flat: dict[str, Any] = {}
            for prefix, opt in (
                ("lora", self.lora_optimizer),
                ("gate", self.gate_optimizer),
                ("mixer", self.mixer_optimizer),
            ):
                if opt is not None and opt.state:
                    for k, v in tree_flatten(opt.state):
                        if isinstance(v, mx.array):
                            opt_flat[f"{prefix}.{k}"] = v
            if opt_flat:
                mx.save_safetensors(str(tmp_dir / "optimizer.safetensors"), opt_flat)

            (tmp_dir / "state.json").write_text(json.dumps(metadata, indent=2))
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir)
            os.replace(tmp_dir, ckpt_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def load_checkpoint(self, ckpt_dir: Path) -> dict[str, Any]:
        from mlx.utils import tree_unflatten

        mx = self.mx
        trainable_path = Path(os.path.abspath(str(ckpt_dir / "trainable.safetensors")))
        st_path = Path(os.path.abspath(str(ckpt_dir / "adapters.safetensors")))
        opt_path = Path(os.path.abspath(str(ckpt_dir / "optimizer.safetensors")))

        if trainable_path.is_file():
            loaded_tr = mx.load(str(trainable_path))
            self.container.update(tree_unflatten(list(loaded_tr.items())))
        elif st_path.is_file():
            loaded = mx.load(str(st_path))
            for lidx, mpath, mod in self._iter_lora_wrappers():
                mod.lora_a = loaded[f"model.layers.{lidx}.{mpath}.lora_a"]
                mod.lora_b = loaded[f"model.layers.{lidx}.{mpath}.lora_b"]

        if opt_path.is_file():
            loaded_opt = mx.load(str(opt_path))
            for prefix, opt in (
                ("lora", self.lora_optimizer),
                ("gate", self.gate_optimizer),
                ("mixer", self.mixer_optimizer),
            ):
                sub_items = [
                    (k[len(prefix) + 1 :], v)
                    for k, v in loaded_opt.items()
                    if k.startswith(f"{prefix}.")
                ]
                if opt is not None and sub_items:
                    opt.state = tree_unflatten(sub_items)

        mx.eval(
            self.container.parameters(),
            self.lora_optimizer.state,
            self.gate_optimizer.state,
            self.mixer_optimizer.state,
        )
        return json.loads((ckpt_dir / "state.json").read_text())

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

        (mlx_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "fine_tune_type": "lora",
                    "num_layers": mlx_num_layers,
                    "lora_parameters": {
                        "rank": config.lora_rank,
                        "alpha": config.lora_alpha,
                        "scale": scale_val,
                        "dropout": config.lora_dropout,
                        "keys": list(config.target_modules),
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
                    "target_modules": list(config.target_modules),
                    "bias": "none",
                    "layers_to_transform": sorted(layer_set),
                },
                indent=2,
            )
        )

        sushi_meta: dict[str, Any] = {
            "format": "layerstream-sushi-wide1",
            "base_model": config.model,
            "boundary_layer": self.boundary_layer,
            "rank": config.lora_rank,
            "scale": scale_val,
        }
        if self.workspace_entry is not None and self.loop_core_range is not None:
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
        }

    def active_memory_gb(self) -> float:
        try:
            return round(self.mx.get_active_memory() / (1024**3), 3)
        except Exception:
            import psutil

            return round(psutil.Process().memory_info().rss / (1024**3), 3)
