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
import inspect
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_torch
from safetensors.torch import save_file as st_save_torch
from torch.utils.checkpoint import checkpoint as torch_ckpt

from ..config import ModelSpec, RunConfig, resolve_model_spec
from ..data import TokenizedExample
from ..loss import torch_chunked_supervised_nll_sum, torch_dpo_loss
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
    dequantize_gsq_tensor,
    quantize_gsq_tensor,
    solve_rco_bit_allocation,
)
from ..shards import SafetensorsShardStreamer
from .base import StreamingBackend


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
        self._eval_cache: tuple[torch.Tensor, torch.Tensor] | None = None

        dev = next(base_linear.parameters()).device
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
        if not torch.is_grad_enabled():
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
        delta = F.linear(F.linear(x_f32, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(base_out.dtype)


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

        p_slot = min(self.max_slots - 1, max(0, int(pass_idx) - 1))
        rem_slot = min(self.max_slots - 1, max(0, int(total_passes) - 1 - int(pass_idx)))

        a = anchor.float()
        s = prev_state.float()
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
        return out.to(anchor.dtype)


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

    def __init__(self, model_path_or_id: str, *, evict_page_cache: bool = True, local_cache_dir: str | None = None):
        self.model_source = model_path_or_id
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
        self._lora_params: list[nn.Parameter] = []
        self._entry_params: list[nn.Parameter] = []
        self._rng_streams = StepRNGStreams(42)
        self._init_meta_skeleton()

    def _init_meta_skeleton(self) -> None:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM

        hf_cfg = AutoConfig.from_pretrained(str(self.streamer.model_dir), trust_remote_code=False)
        if hasattr(hf_cfg, "_attn_implementation"):
            hf_cfg._attn_implementation = "sdpa"
        hf_cfg.use_cache = False

        with init_empty_weights():
            self.causal_lm = AutoModelForCausalLM.from_config(hf_cfg)

        self.backbone = getattr(self.causal_lm, "model", getattr(self.causal_lm, "transformer", self.causal_lm))
        if hasattr(self.backbone, "rotary_emb"):
            rot_cls = type(self.backbone.rotary_emb)
            text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
            try:
                self.rotary_emb = rot_cls(config=text_cfg, device=self.device)
            except TypeError:
                self.rotary_emb = rot_cls(text_cfg).to(self.device)
            self.backbone.rotary_emb = self.rotary_emb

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
        for attr in ("norm", "final_layernorm", "ln_f"):
            if hasattr(self.backbone, attr):
                return getattr(self.backbone, attr)
        raise AttributeError(f"Could not locate final norm on {type(self.backbone)}")

    def _materialize_submodule_from_tensors(
        self,
        module: nn.Module,
        prefix_candidates: list[str],
        loaded_f32: dict[str, np.ndarray],
        *,
        target_device: torch.device,
        rco_bits_for_key: dict[str, int] | None = None,
    ) -> None:
        from accelerate.utils import set_module_tensor_to_device

        for rel_name, _ in list(module.named_parameters(recurse=True)):
            matched_arr = None
            matched_full = None
            for pref in prefix_candidates:
                cand = f"{pref}.{rel_name}" if pref else rel_name
                if cand in loaded_f32:
                    matched_arr = loaded_f32[cand]
                    matched_full = cand
                    break
            if matched_arr is None:
                raise KeyError(f"Missing checkpoint weight for {rel_name} (tried prefixes {prefix_candidates})")
            if rco_bits_for_key and matched_full in rco_bits_for_key:
                bits = rco_bits_for_key[matched_full]
                if bits < 8:
                    q_pack = quantize_gsq_tensor(matched_arr, bits=bits, group_size=32, steps=4)
                    matched_arr = dequantize_gsq_tensor(q_pack, dtype=np.float32)

            t = torch.from_numpy(matched_arr).to(device=target_device, dtype=self.compute_dtype)
            set_module_tensor_to_device(module, rel_name, target_device, value=t)

        for bname, buf in list(module.named_buffers(recurse=True)):
            if buf.is_meta:
                zeros = torch.zeros(buf.shape, dtype=buf.dtype, device=target_device)
                set_module_tensor_to_device(module, bname, target_device, value=zeros)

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
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        pos_ids = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0)
        pos_emb = self.rotary_emb(hidden_states, pos_ids) if self.rotary_emb is not None else None

        def _invoke(h: torch.Tensor) -> torch.Tensor:
            kwargs: dict[str, Any] = {}
            if "attention_mask" in self.layer_sig_params:
                # Passing None on unpadded causal sequences triggers FlashAttention / native is_causal=True SDPA!
                kwargs["attention_mask"] = None
            if "position_ids" in self.layer_sig_params:
                kwargs["position_ids"] = pos_ids
            if pos_emb is not None and "position_embeddings" in self.layer_sig_params:
                kwargs["position_embeddings"] = pos_emb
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
                emb_tensors = self.streamer.load_tensors_f32(self.streamer.keys_for_non_layer("embed"))
                self._materialize_submodule_from_tensors(
                    emb_mod,
                    ["model.embed_tokens", "transformer.wte", "embed_tokens", ""],
                    emb_tensors,
                    target_device=self.device,
                )
                del emb_tensors

                for ckey, ex in uncached.items():
                    ids = torch.tensor([ex.input_ids], dtype=torch.long, device=self.device)
                    h0 = emb_mod(ids).squeeze(0).float().cpu().numpy()
                    work_buf.write(ckey, h0)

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

                for lidx in range(boundary_layer):
                    layer = layers[lidx]
                    ltensors = self.streamer.load_tensors_f32(self.streamer.keys_for_layer(lidx))
                    self._materialize_submodule_from_tensors(
                        layer,
                        [f"model.layers.{lidx}", f"transformer.h.{lidx}", f"layers.{lidx}", f"blocks.{lidx}"],
                        ltensors,
                        target_device=self.device,
                    )
                    del ltensors
                    layer.eval()

                    for ckey in uncached:
                        h_np = work_buf.read(ckey)
                        h_t = torch.from_numpy(h_np).unsqueeze(0).to(device=self.device, dtype=self.compute_dtype)
                        h_out = self._run_decoder_layer(layer, h_t, use_grad_ckpt=False)
                        work_buf.write(ckey, h_out.squeeze(0).float().cpu().numpy())

                    self._evict_module_to_meta(layer)
                    gc.collect()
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
        self.boundary_layer = int(boundary_layer)
        self._rng_streams = StepRNGStreams(config.seed)
        layers = self._layers_list()
        n_layers = len(layers)
        suffix_ids = list(range(boundary_layer, n_layers))

        self.rco_bit_map = {}
        if config.quant_mode == "gsq_rco":
            specs: list[TensorSensitivitySpec] = []
            for lidx in suffix_ids:
                for k in self.streamer.keys_for_layer(lidx):
                    if not k.endswith(".weight"):
                        continue
                    sens, min_b = classify_tensor_sensitivity(k)
                    shard_p = self.streamer.ensure_shard(self.streamer.weight_map[k])
                    hdr, _ = self.streamer._get_header(shard_p)
                    specs.append(
                        TensorSensitivitySpec(
                            name=k,
                            num_params=int(np.prod(hdr[k]["shape"])),
                            sensitivity=sens,
                            min_bits=min_b,
                        )
                    )
            self.rco_bit_map = solve_rco_bit_allocation(specs, target_bpw=config.rco_target_bpw).per_tensor_bits

        pin_count = config.pin_suffix_layers if config.pin_suffix_layers is not None else len(suffix_ids)
        pin_count = max(1, min(len(suffix_ids), int(pin_count)))
        self.pinned_layer_ids = set(suffix_ids[-pin_count:])
        self.streamed_layer_store.clear()

        for lidx in suffix_ids:
            ltensors = self.streamer.load_tensors_f32(self.streamer.keys_for_layer(lidx))
            if lidx in self.pinned_layer_ids:
                self._materialize_submodule_from_tensors(
                    layers[lidx],
                    [f"model.layers.{lidx}", f"transformer.h.{lidx}", f"layers.{lidx}", f"blocks.{lidx}"],
                    ltensors,
                    target_device=self.device,
                    rco_bits_for_key=self.rco_bit_map or None,
                )
            else:
                self.streamed_layer_store[lidx] = ltensors
                self._materialize_submodule_from_tensors(
                    layers[lidx],
                    [f"model.layers.{lidx}", f"transformer.h.{lidx}", f"layers.{lidx}", f"blocks.{lidx}"],
                    ltensors,
                    target_device=torch.device("cpu"),
                    rco_bits_for_key=self.rco_bit_map or None,
                )

        norm_mod = self._norm_module()
        norm_tensors = self.streamer.load_tensors_f32(self.streamer.keys_for_non_layer("norm"))
        self._materialize_submodule_from_tensors(
            norm_mod, ["model.norm", "transformer.ln_f", "norm", ""], norm_tensors, target_device=self.device
        )

        head_keys = self.streamer.keys_for_non_layer("head")
        if head_keys:
            head_tensors = self.streamer.load_tensors_f32(head_keys)
            self._materialize_submodule_from_tensors(
                self.causal_lm.lm_head, ["lm_head", "head", ""], head_tensors, target_device=self.device
            )
        else:
            emb_tensors = self.streamer.load_tensors_f32(self.streamer.keys_for_non_layer("embed"))
            first_w = next(iter(emb_tensors.values()))
            self._materialize_submodule_from_tensors(
                self.causal_lm.lm_head, [""], {"weight": first_w}, target_device=self.device
            )

        for p in self.causal_lm.parameters():
            p.requires_grad_(False)

        freeze_tail = max(0, int(config.freeze_readout_layers))
        adapt_end = max(boundary_layer + 1, n_layers - freeze_tail)
        adapt_ids = list(range(boundary_layer, adapt_end))

        self.lora_modules.clear()
        self._lora_params = []
        self._entry_params = []
        mixer_params: list[nn.Parameter] = []
        gate_params: list[nn.Parameter] = []

        if config.train_full_suffix:
            for lidx in adapt_ids:
                for p in layers[lidx].parameters():
                    p.requires_grad_(True)
                    self._lora_params.append(p)
        elif config.lora_rank > 0:
            # Skip LoRA injection cleanly when lora_rank == 0 (Qwen4-35B pure zero-LoRA bridge mode!)
            targets = set(config.target_modules)
            for lidx in adapt_ids:
                layer = layers[lidx]
                replacements: list[tuple[nn.Module, str, TorchLoRALinear, str]] = []
                for sub_name, sub_mod in layer.named_modules():
                    if not isinstance(sub_mod, nn.Linear):
                        continue
                    leaf = sub_name.split(".")[-1]
                    if targets and leaf not in targets and "all" not in targets:
                        continue
                    parent = layer
                    parts = sub_name.split(".")
                    for part in parts[:-1]:
                        parent = getattr(parent, part)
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
                    setattr(parent, attr, wrapped)
                    self.lora_modules[full_key] = wrapped
                    self._lora_params.extend([wrapped.lora_A, wrapped.lora_B])

                if lidx not in self.pinned_layer_ids:
                    wrapped_bases = {sub_mod.base_layer for sub_mod in layer.modules() if isinstance(sub_mod, TorchLoRALinear)}
                    for sub_mod in layer.modules():
                        if isinstance(sub_mod, TorchLoRALinear):
                            sub_mod.base_layer.to("meta")
                        elif isinstance(sub_mod, nn.Linear) and sub_mod not in wrapped_bases:
                            sub_mod.to("meta")
                    for p in layer.parameters():
                        if not p.is_meta and p.device != self.device:
                            p.data = p.data.to(self.device)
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
            self.workspace_entry = TorchWorkspaceEntry(
                self.spec.hidden_size,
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
        """Load matching LoRA / WorkspaceEntry tensors from a donor checkpoint with loud audit (`REVIEW` §5.1)."""
        dp = Path(donor_path).expanduser()
        sf = dp / "adapter.safetensors" if dp.is_dir() else dp
        if not sf.is_file():
            sf_alt = dp / "adapter_model.safetensors"
            sf = sf_alt if sf_alt.is_file() else sf
        tensors = st_load_torch(str(sf))

        copied = 0
        skipped_missing: list[str] = []
        skipped_shape: list[str] = []
        with torch.no_grad():
            for key, mod in self.lora_modules.items():
                ka = f"{key}.lora_A.weight"
                kb = f"{key}.lora_B.weight"
                if ka not in tensors and f"base_model.model.{ka}" in tensors:
                    ka = f"base_model.model.{ka}"
                    kb = f"base_model.model.{kb}"
                if ka not in tensors or kb not in tensors:
                    skipped_missing.append(key)
                    continue
                if tuple(tensors[ka].shape) != tuple(mod.lora_A.shape) or tuple(tensors[kb].shape) != tuple(mod.lora_B.shape):
                    skipped_shape.append(f"{key}: donor {tuple(tensors[ka].shape)} != target {tuple(mod.lora_A.shape)}")
                    continue
                mod.lora_A.copy_(tensors[ka].to(mod.lora_A.device))
                mod.lora_B.copy_(tensors[kb].to(mod.lora_B.device))
                mod.invalidate_eval_cache()
                copied += 2
        return {
            "donor": str(sf),
            "copied_tensors": copied,
            "skipped_missing_sites": len(skipped_missing),
            "skipped_shape_mismatch": skipped_shape,
        }

    def _set_adapters_enabled(self, enabled: bool) -> None:
        for mod in self.lora_modules.values():
            mod.adapter_enabled = enabled

    def _forward_single_layer_suffix(self, lidx: int, h: torch.Tensor, *, use_ckpt: bool) -> torch.Tensor:
        layer = self._layers_list()[lidx]
        if lidx in self.pinned_layer_ids:
            return self._run_decoder_layer(layer, h, use_grad_ckpt=use_ckpt)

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
                        rco_bits_for_key=self.rco_bit_map or None,
                    )
                elif isinstance(sub_mod, nn.Linear) and sub_mod not in wrapped_bases:
                    self._materialize_submodule_from_tensors(
                        sub_mod,
                        [f"model.layers.{lidx}.{sub_name}", f"layers.{lidx}.{sub_name}"],
                        ltensors,
                        target_device=self.device,
                        rco_bits_for_key=self.rco_bit_map or None,
                    )
        else:
            self._materialize_submodule_from_tensors(
                layer,
                [f"model.layers.{lidx}", f"transformer.h.{lidx}", f"layers.{lidx}", f"blocks.{lidx}"],
                ltensors,
                target_device=self.device,
                rco_bits_for_key=self.rco_bit_map or None,
            )
        out = self._run_decoder_layer(layer, h, use_grad_ckpt=False)
        if self.lora_modules:
            wrapped_bases = {m.base_layer for m in layer.modules() if isinstance(m, TorchLoRALinear)}
            for sub_mod in layer.modules():
                if isinstance(sub_mod, TorchLoRALinear):
                    sub_mod.base_layer.to("meta")
                elif isinstance(sub_mod, nn.Linear) and sub_mod not in wrapped_bases:
                    sub_mod.to("meta")
        else:
            layer.to("meta")
        return out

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
                state = self.workspace_entry(
                    anchor,
                    state,
                    pass_idx=p,
                    total_passes=loop_passes,
                    anchor_only=anchor_only,
                    carry_mask=carry_mask,
                )
            for lidx in range(c0, c1 + 1):
                state = self._forward_single_layer_suffix(lidx, state, use_ckpt=use_ckpt)
        for lidx in range(c1 + 1, n_layers):
            state = self._forward_single_layer_suffix(lidx, state, use_ckpt=use_ckpt)
        return state

    def cache_reference_logprobs(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        chunk_tokens: int = 256,
    ) -> int:
        computed = 0
        norm_mod = self._norm_module()
        self._set_adapters_enabled(False)
        try:
            with torch.no_grad():
                for ex in examples:
                    if cache.get_ref_logprob(ex.cache_key) is not None:
                        continue
                    h_np = cache.get(ex.cache_key)
                    h_t = torch.from_numpy(h_np).unsqueeze(0).to(device=self.device, dtype=self.compute_dtype)
                    lbl = torch.tensor([ex.labels], dtype=torch.long, device=self.device)
                    h_final = norm_mod(self._forward_suffix_pre_norm(h_t, use_ckpt=False, loop_passes=1))
                    nll_sum, _ = torch_chunked_supervised_nll_sum(
                        h_final, lbl, self.causal_lm.lm_head, chunk_tokens=chunk_tokens, use_checkpoint=False
                    )
                    cache.set_ref_logprob(ex.cache_key, -float(nll_sum.item()))
                    computed += 1
            if computed > 0:
                cache.flush_index()
        finally:
            self._set_adapters_enabled(True)
        return computed

    def _update_lr(self, step: int, total_steps: int, config: RunConfig) -> float:
        assert self.optimizer is not None
        warmup = max(1, int(round(total_steps * config.warmup_ratio)))
        if step <= warmup:
            mult = float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            mult = max(0.0, 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
        base_lr = max(0.0, config.learning_rate * mult)

        for g in self.optimizer.param_groups:
            gname = g.get("name", "")
            if gname == "lora":
                # Phase-A freeze (`--freeze-lora-steps N`) with strict non-negative LR guard (`A1`)!
                g["lr"] = 0.0 if step <= int(config.freeze_lora_steps) else base_lr
            elif gname == "entry_gates":
                g["lr"] = base_lr * config.gate_lr_mult
            else:
                g["lr"] = base_lr
        return base_lr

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
        norm_mod = self._norm_module()
        self._set_adapters_enabled(True)
        lr = self._update_lr(step, total_steps, config)
        self.optimizer.zero_grad(set_to_none=True)

        total_loss_val = 0.0
        total_kl_val = 0.0
        total_margin_val = 0.0
        total_tokens = 0

        if config.objective == "dpo":
            pairs: dict[str, dict[str, TokenizedExample]] = {}
            for ex in batch:
                pid = ex.pair_id or ex.example_id
                pairs.setdefault(pid, {})["chosen" if ex.is_chosen else "rejected"] = ex
            valid_pairs = [p for p in pairs.values() if "chosen" in p and "rejected" in p]
            denom = max(1, len(valid_pairs))
            for pair in valid_pairs:
                ex_c, ex_r = pair["chosen"], pair["rejected"]
                ref_c = cache.get_ref_logprob(ex_c.cache_key) or 0.0
                ref_r = cache.get_ref_logprob(ex_r.cache_key) or 0.0

                hc = torch.from_numpy(cache.get(ex_c.cache_key)).unsqueeze(0).to(self.device, self.compute_dtype)
                hc.requires_grad_(True)
                hr = torch.from_numpy(cache.get(ex_r.cache_key)).unsqueeze(0).to(self.device, self.compute_dtype)
                hr.requires_grad_(True)

                yc = torch.tensor([ex_c.labels], dtype=torch.long, device=self.device)
                yr = torch.tensor([ex_r.labels], dtype=torch.long, device=self.device)

                nll_c, n_c = torch_chunked_supervised_nll_sum(
                    norm_mod(self._forward_suffix_pre_norm(hc, use_ckpt=config.grad_checkpoint)),
                    yc,
                    self.causal_lm.lm_head,
                    chunk_tokens=config.ce_chunk_tokens,
                    use_checkpoint=config.grad_checkpoint,
                )
                nll_r, n_r = torch_chunked_supervised_nll_sum(
                    norm_mod(self._forward_suffix_pre_norm(hr, use_ckpt=config.grad_checkpoint)),
                    yr,
                    self.causal_lm.lm_head,
                    chunk_tokens=config.ce_chunk_tokens,
                    use_checkpoint=config.grad_checkpoint,
                )
                loss, margin = torch_dpo_loss(-nll_c, -nll_r, ref_c, ref_r, beta=config.dpo_beta)
                (loss / float(denom)).backward()
                total_loss_val += float(loss.detach().item()) / float(denom)
                total_margin_val += margin / float(denom)
                total_tokens += n_c + n_r
        else:
            denom = max(1, len(batch))
            depth = int(sampled_depth) if sampled_depth is not None else (2 if config.objective == "looped_sft" else 1)

            for r_idx, ex in enumerate(batch):
                h_np = cache.get(ex.cache_key)
                h_in = torch.from_numpy(h_np).unsqueeze(0).to(device=self.device, dtype=self.compute_dtype)
                lbl = torch.tensor([ex.labels], dtype=torch.long, device=self.device)
                targets = lbl[:, 1:]

                L_d1 = None
                L_prev = None
                tk_vals_d1 = None
                tk_idx_d1 = None

                # Pre-Backward Reference Eviction (`LOOP_VRAM` §1): compute compact reference targets
                # in `no_grad` and delete `h_d1` / `h_prev` BEFORE running Pass `T` with autograd!
                if config.objective == "looped_sft" and depth >= 2 and (config.kl_weight > 0.0 or config.prog_margin_w > 0.0):
                    with torch.no_grad():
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
                del L_d1, L_prev, tk_vals_d1, tk_idx_d1, h_pre_norm
                total_loss_val += head_stats["ce_loss"] / float(denom)
                total_kl_val += head_stats["kl_loss"] / float(denom)
                total_tokens += max(1, int(head_stats["supervised_tokens"]))

        # Separate gradient-norm clipping between LoRA and WorkspaceEntry (`LOOP_B20` / `LOOP_SFT`)
        lora_active = [p for p in self._lora_params if p.grad is not None]
        entry_active = [p for p in self._entry_params if p.grad is not None]
        gn_lora = float(torch.nn.utils.clip_grad_norm_(lora_active, config.max_grad_norm).item()) if lora_active else 0.0
        gn_entry = float(torch.nn.utils.clip_grad_norm_(entry_active, config.max_grad_norm).item()) if entry_active else 0.0
        grad_norm = math.hypot(gn_lora, gn_entry)

        self.optimizer.step()
        for mod in self.lora_modules.values():
            mod.invalidate_eval_cache()

        metrics: dict[str, Any] = {
            "loss": round(total_loss_val, 6),
            "grad_norm": round(grad_norm, 6),
            "lr": lr,
            "supervised_tokens": total_tokens,
            "active_memory_gb": self.active_memory_gb(),
        }
        if config.objective == "dpo":
            metrics["reward_margin"] = round(total_margin_val, 5)
        if config.objective == "looped_sft" and self.workspace_entry is not None:
            metrics["kl_loss"] = round(total_kl_val, 6)
            metrics["grad_norm_lora"] = round(gn_lora, 6)
            metrics["grad_norm_entry"] = round(gn_entry, 6)
            metrics["gate_gs_absmax"] = round(
                float(torch.tanh(self.workspace_entry.gs).abs().max().item()), 5
            )
        return metrics

    def evaluate_nll(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        chunk_tokens: int = 256,
        adapter_enabled: bool = True,
        loop_depth: int | None = None,
        anchor_only: bool = False,
    ) -> dict[str, Any]:
        norm_mod = self._norm_module()
        self._set_adapters_enabled(adapter_enabled)
        passes = int(loop_depth) if loop_depth is not None else (2 if self.workspace_entry is not None and adapter_enabled else 1)
        total_nll = 0.0
        total_sup = 0
        try:
            with torch.no_grad():
                for ex in examples:
                    h_np = cache.get(ex.cache_key)
                    h_t = torch.from_numpy(h_np).unsqueeze(0).to(device=self.device, dtype=self.compute_dtype)
                    lbl = torch.tensor([ex.labels], dtype=torch.long, device=self.device)
                    h_out = norm_mod(
                        self._forward_suffix_pre_norm(
                            h_t, use_ckpt=False, loop_passes=passes, anchor_only=anchor_only
                        )
                    )
                    nll_sum, n_sup = torch_chunked_supervised_nll_sum(
                        h_out, lbl, self.causal_lm.lm_head, chunk_tokens=chunk_tokens, use_checkpoint=False
                    )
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

        with torch.no_grad():
            for ex in examples:
                h_t = torch.from_numpy(cache.get(ex.cache_key)).unsqueeze(0).to(self.device, self.compute_dtype)
                lbl = torch.tensor([ex.labels], dtype=torch.long, device=self.device)
                n_sup_ex = ex.supervised_tokens
                total_sup += n_sup_ex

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
                nll_anc, _ = torch_chunked_supervised_nll_sum(
                    norm_mod(h_anc), lbl, self.causal_lm.lm_head, chunk_tokens=chunk_tokens, use_checkpoint=False
                )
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
        norm_mod = self._norm_module()
        self._set_adapters_enabled(adapter_enabled)
        layers = self._layers_list()
        ids = list(prompt_ids)
        passes = 2 if (self.workspace_entry is not None and adapter_enabled) else 1

        emb_mod = self._embed_module()
        emb_tensors = self.streamer.load_tensors_f32(self.streamer.keys_for_non_layer("embed"))
        self._materialize_submodule_from_tensors(
            emb_mod, ["model.embed_tokens", "transformer.wte", "embed_tokens", ""], emb_tensors, target_device=self.device
        )
        del emb_tensors

        try:
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    t_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
                    h = emb_mod(t_ids)
                    for lidx in range(self.boundary_layer):
                        layer = layers[lidx]
                        ltensors = self.streamer.load_tensors_f32(self.streamer.keys_for_layer(lidx))
                        self._materialize_submodule_from_tensors(
                            layer,
                            [f"model.layers.{lidx}", f"transformer.h.{lidx}", f"layers.{lidx}", f"blocks.{lidx}"],
                            ltensors,
                            target_device=self.device,
                        )
                        del ltensors
                        h = self._run_decoder_layer(layer, h, use_grad_ckpt=False)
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

    def save_checkpoint(self, ckpt_dir: Path, metadata: dict[str, Any]) -> None:
        parent = ckpt_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(dir=str(parent), prefix=f".{ckpt_dir.name}.tmp."))
        try:
            tensors: dict[str, torch.Tensor] = {}
            for key, mod in self.lora_modules.items():
                tensors[f"{key}.lora_A.weight"] = mod.lora_A.detach().cpu().contiguous()
                tensors[f"{key}.lora_B.weight"] = mod.lora_B.detach().cpu().contiguous()
            if self.workspace_entry is not None:
                for k, v in self.workspace_entry.state_dict().items():
                    tensors[f"workspace_entry.{k}"] = v.detach().cpu().contiguous()
            if tensors:
                st_save_torch(tensors, str(tmp_dir / "adapter.safetensors"))
            if self.optimizer is not None:
                torch.save(self.optimizer.state_dict(), tmp_dir / "optimizer.pt")
            (tmp_dir / "state.json").write_text(json.dumps(metadata, indent=2))
            if ckpt_dir.exists():
                import shutil

                shutil.rmtree(ckpt_dir)
            os.replace(tmp_dir, ckpt_dir)
        except Exception:
            import shutil

            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def load_checkpoint(self, ckpt_dir: Path) -> dict[str, Any]:
        st_path = ckpt_dir / "adapter.safetensors"
        if st_path.is_file():
            tensors = st_load_torch(str(st_path))
            with torch.no_grad():
                for key, mod in self.lora_modules.items():
                    mod.lora_A.copy_(tensors[f"{key}.lora_A.weight"].to(mod.lora_A.device))
                    mod.lora_B.copy_(tensors[f"{key}.lora_B.weight"].to(mod.lora_B.device))
                    mod.invalidate_eval_cache()
                if self.workspace_entry is not None:
                    entry_sd = {
                        k.removeprefix("workspace_entry."): v
                        for k, v in tensors.items()
                        if k.startswith("workspace_entry.")
                    }
                    if entry_sd:
                        self.workspace_entry.load_state_dict(entry_sd)
        opt_path = ckpt_dir / "optimizer.pt"
        if opt_path.is_file() and self.optimizer is not None:
            self.optimizer.load_state_dict(torch.load(opt_path, map_location=self.device, weights_only=False))
        return json.loads((ckpt_dir / "state.json").read_text())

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
        peft_cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": config.model,
            "r": config.lora_rank,
            "lora_alpha": config.lora_alpha,
            "lora_dropout": config.lora_dropout,
            "target_modules": list(config.target_modules),
            "bias": "none",
            "layers_to_transform": layers_transformed,
        }
        (peft_dir / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2))
        (mlx_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "fine_tune_type": "lora",
                    "num_layers": len(layers_transformed),
                    "lora_parameters": {
                        "rank": config.lora_rank,
                        "alpha": config.lora_alpha,
                        "scale": scale,
                        "dropout": config.lora_dropout,
                        "keys": list(config.target_modules),
                    },
                },
                indent=2,
            )
        )

        # Sushi / vLLM sidecar metadata: explicitly serialize `loop_cd_ref="first"`, `cd_omega=0.0`,
        # `delta_rms_match`, and raw `gs`/`gm` WITHOUT double-`tanh` (`REVIEW` §4.3, §4.6, `A4`, `A7`)!
        sushi_meta: dict[str, Any] = {
            "format": "layerstream-sushi-wide1",
            "base_model": config.model,
            "boundary_layer": self.boundary_layer,
            "rank": config.lora_rank,
            "scale": scale if config.lora_rank > 0 else 0.0,
        }
        if self.workspace_entry is not None and self.loop_core_range is not None:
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
        }

    def active_memory_gb(self) -> float:
        if self.device.type == "cuda":
            return round(torch.cuda.memory_allocated(self.device) / (1024**3), 3)
        import psutil

        return round(psutil.Process().memory_info().rss / (1024**3), 3)
