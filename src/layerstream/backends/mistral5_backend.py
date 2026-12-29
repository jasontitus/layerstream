"""Apple Silicon MLX layer-streaming backend for Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview-Sushi`).

Supports:
- Single-layer frozen-prefix streaming (`0 .. boundary_layer-1`) over 3-stream wide residuals
  (`[1, S, 3, 3072]` flattened to `[S, 9216]` in `PackedBoundaryCache`), keeping peak prefix RAM `< 6 GiB`.
- Cross-boundary DSA KV sidecar persistence when `dsa.sharing` contains `shared` consumers
  (on NemoChonk-Nano all 8 DSA layers `[5, 12, 21, 30, 39, 48, 57, 64]` are `full`, requiring 0 sidecar bytes).
- Resident suffix training (`boundary_layer .. 71`) with `freeze_readout_layers`, `mlx.nn.checkpoint`,
  `FAST8` `output` (`lm_head`) with float32 logits (`unemb_logits_in_fp32=True`), and chunked CE.
- Fixed-Share Span Loss (`config.span_shares = "0.45,0.05,0.50"`) giving exact `45% think / 5% [/THINK] / 50% code`
  gradient mass regardless of reasoning trace length, with automatic mean-CE fallback.
- Checkpointing (`save_checkpoint` / `load_checkpoint`), `warmstart_weights`, `evaluate_nll`,
  `cache_reference_logprobs`, `generate_text`, and `export_adapters` (including `fold_lora_into_sushi_pack`).
"""

from __future__ import annotations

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
from pathlib import Path
from typing import Any, Callable
from zipfile import BadZipFile

import numpy as np

from ..config import (
    MISTRAL5_ATTENTION_LORA_TARGETS,
    MISTRAL5_MLP_LORA_TARGETS,
    ModelSpec,
    RunConfig,
    build_sushi_lora_metadata,
    resolve_model_spec,
)
from ..cpu_accel import BoundaryCachePrefetcher
from ..data import TokenizedExample
from ..loss import compute_fixed_share_token_weights
from ..models.mistral5_ce_fast import fast_head_ce_loss_and_grad, fused_weighted_ce_sum
from ..quant_cache import PackedBoundaryCache
from ..shards import bf16_u16_to_f32, prefix_identity_sha256, read_safetensors_header, tensor_layer_index
from .base import warmstart_metadata, warmstart_mlx_weights
from .mlx_backend import _MLXScoringBackend, _inference_mode, _validate_mlx_gradients, _validate_mlx_optimizer
from .mlx_device import on_mlx_cuda, to_device

DEFAULT_TEKKEN_THINK_START_ID = 34
DEFAULT_TEKKEN_THINK_END_ID = 35

_HF_DEFAULT_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
_HF_TO_MISTRAL5_TARGETS: dict[str, list[str]] = {
    "q_proj": ["wq"],
    "k_proj": ["wk"],
    "v_proj": ["wv"],
    "o_proj": ["wo", "wo_gate", "w_beta", "w_decay"],
    "gate_proj": ["w1", "shared_experts.w1"],
    "up_proj": ["w1", "shared_experts.w1", "routed_expert_up_proj"],
    "down_proj": ["w2", "shared_experts.w2", "routed_expert_down_proj"],
}


def _import_mistral5_codecs() -> Any:
    from ..models.mistral5_codecs import Mistral5PackLoader

    return Mistral5PackLoader


def _import_mistral5_mlx() -> tuple[Any, Any, Any, Any, Any, Any]:
    from ..models.mistral5_mlx import (
        Mistral5Params,
        build_mistral5_layer,
        collect_lora_tensors,
        init_wide_streams,
        readout_wide_streams,
        valid_dsa_cut_layers,
    )

    return (
        Mistral5Params,
        build_mistral5_layer,
        collect_lora_tensors,
        init_wide_streams,
        readout_wide_streams,
        valid_dsa_cut_layers,
    )


def _import_mistral5_fold() -> Any:
    from ..mistral5_fold import fold_lora_into_sushi_pack

    return fold_lora_into_sushi_pack


def _u16_to_mlx_bf16(mx: Any, u16_arr: np.ndarray) -> Any:
    contig = np.ascontiguousarray(u16_arr, dtype=np.uint16)
    if hasattr(mx, "view"):
        return to_device(mx.view(mx.array(contig), mx.bfloat16))
    return to_device(mx.array(bf16_u16_to_f32(contig), dtype=mx.bfloat16))


def _detect_tekken_think_ids(model_dir: Path) -> tuple[int, int]:
    """Read `[THINK]` and `[/THINK]` special token IDs from `tekken.json` in <1 ms (scanning tail)."""
    tekken_path = model_dir / "tekken.json"
    if not tekken_path.is_file():
        return DEFAULT_TEKKEN_THINK_START_ID, DEFAULT_TEKKEN_THINK_END_ID
    try:
        size = tekken_path.stat().st_size
        tail_bytes = min(size, 512 * 1024)
        with tekken_path.open("rb") as f:
            f.seek(max(0, size - tail_bytes))
            tail_txt = f.read(tail_bytes).decode("utf-8", errors="ignore")
        m_start = re.search(
            r'"rank"\s*:\s*(\d+)\s*,\s*"token_str"\s*:\s*"\[THINK\]"', tail_txt
        ) or re.search(r'"token_str"\s*:\s*"\[THINK\]"\s*,\s*"rank"\s*:\s*(\d+)', tail_txt)
        m_end = re.search(
            r'"rank"\s*:\s*(\d+)\s*,\s*"token_str"\s*:\s*"\[/THINK\]"', tail_txt
        ) or re.search(r'"token_str"\s*:\s*"\[/THINK\]"\s*,\s*"rank"\s*:\s*(\d+)', tail_txt)
        start_id = int(m_start.group(1)) if m_start else DEFAULT_TEKKEN_THINK_START_ID
        end_id = int(m_end.group(1)) if m_end else DEFAULT_TEKKEN_THINK_END_ID
        return start_id, end_id
    except OSError:
        return DEFAULT_TEKKEN_THINK_START_ID, DEFAULT_TEKKEN_THINK_END_ID


def normalize_mistral5_lora_targets(target_modules: list[str] | None) -> list[str]:
    """Translate generic HF projection names to Mistral 5 projection names while preserving explicit names."""
    if not target_modules:
        return list(MISTRAL5_ATTENTION_LORA_TARGETS) + list(MISTRAL5_MLP_LORA_TARGETS)
    if set(target_modules).issubset(_HF_DEFAULT_MODULES):
        if set(target_modules) >= {"q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"}:
            return list(MISTRAL5_ATTENTION_LORA_TARGETS) + list(MISTRAL5_MLP_LORA_TARGETS)
        out: list[str] = []
        for item in target_modules:
            for mapped in _HF_TO_MISTRAL5_TARGETS.get(item, [item]):
                if mapped not in out:
                    out.append(mapped)
        return out
    out_custom: list[str] = []
    for item in target_modules:
        for mapped in _HF_TO_MISTRAL5_TARGETS.get(item, [item]):
            if mapped not in out_custom:
                out_custom.append(mapped)
    return out_custom


def find_cross_boundary_dsa_provider(sharing: str | None, boundary_layer: int, num_layers: int) -> int | None:
    """Return prefix `full` DSA sublayer index if any suffix `shared` sublayer `>= boundary_layer` consumes it."""
    if not sharing or boundary_layer <= 0 or boundary_layer >= num_layers:
        return None
    modes = [m.strip() for m in sharing.split(",") if m.strip()]
    if len(modes) < boundary_layer:
        return None
    last_prefix_provider: int | None = None
    for idx in range(min(boundary_layer, len(modes))):
        if modes[idx] == "full":
            last_prefix_provider = idx
    if last_prefix_provider is None:
        return None
    for idx in range(boundary_layer, min(num_layers, len(modes))):
        if modes[idx] == "full":
            return None
        if modes[idx] == "shared":
            return last_prefix_provider
    return None


class _Mistral5StreamerView:
    """Lightweight metadata and shard-index view for Sushi Mistral 5 packs (`params.json` + `consolidated`)."""

    def __init__(self, model_path_or_id: str | Path):
        self.source = str(model_path_or_id)
        p = Path(model_path_or_id).expanduser()
        self.model_dir = p.resolve() if p.exists() else p
        self.config: dict[str, Any] = {}
        self.weight_map: dict[str, str] = {}

        if p.is_dir():
            if (p / "params.json").is_file():
                self.config = json.loads((p / "params.json").read_text())
            elif (p / "config.json").is_file():
                self.config = json.loads((p / "config.json").read_text())

            for idx_name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
                idx_file = p / idx_name
                if idx_file.is_file():
                    self.weight_map = dict(json.loads(idx_file.read_text()).get("weight_map") or {})
                    break
            if not self.weight_map:
                for sf in sorted(p.glob("*.safetensors")):
                    try:
                        hdr, _ = read_safetensors_header(sf)
                        for k in hdr:
                            if k != "__metadata__":
                                self.weight_map[k] = sf.name
                    except Exception:
                        continue

    def identity_sha256(self, boundary_layer: int) -> str:
        return prefix_identity_sha256(self, boundary_layer)

    def legacy_identity_sha256(self, boundary_layer: int) -> str:
        h = hashlib.sha256()
        h.update(json.dumps(self.config, sort_keys=True).encode())
        prefix_map = {
            k: v
            for k, v in sorted(self.weight_map.items())
            if (tensor_layer_index(k) is None and ("tok_embeddings" in k or "embed" in k))
            or (tensor_layer_index(k) is not None and int(tensor_layer_index(k)) < boundary_layer)
        }
        h.update(json.dumps(prefix_map, sort_keys=True).encode())
        if self.model_dir.is_dir():
            for shard_name in sorted(set(prefix_map.values())):
                sp = self.model_dir / shard_name
                if sp.is_file():
                    st = sp.stat()
                    with sp.open("rb") as fh:
                        head_digest = hashlib.sha256(fh.read(65536)).hexdigest()
                    h.update(f":{shard_name}:{st.st_size}:{head_digest}".encode())
        h.update(f":mistral5:boundary={int(boundary_layer)}".encode())
        return h.hexdigest()

    def has_local_prefix_shards(self, boundary_layer: int) -> bool:
        if not self.model_dir.is_dir():
            return False
        if not self.weight_map:
            return True
        needed: set[str] = set()
        for k, shard in self.weight_map.items():
            lidx = tensor_layer_index(k)
            if (lidx is not None and lidx < boundary_layer) or k.startswith("tok_embeddings."):
                needed.add(shard)
        return all((self.model_dir / s).is_file() for s in needed)

    def exclusive_prefix_names(self, boundary_layer: int) -> set[str]:
        prefix_shards: set[str] = set()
        protected_shards: set[str] = set()
        for k, shard in self.weight_map.items():
            lidx = tensor_layer_index(k)
            if lidx is not None and lidx < boundary_layer:
                prefix_shards.add(shard)
            else:
                protected_shards.add(shard)
        return prefix_shards - protected_shards

    def purge_prefix_shards(self, boundary_layer: int) -> dict[str, Any]:
        purged: list[str] = []
        freed = 0
        for shard in sorted(self.exclusive_prefix_names(boundary_layer)):
            sp = self.model_dir / shard
            if sp.is_file():
                freed += sp.stat().st_size
                sp.unlink()
                purged.append(shard)
        return {"purged_shards": purged, "freed_bytes": freed}


class _WideStreamScratchBuffer:
    """RAM-bounded FP32 `[S, 3, D]` scratch store (`<= 512 MiB` RAM, automatic `.npy` disk spill)."""

    def __init__(self, work_dir: Path, max_ram_bytes: int = 512 << 20):
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.max_ram_bytes = max(0, int(max_ram_bytes))
        self._ram: dict[str, np.ndarray] = {}
        self._used_bytes = 0
        self._spilled = False

    def write(self, key: str, arr_f32: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
        if not self._spilled and (self._used_bytes + arr.nbytes <= self.max_ram_bytes):
            prev = self._ram.get(key)
            if prev is not None:
                self._used_bytes -= prev.nbytes
            self._ram[key] = arr
            self._used_bytes += arr.nbytes
            return
        if not self._spilled:
            self._spilled = True
            for k_mem, v_mem in list(self._ram.items()):
                np.save(self.work_dir / f"{k_mem}.npy", v_mem)
            self._ram.clear()
            self._used_bytes = 0
        np.save(self.work_dir / f"{key}.npy", arr)

    def read(self, key: str) -> np.ndarray:
        if not self._spilled and key in self._ram:
            return self._ram[key]
        return np.load(self.work_dir / f"{key}.npy")

    def cleanup(self) -> None:
        self._ram.clear()
        self._used_bytes = 0
        shutil.rmtree(self.work_dir, ignore_errors=True)


class Mistral5StreamingBackend(_MLXScoringBackend):
    """Apple Silicon MLX layer-streaming backend for Mistral 5 / NemoChonk-Nano Sushi packs."""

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
        self.model_path_or_id = model_path_or_id
        self.evict_page_cache = bool(evict_page_cache)
        self.local_cache_dir = local_cache_dir
        self.spec: ModelSpec = resolve_model_spec(model_path_or_id)
        self.streamer = _Mistral5StreamerView(model_path_or_id)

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
        if hasattr(mx, "set_cache_limit"):
            # Per-expert pruned MXFP4 experts have 512 distinct heights `H_e`; cap MLX's buffer
            # recycle bin at 1 GiB so un-reusable irregular buffers never hoard Unified Memory.
            mx.set_cache_limit(1 << 30)

        self.think_start_id, self.think_end_id = _detect_tekken_think_ids(self.streamer.model_dir)
        self.boundary_layer: int = 0
        self.params: Any = None
        self.loader: Any = None
        self.suffix_layers: dict[int, Any] = {}
        self.norm_weight: Any = None
        self.read_logit: Any = None
        self.output_head: Any = None
        self.container: Any = None
        self.lora_optimizer: Any = None
        self.gate_optimizer: Any = None
        self.mixer_optimizer: Any = None
        self._saved_lora_state: dict[int, tuple[str, Any]] = {}
        self._active_config: RunConfig | None = None
        self._geometry: Any = None
        self._sft_kl_store: Any = None

    def bind_sft_kl_store(self, store: Any) -> None:
        self._sft_kl_store = store

    # ------------------------------------------------------------------
    # Sibling Module Construction & Invocation Adapters
    # ------------------------------------------------------------------

    def _ensure_params_and_loader(self) -> tuple[Any, Any]:
        if self.params is not None and self.loader is not None:
            return self.params, self.loader

        Mistral5PackLoader = _import_mistral5_codecs()
        Mistral5Params, _, _, _, _, _ = _import_mistral5_mlx()

        model_dir = self.streamer.model_dir
        params_path = model_dir / "params.json"
        raw_cfg = self.streamer.config

        if self.params is None:
            if hasattr(Mistral5Params, "from_file") and params_path.is_file():
                self.params = Mistral5Params.from_file(params_path)
            elif hasattr(Mistral5Params, "from_path") and params_path.is_file():
                self.params = Mistral5Params.from_path(params_path)
            elif hasattr(Mistral5Params, "from_dir") and model_dir.is_dir():
                self.params = Mistral5Params.from_dir(model_dir)
            elif hasattr(Mistral5Params, "load") and model_dir.is_dir():
                self.params = Mistral5Params.load(model_dir)
            elif hasattr(Mistral5Params, "from_dict"):
                self.params = Mistral5Params.from_dict(raw_cfg)
            elif hasattr(Mistral5Params, "from_json"):
                try:
                    self.params = Mistral5Params.from_json(params_path if params_path.is_file() else raw_cfg)
                except TypeError:
                    self.params = Mistral5Params.from_json(json.dumps(raw_cfg))
            else:
                try:
                    self.params = Mistral5Params(model_dir if params_path.is_file() else raw_cfg)
                except TypeError:
                    sig = inspect.signature(Mistral5Params)
                    filtered = {k: v for k, v in raw_cfg.items() if k in sig.parameters}
                    self.params = Mistral5Params(**filtered)

        if self.loader is None:
            kwargs: dict[str, Any] = {}
            try:
                sig = inspect.signature(Mistral5PackLoader)
                if "evict_page_cache" in sig.parameters:
                    kwargs["evict_page_cache"] = self.evict_page_cache
                if "params" in sig.parameters:
                    kwargs["params"] = self.params
            except (TypeError, ValueError):
                pass
            self.loader = Mistral5PackLoader(model_dir, **kwargs)
            if not self.streamer.weight_map and hasattr(self.loader, "weight_map"):
                self.streamer.weight_map = dict(getattr(self.loader, "weight_map") or {})

        return self.params, self.loader

    def _call_init_wide_streams(self, emb: Any) -> Any:
        _, _, _, init_wide_streams, _, _ = _import_mistral5_mlx()
        mx = self.mx
        kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(init_wide_streams)
            for pname, p in sig.parameters.items():
                if pname in ("num_streams", "num_residuals", "hc_streams"):
                    kwargs[pname] = int(self.spec.hc_streams)
                elif pname in ("params", "cfg", "config") and p.default is inspect.Parameter.empty:
                    kwargs[pname] = self.params
        except (TypeError, ValueError):
            pass
        streams = init_wide_streams(emb, **kwargs)
        if streams.ndim == 2:
            # [S, 3*D] -> [1, S, 3, D]
            streams = streams.reshape(1, streams.shape[0], self.spec.hc_streams, self.spec.hidden_size)
        elif streams.ndim == 3:
            if streams.shape[-1] == self.spec.hidden_size * self.spec.hc_streams:
                streams = streams.reshape(
                    streams.shape[0], streams.shape[1], self.spec.hc_streams, self.spec.hidden_size
                )
            else:
                streams = mx.expand_dims(streams, axis=0)
        return streams

    def _call_readout_wide_streams(self, streams: Any) -> Any:
        _, _, _, _, readout_wide_streams, _ = _import_mistral5_mlx()
        eps = float(
            getattr(self.params, "norm_eps", None)
            or self.streamer.config.get("norm_eps", 1e-5)
            or 1e-5
        )
        try:
            sig = inspect.signature(readout_wide_streams)
            params_list = list(sig.parameters.values())
            bound_args: list[Any] = []
            bound_kwargs: dict[str, Any] = {}
            for idx, p in enumerate(params_list):
                pname = p.name
                if idx == 0:
                    bound_args.append(streams)
                elif pname in ("read_logit", "read_logits", "logits"):
                    if p.kind == inspect.Parameter.KEYWORD_ONLY:
                        bound_kwargs[pname] = self.read_logit
                    else:
                        bound_args.append(self.read_logit)
                elif pname in ("norm_weight", "norm", "weight"):
                    if p.kind == inspect.Parameter.KEYWORD_ONLY:
                        bound_kwargs[pname] = self.norm_weight
                    else:
                        bound_args.append(self.norm_weight)
                elif pname in ("eps", "norm_eps"):
                    if p.kind == inspect.Parameter.KEYWORD_ONLY:
                        bound_kwargs[pname] = eps
                    else:
                        bound_args.append(eps)
                elif pname in ("params", "cfg", "config"):
                    if p.kind == inspect.Parameter.KEYWORD_ONLY:
                        bound_kwargs[pname] = self.params
                    else:
                        bound_args.append(self.params)
            return readout_wide_streams(*bound_args, **bound_kwargs)
        except (TypeError, ValueError):
            return readout_wide_streams(streams, self.read_logit, self.norm_weight, eps)

    def _build_single_layer(
        self,
        layer_idx: int,
        *,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        lora_targets: list[str] | None = None,
        seed: int = 42,
    ) -> Any:
        _, build_mistral5_layer, _, _, _, _ = _import_mistral5_mlx()
        params, loader = self._ensure_params_and_loader()
        targets = normalize_mistral5_lora_targets(lora_targets) if lora_rank > 0 else []

        try:
            sig = inspect.signature(build_mistral5_layer)
            p_list = list(sig.parameters.values())
            args: list[Any] = []
            kwargs: dict[str, Any] = {}
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in p_list)

            value_by_name: dict[str, Any] = {
                "layer_idx": int(layer_idx),
                "idx": int(layer_idx),
                "sublayer_idx": int(layer_idx),
                "block_idx": int(layer_idx),
                "params": params,
                "cfg": params,
                "config": params,
                "loader": loader,
                "pack": loader,
                "pack_loader": loader,
                "weights": loader,
                "lora_rank": int(lora_rank),
                "rank": int(lora_rank),
                "lora_alpha": float(lora_alpha),
                "alpha": float(lora_alpha),
                "lora_targets": targets,
                "target_modules": targets,
                "targets": targets,
                "lora_dropout": float(lora_dropout),
                "dropout": float(lora_dropout),
                "seed": int(seed) + int(layer_idx) * 131,
            }

            for p in p_list:
                if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    continue
                if p.name in value_by_name:
                    val = value_by_name[p.name]
                    if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                        args.append(val)
                    else:
                        kwargs[p.name] = val
                elif p.default is inspect.Parameter.empty:
                    raise TypeError(f"Unmapped required parameter {p.name!r} in build_mistral5_layer")

            if accepts_var_kw and "lora_rank" not in kwargs and "rank" not in kwargs:
                kwargs["lora_rank"] = int(lora_rank)
                kwargs["lora_alpha"] = float(lora_alpha)
                kwargs["lora_targets"] = targets
            return build_mistral5_layer(*args, **kwargs)
        except (TypeError, ValueError):
            return build_mistral5_layer(
                params,
                loader,
                int(layer_idx),
                lora_rank=int(lora_rank),
                lora_alpha=float(lora_alpha),
                lora_targets=targets,
            )

    def _embed_tokens(self, tok_emb: Any, ids_mx: Any) -> Any:
        import mlx.nn as nn

        mx = self.mx
        if isinstance(tok_emb, mx.array):
            return mx.take(tok_emb, ids_mx, axis=0)
        if isinstance(tok_emb, nn.Embedding):
            return tok_emb(ids_mx)
        if isinstance(tok_emb, nn.Linear):
            return mx.take(tok_emb.weight, ids_mx, axis=0)
        if hasattr(tok_emb, "embed") and callable(tok_emb.embed):
            return tok_emb.embed(ids_mx)
        if hasattr(tok_emb, "weight") and isinstance(tok_emb.weight, mx.array) and not callable(tok_emb):
            return mx.take(tok_emb.weight, ids_mx, axis=0)
        if callable(tok_emb):
            try:
                out = tok_emb(ids_mx)
                if isinstance(out, mx.array) and out.shape[-1] == self.spec.hidden_size:
                    return out
            except Exception:
                pass
        if hasattr(tok_emb, "weight") and isinstance(tok_emb.weight, mx.array):
            return mx.take(tok_emb.weight, ids_mx, axis=0)
        raise TypeError(f"Unsupported tok_embeddings representation: {type(tok_emb)!r}")

    def _load_readout_and_head(self) -> tuple[Any, Any, Any]:
        """Load `norm.weight`, `wide_residual_readout.read_logit`, and `FAST8` `output` (`lm_head`)."""
        import mlx.nn as nn

        mx = self.mx
        _, loader = self._ensure_params_and_loader()

        def _fetch_tensor(key: str, default_fn: Callable[[], Any], *, as_f32: bool = False) -> Any:
            load_bf16 = getattr(loader, "load_bf16", None)
            if callable(load_bf16):
                try:
                    val = load_bf16(key, as_f32=as_f32)
                    if val is not None:
                        return val
                except TypeError:
                    try:
                        val = load_bf16(key)
                        if val is not None:
                            return val.astype(mx.float32) if as_f32 else val
                    except KeyError:
                        pass
                except KeyError:
                    pass
            for mname in ("load_tensor", "get_tensor", "load_f32", "load_array", "tensor"):
                fn = getattr(loader, mname, None)
                if callable(fn):
                    try:
                        val = fn(key)
                        if val is not None:
                            return val.astype(mx.float32) if as_f32 else val
                    except KeyError:
                        continue
            if hasattr(loader, "__getitem__"):
                try:
                    val = loader[key]
                    return val.astype(mx.float32) if as_f32 else val
                except Exception:
                    pass
            return default_fn()

        norm_w = _fetch_tensor(
            "norm.weight",
            lambda: mx.ones((self.spec.hidden_size,), dtype=mx.bfloat16),
            as_f32=False,
        )
        read_l = _fetch_tensor(
            "wide_residual_readout.read_logit",
            lambda: mx.zeros((self.spec.hc_streams,), dtype=mx.float32),
            as_f32=True,
        ).astype(mx.float32)

        head_obj: Any = None
        for mname in (
            "load_fast8_linear",
            "load_linear_fast8",
            "load_output_head",
            "load_linear",
            "load_linear_bf16",
        ):
            fn = getattr(loader, mname, None)
            if callable(fn):
                try:
                    head_obj = fn() if mname == "load_output_head" else fn("output")
                    if head_obj is not None:
                        break
                except (KeyError, TypeError):
                    continue

        if head_obj is None:
            w_out = _fetch_tensor(
                "output.weight",
                lambda: mx.zeros((self.spec.vocab_size, self.spec.hidden_size), dtype=mx.bfloat16),
            )
            head_obj = w_out

        if isinstance(head_obj, nn.Module):
            head_obj.freeze()
            return norm_w, read_l, head_obj

        if isinstance(head_obj, tuple) and len(head_obj) == 2:
            w_q, sc_q = head_obj

            class _Fast8HeadModule(nn.Module):
                def __init__(self, weight_i8: Any, scales_f16: Any):
                    super().__init__()
                    self.weight = weight_i8
                    self.scales = scales_f16
                    self.freeze()

                def __call__(self, x: Any) -> Any:
                    # FAST8 layout: weight [V, D] int8, scales [D // 128, V] float16
                    orig_shape = x.shape[:-1]
                    d = int(x.shape[-1])
                    x2 = x.reshape(-1, d).astype(mx.float32)
                    n_blocks = int(self.scales.shape[0])
                    block_sz = d // max(1, n_blocks)
                    xb = x2.reshape(-1, n_blocks, block_sz)
                    wb = self.weight.reshape(self.weight.shape[0], n_blocks, block_sz).astype(mx.float32)
                    # Sum over block_sz per block -> [M, n_blocks, V] * [n_blocks, V] -> [M, V]
                    acc = mx.zeros((x2.shape[0], self.weight.shape[0]), dtype=mx.float32)
                    sc_f32 = self.scales.astype(mx.float32)
                    for b_i in range(n_blocks):
                        part = xb[:, b_i, :] @ mx.transpose(wb[:, b_i, :])
                        acc = acc + part * sc_f32[b_i : b_i + 1, :]
                    return acc.reshape(*orig_shape, self.weight.shape[0])

            return norm_w, read_l, _Fast8HeadModule(w_q, sc_q)

        if isinstance(head_obj, mx.array):

            class _ArrayHeadModule(nn.Module):
                _is_pure_linear_head = True

                def __init__(self, weight: Any):
                    super().__init__()
                    self.weight = weight
                    self.freeze()

                def __call__(self, x: Any) -> Any:
                    w = self.weight
                    x_cast = x if x.dtype == w.dtype else x.astype(w.dtype)
                    return (x_cast @ mx.transpose(w)).astype(mx.float32)

            return norm_w, read_l, _ArrayHeadModule(head_obj)

        if callable(head_obj):

            class _CallableHeadModule(nn.Module):
                def __init__(self, fn_head: Callable[[Any], Any]):
                    super().__init__()
                    self._fn = fn_head
                    self.freeze()

                def __call__(self, x: Any) -> Any:
                    return self._fn(x)

            return norm_w, read_l, _CallableHeadModule(head_obj)

        raise TypeError(f"Unsupported output head representation: {type(head_obj)!r}")

    def _forward_single_layer(
        self,
        layer: Any,
        streams: Any,
        *,
        dsa_state: dict[str, Any] | None = None,
        want_shared_dsa: bool = False,
    ) -> tuple[Any, Any]:
        """Run one `Mistral5Layer`, optionally exchanging `shared_dsa = (picks, k, v)` state."""
        call_target = layer.__call__ if hasattr(layer, "__call__") else layer
        kwargs: dict[str, Any] = {}
        if dsa_state is not None or want_shared_dsa:
            try:
                sig = inspect.signature(call_target)
                if "shared_dsa" in sig.parameters and dsa_state is not None and "kv" in dsa_state:
                    kwargs["shared_dsa"] = dsa_state["kv"]
                else:
                    for kname in ("dsa_state", "shared_dsa_kv", "dsa_kv", "shared_kv"):
                        if kname in sig.parameters and dsa_state is not None:
                            kwargs[kname] = dsa_state.get("kv") if kname != "dsa_state" else dsa_state
                            break
                if "return_shared_dsa" in sig.parameters and (want_shared_dsa or dsa_state is not None):
                    kwargs["return_shared_dsa"] = True
            except (TypeError, ValueError):
                pass
        res = layer(streams, **kwargs) if kwargs else layer(streams)
        if isinstance(res, tuple) and len(res) == 2:
            return res[0], res[1]
        captured = getattr(layer, "last_dsa_kv", None)
        if captured is None and dsa_state is not None:
            captured = dsa_state.get("kv")
        return res, captured

    def _prefix_dsa_provider(self, boundary_layer: int) -> int | None:
        dsa = self.streamer.config.get("dsa") or {}
        return find_cross_boundary_dsa_provider(dsa.get("sharing"), boundary_layer, self.spec.num_layers)

    @staticmethod
    def _read_dsa_kv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read the entire producer tuple, including the archive's CRC checks."""
        try:
            archive = np.load(path, allow_pickle=False)
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise ValueError("Expected an NPZ archive")
            with archive:
                return archive["kv_0"], archive["kv_1"], archive["kv_2"]
        except FileNotFoundError as exc:
            raise ValueError(f"Missing DSA sidecar: {path}") from exc
        except (BadZipFile, EOFError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid DSA sidecar: {path}") from exc

    def validate_prefix_cache(
        self, examples: list[TokenizedExample], cache: PackedBoundaryCache, boundary_layer: int
    ) -> None:
        """Validate required auxiliaries without constructing a pack loader or opening scratch."""
        if self._prefix_dsa_provider(boundary_layer) is None:
            return
        params_cls, *_ = _import_mistral5_mlx()
        params = self.params or params_cls.from_dict(self.streamer.config)
        seen: set[str] = set()
        for ex in examples:
            if ex.cache_key in seen:
                continue
            seen.add(ex.cache_key)
            path = cache.dir / "dsa_kv_sidecar" / f"{ex.cache_key}.npz"
            picks, k, v = self._read_dsa_kv(path)
            topk = params.dsa.topk
            picks_shape = (0,) if ex.seq_len <= topk else (1, ex.seq_len, topk)
            kv_shape = (1, ex.seq_len, params.n_kv_heads, params.head_dim)
            if (picks.shape != picks_shape or picks.dtype != np.int32
                    or k.shape != kv_shape or v.shape != kv_shape
                    or k.dtype != np.float32 or v.dtype != np.float32):
                raise ValueError(f"Invalid DSA sidecar for {ex.example_id}: {path}")
            del picks, k, v

    def _save_dsa_sidecar(self, path: Path, kv: Any) -> None:
        mx = self.mx
        picks, k, v = kv
        mx.eval(picks, k, v)
        np.savez(path, kv_0=np.asarray(picks), kv_1=np.asarray(k.astype(mx.float32)),
                 kv_2=np.asarray(v.astype(mx.float32)))

    def _dsa_state(self, path: Path) -> dict[str, Any]:
        mx = self.mx
        picks, k, v = self._read_dsa_kv(path)
        return {"kv": (to_device(mx.array(picks)), to_device(mx.array(k, dtype=mx.bfloat16)),
                       to_device(mx.array(v, dtype=mx.bfloat16)))}

    def _load_dsa_sidecar(self, cache: PackedBoundaryCache, ckey: str) -> dict[str, Any] | None:
        if self._cross_boundary_provider is None:
            return None
        return self._dsa_state(cache.dir / "dsa_kv_sidecar" / f"{ckey}.npz")

    # ------------------------------------------------------------------
    # Phase 1: Single-Layer Frozen-Prefix Pre-Caching (< 6 GiB Peak RAM)
    # ------------------------------------------------------------------

    def precache_prefix(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        boundary_layer: int,
        *,
        purge_during_stream: bool = False,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        mx = self.mx
        boundary_k = int(boundary_layer)
        if not 0 <= boundary_k < self.spec.num_layers:
            raise ValueError(
                f"boundary_layer={boundary_k} out of range for Mistral 5 ({self.spec.num_layers} layers)"
            )

        provider_idx = self._prefix_dsa_provider(boundary_k)
        sidecar_dir = cache.dir / "dsa_kv_sidecar" if provider_idx is not None else None
        if cache.require_cache:
            for key in dict.fromkeys(ex.cache_key for ex in examples):
                cache.verify_entry(key)
            self.validate_prefix_cache(examples, cache, boundary_k)
            return {
                "cached_hits": len(examples),
                "newly_computed": 0,
                "boundary_layer": boundary_k,
                "peak_memory_gb": self.peak_memory_gb(),
            }
        unique_uncached: list[TokenizedExample] = []
        seen_keys: set[str] = set()
        cached_hits = 0
        for ex in examples:
            sidecar_ok = sidecar_dir is None or (sidecar_dir / f"{ex.cache_key}.npz").is_file()
            if cache.has(ex.cache_key) and sidecar_ok:
                cached_hits += 1
                continue
            if ex.cache_key not in seen_keys:
                seen_keys.add(ex.cache_key)
                unique_uncached.append(ex)

        if not unique_uncached:
            return {
                "cached_hits": cached_hits,
                "newly_computed": 0,
                "boundary_layer": boundary_k,
                "peak_memory_gb": self.peak_memory_gb(),
            }

        params, loader = self._ensure_params_and_loader()
        # A shared consumer always refers to the most recent full producer.
        # Groups cannot overlap, so one scratch tuple per row suffices.
        consumers = {
            s.layer_idx: s.dsa_producer_sublayer for s in getattr(params, "sublayers", ())
            if s.dsa_sharing_mode == "shared"
        }
        last_consumer = {p: c for c, p in consumers.items()}
        scratch_dir = Path(tempfile.mkdtemp(dir=str(cache.dir), prefix=".m5_pingpong_"))
        scratch = _WideStreamScratchBuffer(scratch_dir, max_ram_bytes=512 << 20)
        peak_gb = 0.0

        try:
            # Step 1: Embed all uncached examples once and initialize [1, S, 3, 3072] wide streams.
            tok_emb = loader.load_linear_bf16("tok_embeddings")
            for ex in unique_uncached:
                ids_mx = mx.array([ex.input_ids], dtype=mx.int32)
                emb = self._embed_tokens(tok_emb, ids_mx)
                streams = self._call_init_wide_streams(emb).astype(mx.float32)
                mx.eval(streams)
                arr_s = np.array(streams[0], dtype=np.float32)  # [S, 3, 3072]
                scratch.write(ex.cache_key, arr_s)
            del tok_emb
            gc.collect()
            mx.clear_cache()
            peak_gb = max(peak_gb, self.active_memory_gb())

            # Step 2: Stream prefix layers 0 .. boundary_k - 1 strictly ONE layer at a time!
            for layer_idx in range(boundary_k):
                layer = self._build_single_layer(layer_idx, lora_rank=0)
                capture = layer_idx in last_consumer
                source = consumers.get(layer_idx)
                if getattr(layer, "is_noop", False) and not capture and source is None:
                    del layer
                    if on_progress is not None:
                        on_progress(
                            {
                                "layer": layer_idx + 1,
                                "total_prefix_layers": boundary_k,
                                "examples": len(unique_uncached),
                                "skipped_noop": True,
                                "active_memory_gb": self.active_memory_gb(),
                            }
                        )
                    continue

                for ex_i, ex in enumerate(unique_uncached, 1):
                    cur_np = scratch.read(ex.cache_key)
                    streams_in = to_device(mx.array(cur_np[None, :, :, :], dtype=mx.float32))
                    dsa_path = scratch_dir / f"{ex.cache_key}.npz" if capture or source is not None else None
                    streams_out, captured_kv = self._forward_single_layer(
                        layer,
                        streams_in,
                        dsa_state=self._dsa_state(dsa_path) if source is not None else None,
                        want_shared_dsa=capture,
                    )
                    streams_f32 = streams_out.astype(mx.float32)
                    mx.eval(streams_f32)
                    if capture:
                        if captured_kv is None:
                            raise ValueError(f"Layer {layer_idx} did not emit required shared DSA KV.")
                        self._save_dsa_sidecar(dsa_path, captured_kv)
                    elif source is not None and last_consumer[source] == layer_idx:
                        dsa_path.unlink()
                    scratch.write(ex.cache_key, np.array(streams_f32[0], dtype=np.float32))
                    del streams_in, streams_out, streams_f32, captured_kv
                    if ex_i % 16 == 0:
                        mx.clear_cache()

                peak_gb = max(peak_gb, self.active_memory_gb())
                del layer
                gc.collect()
                mx.clear_cache()

                if on_progress is not None:
                    on_progress(
                        {
                            "layer": layer_idx + 1,
                            "total_prefix_layers": boundary_k,
                            "examples": len(unique_uncached),
                            "active_memory_gb": self.active_memory_gb(),
                        }
                    )

            # Step 3: Publish only tuples still live across the cut, then pack activations.
            if sidecar_dir is not None:
                sidecar_dir.mkdir(exist_ok=True)
            for ex in unique_uncached:
                if sidecar_dir is not None:
                    name = f"{ex.cache_key}.npz"
                    (scratch_dir / name).replace(sidecar_dir / name)
                final_streams = scratch.read(ex.cache_key)  # [S, 3, 3072]
                flat_state = final_streams.reshape(final_streams.shape[0], -1)  # [S, 9216]
                cache.put(ex.cache_key, flat_state, flush=False)
            cache.flush_index()
        finally:
            scratch.cleanup()
            gc.collect()
            mx.clear_cache()

        purged_shards: list[str] = []
        if purge_during_stream:
            p_res = self.streamer.purge_prefix_shards(boundary_k)
            purged_shards = list(p_res.get("purged_shards", []))

        self._check_memory_limit("precache_prefix")
        return {
            "cached_hits": cached_hits,
            "newly_computed": len(unique_uncached),
            "boundary_layer": boundary_k,
            "purged_shards": purged_shards,
            "peak_memory_gb": round(max(peak_gb, self.peak_memory_gb()), 3),
        }

    # ------------------------------------------------------------------
    # Phase 2: Resident Suffix Materialization (`boundary_layer .. 71`)
    # ------------------------------------------------------------------

    def setup_suffix(
        self,
        boundary_layer: int,
        config: RunConfig,
    ) -> dict[str, Any]:
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten

        mx = self.mx
        boundary_k = int(boundary_layer)
        n_layers = int(self.spec.num_layers)
        if not 0 <= boundary_k < n_layers:
            raise ValueError(f"boundary_layer={boundary_k} must be in [0, {n_layers - 1}]")

        self._cross_boundary_provider = self._prefix_dsa_provider(boundary_k)
        self.boundary_layer = boundary_k
        self._active_config = config
        self.suffix_layers.clear()
        self._saved_lora_state.clear()

        freeze_tail = max(0, int(config.freeze_readout_layers))
        params, _ = self._ensure_params_and_loader()
        sublayers_meta = getattr(params, "sublayers", None)
        if sublayers_meta and len(sublayers_meta) == n_layers and freeze_tail > 0:
            active_suffix = [
                i for i in range(boundary_k, n_layers) if not getattr(sublayers_meta[i], "is_absorbed_moe", False)
            ]
            if freeze_tail >= len(active_suffix):
                readout_cutoff = boundary_k
            else:
                readout_cutoff = active_suffix[len(active_suffix) - freeze_tail]
        else:
            readout_cutoff = max(boundary_k, n_layers - freeze_tail)
        explicit_lora = set(config.lora_layers) if config.lora_layers is not None else None
        resolved_targets = normalize_mistral5_lora_targets(config.target_modules)

        blocks_list: list[Any] = []
        for layer_idx in range(boundary_k, n_layers):
            if config.train_full_suffix:
                eff_rank = 0
            elif layer_idx >= readout_cutoff:
                eff_rank = 0
            elif explicit_lora is not None and layer_idx not in explicit_lora:
                eff_rank = 0
            else:
                eff_rank = int(config.lora_rank)

            blk = self._build_single_layer(
                layer_idx,
                lora_rank=eff_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                lora_targets=resolved_targets,
                seed=config.seed,
            )
            if config.train_full_suffix and isinstance(blk, nn.Module) and layer_idx < readout_cutoff:
                blk.unfreeze()
            self.suffix_layers[layer_idx] = blk
            blocks_list.append(blk)

        self.norm_weight, self.read_logit, self.output_head = self._load_readout_and_head()

        class _Mistral5BlocksGroup(nn.Module):
            def __init__(self, blocks: list[Any]):
                super().__init__()
                self.blocks = blocks

        class _Mistral5SuffixContainer(nn.Module):
            def __init__(self, blocks: list[Any], head_mod: Any):
                super().__init__()
                self.blocks_group = _Mistral5BlocksGroup(blocks)
                self.head = head_mod

            @property
            def blocks(self) -> list[Any]:
                return self.blocks_group.blocks

        self.container = _Mistral5SuffixContainer(blocks_list, self.output_head)
        self.container.head.freeze()
        mx.eval(self.container.parameters())
        gc.collect()
        mx.clear_cache()

        self.lora_optimizer = optim.AdamW(
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.gate_optimizer = None
        self.mixer_optimizer = None
        self.reset_geometry_state(config)

        self._check_memory_limit("setup_suffix")
        n_trainable = sum(int(v.size) for _, v in tree_flatten(self.container.trainable_parameters()))
        lora_dict = self._collect_canonical_lora_tensors()
        if config.objective == "dpo" and not n_trainable:
            raise ValueError("No trainable Mistral 5 suffix parameters matched the requested DPO configuration")
        return {
            "backend": "mlx",
            "model_type": "mistral5",
            "device": str(mx.default_device()),
            "boundary_layer": boundary_k,
            "suffix_layers": n_layers - boundary_k,
            "frozen_readout_layers": n_layers - readout_cutoff,
            "trainable_params": n_trainable,
            "lora_tensors": len(lora_dict),
            "target_modules": resolved_targets,
            "active_memory_gb": self.active_memory_gb(),
            "peak_memory_gb": self.peak_memory_gb(),
        }

    # ------------------------------------------------------------------
    # Adapter Toggle & Canonical LoRA Collection
    # ------------------------------------------------------------------

    def _iter_lora_submodules(self) -> list[tuple[int, str, Any]]:
        found: list[tuple[int, str, Any]] = []
        for lidx, blk in sorted(self.suffix_layers.items()):
            if hasattr(blk, "named_modules"):
                for subpath, mod in blk.named_modules():
                    if hasattr(mod, "lora_a") and hasattr(mod, "lora_b"):
                        found.append((lidx, subpath, mod))
            elif hasattr(blk, "lora_a") and hasattr(blk, "lora_b"):
                found.append((lidx, "", blk))
        return found

    def _set_adapters_enabled(self, enabled: bool) -> None:
        mx = self.mx
        for _, _, mod in self._iter_lora_submodules():
            mid = id(mod)
            if hasattr(mod, "adapter_enabled"):
                mod.adapter_enabled = bool(enabled)
            if not enabled:
                if mid not in self._saved_lora_state:
                    if hasattr(mod, "scale"):
                        self._saved_lora_state[mid] = ("scale", mod.scale)
                        mod.scale = 0.0
                    elif hasattr(mod, "lora_scale"):
                        self._saved_lora_state[mid] = ("lora_scale", mod.lora_scale)
                        mod.lora_scale = 0.0
                    else:
                        self._saved_lora_state[mid] = ("lora_b", mod.lora_b)
                        mod.lora_b = mx.zeros_like(mod.lora_b)
            else:
                saved = self._saved_lora_state.pop(mid, None)
                if saved is not None:
                    attr_name, orig_val = saved
                    setattr(mod, attr_name, orig_val)

    def _collect_canonical_lora_tensors(self) -> dict[str, Any]:
        _, _, collect_lora_tensors, _, _, _ = _import_mistral5_mlx()
        collected: dict[str, Any] = {}
        if callable(collect_lora_tensors):
            try:
                sig = inspect.signature(collect_lora_tensors)
                pnames = list(sig.parameters.keys())
                if len(pnames) >= 2 and pnames[1] in ("layer_idx", "idx", "sublayer_idx", "block_idx"):
                    for lidx, blk in sorted(self.suffix_layers.items()):
                        part = collect_lora_tensors(blk, lidx)
                        if isinstance(part, dict):
                            collected.update(part)
                elif "boundary_layer" in sig.parameters:
                    ordered = [self.suffix_layers[i] for i in sorted(self.suffix_layers)]
                    res = collect_lora_tensors(ordered, boundary_layer=self.boundary_layer)
                    if isinstance(res, dict):
                        collected.update(res)
                else:
                    try:
                        res = collect_lora_tensors(self.suffix_layers)
                    except (TypeError, AttributeError):
                        res = collect_lora_tensors(self.container)
                    if isinstance(res, dict):
                        collected.update(res)
            except Exception:
                collected = {}

        if not collected:
            for lidx, subpath, mod in self._iter_lora_submodules():
                leaf = f".{subpath}" if subpath else ""
                prefix = f"model.layers.{lidx}{leaf}"
                collected[f"{prefix}.lora_a"] = mod.lora_a
                collected[f"{prefix}.lora_b"] = mod.lora_b
            return collected

        normalized: dict[str, Any] = {}
        for k, v in collected.items():
            if k.startswith("layers."):
                normalized[f"model.{k}"] = v
            elif k.startswith("blocks."):
                normalized[f"model.layers.{k[len('blocks.'):]}"] = v
            else:
                normalized[k] = v
        return normalized

    # ------------------------------------------------------------------
    # Forward Suffix + Chunked Float32 Cross-Entropy / Fixed-Share Span Loss
    # ------------------------------------------------------------------

    def _load_cached_wide_streams(
        self,
        cache: PackedBoundaryCache,
        ckey: str,
        prefetcher: BoundaryCachePrefetcher | None = None,
    ) -> Any:
        """Unpack cached `[S, 9216]` BF16 state and reshape into `[1, S, 3, 3072]`."""
        u16 = prefetcher.next_u16(ckey) if prefetcher is not None else cache.get_bf16_u16(ckey)  # [S, 9216]
        flat_bf16 = _u16_to_mlx_bf16(self.mx, u16)
        seq_len = int(flat_bf16.shape[0])
        return flat_bf16.reshape(1, seq_len, self.spec.hc_streams, self.spec.hidden_size)

    def _get_cached_mx(
        self,
        cache: PackedBoundaryCache,
        ckey: str,
        prefetcher: BoundaryCachePrefetcher | None = None,
    ) -> Any:
        """Load cached wide streams and the optional prefix DSA provider."""
        return self._load_cached_wide_streams(cache, ckey, prefetcher), self._load_dsa_sidecar(cache, ckey)

    def _dpo_readout_vjp(self, weighted_loss: Any) -> Any:
        mx = self.mx
        return mx.value_and_grad(lambda h: weighted_loss(self._call_readout_wide_streams(h).astype(mx.float32)))

    def _loss_and_grad_blockwise(
        self,
        cached_input: Any,
        head_loss_and_norm_grad_fn: Any,
    ) -> tuple[Any, dict[str, Any]]:
        """Eager layer-by-layer forward/backward for Mistral 5 DPO (matches `_eager_layerwise_sft_step`)."""
        import mlx.nn as nn
        from mlx.utils import tree_flatten, tree_unflatten

        mx = self.mx
        if isinstance(cached_input, tuple) and len(cached_input) == 2:
            streams_in, dsa_side = cached_input
        else:
            streams_in, dsa_side = cached_input, None

        blocks = list(self.container.blocks)
        saved_inputs: list[Any] = [None] * len(blocks)
        saved_dsa: list[Any] = [None] * len(blocks)
        cur_dsa: dict[str, Any] | None = dict(dsa_side) if dsa_side is not None else None
        h = mx.stop_gradient(streams_in)
        mx.eval(h)
        for b_i, blk in enumerate(blocks):
            saved_inputs[b_i] = h
            saved_dsa[b_i] = cur_dsa.get("kv") if cur_dsa is not None else None
            if getattr(blk, "is_noop", False):
                continue
            if cur_dsa is not None:
                h_next, captured = self._forward_single_layer(blk, h, dsa_state=cur_dsa)
                if captured is not None:
                    cur_dsa["kv"] = captured
            else:
                h_next, _ = self._forward_single_layer(blk, h, dsa_state=None)
            h = mx.stop_gradient(h_next)
            mx.eval(h)
            mx.synchronize()

        h_final = h
        loss_mx, cotangent = head_loss_and_norm_grad_fn(h_final)
        mx.eval(loss_mx, cotangent)
        mx.synchronize()
        del h_final
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        blk_grads_list: list[Any] = [{} for _ in range(len(blocks))]
        for b_i in range(len(blocks) - 1, -1, -1):
            blk = blocks[b_i]
            h_in = saved_inputs[b_i]
            saved_inputs[b_i] = None
            if getattr(blk, "is_noop", False):
                continue
            dsa_kv_in = saved_dsa[b_i]

            if hasattr(blk, "eager_backward_from_input"):
                cot_prev, g_blk = blk.eager_backward_from_input(
                    h_in, cotangent, shared_dsa=dsa_kv_in
                )
                blk_grads_list[b_i] = g_blk
                cotangent = cot_prev
                del h_in
                mx.synchronize()
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                continue

            def _run_blk(st_arg: Any, _blk: Any = blk, _kv: Any = dsa_kv_in) -> Any:
                if _kv is not None:
                    out_st, _ = self._forward_single_layer(_blk, st_arg, dsa_state={"kv": _kv})
                else:
                    out_st, _ = self._forward_single_layer(_blk, st_arg, dsa_state=None)
                return out_st

            tr_params = blk.trainable_parameters() if isinstance(blk, nn.Module) else {}
            flat_tr = tree_flatten(tr_params) if tr_params else []
            if flat_tr:
                p_keys = [k for k, _ in flat_tr]
                p_vals = [v for _, v in flat_tr]

                def _blk_with_flat(
                    *primals_in: Any,
                    _blk: Any = blk,
                    _keys: list[str] = p_keys,
                ) -> Any:
                    st_arg = primals_in[0]
                    p_tree = tree_unflatten(list(zip(_keys, primals_in[1:])))
                    _blk.update(p_tree)
                    return _run_blk(st_arg).astype(mx.float32)

                _, all_grads = mx.vjp(
                    _blk_with_flat,
                    [h_in, *p_vals],
                    [cotangent.astype(mx.float32)],
                )
                cot_prev = all_grads[0]
                g_vals = list(all_grads[1:])
                mx.eval(cot_prev, *g_vals)
                blk_grads_list[b_i] = tree_unflatten(list(zip(p_keys, g_vals)))
            else:
                _, (cot_prev,) = mx.vjp(
                    lambda st_arg: _run_blk(st_arg).astype(mx.float32),
                    [h_in],
                    [cotangent.astype(mx.float32)],
                )
                mx.eval(cot_prev)
            cotangent = cot_prev
            del h_in
            mx.synchronize()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()

        return loss_mx, {"blocks_group": {"blocks": blk_grads_list}}

    def _forward_container(self, cached_input: Any, *, use_ckpt: bool = False, loop_passes: int = 1) -> Any:
        """Run suffix + final RMSNorm readout `[1, S, dim]`."""
        if loop_passes != 1:
            raise ValueError("Mistral 5 does not support looped suffix evaluation")
        if isinstance(cached_input, tuple) and len(cached_input) == 2:
            streams, dsa_side = cached_input
        else:
            streams, dsa_side = cached_input, None
        return self._forward_suffix_readout(streams, use_ckpt=use_ckpt, dsa_state=dsa_side)

    def _forward_suffix_readout(
        self,
        streams_in: Any,
        *,
        use_ckpt: bool = False,
        dsa_state: dict[str, Any] | None = None,
    ) -> Any:
        import mlx.nn as nn

        mlx_ckpt = getattr(nn, "checkpoint", None)
        if mlx_ckpt is None:
            from mlx.nn.utils import checkpoint as mlx_ckpt

        # Never mutate a cached prefix provider: DPO replays this sequence
        # during backward. A full provider may also live entirely in the suffix.
        if dsa_state is not None:
            dsa_state = dict(dsa_state)
        elif any(getattr(getattr(b, "spec", None), "dsa_sharing_mode", "off") == "shared"
                 for b in self.container.blocks):
            dsa_state = {}

        h = streams_in
        for blk in self.container.blocks:
            accepts_inner_ckpt = False
            try:
                accepts_inner_ckpt = "use_ckpt" in inspect.signature(blk.__call__).parameters
            except (TypeError, ValueError, AttributeError):
                accepts_inner_ckpt = False

            if accepts_inner_ckpt:
                # `Mistral5Layer` natively checkpoints pure-MLX GDP/DSA/Dense/Shared-FFN blocks while
                # `CompactMXFP4MoEWeights` uses its zero-retention custom VJP without host-sync inside `mx.checkpoint`.
                if dsa_state is not None:
                    kv = dsa_state.get("kv")
                    h, captured = blk(
                        h,
                        shared_dsa=kv,
                        return_shared_dsa=True,
                        use_ckpt=use_ckpt,
                    )
                    if captured is not None:
                        dsa_state["kv"] = captured
                else:
                    h = blk(h, use_ckpt=use_ckpt)
            elif use_ckpt and isinstance(blk, nn.Module) and dsa_state is None:

                def _step_fn(x_streams: Any, _b: Any = blk) -> Any:
                    out, _ = self._forward_single_layer(_b, x_streams, dsa_state=None)
                    return out

                h = mlx_ckpt(blk, _step_fn)(h)
            else:
                h, captured = self._forward_single_layer(blk, h, dsa_state=dsa_state)
                if dsa_state is not None and captured is not None:
                    dsa_state["kv"] = captured
        return self._call_readout_wide_streams(h)

    def _chunked_weighted_fp32_ce(
        self,
        hidden_states: Any,
        sup_indices_np: np.ndarray,
        y_sup_np: np.ndarray,
        weights_np: np.ndarray,
        *,
        chunk_tokens: int = 256,
        kl_top_idx_np: np.ndarray | None = None,
        kl_top_logp_np: np.ndarray | None = None,
        sft_kl_weight: float = 0.0,
    ) -> Any:
        """Memory-bounded float32 cross-entropy (+ optional Top-K+Tail Stock KL) with exact token weights."""
        mx = self.mx
        n_sup = int(len(sup_indices_np))
        if n_sup == 0:
            return mx.sum(hidden_states) * 0.0

        use_kl = (
            float(sft_kl_weight) > 0.0
            and kl_top_idx_np is not None
            and kl_top_logp_np is not None
        )
        if use_kl:
            from ..sft_kl_anchor import mlx_weighted_ce_plus_topk_kl_chunk

        shift_h = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        total = mx.array(0.0, dtype=mx.float32)
        step = max(1, int(chunk_tokens))
        head_fn = self.container.head
        for start in range(0, n_sup, step):
            end = min(n_sup, start + step)
            idx_c = mx.stop_gradient(mx.array(sup_indices_np[start:end]))
            y_c = mx.stop_gradient(mx.array(y_sup_np[start:end]))
            w_c = mx.stop_gradient(mx.array(weights_np[start:end], dtype=mx.float32))
            h_c = mx.take(shift_h, idx_c, axis=0)

            if use_kl:
                assert kl_top_idx_np is not None and kl_top_logp_np is not None
                ti_c = mx.stop_gradient(mx.array(kl_top_idx_np[start:end], dtype=mx.int32))
                tl_c = mx.stop_gradient(mx.array(kl_top_logp_np[start:end], dtype=mx.float32))

                def _ce_kl_chunk(
                    h_in: Any,
                    _y: Any = y_c,
                    _w: Any = w_c,
                    _ti: Any = ti_c,
                    _tl: Any = tl_c,
                ) -> Any:
                    return mlx_weighted_ce_plus_topk_kl_chunk(
                        head_fn(h_in),
                        _y,
                        _w,
                        _ti,
                        _tl,
                        sft_kl_weight=float(sft_kl_weight),
                    )

                total = total + mx.checkpoint(_ce_kl_chunk)(h_c)
            else:
                def _ce_chunk(h_in: Any, _y: Any = y_c, _w: Any = w_c) -> Any:
                    return fused_weighted_ce_sum(head_fn(h_in), _y, _w)

                total = total + mx.checkpoint(_ce_chunk)(h_c)
        return total

    @_inference_mode
    def cache_sft_kl_topk(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        requested_topk: int = 64,
        chunk_tokens: int = 256,
    ) -> int:
        from ..sft_kl_anchor import SFTKLTopKStore, extract_teacher_topk_mlx

        if self._sft_kl_store is None:
            ro_cache = bool(getattr(cache, "_read_only", False))
            cfg_out = getattr(self._active_config, "output_dir", None)
            fallback_out = (
                Path(cfg_out)
                if (ro_cache and cfg_out)
                else (Path(tempfile.gettempdir()) / f"ls_sft_kl_m5_{os.getpid()}" if ro_cache else cache.dir)
            )
            self._sft_kl_store = SFTKLTopKStore(
                cache_dir=cache.dir,
                run_out_dir=fallback_out,
                context_sha16=f"adhoc_mistral5_b{self.boundary_layer}_k{int(requested_topk)}",
                requested_topk=requested_topk,
                cache_writable=not ro_cache,
            )
        store = self._sft_kl_store
        computed = 0
        self._set_adapters_enabled(False)
        try:
            for ex in examples:
                if ex.supervised_tokens <= 0:
                    continue
                sup_idx, _y_sup, _tw, _used = compute_fixed_share_token_weights(
                    ex.labels,
                    think_end_id=self.think_end_id,
                    span_shares=getattr(self._active_config, "span_shares", None),
                    span_mask_np=getattr(ex, "span_mask", None),
                )
                if len(sup_idx) == 0 or store.has(ex.cache_key, sup_idx):
                    continue
                streams = self._load_cached_wide_streams(cache, ex.cache_key)
                dsa_side = self._load_dsa_sidecar(cache, ex.cache_key)
                h_out = self._forward_suffix_readout(streams, use_ckpt=False, dsa_state=dsa_side)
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
        from mlx.utils import tree_flatten, tree_map, tree_unflatten

        del sampled_depth
        mx = self.mx
        _, lr, _ = config.optimizer_rates(step, total_steps)
        _validate_mlx_optimizer(self.lora_optimizer, lr)
        self._set_adapters_enabled(True)
        use_ckpt = bool(config.grad_checkpoint)

        acc_grads = None
        total_loss = 0.0
        total_tokens = 0
        span_loss_rows = 0

        if config.objective == "dpo":
            blocks = list(self.container.blocks)
            has_intra_suffix_shared_dsa = any(
                getattr(getattr(b, "spec", None), "dsa_sharing_mode", "off") == "shared"
                for b in blocks
            )
            bw = self._loss_and_grad_blockwise if (use_ckpt and not has_intra_suffix_shared_dsa) else None
            acc_grads, denom, total_loss, total_tokens = self._dpo_batch(
                batch, cache, config, step, blockwise=bw,
            )
        else:
            prepared_batch: list[tuple[TokenizedExample, np.ndarray, np.ndarray, np.ndarray, bool]] = []
            for ex in batch:
                if ex.supervised_tokens <= 0:
                    continue
                sup_idx, y_sup, tok_weights, used_span = compute_fixed_share_token_weights(
                    ex.labels,
                    think_end_id=self.think_end_id,
                    span_shares=config.span_shares,
                    span_mask_np=getattr(ex, "span_mask", None),
                )
                if len(sup_idx) > 0:
                    prepared_batch.append((ex, sup_idx, y_sup, tok_weights, used_span))
            denom = max(1, len(prepared_batch))
            blocks = list(self.container.blocks)
            has_intra_suffix_shared_dsa = any(
                getattr(getattr(b, "spec", None), "dsa_sharing_mode", "off") == "shared"
                for b in blocks
            )

            sft_kl_w = float(getattr(config, "sft_kl_weight", 0.0) or 0.0)
            sft_ce_acc = 0.0
            sft_kl_acc = 0.0

            def _sft_loss(
                streams_in: Any,
                sup_idx: np.ndarray,
                y_sup: np.ndarray,
                tok_weights: np.ndarray,
                doc_weight: float,
                dsa_side: dict[str, Any] | None,
                kl_top_idx: np.ndarray | None = None,
                kl_top_logp: np.ndarray | None = None,
            ) -> Any:
                h_out = self._forward_suffix_readout(streams_in, use_ckpt=use_ckpt, dsa_state=dsa_side)
                ce_val = self._chunked_weighted_fp32_ce(
                    h_out,
                    sup_idx,
                    y_sup,
                    tok_weights,
                    chunk_tokens=config.ce_chunk_tokens,
                    kl_top_idx_np=kl_top_idx,
                    kl_top_logp_np=kl_top_logp,
                    sft_kl_weight=sft_kl_w,
                )
                return ce_val * float(doc_weight)

            def _eager_layerwise_sft_step(
                streams_in: Any,
                sup_idx: np.ndarray,
                y_sup: np.ndarray,
                tok_weights: np.ndarray,
                doc_weight: float,
                dsa_side: dict[str, Any] | None,
                kl_top_idx: np.ndarray | None = None,
                kl_top_logp: np.ndarray | None = None,
            ) -> tuple[float, dict[str, Any]]:
                # 1. Eager layer-by-layer forward saving only boundary wide-stream activations (`[1, S, 3, D]`).
                saved_inputs: list[Any] = [None] * len(blocks)
                saved_dsa: list[Any] = [None] * len(blocks)
                cur_dsa: dict[str, Any] | None = dict(dsa_side) if dsa_side is not None else None
                h = mx.stop_gradient(streams_in)
                mx.eval(h)
                for b_i, blk in enumerate(blocks):
                    saved_inputs[b_i] = h
                    saved_dsa[b_i] = cur_dsa.get("kv") if cur_dsa is not None else None
                    if getattr(blk, "is_noop", False):
                        continue
                    if cur_dsa is not None:
                        h_next, captured = self._forward_single_layer(blk, h, dsa_state=cur_dsa)
                        if captured is not None:
                            cur_dsa["kv"] = captured
                    else:
                        h_next, _ = self._forward_single_layer(blk, h, dsa_state=None)
                    h = mx.stop_gradient(h_next)
                    mx.eval(h)
                    mx.synchronize()

                # 2. Eager chunk-by-chunk FP32 lm_head cross-entropy (+ optional Top-K Stock KL) forward + backward.
                h_final = h
                h_readout = mx.stop_gradient(self._call_readout_wide_streams(h_final).astype(mx.float32))
                mx.eval(h_readout)
                mx.synchronize()
                seq_l = int(h_readout.shape[1])
                d_out = int(h_readout.shape[2])
                shift_h = h_readout[:, :-1, :].reshape(seq_l - 1, d_out)
                step_ce = max(1, int(config.ce_chunk_tokens))
                doc_w_f = float(doc_weight)
                head_mod = self.container.head
                kl_step_stat: dict[str, float] = {"ce": 0.0, "kl": 0.0}
                if sft_kl_w > 0.0 and kl_top_idx is not None and kl_top_logp is not None:
                    from ..sft_kl_anchor import chunked_head_ce_kl_loss_and_grad

                    sup_idx_mx = mx.array(np.ascontiguousarray(sup_idx, dtype=np.int32))
                    h_sup = mx.stop_gradient(mx.take(shift_h, sup_idx_mx, axis=0))
                    loss_acc, _ce_v, _kl_v, dh_sup = chunked_head_ce_kl_loss_and_grad(
                        h_sup,
                        y_sup,
                        tok_weights,
                        kl_top_idx,
                        kl_top_logp,
                        head_mod,
                        doc_weight=doc_w_f,
                        sft_kl_weight=sft_kl_w,
                        chunk_tokens=step_ce,
                        cast_input_bf16=True,
                    )
                    kl_step_stat["ce"] = _ce_v
                    kl_step_stat["kl"] = _kl_v
                    grad_shift_f32 = mx.zeros(shift_h.shape, dtype=mx.float32).at[sup_idx_mx].add(dh_sup)
                    mx.eval(grad_shift_f32)
                else:
                    loss_acc, grad_shift_f32 = fast_head_ce_loss_and_grad(
                        shift_h,
                        sup_idx,
                        y_sup,
                        tok_weights,
                        head_mod,
                        doc_weight=doc_w_f,
                        chunk_tokens=step_ce,
                    )
                    kl_step_stat["ce"] = loss_acc
                mx.synchronize()

                zero_tail = mx.zeros((1, d_out), dtype=mx.float32)
                grad_h_read = mx.concatenate([grad_shift_f32, zero_tail], axis=0).reshape(1, seq_l, d_out)
                _, (cotangent,) = mx.vjp(
                    lambda st: self._call_readout_wide_streams(st).astype(mx.float32),
                    [h_final],
                    [grad_h_read],
                )
                mx.eval(cotangent)
                mx.synchronize()
                del h_readout, shift_h, grad_shift_f32, grad_h_read, h_final
                mx.clear_cache()

                # 3. Eager layer-by-layer backward: evaluates and frees ONE layer's VJP graph at a time!
                blk_grads_list: list[Any] = [{} for _ in range(len(blocks))]
                for b_i in range(len(blocks) - 1, -1, -1):
                    blk = blocks[b_i]
                    h_in = saved_inputs[b_i]
                    saved_inputs[b_i] = None
                    if getattr(blk, "is_noop", False):
                        continue
                    dsa_kv_in = saved_dsa[b_i]

                    if hasattr(blk, "eager_backward_from_input"):
                        cot_prev, g_blk = blk.eager_backward_from_input(
                            h_in, cotangent, shared_dsa=dsa_kv_in
                        )
                        blk_grads_list[b_i] = g_blk
                        cotangent = cot_prev
                        del h_in
                        mx.synchronize()
                        mx.clear_cache()
                        continue

                    def _run_blk(st_arg: Any, _blk: Any = blk, _kv: Any = dsa_kv_in) -> Any:
                        if _kv is not None:
                            out_st, _ = self._forward_single_layer(_blk, st_arg, dsa_state={"kv": _kv})
                        else:
                            out_st, _ = self._forward_single_layer(_blk, st_arg, dsa_state=None)
                        return out_st

                    tr_params = blk.trainable_parameters() if isinstance(blk, nn.Module) else {}
                    flat_tr = tree_flatten(tr_params) if tr_params else []
                    if flat_tr:
                        p_keys = [k for k, _ in flat_tr]
                        p_vals = [v for _, v in flat_tr]

                        def _blk_with_flat(
                            *primals_in: Any,
                            _blk: Any = blk,
                            _keys: list[str] = p_keys,
                        ) -> Any:
                            st_arg = primals_in[0]
                            p_tree = tree_unflatten(list(zip(_keys, primals_in[1:])))
                            _blk.update(p_tree)
                            return _run_blk(st_arg).astype(mx.float32)

                        _, all_grads = mx.vjp(
                            _blk_with_flat,
                            [h_in, *p_vals],
                            [cotangent.astype(mx.float32)],
                        )
                        cot_prev = all_grads[0]
                        g_vals = list(all_grads[1:])
                        mx.eval(cot_prev, *g_vals)
                        blk_grads_list[b_i] = tree_unflatten(list(zip(p_keys, g_vals)))
                    else:
                        _, (cot_prev,) = mx.vjp(
                            lambda st_arg: _run_blk(st_arg).astype(mx.float32),
                            [h_in],
                            [cotangent.astype(mx.float32)],
                        )
                        mx.eval(cot_prev)
                    cotangent = cot_prev
                    del h_in
                    mx.clear_cache()

                return loss_acc, {"blocks_group": {"blocks": blk_grads_list}}, kl_step_stat

            vg_sft = nn.value_and_grad(self.container, _sft_loss) if (not use_ckpt or has_intra_suffix_shared_dsa) else None
            use_pf = os.environ.get("LAYERSTREAM_PREFETCH_CACHE", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            pf = BoundaryCachePrefetcher(cache, [item[0].cache_key for item in prepared_batch]) if use_pf else None
            try:
                for ex, sup_idx, y_sup, tok_weights, used_span in prepared_batch:
                    if used_span:
                        span_loss_rows += 1
                    streams_mx = self._load_cached_wide_streams(cache, ex.cache_key, prefetcher=pf)
                    dsa_side = self._load_dsa_sidecar(cache, ex.cache_key)
                    doc_w = (
                        (1.0 / math.sqrt(max(1, len(sup_idx)))) * 16.0
                        if config.per_doc_ce == "sqrt"
                        else 1.0
                    )
                    kl_t_idx: np.ndarray | None = None
                    kl_t_lp: np.ndarray | None = None
                    if sft_kl_w > 0.0:
                        if self._sft_kl_store is None or not self._sft_kl_store.has(ex.cache_key, sup_idx):
                            self.cache_sft_kl_topk(
                                [ex],
                                cache,
                                requested_topk=config.sft_kl_topk,
                                chunk_tokens=config.ce_chunk_tokens,
                            )
                        kl_t_idx, kl_t_lp = self._sft_kl_store.get(ex.cache_key, sup_idx)

                    if vg_sft is None:
                        for _attempt in range(3):
                            try:
                                loss_val, grads, kl_st = _eager_layerwise_sft_step(
                                    streams_mx,
                                    sup_idx,
                                    y_sup,
                                    tok_weights,
                                    doc_w,
                                    dsa_side,
                                    kl_top_idx=kl_t_idx,
                                    kl_top_logp=kl_t_lp,
                                )
                                break
                            except RuntimeError as exc:
                                if "ImpactingInteractivity" in str(exc) or "Impacting Interactivity" in str(exc):
                                    if _attempt < 2:
                                        mx.clear_cache()
                                        time.sleep(1.0 * (_attempt + 1))
                                        continue
                                raise
                        total_loss += loss_val / float(denom)
                        sft_ce_acc += float(kl_st.get("ce", 0.0)) / float(denom)
                        sft_kl_acc += float(kl_st.get("kl", 0.0)) / float(denom)
                    else:
                        loss_mx, grads = vg_sft(
                            streams_mx,
                            sup_idx,
                            y_sup,
                            tok_weights,
                            doc_w,
                            dsa_side,
                            kl_t_idx,
                            kl_t_lp,
                        )
                        mx.eval(loss_mx, grads)
                        total_loss += float(loss_mx.item()) / float(denom)
                    total_tokens += int(len(sup_idx))
                    acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
            finally:
                if pf is not None:
                    pf.close()

        if not math.isfinite(total_loss):
            raise ValueError(f"Non-finite Mistral 5 loss at step {step}")
        grad_norm_val = 0.0
        teleport_stats: dict[str, Any] | None = None
        if acc_grads is not None:
            use_cpu_opt = (
                not config.train_full_suffix
                and not on_mlx_cuda()
                and os.environ.get("LAYERSTREAM_CPU_OPTIM", "0").strip().lower() in ("1", "true", "yes", "on")
            )
            opt_stream = mx.cpu if use_cpu_opt else mx.default_device()
            with mx.stream(opt_stream):
                mean_grads = tree_map(lambda g: g / float(denom), acc_grads)
                has_bg = "blocks_group" in mean_grads
                blk_grads = mean_grads.get("blocks_group", mean_grads)
                clipped = None
                if blk_grads and tree_flatten(blk_grads) and (lr > 0.0 or config.objective == "dpo"):
                    clipped, gnorm = optim.clip_grad_norm(blk_grads, max_norm=config.max_grad_norm)
                    grad_norm_val = _validate_mlx_gradients(mx, step, (clipped, gnorm))
                self.lora_optimizer.learning_rate = lr
                if clipped is not None and lr > 0.0:
                    target_mod = self.container.blocks_group if has_bg else self.container
                    key_prefix = "blocks_group" if has_bg else ""
                    self.lora_optimizer.update(target_mod, clipped)
                    mx.eval(self.container.parameters(), self.lora_optimizer.state)
                    if self._geometry is not None and self._geometry.active:
                        self._geometry.record_lora_grads(clipped, key_prefix=key_prefix)
                        teleport_stats = self._geometry.maybe_teleport_mlx(
                            mx,
                            target_mod,
                            self.lora_optimizer,
                            step=step,
                            total_steps=total_steps,
                            config=config,
                            lora_lr=lr,
                            key_prefix=key_prefix,
                        )
                if self._geometry is not None and self._geometry.active:
                    self._geometry.update_ema_mlx(self.container, step=step)

        self._check_memory_limit(f"train_step_{step}")
        mx.clear_cache()

        return {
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
            "lr": lr,
            "lora_lr": lr,
            "supervised_tokens": total_tokens,
            "span_loss_rows": span_loss_rows,
            "active_memory_gb": self.active_memory_gb(),
            "peak_memory_gb": self.peak_memory_gb(),
        }

    # ------------------------------------------------------------------
    # Evaluation & Stream-Capable Generation
    # ------------------------------------------------------------------

    @_inference_mode
    def generate_text(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        adapter_enabled: bool = True,
    ) -> list[int]:
        if not prompt_ids:
            return []
        if self.boundary_layer > 0 and not self.streamer.has_local_prefix_shards(self.boundary_layer):
            return []

        mx = self.mx
        _, loader = self._ensure_params_and_loader()
        self._set_adapters_enabled(adapter_enabled)
        ids = [int(x) for x in prompt_ids]
        eos_id = 2  # Tekken v15 </s>
        tok_emb = loader.load_linear_bf16("tok_embeddings")
        try:
            for step_i in range(max_new_tokens):
                ids_mx = mx.array([ids], dtype=mx.int32)
                emb = self._embed_tokens(tok_emb, ids_mx)
                streams = self._call_init_wide_streams(emb).astype(mx.float32)
                for lidx in range(self.boundary_layer):
                    layer = self._build_single_layer(lidx, lora_rank=0)
                    streams, _ = self._forward_single_layer(layer, streams)
                    mx.eval(streams)
                    del layer
                    gc.collect()
                    mx.clear_cache()
                h_out = self._forward_suffix_readout(streams, use_ckpt=False)
                logits = self.container.head(h_out[:, -1, :]).astype(mx.float32)
                mx.eval(logits)
                if temperature > 1e-5:
                    nxt = int(mx.random.categorical(logits / float(temperature)).item())
                else:
                    nxt = int(mx.argmax(logits, axis=-1).item())
                ids.append(nxt)
                if nxt == eos_id or step_i + 1 >= max_new_tokens:
                    break
        finally:
            del tok_emb
            gc.collect()
            mx.clear_cache()
            self._set_adapters_enabled(True)
        return ids[len(prompt_ids) :]

    # ------------------------------------------------------------------
    # Checkpointing, Warmstart, and Adapter / Folded-Pack Export
    # ------------------------------------------------------------------

    def warmstart_weights(self, donor_path: str | Path) -> dict[str, Any]:
        paths = {}
        for layer, subpath, mod in self._iter_lora_submodules():
            canonical = getattr(mod, "canonical_prefix", "")
            if canonical:
                module = f"model.layers.{layer}" + (f".{subpath}" if subpath else "")
                paths[module] = canonical if canonical.startswith("model.") else f"model.{canonical}"
        return warmstart_mlx_weights(self, donor_path, layout="mistral5", canonical_paths=paths)

    def save_checkpoint(self, ckpt_dir: Path, metadata: dict[str, Any]) -> None:
        from mlx.utils import tree_flatten

        mx = self.mx
        parent = ckpt_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(dir=str(parent), prefix=f".{ckpt_dir.name}.tmp."))
        try:
            trainable_flat = {k: v for k, v in tree_flatten(self.container.trainable_parameters())}
            if trainable_flat:
                mx.save_safetensors(str(tmp_dir / "trainable.safetensors"), trainable_flat,
                                    metadata=warmstart_metadata(self.boundary_layer))

            lora_tensors = self._collect_canonical_lora_tensors()
            if lora_tensors:
                mx.save_safetensors(str(tmp_dir / "adapters.safetensors"), lora_tensors)

            self._save_checkpoint_state(tmp_dir, metadata)
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir)
            os.replace(tmp_dir, ckpt_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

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
        has_bg = hasattr(self.container, "blocks_group")
        prefix = "blocks_group" if has_bg else ""
        filtered_flat, stats = self._geometry.build_filtered_mlx_params(
            self.mx,
            self.container,
            [(prefix, self.lora_optimizer)],
        )
        self.container.update(tree_unflatten(list(filtered_flat.items())))
        self.mx.eval(self.container.parameters())
        return {"applied": True, **stats}

    def _invoke_sushi_fold(
        self,
        fold_fn: Any,
        *,
        mlx_dir: Path,
        lora_tensors: dict[str, Any],
        folded_dir: Path,
        config: RunConfig,
        scale_val: float,
    ) -> Any:
        folded_dir.mkdir(parents=True, exist_ok=True)
        model_dir = self.streamer.model_dir
        safetensors_file = mlx_dir / "adapters.safetensors"

        try:
            sig = inspect.signature(fold_fn)
        except (TypeError, ValueError):
            return fold_fn(model_dir, safetensors_file, folded_dir)

        args: list[Any] = []
        kwargs: dict[str, Any] = {}
        adapter_param_name: str | None = None
        adapter_used_dir = False

        for p in sig.parameters.values():
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            pname = p.name
            ann = str(p.annotation).lower()
            val: Any = inspect.Parameter.empty

            if pname in (
                "base_pack_dir",
                "src_dir",
                "source_dir",
                "model_dir",
                "pack_dir",
                "src_pack_dir",
                "base_dir",
                "base_model_dir",
                "src",
                "model_path",
                "pack_path",
            ):
                val = model_dir
            elif pname in (
                "out_pack_dir",
                "out_dir",
                "output_dir",
                "dst_dir",
                "dest_dir",
                "dst_pack_dir",
                "target_dir",
                "export_dir",
                "folded_dir",
                "dst",
                "out_path",
            ):
                val = folded_dir
            elif pname in ("lora_weights", "lora_tensors", "tensors", "adapters_dict"):
                val = lora_tensors
            elif pname in ("adapter_dir",):
                val = mlx_dir
            elif pname in ("adapter_file", "safetensors_path", "adapters_safetensors"):
                val = safetensors_file
            elif pname in ("adapter_path", "adapters_path", "lora_path", "adapter", "adapters"):
                if "dict" in ann or "mapping" in ann:
                    val = lora_tensors
                else:
                    adapter_param_name = pname
                    adapter_used_dir = True
                    val = mlx_dir
            elif pname in ("scale", "lora_scale"):
                val = float(scale_val)
            elif pname in ("rank", "lora_rank"):
                val = int(config.lora_rank)
            elif pname in ("alpha", "lora_alpha"):
                val = float(config.lora_alpha)

            if val is not inspect.Parameter.empty:
                if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                    args.append(val)
                else:
                    kwargs[pname] = val

        try:
            return fold_fn(*args, **kwargs)
        except (IsADirectoryError, ValueError, OSError):
            if adapter_used_dir and adapter_param_name and adapter_param_name in kwargs:
                kwargs[adapter_param_name] = safetensors_file
                return fold_fn(*args, **kwargs)
            raise

    def export_adapters(self, export_dir: Path, config: RunConfig) -> dict[str, Any]:
        mx = self.mx
        export_dir.mkdir(parents=True, exist_ok=True)
        mlx_dir = export_dir / "mlx_adapter"
        peft_dir = export_dir / "peft"
        sushi_dir = export_dir / "sushi_adapter"
        for d in (mlx_dir, peft_dir, sushi_dir):
            d.mkdir(parents=True, exist_ok=True)

        mlx_t = self._collect_canonical_lora_tensors()
        peft_t: dict[str, Any] = {}
        sushi_t: dict[str, Any] = {}
        layer_set: set[int] = set()
        target_paths: set[str] = set()

        for full_key, tensor in sorted(mlx_t.items()):
            if full_key.endswith(".lora_a"):
                prefix = full_key[: -len(".lora_a")]
                peft_t[f"base_model.model.{prefix}.lora_A.weight"] = mx.transpose(tensor)
                sushi_prefix = (
                    prefix.replace("model.layers.", "blocks.", 1)
                    if prefix.startswith("model.layers.")
                    else prefix
                )
                sushi_t[f"{sushi_prefix}.lora_a"] = tensor
            elif full_key.endswith(".lora_b"):
                prefix = full_key[: -len(".lora_b")]
                peft_t[f"base_model.model.{prefix}.lora_B.weight"] = mx.transpose(tensor)
                sushi_prefix = (
                    prefix.replace("model.layers.", "blocks.", 1)
                    if prefix.startswith("model.layers.")
                    else prefix
                )
                sushi_t[f"{sushi_prefix}.lora_b"] = tensor
            else:
                continue

            lidx = tensor_layer_index(prefix)
            if lidx is not None:
                layer_set.add(int(lidx))
            m = re.match(r"^(?:model\.)?(?:layers|blocks)\.(\d+)\.(.+)$", prefix)
            if m:
                target_paths.add(m.group(2))

        if mlx_t:
            mx.save_safetensors(str(mlx_dir / "adapters.safetensors"), mlx_t)
            mx.save_safetensors(str(peft_dir / "adapter_model.safetensors"), peft_t)
            mx.save_safetensors(str(sushi_dir / "adapter.safetensors"), sushi_t)

        scale_val = (float(config.lora_alpha) / float(config.lora_rank)) if config.lora_rank > 0 else 0.0
        mlx_num_layers = int(self.spec.num_layers - self.boundary_layer)
        sorted_keys = sorted(target_paths)
        sorted_layers = sorted(layer_set)

        (mlx_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "fine_tune_type": "lora",
                    "model_type": "mistral5",
                    "num_layers": mlx_num_layers,
                    "boundary_layer": self.boundary_layer,
                    "lora_parameters": {
                        "rank": config.lora_rank,
                        "alpha": config.lora_alpha,
                        "scale": scale_val,
                        "dropout": config.lora_dropout,
                        "keys": sorted_keys,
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
                    "target_modules": sorted_keys,
                    "bias": "none",
                    "layers_to_transform": sorted_layers,
                },
                indent=2,
            )
        )
        sushi_meta = build_sushi_lora_metadata(
            base_model=config.model,
            boundary_layer=self.boundary_layer,
            rank=config.lora_rank,
            alpha=config.lora_alpha,
            scale=scale_val,
            adapter_layers=sorted_layers,
            is_restricted_layers=bool(layer_set) and len(layer_set) != mlx_num_layers,
            targets=sorted_keys,
            sushi_safetensors_path=sushi_dir / "adapter.safetensors",
            model_type=self.spec.model_type,
            objective=config.objective,
            train_full_suffix=config.train_full_suffix,
            has_loop=False,
        )
        sushi_meta["arch"] = self.spec.model_type
        (sushi_dir / "adapter_config.json").write_text(json.dumps(sushi_meta, indent=2))

        manifest: dict[str, Any] = {
            "peft_dir": str(peft_dir),
            "mlx_adapter_dir": str(mlx_dir),
            "sushi_adapter_dir": str(sushi_dir),
            "num_lora_tensors": len(mlx_t),
            "native_text_adapter": True,
        }

        if getattr(config, "export_sushi_fold", False):
            fold_fn = _import_mistral5_fold()
            folded_dir = export_dir / "sushi_folded_pack"
            fold_res = self._invoke_sushi_fold(
                fold_fn,
                mlx_dir=mlx_dir,
                lora_tensors=mlx_t,
                folded_dir=folded_dir,
                config=config,
                scale_val=scale_val,
            )
            manifest["sushi_folded_pack_dir"] = str(folded_dir)
            if isinstance(fold_res, dict):
                manifest["sushi_fold"] = fold_res

        return manifest

    # ------------------------------------------------------------------
    # Memory Telemetry
    # ------------------------------------------------------------------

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
            return self.process_rss_gb()
