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
from functools import partial, wraps
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import (
    MISTRAL5_ATTENTION_LORA_TARGETS,
    MISTRAL5_MLP_LORA_TARGETS,
    ModelSpec,
    RunConfig,
    parse_span_shares,
    resolve_model_spec,
)
from ..cpu_accel import BoundaryCachePrefetcher
from ..data import IGNORE_INDEX, TokenizedExample
from ..loss import mlx_chunked_supervised_nll_sum
from ..models.mistral5_ce_fast import (
    fast_head_ce_loss_and_grad,
    fast_head_supervised_nll_sum,
    fused_weighted_ce_sum,
)
from ..quant_cache import PackedBoundaryCache
from ..shards import bf16_u16_to_f32, read_safetensors_header, tensor_layer_index
from .base import StreamingBackend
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


def compute_fixed_share_token_weights(
    labels_np: Any,
    *,
    think_end_id: int = DEFAULT_TEKKEN_THINK_END_ID,
    span_shares: str | tuple[float, float, float] | None = None,
    span_mask_np: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Compute causal-shifted supervised indices, target IDs, and per-token normalized loss weights.

    Returns `(sup_indices_i32, y_sup_i32, weights_f32, used_span_shares)`.
    When `span_shares` (e.g. `"0.45,0.05,0.50"`) is set and `think_end_id` (`[/THINK]`) appears in
    the supervised targets `y_sup` (or `span_mask_np` contains Tekken v15 span tags `1/2/3`), assigns:
      - Span 0 (`think`: tokens preceding `[/THINK]` within each supervised assistant turn)
      - Span 1 (`think_end`: the `[/THINK]` token(s))
      - Span 2 (`code`: tokens after `[/THINK]` within the turn, plus turns without `[/THINK]`)
    such that each non-empty span receives its exact normalized share of the total loss (summing to 1.0),
    independent of reasoning trace length. Falls back to uniform `1 / N_sup` mean CE otherwise.
    """
    lbl = np.asarray(labels_np, dtype=np.int64).reshape(-1)
    shift_y = lbl[1:]
    sup_indices = np.flatnonzero(shift_y != IGNORE_INDEX).astype(np.int32)
    n_sup = int(len(sup_indices))
    if n_sup == 0:
        return (
            sup_indices,
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
            False,
        )

    y_sup = shift_y[sup_indices].astype(np.int32)
    has_end_tok = bool(np.any(y_sup == int(think_end_id)))
    sup_span_tags: np.ndarray | None = None
    if span_mask_np is not None:
        sm = np.asarray(span_mask_np, dtype=np.int8).reshape(-1)
        if len(sm) == len(lbl):
            cand = sm[1:][sup_indices]
            if np.any(cand == 2):
                sup_span_tags = cand

    if span_shares is None or (not has_end_tok and sup_span_tags is None):
        uniform = np.full((n_sup,), 1.0 / float(n_sup), dtype=np.float32)
        return sup_indices, y_sup, uniform, False

    shares = parse_span_shares(span_shares) if isinstance(span_shares, str) else (
        float(span_shares[0]),
        float(span_shares[1]),
        float(span_shares[2]),
    )

    if sup_span_tags is not None:
        # TekkenV15Tokenizer.encode_chat_for_sft tags: 1 -> think (0), 2 -> [/THINK] (1), 3 -> code (2)
        span_ids = np.clip(sup_span_tags - 1, 0, 2).astype(np.int8)
    else:
        # Partition supervised tokens into contiguous assistant turns (separated by -100 context gaps).
        span_ids = np.full((n_sup,), 2, dtype=np.int8)
        turn_starts = [0]
        for j in range(1, n_sup):
            if int(sup_indices[j]) > int(sup_indices[j - 1]) + 1:
                turn_starts.append(j)
        turn_starts.append(n_sup)

        end_tok = int(think_end_id)
        for t_idx in range(len(turn_starts) - 1):
            lo, hi = turn_starts[t_idx], turn_starts[t_idx + 1]
            turn_y = y_sup[lo:hi]
            end_locs = np.flatnonzero(turn_y == end_tok)
            if len(end_locs) == 0:
                span_ids[lo:hi] = 2
                continue
            last_end = int(end_locs[-1])
            if last_end > 0:
                span_ids[lo : lo + last_end] = 0
            for e_rel in end_locs:
                span_ids[lo + int(e_rel)] = 1
            if last_end + 1 < (hi - lo):
                span_ids[lo + last_end + 1 : hi] = 2

    counts = [int(np.sum(span_ids == b)) for b in (0, 1, 2)]
    active_mass = sum(shares[b] for b in (0, 1, 2) if counts[b] > 0 and shares[b] > 0.0)
    if active_mass <= 0.0:
        uniform = np.full((n_sup,), 1.0 / float(n_sup), dtype=np.float32)
        return sup_indices, y_sup, uniform, False

    weights = np.zeros((n_sup,), dtype=np.float32)
    for b in (0, 1, 2):
        if counts[b] > 0 and shares[b] > 0.0:
            norm_share = float(shares[b]) / float(active_mass)
            weights[span_ids == b] = norm_share / float(counts[b])
    return sup_indices, y_sup, weights, True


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

    def purge_prefix_shards(self, boundary_layer: int) -> dict[str, Any]:
        prefix_shards: set[str] = set()
        protected_shards: set[str] = set()
        for k, shard in self.weight_map.items():
            lidx = tensor_layer_index(k)
            if lidx is not None and lidx < boundary_layer:
                prefix_shards.add(shard)
            else:
                protected_shards.add(shard)
        purged: list[str] = []
        freed = 0
        for shard in sorted(prefix_shards - protected_shards):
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


def _inference_mode(fn: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(fn)
    def _wrapped(self: "Mistral5StreamingBackend", *args: Any, **kwargs: Any) -> Any:
        if self.container is None:
            return fn(self, *args, **kwargs)
        was_training = bool(getattr(self.container, "training", True))
        self.container.eval()
        try:
            return fn(self, *args, **kwargs)
        finally:
            self.container.train(was_training)

    return _wrapped


class Mistral5StreamingBackend(StreamingBackend):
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

    def _validate_or_prepare_dsa_boundary(
        self,
        boundary_layer: int,
        cache: PackedBoundaryCache | None = None,
    ) -> tuple[int | None, Path | None]:
        """Verify `boundary_layer` against `dsa.sharing` / `valid_dsa_cut_layers` & prepare sidecar dir."""
        _, _, _, _, _, valid_dsa_cut_layers = _import_mistral5_mlx()
        params, _ = self._ensure_params_and_loader()

        sharing: str | None = None
        if isinstance(self.streamer.config.get("dsa"), dict):
            sharing = self.streamer.config["dsa"].get("sharing")
        if sharing is None and hasattr(params, "dsa_sharing"):
            sharing = getattr(params, "dsa_sharing")
        elif sharing is None and hasattr(params, "dsa") and hasattr(params.dsa, "sharing"):
            sharing = getattr(params.dsa, "sharing")

        provider = find_cross_boundary_dsa_provider(sharing, boundary_layer, self.spec.num_layers)
        sidecar_dir = (cache.dir / "dsa_kv_sidecar") if (cache is not None and provider is not None) else None
        if sidecar_dir is not None:
            sidecar_dir.mkdir(parents=True, exist_ok=True)
        return provider, sidecar_dir

    def _save_dsa_sidecar(self, sidecar_dir: Path, ckey: str, kv_obj: Any) -> None:
        mx = self.mx
        arrays: dict[str, np.ndarray] = {}
        if isinstance(kv_obj, mx.array):
            mx.eval(kv_obj)
            arrays["kv_0"] = np.array(kv_obj.astype(mx.float32), dtype=np.float32)
        elif isinstance(kv_obj, (tuple, list)):
            for i, item in enumerate(kv_obj):
                if isinstance(item, mx.array):
                    mx.eval(item)
                    dt = np.int32 if item.dtype in (mx.int32, mx.uint32) else np.float32
                    arrays[f"kv_{i}"] = np.array(
                        item if dt is np.int32 else item.astype(mx.float32), dtype=dt
                    )
        elif isinstance(kv_obj, dict):
            for k, item in kv_obj.items():
                if isinstance(item, mx.array):
                    mx.eval(item)
                    dt = np.int32 if item.dtype in (mx.int32, mx.uint32) else np.float32
                    arrays[str(k)] = np.array(
                        item if dt is np.int32 else item.astype(mx.float32), dtype=dt
                    )
        if arrays:
            np.savez(sidecar_dir / f"{ckey}.npz", **arrays)

    def _load_dsa_sidecar(self, cache: PackedBoundaryCache, ckey: str) -> dict[str, Any] | None:
        p = cache.dir / "dsa_kv_sidecar" / f"{ckey}.npz"
        if not p.is_file():
            return None
        mx = self.mx
        with np.load(p) as z:
            keys = sorted(z.files)
            if keys == ["kv_0"]:
                return {"kv": mx.array(z["kv_0"]).astype(mx.bfloat16)}
            if all(k.startswith("kv_") for k in keys):
                tup = tuple(
                    mx.array(z[k]) if z[k].dtype == np.int32 else mx.array(z[k]).astype(mx.bfloat16)
                    for k in keys
                )
                return {"kv": tup}
            return {
                k: (mx.array(z[k]) if z[k].dtype == np.int32 else mx.array(z[k]).astype(mx.bfloat16))
                for k in keys
            }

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

        provider_idx, sidecar_dir = self._validate_or_prepare_dsa_boundary(boundary_k, cache=cache)
        unique_uncached: list[TokenizedExample] = []
        seen_keys: set[str] = set()
        cached_hits = 0
        for ex in examples:
            sidecar_ok = (
                provider_idx is None
                or sidecar_dir is None
                or (sidecar_dir / f"{ex.cache_key}.npz").is_file()
            )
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

        _, loader = self._ensure_params_and_loader()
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
                if getattr(layer, "is_noop", False) and provider_idx != layer_idx:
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
                    dsa_box: dict[str, Any] = {}
                    streams_out, captured_kv = self._forward_single_layer(
                        layer,
                        streams_in,
                        dsa_state=dsa_box if provider_idx == layer_idx else None,
                        want_shared_dsa=(provider_idx == layer_idx),
                    )
                    streams_f32 = streams_out.astype(mx.float32)
                    mx.eval(streams_f32)
                    if provider_idx == layer_idx and sidecar_dir is not None:
                        if captured_kv is None:
                            raise ValueError(
                                f"boundary_layer={boundary_k} crosses DSA sharing group starting at "
                                f"layer {provider_idx}, and layer {provider_idx} did not emit shared DSA KV."
                            )
                        self._save_dsa_sidecar(sidecar_dir, ex.cache_key, captured_kv)
                    scratch.write(ex.cache_key, np.array(streams_f32[0], dtype=np.float32))
                    del streams_in, streams_out, streams_f32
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

            # Step 3: Flatten [S, 3, 3072] -> [S, 9216] and pack into PackedBoundaryCache.
            for ex in unique_uncached:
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

        self._validate_or_prepare_dsa_boundary(boundary_k, cache=None)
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

    def _get_cached_mx(self, cache: PackedBoundaryCache, ckey: str) -> Any:
        """Studio evaluation hook (`studio_eval.py:85`): load cached wide streams + optional DSA sidecar."""
        return (self._load_cached_wide_streams(cache, ckey), self._load_dsa_sidecar(cache, ckey))

    def _forward_container(self, cached_input: Any) -> Any:
        """Studio evaluation hook (`studio_eval.py:85`): run suffix + final RMSNorm readout `[1, S, dim]`."""
        if isinstance(cached_input, tuple) and len(cached_input) == 2:
            streams, dsa_side = cached_input
        else:
            streams, dsa_side = cached_input, None
        return self._forward_suffix_readout(streams, use_ckpt=False, dsa_state=dsa_side)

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
    ) -> Any:
        """Memory-bounded float32 cross-entropy (`unemb_logits_in_fp32=True`) with exact token weights."""
        mx = self.mx
        n_sup = int(len(sup_indices_np))
        if n_sup == 0:
            return mx.sum(hidden_states) * 0.0

        shift_h = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        total = mx.array(0.0, dtype=mx.float32)
        step = max(16, int(chunk_tokens))
        head_fn = self.container.head
        for start in range(0, n_sup, step):
            end = min(n_sup, start + step)
            idx_c = mx.stop_gradient(mx.array(sup_indices_np[start:end]))
            y_c = mx.stop_gradient(mx.array(y_sup_np[start:end]))
            w_c = mx.stop_gradient(mx.array(weights_np[start:end], dtype=mx.float32))
            h_c = mx.take(shift_h, idx_c, axis=0)

            def _ce_chunk(h_in: Any, _y: Any = y_c, _w: Any = w_c) -> Any:
                return fused_weighted_ce_sum(head_fn(h_in), _y, _w)

            total = total + mx.checkpoint(_ce_chunk)(h_c)
        return total

    def _compute_lr(self, step: int, total_steps: int, config: RunConfig) -> float:
        warmup = max(1, int(round(total_steps * config.warmup_ratio)))
        if step <= warmup:
            mult = float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            mult = max(0.0, 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
        base_lr = max(0.0, float(config.learning_rate) * mult)
        return 0.0 if step <= int(config.freeze_lora_steps) else base_lr

    @_inference_mode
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
                if cache.get_ref_logprob(ex.cache_key, labels=ex.labels) is not None:
                    continue
                streams = self._load_cached_wide_streams(cache, ex.cache_key)
                dsa_side = self._load_dsa_sidecar(cache, ex.cache_key)
                h_out = self._forward_suffix_readout(streams, use_ckpt=False, dsa_state=dsa_side)
                nll_sum, _ = fast_head_supervised_nll_sum(
                    h_out,
                    ex.labels,
                    self.container.head,
                    chunk_tokens=chunk_tokens,
                )
                mx.eval(nll_sum)
                cache.set_ref_logprob(ex.cache_key, -float(nll_sum.item()), labels=ex.labels)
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
        self._set_adapters_enabled(True)
        lr = self._compute_lr(step, total_steps, config)
        self.lora_optimizer.learning_rate = lr
        use_ckpt = bool(config.grad_checkpoint)

        acc_grads = None
        total_loss = 0.0
        total_tokens = 0
        span_loss_rows = 0

        if config.objective == "dpo":
            pairs: dict[str, dict[str, TokenizedExample]] = {}
            for ex in batch:
                pairs.setdefault(ex.pair_id or ex.example_id, {})["chosen" if ex.is_chosen else "rejected"] = ex
            valid_pairs = [p for p in pairs.values() if "chosen" in p and "rejected" in p]
            denom = max(1, len(valid_pairs))

            def _dpo_loss(
                model: Any,
                sc_mx: Any,
                yc: list[int],
                dsa_c: dict[str, Any] | None,
                sr_mx: Any,
                yr: list[int],
                dsa_r: dict[str, Any] | None,
                rc: float,
                rr: float,
            ) -> Any:
                hc_out = self._forward_suffix_readout(sc_mx, use_ckpt=use_ckpt, dsa_state=dsa_c)
                hr_out = self._forward_suffix_readout(sr_mx, use_ckpt=use_ckpt, dsa_state=dsa_r)
                nll_c, _ = mlx_chunked_supervised_nll_sum(
                    hc_out, yc, lambda x: model.head(x).astype(mx.float32), chunk_tokens=config.ce_chunk_tokens
                )
                nll_r, _ = mlx_chunked_supervised_nll_sum(
                    hr_out, yr, lambda x: model.head(x).astype(mx.float32), chunk_tokens=config.ce_chunk_tokens
                )
                logits = float(config.dpo_beta) * (((-nll_c) - (-nll_r)) - (rc - rr))
                return mx.logaddexp(mx.array(0.0, dtype=mx.float32), -logits)

            vg_dpo = nn.value_and_grad(self.container, partial(_dpo_loss, self.container))
            for pair in valid_pairs:
                ec, er = pair["chosen"], pair["rejected"]
                sc = self._load_cached_wide_streams(cache, ec.cache_key)
                sr = self._load_cached_wide_streams(cache, er.cache_key)
                dsa_c = self._load_dsa_sidecar(cache, ec.cache_key)
                dsa_r = self._load_dsa_sidecar(cache, er.cache_key)
                rc_opt = cache.get_ref_logprob(ec.cache_key, labels=ec.labels)
                rr_opt = cache.get_ref_logprob(er.cache_key, labels=er.labels)
                if rc_opt is None or rr_opt is None:
                    self.cache_reference_logprobs([ec, er], cache, chunk_tokens=config.ce_chunk_tokens)
                    rc_opt = cache.get_ref_logprob(ec.cache_key, labels=ec.labels)
                    rr_opt = cache.get_ref_logprob(er.cache_key, labels=er.labels)
                    if rc_opt is None or rr_opt is None:
                        raise RuntimeError("Missing DPO reference logprobs for Mistral 5 pair")
                loss_mx, grads = vg_dpo(sc, ec.labels, dsa_c, sr, er.labels, dsa_r, rc_opt, rr_opt)
                mx.eval(loss_mx, grads)
                total_loss += float(loss_mx.item()) / float(denom)
                total_tokens += ec.supervised_tokens + er.supervised_tokens
                acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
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

            def _sft_loss(
                streams_in: Any,
                sup_idx: np.ndarray,
                y_sup: np.ndarray,
                tok_weights: np.ndarray,
                doc_weight: float,
                dsa_side: dict[str, Any] | None,
            ) -> Any:
                h_out = self._forward_suffix_readout(streams_in, use_ckpt=use_ckpt, dsa_state=dsa_side)
                ce_val = self._chunked_weighted_fp32_ce(
                    h_out,
                    sup_idx,
                    y_sup,
                    tok_weights,
                    chunk_tokens=config.ce_chunk_tokens,
                )
                return ce_val * float(doc_weight)

            def _eager_layerwise_sft_step(
                streams_in: Any,
                sup_idx: np.ndarray,
                y_sup: np.ndarray,
                tok_weights: np.ndarray,
                doc_weight: float,
                dsa_side: dict[str, Any] | None,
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

                # 2. Eager chunk-by-chunk FP32 lm_head cross-entropy forward + backward (`<= 256` tokens/chunk).
                h_final = h
                h_readout = mx.stop_gradient(self._call_readout_wide_streams(h_final).astype(mx.float32))
                mx.eval(h_readout)
                mx.synchronize()
                seq_l = int(h_readout.shape[1])
                d_out = int(h_readout.shape[2])
                shift_h = h_readout[:, :-1, :].reshape(seq_l - 1, d_out)
                step_ce = max(16, int(config.ce_chunk_tokens))
                doc_w_f = float(doc_weight)
                head_mod = self.container.head
                loss_acc, grad_shift_f32 = fast_head_ce_loss_and_grad(
                    shift_h,
                    sup_idx,
                    y_sup,
                    tok_weights,
                    head_mod,
                    doc_weight=doc_w_f,
                    chunk_tokens=step_ce,
                )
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

                return loss_acc, {"blocks_group": {"blocks": blk_grads_list}}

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
                    if vg_sft is None:
                        for _attempt in range(3):
                            try:
                                loss_val, grads = _eager_layerwise_sft_step(
                                    streams_mx, sup_idx, y_sup, tok_weights, doc_w, dsa_side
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
                    else:
                        loss_mx, grads = vg_sft(streams_mx, sup_idx, y_sup, tok_weights, doc_w, dsa_side)
                        mx.eval(loss_mx, grads)
                        total_loss += float(loss_mx.item()) / float(denom)
                    total_tokens += int(len(sup_idx))
                    acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
            finally:
                if pf is not None:
                    pf.close()

        grad_norm_val = 0.0
        if acc_grads is not None:
            use_cpu_opt = (
                not config.train_full_suffix
                and not on_mlx_cuda()
                and os.environ.get("LAYERSTREAM_CPU_OPTIM", "0").strip().lower() in ("1", "true", "yes", "on")
            )
            opt_stream = mx.cpu if use_cpu_opt else mx.default_device()
            teleport_stats: dict[str, Any] | None = None
            with mx.stream(opt_stream):
                mean_grads = tree_map(lambda g: g / float(denom), acc_grads)
                has_bg = "blocks_group" in mean_grads
                blk_grads = mean_grads.get("blocks_group", mean_grads)
                if blk_grads and tree_flatten(blk_grads) and lr > 0.0:
                    clipped, gnorm = optim.clip_grad_norm(blk_grads, max_norm=config.max_grad_norm)
                    mx.eval(gnorm)
                    grad_norm_val = float(gnorm.item())
                    if not math.isfinite(grad_norm_val):
                        raise ValueError(f"Non-finite Mistral 5 gradient norm at step {step}: {grad_norm_val}")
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
    def evaluate_nll(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        chunk_tokens: int = 256,
        adapter_enabled: bool = True,
        track_questions: bool = False,
        loop_depth: int | None = None,
    ) -> dict[str, Any]:
        mx = self.mx
        passes = max(1, int(loop_depth or 1)) if adapter_enabled else 1
        self._set_adapters_enabled(adapter_enabled)
        total_nll = 0.0
        total_sup = 0
        questions: list[dict[str, Any]] = []
        use_pf = os.environ.get("LAYERSTREAM_PREFETCH_CACHE", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        pf = BoundaryCachePrefetcher(cache, [ex.cache_key for ex in examples]) if use_pf else None
        try:
            for ex in examples:
                streams = self._load_cached_wide_streams(cache, ex.cache_key, prefetcher=pf)
                dsa_side = self._load_dsa_sidecar(cache, ex.cache_key)
                h_out = self._forward_suffix_readout(streams, use_ckpt=False, dsa_state=dsa_side)
                matches: list[bool] | None = [] if (track_questions and len(questions) < 32) else None
                nll_sum, n_sup = fast_head_supervised_nll_sum(
                    h_out,
                    ex.labels,
                    self.container.head,
                    chunk_tokens=chunk_tokens,
                    matches=matches,
                )
                mx.eval(nll_sum)
                loss_val = float(nll_sum.item())
                total_nll += loss_val
                total_sup += n_sup
                if matches is not None:
                    questions.append(
                        {
                            "nll": round(loss_val / max(1, n_sup), 6),
                            "exact": bool(matches) and all(matches),
                        }
                    )
        finally:
            if pf is not None:
                pf.close()
            self._set_adapters_enabled(True)

        mean_nll = total_nll / max(1, total_sup)
        return {
            **({"questions": questions} if questions else {}),
            "nll": round(mean_nll, 6),
            "perplexity": round(math.exp(min(20.0, mean_nll)), 4),
            "supervised_tokens": total_sup,
            "adapter_enabled": adapter_enabled,
            "loop_depth": passes,
        }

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
        from mlx.utils import tree_flatten, tree_unflatten

        mx = self.mx
        dp = Path(donor_path).expanduser()
        cand_files: list[Path] = []
        if dp.is_file():
            cand_files.append(dp)
        elif dp.is_dir():
            for fname in ("trainable.safetensors", "adapters.safetensors", "adapter.safetensors"):
                if (dp / fname).is_file():
                    cand_files.append(dp / fname)

        donor_tensors: dict[str, Any] = {}
        for cf in cand_files:
            donor_tensors.update(mx.load(str(cf.resolve())))

        # Map canonical `layers.{L}.{sub}.lora_{a,b}` or `model.layers.{L}.{sub}.lora_{a,b}` to container paths
        for lidx, subpath, mod in self._iter_lora_submodules():
            rel_idx = lidx - self.boundary_layer
            leaf = f".{subpath}" if subpath else ""
            dest_base = f"blocks_group.blocks.{rel_idx}{leaf}"
            canon = str(getattr(mod, "canonical_prefix", "") or "")
            candidates: list[str] = []
            if canon:
                candidates.append(f"model.{canon}" if not canon.startswith("model.") else canon)
                candidates.append(canon)
                if canon.startswith("layers."):
                    candidates.append(f"blocks.{canon[len('layers.'):]}")
            candidates.extend([f"model.layers.{lidx}{leaf}", f"layers.{lidx}{leaf}", f"blocks.{lidx}{leaf}"])
            for src_base in candidates:
                for factor in ("lora_a", "lora_b"):
                    src_k = f"{src_base}.{factor}"
                    if src_k in donor_tensors:
                        donor_tensors[f"{dest_base}.{factor}"] = donor_tensors[src_k]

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
            trainable_flat = {k: v for k, v in tree_flatten(self.container.trainable_parameters())}
            if trainable_flat:
                mx.save_safetensors(str(tmp_dir / "trainable.safetensors"), trainable_flat)

            lora_tensors = self._collect_canonical_lora_tensors()
            if lora_tensors:
                mx.save_safetensors(str(tmp_dir / "adapters.safetensors"), lora_tensors)

            if self.lora_optimizer is not None and self.lora_optimizer.state:
                opt_flat = {
                    f"lora.{k}": v
                    for k, v in tree_flatten(self.lora_optimizer.state)
                    if isinstance(v, mx.array)
                }
                if opt_flat:
                    mx.save_safetensors(str(tmp_dir / "optimizer.safetensors"), opt_flat)
            if self._geometry is not None and self._geometry.active:
                self._geometry.save(tmp_dir / "geometry_state.npz")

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
        trainable_path = (ckpt_dir / "trainable.safetensors").resolve()
        adapters_path = (ckpt_dir / "adapters.safetensors").resolve()
        opt_path = (ckpt_dir / "optimizer.safetensors").resolve()

        if trainable_path.is_file():
            loaded_tr = mx.load(str(trainable_path))
            self.container.update(tree_unflatten(list(loaded_tr.items())))
        elif adapters_path.is_file():
            self.warmstart_weights(adapters_path)

        if opt_path.is_file() and self.lora_optimizer is not None:
            loaded_opt = mx.load(str(opt_path))
            sub_items = [
                (k[len("lora.") :], v) for k, v in loaded_opt.items() if k.startswith("lora.")
            ]
            if sub_items:
                self.lora_optimizer.state = tree_unflatten(sub_items)

        mx.eval(
            self.container.parameters(),
            self.lora_optimizer.state if self.lora_optimizer is not None else [],
        )
        geom_path = (ckpt_dir / "geometry_state.npz").resolve()
        if geom_path.is_file() and self._geometry is not None:
            self._geometry.load(geom_path)
        return json.loads((ckpt_dir / "state.json").read_text())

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
        sorted_keys = sorted(target_paths) if target_paths else normalize_mistral5_lora_targets(config.target_modules)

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
                    "layers_to_transform": sorted(layer_set),
                },
                indent=2,
            )
        )
        (sushi_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "format": "layerstream-sushi-wide1",
                    "arch": "mistral5",
                    "base_model": config.model,
                    "boundary_layer": self.boundary_layer,
                    "rank": config.lora_rank,
                    "alpha": config.lora_alpha,
                    "scale": scale_val,
                },
                indent=2,
            )
        )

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
