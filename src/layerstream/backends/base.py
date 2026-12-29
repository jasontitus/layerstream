"""Abstract streaming execution backend contract for Apple Silicon (MLX) and Linux/CUDA (PyTorch)."""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import re
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from ..config import RunConfig, resolve_model_spec
from ..data import TokenizedExample
from ..loss import DpoScoringSpec
from ..quant_cache import PackedBoundaryCache, ReferenceContextHandle, token_row_key


def warmstart_files(donor_path: str | Path, *, layout: str, include_workspace: bool = False) -> list[Path]:
    """Use the same file selection and precedence for loading and reference identity."""
    root = Path(donor_path).expanduser()
    if root.is_file():
        return [root]
    if layout == "torch":
        formats = ("adapter_model", "adapter", "adapters")
        names = (*formats, *(f"{folder}/{name}" for folder in ("peft", "mlx_adapter", "sushi_adapter")
                             for name in formats))
    else:
        names = ("adapters", "adapter", "mlx_adapter/adapters", "sushi_adapter/adapter",
                 "adapter_model", "peft/adapter_model")
    # Never combine alternate exports or fill holes in an absolute adapter with relative blocks.
    primary = next((p for name in names if (p := root / f"{name}.safetensors").is_file()), None)
    if primary and not include_workspace:
        return [primary]
    files = [primary] if primary else []
    for name in ("trainable", "loop", "sushi_adapter/loop", "mlx_adapter/loop", "peft/loop"):
        path = root / f"{name}.safetensors"
        if path.is_file():
            files.append(path)
            break
    if not files:
        raise FileNotFoundError(f"No donor safetensors checkpoint found at {root}")
    return files


_RELATIVE_BLOCK = "blocks_group.blocks."
_BOUNDARY_KEY = "layerstream.boundary_layer"


def warmstart_metadata(boundary_layer: int) -> dict[str, str]:
    """Keep the source origin in the same artifact as its relative tensors."""
    return {_BOUNDARY_KEY: str(boundary_layer)}


def _absolute_name(name: str, boundary: int) -> str:
    if name.startswith(_RELATIVE_BLOCK):
        index, _, suffix = name[len(_RELATIVE_BLOCK):].partition(".")
        if not re.fullmatch(r"0|[1-9][0-9]*", index) or not suffix:
            raise ValueError(f"Malformed relative donor key: {name}")
        return f"model.layers.{boundary + int(index)}.{suffix}"
    if name.startswith(("layers.", "blocks.")):
        return "model.layers." + name.split(".", 1)[1]
    return name.removeprefix("base_model.model.")


def _warmstart_mapping(donor_path: str | Path, layout: str, include_workspace: bool):
    """Project each selected tensor onto an absolute site, before any policy mutation."""
    from safetensors import safe_open

    seen = set()
    files = warmstart_files(donor_path, layout=layout, include_workspace=include_workspace)
    for i, path in enumerate(files):
        with safe_open(path, framework="np") as donor:
            keys = donor.keys()
            if i and path.name == "trainable.safetensors":
                # A looped MLX checkpoint keeps the workspace only in trainable.
                keys = [k for k in keys if k.startswith("workspace_entry.")]
            boundary = 0
            if any(k.startswith(_RELATIVE_BLOCK) for k in keys):
                origin = (donor.metadata() or {}).get(_BOUNDARY_KEY, "")
                if not re.fullmatch(r"0|[1-9][0-9]*", origin):
                    raise ValueError(f"Relative donor {path} requires embedded boundary metadata")
                boundary = int(origin)
                state = path.parent / "state.json"
                if state.is_file():
                    signature = json.loads(state.read_text()).get("structural_signature", {})
                    if signature.get("boundary_layer", boundary) != boundary:
                        raise ValueError("Conflicting donor boundary metadata")
                if any(k.startswith(("model.layers.", "layers.", "blocks.", "base_model.model.")) for k in keys):
                    raise ValueError("Ambiguous mixture of absolute and relative donor layers")
            mapping = {}
            for raw in sorted(keys):
                name = _absolute_name(raw, boundary)
                if path.name == "loop.safetensors" and not name.startswith("workspace_entry."):
                    name = f"workspace_entry.{name}"
                # Normalize PEFT and MLX/Sushi aliases before detecting duplicate assignments.
                peft = re.search(r"\.lora_([AB])(?:\.weight)?$", name)
                if peft:
                    name = name[:peft.start()] + ".lora_" + peft[1].lower()
                if name in seen:
                    raise ValueError(f"Ambiguous warmstart donor mapping for {name}")
                seen.add(name)
                transpose = name.endswith((".lora_a", ".lora_b")) and bool(peft) != (layout == "torch")
                mapping[raw] = (name, transpose)
        if mapping:
            yield path, mapping


def load_warmstart(donor_path: str | Path, layout: str, load: Callable, *, include_workspace: bool) -> dict[str, Any]:
    tensors = {}
    for path, mapping in _warmstart_mapping(donor_path, layout, include_workspace):
        loaded = load(str(path.resolve()))
        for raw, (name, transpose) in mapping.items():
            value = loaded[raw]
            tensors[name] = value.T if transpose else value
    return tensors


def warmstart_mlx_weights(backend, donor_path: str | Path, *, layout: str,
                          canonical_paths: dict[str, str] | None = None) -> dict[str, Any]:
    from mlx.utils import tree_flatten, tree_unflatten

    donor = load_warmstart(donor_path, layout, backend.mx.load,
                           include_workspace=layout == "mlx" and backend.workspace_entry is not None)
    updates = []
    missing = []
    mismatches = []
    for key, current in tree_flatten(backend.container.trainable_parameters()):
        name = _absolute_name(key, backend.boundary_layer)
        if canonical_paths:
            module, _, factor = name.rpartition(".")
            if module in canonical_paths:
                alias = f"{canonical_paths[module]}.{factor}"
                if alias != name and alias in donor:
                    if name in donor:
                        raise ValueError(f"Ambiguous warmstart donor mapping for {name}")
                    name = alias
        value = donor.get(name)
        if value is None:
            missing.append(name)
        elif value.shape != current.shape:
            mismatches.append(f"{name}: donor={value.shape} vs model={current.shape}")
        else:
            updates.append((key, value.astype(current.dtype)))

    if any(name.startswith("model.layers.") for name in missing) or mismatches:
        raise ValueError(f"Incomplete warmstart donor: missing={missing[:4]}, shape mismatches={mismatches[:4]}")
    if updates:
        backend.container.update(tree_unflatten(updates))
        backend.mx.eval(backend.container.parameters())
    return {"copied": len(updates), "skipped_missing": len(missing), "skipped_shape_mismatch": mismatches}


def reference_adapter_digest(cfg: RunConfig, *, boundary_layer: int | None = None) -> str:
    """Bind tensor bytes and their source-to-absolute mapping to this target suffix."""
    from . import resolve_backend_name

    layout = resolve_backend_name(cfg.backend)
    if layout == "mlx" and resolve_model_spec(cfg.model).model_type == "mistral5":
        layout = "mistral5"
    target = cfg.boundary_layer if boundary_layer is None else boundary_layer
    scale = cfg.lora_alpha / cfg.lora_rank if cfg.lora_rank else 0.0
    identity = [layout, target, scale, sorted(cfg.target_modules), cfg.lora_layers,
                cfg.freeze_readout_layers, cfg.train_full_suffix, cfg.objective, cfg.loop_core_span]
    digest = hashlib.sha256(json.dumps(identity, allow_nan=False).encode())
    for path, mapping in _warmstart_mapping(cfg.warmstart_from, layout, cfg.objective == "looped_sft"):
        # Read raw slices, including BF16, without materializing another adapter in RAM.
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(size))
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as buf:
                for raw, assignment in mapping.items():
                    meta = header[raw]
                    lo, hi = meta["data_offsets"]
                    digest.update(json.dumps([raw, assignment, meta["shape"], meta["dtype"], hi - lo]).encode())
                    digest.update(memoryview(buf)[8 + size + lo:8 + size + hi])
    return digest.hexdigest()


def reference_row(ex: TokenizedExample, ctx: ReferenceContextHandle) -> dict[str, Any]:
    return dict(labels=ex.labels, span_mask=ex.span_mask, think_end_ids=ex.think_end_ids, ctx=ctx)


class StreamingBackend(ABC):
    """Common layer-streaming pre-cache, suffix training, evaluation, and adapter export interface."""

    name: str = "base"

    @abstractmethod
    def precache_prefix(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        boundary_layer: int,
        *,
        purge_during_stream: bool = False,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Stream frozen prefix layers `0 .. boundary_layer-1` one layer at a time and populate `cache`."""

    @abstractmethod
    def setup_suffix(
        self,
        boundary_layer: int,
        config: RunConfig,
    ) -> dict[str, Any]:
        """Materialize only suffix layers `boundary_layer .. N-1` + `norm` + `lm_head` and attach adapters."""

    def checkpoint_tensors(self) -> dict[str, Any]:
        """Exact names and shapes required to restore the policy, not just its LoRA sites."""
        raise NotImplementedError

    def checkpoint_geometry(self) -> dict[str, list[int]]:
        return {k: list(v.shape) for k, v in self.checkpoint_tensors().items()}

    def _checkpoint_components(self, directory: Path, *, digest: bool = True) -> dict[str, Any]:
        """Derive requirements from the live backend, never from which files survived."""
        torch = self.name == "torch"
        layout = self._optimizer_layout()
        geom = self._geometry
        components = {
            "weights": {"file": "adapter.safetensors" if torch else "trainable.safetensors"},
            "optimizer": {"file": "optimizer.pt" if torch else "optimizer.safetensors",
                          "layout": layout} if layout else None,
            "geometry": {"file": "geometry_state.npz", "eigen_swa": geom.eigen_swa_enabled,
                         "rank_teleport": geom.rank_teleport_enabled, "restore_rms": geom.restore_rms}
                        if geom is not None and geom.active else None,
        }
        for component, spec in components.items():
            if spec is None:
                continue
            path = directory / spec["file"]
            if not path.is_file():
                raise ValueError(f"Missing checkpoint {component}: {path}")
            if digest:
                with path.open("rb") as stream:
                    spec["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        return components

    def _save_checkpoint_state(self, directory: Path, metadata: dict[str, Any]) -> None:
        self._save_optimizer(directory)
        if self._geometry is not None and self._geometry.active:
            self._geometry.save(directory / "geometry_state.npz")
        state = dict(metadata, checkpoint_components=self._checkpoint_components(directory))
        (directory / "state.json").write_text(json.dumps(state, indent=2))

    def _read_geometry(self, path: Path, step: int | None):
        from copy import copy
        from zipfile import BadZipFile

        import numpy as np

        from ..eigen_swa import _split_mlx_lora_key, _split_peft_lora_key, is_gate_or_vector_param

        # Validate the original state before horizon extension can discard stale EMAs.
        geom = copy(self._geometry)
        torch = self.name == "torch"
        params = self._named_trainable_params() if torch else self.checkpoint_tensors()
        split = _split_peft_lora_key if torch else _split_mlx_lora_key
        geom.ema, geom.rms_sq, geom.grad_sq_a, geom.grad_sq_b = {}, {}, {}, {}
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = data["__meta__"]
                if (meta.dtype != np.int64 or meta.shape not in ((2,), (3,)) or (meta < 0).any()
                        or (step is not None and (meta > step).any())):
                    raise ValueError("Invalid counters")
                geom.ema_updates, geom.teleport_count = map(int, meta[:2])
                geom.last_ema_step = int(meta[2]) if meta.size == 3 else 0
                if ((geom.ema_updates and not geom.eigen_swa_enabled)
                        or (geom.teleport_count and not geom.rank_teleport_enabled)
                        or (meta.size == 3 and (bool(geom.ema_updates) != bool(geom.last_ema_step)
                                                or geom.ema_updates > geom.last_ema_step))):
                    raise ValueError("Incompatible counters")
                files = set(data.files)
                expected = {}
                for key, param in params.items():
                    shape = tuple(param.shape)
                    part = split(key)
                    if geom.ema_updates:
                        expected[f"ema::{key}"] = (geom.ema, shape, np.float32)
                        if geom.restore_rms and not part and not is_gate_or_vector_param(key, shape):
                            expected[f"rms::{key}"] = (geom.rms_sq, (*shape[:-1], 1), np.float32)
                    if geom.rank_teleport_enabled and part and part[1].lower() == "a":
                        site = part[0]
                        if f"ga::{site}" in files or f"gb::{site}" in files:
                            rank = shape[0 if torch else 1]
                            expected[f"ga::{site}"] = (geom.grad_sq_a, (rank,), np.float64)
                            expected[f"gb::{site}"] = (geom.grad_sq_b, (rank,), np.float64)
                if files != {"__meta__", *expected} or len(files) != len(data.files):
                    raise ValueError("Incompatible tensor keys")
                for name, (target, shape, dtype) in expected.items():
                    value = data[name]
                    if (value.shape != shape or value.dtype != dtype or not np.isfinite(value).all()
                            or (target is not geom.ema and (value < 0).any())):
                        raise ValueError(f"Invalid tensor {name}")
                    target[name.split("::", 1)[1]] = value
        except (BadZipFile, EOFError, OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid checkpoint geometry: {path}: {exc}") from exc
        geom._reset_stale_ema_if_needed()
        return geom

    def _read_checkpoint(self, directory: Path):
        from safetensors import SafetensorError, safe_open

        path = directory / ("adapter.safetensors" if self.name == "torch" else "trainable.safetensors")
        expected = self.checkpoint_tensors()
        if not expected or not path.is_file():
            raise ValueError(f"Missing checkpoint weights: {path}")
        dtypes = {"float16": "F16", "float32": "F32", "float64": "F64", "bfloat16": "BF16"}
        try:
            with safe_open(path, framework="np") as stored:
                if set(stored.keys()) != expected.keys():
                    raise ValueError(f"Incomplete checkpoint or changed trainable keys/shapes: {path}")
                for key, tensor in expected.items():
                    item = stored.get_slice(key)
                    if item.get_shape() != list(tensor.shape):
                        raise ValueError(f"Changed checkpoint trainable keys/shapes: {key}")
                    if item.get_dtype() != dtypes.get(str(tensor.dtype).rsplit(".", 1)[-1]):
                        raise ValueError(f"Changed checkpoint weight dtype: {key}")
        except SafetensorError as exc:
            raise ValueError(f"Invalid checkpoint weights: {path}") from exc

        state = json.loads((directory / "state.json").read_text())
        has_manifest = "checkpoint_components" in state
        if not has_manifest and state.get("structural_signature", {}).get("sig_version", 1) >= 3:
            raise ValueError("Missing checkpoint_components manifest")
        # Historical writers omitted hashes, but still require all configured state.
        components = self._checkpoint_components(directory, digest=has_manifest)
        if has_manifest and state["checkpoint_components"] != components:
            raise ValueError("Damaged or incompatible checkpoint components (weights, optimizer or geometry)")
        step = state.get("step")
        optimizer = geometry = None
        if components["optimizer"]:
            optimizer = self._read_optimizer(directory / components["optimizer"]["file"], state)
        elif (directory / ("optimizer.pt" if self.name == "torch" else "optimizer.safetensors")).exists():
            raise ValueError("Unexpected checkpoint optimizer state")
        if components["geometry"]:
            geometry = self._read_geometry(directory / components["geometry"]["file"], step)
        elif (directory / "geometry_state.npz").exists():
            raise ValueError("Unexpected checkpoint geometry state")
        return path, state, optimizer, geometry

    def validate_checkpoint(self, directory: Path) -> Path:
        return self._read_checkpoint(directory)[0]

    def scoring_fingerprint(self, cfg: RunConfig) -> dict[str, Any]:
        """Fingerprint the materialized suffix, not the planner's requested quantization."""
        raise NotImplementedError

    def configure_references(self, cfg: RunConfig, ctx: ReferenceContextHandle) -> None:
        spec = DpoScoringSpec.from_config(cfg)
        if (ctx.ref_source, ctx.norm, ctx.span_shares) != (cfg.dpo_ref_source, cfg.dpo_norm, spec.span_shares):
            raise ValueError("DPO scoring and reference contexts differ")
        if ctx.ref_source == "warmstart" and (
            cfg.train_full_suffix or reference_adapter_digest(cfg, boundary_layer=self.boundary_layer) != ctx.ref_adapter_digest
        ):
            raise ValueError("Warmstart reference donor changed or cannot be restored")
        self._reference_config = cfg
        self._reference_spec = spec
        self._reference_context = ctx

    @contextmanager
    def _reference_policy(self):
        cfg = self._reference_config
        if self._reference_spec.ref_source == "stock":
            yield False
            return
        expected = self._reference_context.ref_adapter_digest
        if cfg.train_full_suffix or reference_adapter_digest(cfg, boundary_layer=self.boundary_layer) != expected:
            raise ValueError("Warmstart reference donor changed or cannot be restored")
        snapshot = self.snapshot_trainable_weights()
        if not snapshot:
            raise ValueError("Cannot isolate the warmstart reference without a policy snapshot")
        try:
            audit = self.warmstart_weights(cfg.warmstart_from)
            if (not audit["copied"] or audit["skipped_missing"] or audit["skipped_shape_mismatch"]
                    or reference_adapter_digest(cfg, boundary_layer=self.boundary_layer) != expected):
                raise ValueError("Incomplete or changed warmstart reference donor")
            yield True
        finally:
            self.restore_trainable_weights(snapshot)

    def cache_reference_logprobs(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        chunk_tokens: int = 256,
    ) -> int:
        """Score misses under one immutable policy, including after checkpoint restore."""
        ctx = self._reference_context
        # A repeated chosen continuation needs one forward, even if several pairs use it.
        missing = []
        seen = set()
        for ex in examples:
            if cache.get_ref_logprob(ex.cache_key, **reference_row(ex, ctx)) is not None:
                continue
            identity = (ex.cache_key, token_row_key(ex.labels))
            if ctx.norm == "span":
                identity += (token_row_key(ex.span_mask) if ex.span_mask is not None else None, ex.think_end_ids)
            if identity not in seen:
                seen.add(identity)
                missing.append(ex)
        if not missing:
            return 0
        with self._reference_policy() as enabled:
            result = self.evaluate_nll(
                missing, cache, chunk_tokens=chunk_tokens, adapter_enabled=enabled,
                return_per_example=True, scoring_spec=self._reference_spec,
            )
            rows = result["row_nlls"]
            if len(rows) != len(missing) or any(
                r.get("dpo_score") is None or not math.isfinite(r["dpo_score"]) for r in rows
            ):
                raise ValueError("Missing or nonfinite DPO reference scores")
            for ex, row in zip(missing, rows, strict=True):
                cache.set_ref_logprob(ex.cache_key, row["dpo_score"], **reference_row(ex, ctx))
        return len(missing)

    def reference_scores(
        self, examples: list[TokenizedExample], cache: PackedBoundaryCache, *, chunk_tokens: int
    ) -> list[float]:
        def read():
            return [cache.get_ref_logprob(ex.cache_key, **reference_row(ex, self._reference_context))
                    for ex in examples]

        scores = read()
        if None in scores:
            if self._reference_config.train_full_suffix:
                raise ValueError("Missing frozen reference after full-suffix training began")
            self.cache_reference_logprobs(examples, cache, chunk_tokens=chunk_tokens)
            scores = read()
        if any(s is None or not math.isfinite(s) for s in scores):
            raise ValueError("Missing or nonfinite DPO reference scores")
        return scores

    @abstractmethod
    def train_step(
        self,
        batch: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        step: int,
        total_steps: int,
        config: RunConfig,
    ) -> dict[str, Any]:
        """Execute one optimizer update (with gradient accumulation) on pre-cached boundary states."""

    @abstractmethod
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
        """Compute exact token-weighted NLL and perplexity over held-out cached boundary states."""

    def evaluate_multi_depth_nll(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        depths: list[int],
        *,
        chunk_tokens: int = 256,
        cached_stock_t1: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Share the pass chain `p = 0..max(depths)-1` across depths (`final_states_multi` + `stock_t1_cache`)."""
        by_depth: dict[str, Any] = {}
        for d in sorted(set(int(x) for x in depths)):
            if d == 1 and cached_stock_t1 is not None:
                by_depth["1"] = cached_stock_t1
            else:
                by_depth[str(d)] = self.evaluate_nll(
                    examples, cache, chunk_tokens=chunk_tokens, adapter_enabled=(d > 1), loop_depth=d
                )
        return {"by_depth": by_depth, "anchor_only_t2": None}

    def warmstart_weights(self, donor_path: str | Path) -> dict[str, Any]:
        """Load matching tensors from a donor checkpoint, logging copied vs skipped tensors loudly."""
        return {"copied": 0, "skipped_missing": 0, "skipped_shape_mismatch": []}

    def eigen_swa_ready(self) -> bool:
        """Return True when trailing Eigen-SWA statistics are populated for readout."""
        return False

    def snapshot_trainable_weights(self) -> dict[str, Any]:
        """Capture an in-memory copy of current trainable parameters before readout transforms."""
        return {}

    def restore_trainable_weights(self, snapshot: dict[str, Any]) -> None:
        """Restore trainable parameters from a snapshot captured by `snapshot_trainable_weights`."""

    def apply_eigen_swa(self) -> dict[str, Any]:
        """Apply zero-FLOP Curvature-Conditioned Eigen-SWA in-place and return telemetry."""
        return {"applied": False}

    @abstractmethod
    def generate_text(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        adapter_enabled: bool = True,
    ) -> list[int]:
        """Stream-capable greedy/sampled generation for base-vs-adapter side-by-side comparison."""

    @abstractmethod
    def save_checkpoint(self, ckpt_dir: Path, metadata: dict[str, Any]) -> None:
        """Atomically persist trainable adapter/loop/suffix weights and optimizer state."""

    @abstractmethod
    def load_checkpoint(self, ckpt_dir: Path) -> dict[str, Any]:
        """Restore trainable weights and optimizer state for exact continuation."""

    @abstractmethod
    def export_adapters(self, export_dir: Path, config: RunConfig) -> dict[str, Any]:
        """Export standard HuggingFace PEFT (`adapter_model.safetensors`), MLX-LM, and Sushi formats."""

    @abstractmethod
    def active_memory_gb(self) -> float:
        """Return currently allocated accelerator / process memory in GiB."""
