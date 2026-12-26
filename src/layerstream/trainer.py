"""End-to-end LayerStream Training, Pre-Caching, Safe-Stop, Resume, and Evaluation Orchestrator.

Integrates all cross-repo training & evaluation optimizations:
- Preflight schedule/readout/UMA-cache auditor (`audit_training_configuration`).
- Decoupled prime-offset RNG streams & independent-cursor `TokenBudgetScheduler` (`--pass-tokens`).
- `stock_t1_cache` + `evaluate_multi_depth_nll` (`final_states_multi` + `anchor_only` `state_gain`).
- Structural `--resume` parity check, loud `--warmstart-from` tensor audit, final-step validation,
  and full `MANIFEST.json` provenance recording (`REVIEW_2026-12-05.md` §5, §7, §8.5).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import __version__
from .backends import create_backend
from .config import RunConfig, resolve_model_spec
from .data import PreparedDataset, SimpleTokenizerAdapter, TokenizedExample, prepare_dataset
from .evaluator import (
    build_engine_launch_commands,
    run_builtin_evaluation,
    run_external_engine_evaluation,
)
from .hardware import FitPlan, detect_hardware, plan_training_fit
from .optimizations import TokenBudgetScheduler, audit_training_configuration
from .quant_cache import PackedBoundaryCache, acquire_cache_lock, default_shared_cache_dir
from .telemetry import Sampler


def _atomic_write_json(path: Path, payload: Any, *, fsync: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _structural_signature(cfg: RunConfig, boundary_k: int) -> dict[str, Any]:
    """Structural invariants that must match across `--resume` (`REVIEW` §5.3 & §13.3)."""
    return {
        "objective": cfg.objective,
        "boundary_layer": int(boundary_k),
        "lora_rank": int(cfg.lora_rank),
        "lora_alpha": float(cfg.lora_alpha),
        "target_modules": sorted(cfg.target_modules),
        **({"lora_layers": cfg.lora_layers} if cfg.lora_layers is not None else {}),
        "freeze_readout_layers": int(cfg.freeze_readout_layers),
        "loop_core_span": cfg.loop_core_span,
        "delta_rms_match": bool(cfg.delta_rms_match),
        "train_full_suffix": bool(cfg.train_full_suffix),
        **({"pack_bfd": True} if getattr(cfg, "pack_bfd", False) else {}),
        **({"span_shares": cfg.span_shares} if getattr(cfg, "span_shares", None) is not None else {}),
    }


def _validation_key(cfg: RunConfig, rows: list[TokenizedExample], binding: dict, backend: str) -> str:
    """A token cache hit alone says nothing about the supervised mask or question order."""
    context = [binding, backend, cfg.model, cfg.quant_mode, cfg.rco_target_bpw,
               cfg.cache.cache_dtype, cfg.cache.group_size, cfg.ce_chunk_tokens]
    digest = hashlib.sha256(json.dumps(context, sort_keys=True).encode())
    for ex in rows:
        digest.update(json.dumps([ex.cache_key, ex.labels], separators=(",", ":")).encode())
    return digest.hexdigest()


def _collect_provenance(cfg: RunConfig, dataset: PreparedDataset, out_dir: Path) -> dict[str, Any]:
    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(out_dir), stderr=subprocess.DEVNULL, text=True, timeout=1.5
        ).strip()
    except Exception:
        pass

    row_keys_concat = "\n".join(ex.cache_key for ex in (dataset.train + dataset.val))
    rows_sha256 = hashlib.sha256(row_keys_concat.encode()).hexdigest()

    import importlib.metadata

    versions: dict[str, str] = {"layerstream": __version__, "python": platform.python_version()}
    for dist_name in ("torch", "transformers", "accelerate", "peft", "mlx", "mlx-lm", "safetensors"):
        try:
            versions[dist_name] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue

    return {
        "git_commit": git_sha,
        "argv": list(sys.argv),
        "versions": versions,
        "rows_digest_sha256": rows_sha256,
        "train_rows": len(dataset.train),
        "val_rows": len(dataset.val),
        "config": cfg.to_dict(),
    }


class ExternalTrackerBridge:
    """Zero-hard-dependency bridge for `trackio` (HuggingFace local dashboard) or `wandb`."""

    def __init__(self, tracker_kind: str, project: str, config_dict: dict[str, Any]):
        self.kind = tracker_kind.strip().lower()
        self._mod: Any = None
        if self.kind in ("trackio", "wandb"):
            try:
                self._mod = __import__(self.kind)
                self._mod.init(project=project, config=config_dict)
            except Exception:
                self._mod = None

    def log(self, data: dict[str, Any], step: int | None = None) -> None:
        if self._mod is not None:
            try:
                if step is not None:
                    self._mod.log(data, step=step)
                else:
                    self._mod.log(data)
            except Exception:
                pass

    def finish(self) -> None:
        if self._mod is not None and hasattr(self._mod, "finish"):
            try:
                self._mod.finish()
            except Exception:
                pass


@contextmanager
def _cache_access(directory: Path, require_cache: bool):
    """Acquire shared (`LOCK_SH`) or exclusive (`LOCK_EX`) non-blocking cache lock on `<cache_dir>/.writer.lock`."""
    if require_cache:
        for name in ("binding.json", "index.json"):
            if not (directory / name).is_file():
                raise FileNotFoundError(f"Missing boundary cache file {directory / name}")
        with acquire_cache_lock(directory, exclusive=False, blocking=False):
            yield
        return
    with acquire_cache_lock(directory, exclusive=True, blocking=False, producer_scope=True):
        yield


def _fast_shard_sample_sha256(path: Path, size: int) -> str:
    """Hash first 8 KiB (safetensors header + initial tensor bytes) + final 4 KiB to catch `cp -p` swaps in <0.2ms."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        head = f.read(8192)
        h.update(head)
        if size > 8192:
            tail_off = max(8192, size - 4096)
            f.seek(tail_off)
            h.update(f.read(4096))
    return h.hexdigest()[:24]


def _check_local_weights(cache, streamer, *, allow_write: bool = True):
    """Catch in-place or `cp -p` local checkpoint changes without hashing multi-GB shards end-to-end."""
    marker = cache.dir / "source_files.json"
    files: dict[str, list[Any]] = {}
    for name in set(streamer.weight_map.values()):
        path = streamer.model_dir / name
        if path.is_file():
            st = path.stat()
            files[name] = [st.st_size, st.st_mtime_ns, _fast_shard_sample_sha256(path, st.st_size)]
    if marker.exists():
        previous = json.loads(marker.read_text())
        for name, value in files.items():
            if name not in previous:
                continue
            prev_val = previous[name]
            if isinstance(prev_val, list) and len(prev_val) == 2:
                mismatch = value[:2] != prev_val
            else:
                mismatch = value != prev_val
            if mismatch:
                raise ValueError("Local model weights changed. Choose a fresh --cache-dir.")
    elif allow_write:
        _atomic_write_json(marker, files)


class LayerStreamTrainer:
    """Manages the complete lifecycle of a larger-than-memory training run."""

    def __init__(self, config: RunConfig):
        config.validate()
        self.config = config
        self.out_dir = Path(config.output_dir).expanduser().resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_root = (
            self.out_dir.parent.parent if self.out_dir.parent.name == "runs" else self.out_dir.parent
        )
        self.events_path = self.out_dir / "events.jsonl"
        self.status_path = self.out_dir / "status.json"
        self.stop_flag_path = self.out_dir / "stop.request"
        self.ckpt_root = self.out_dir / "checkpoints"
        self.export_root = self.out_dir / "exported_adapters"

        self.hardware = detect_hardware(self.out_dir)
        self.spec = resolve_model_spec(config.model)
        self.resident = None
        self.replica = None
        self._status_cache: dict[str, Any] | None = None

    def _emit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        record = {"ts": round(time.time(), 3), "event": event_type, **payload}
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()

    def _update_status(self, **fields: Any) -> dict[str, Any]:
        cached = getattr(self, "_status_cache", None)
        if cached is not None:
            cur = dict(cached)
        elif self.status_path.is_file():
            try:
                cur = json.loads(self.status_path.read_text())
            except Exception:
                cur = {}
        else:
            cur = {}
        if fields.get("state") == "initializing":
            cur.pop("timings", None)
        if "phase" in fields and hasattr(self, "sampler"):
            self.sampler.phase = fields["phase"]
            if hasattr(self, "_phase_start"):
                now = time.perf_counter()
                phase = self._timed_phase
                self._durations[phase] = self._durations.get(phase, 0) + now - self._phase_start
                self._phase_start = now
                self._timed_phase = "generating" if "generation" in fields else fields["phase"]
                if fields.get("state") in ("completed", "failed", "stopped"):
                    fields["timings"] = {
                        "wall_sec": round(now - self._run_start, 6),
                        "phases_sec": {k: round(v, 6) for k, v in self._durations.items()},
                    }
        cur.update(fields)
        cur["updated_at"] = round(time.time(), 3)
        cur["pid"] = os.getpid()
        self._status_cache = dict(cur)
        is_terminal = cur.get("state") in ("completed", "failed", "stopped")
        _atomic_write_json(self.status_path, cur, fsync=is_terminal)
        return cur

    def compute_plan(self, dataset: PreparedDataset | None = None) -> FitPlan:
        est_n = len(dataset.train) + len(dataset.val) if dataset else 500
        avg_tok = (
            max(32, int(dataset.summary()["total_tokens"] / max(1, est_n)))
            if dataset
            else min(1024, self.config.max_seq_len // 2)
        )
        return plan_training_fit(
            self.spec,
            hardware=self.hardware,
            backend=self.config.backend,
            target_memory_gb=self.config.target_memory_gb,
            reserve_memory_gb=self.config.reserve_memory_gb,
            boundary_layer=self.config.boundary_layer,
            quant_mode=self.config.quant_mode,
            rco_target_bpw=self.config.rco_target_bpw,
            cache_dtype=self.config.cache.cache_dtype,
            stem_ram_cache_gb=self.config.cache.stem_ram_cache_gb,
            objective=self.config.objective,
            lora_rank=self.config.lora_rank,
            train_full_suffix=self.config.train_full_suffix,
            max_seq_len=self.config.max_seq_len,
            batch_size=self.config.batch_size,
            est_num_examples=max(1, est_n),
            avg_tokens_per_example=avg_tok,
            purge_prefix_shards=self.config.cache.purge_prefix_shards,
        )

    def _latest_checkpoint(self) -> Path | None:
        if not self.ckpt_root.is_dir():
            return None
        ckpts = sorted(
            [
                d
                for d in self.ckpt_root.iterdir()
                if d.is_dir() and d.name.startswith("step-") and (d / "state.json").is_file()
            ]
        )
        return ckpts[-1] if ckpts else None

    def _prune_old_checkpoints(self, best_step: int | None) -> None:
        if not self.ckpt_root.is_dir() or self.config.save_total_limit < 1:
            return
        ckpts = sorted([d for d in self.ckpt_root.iterdir() if d.is_dir() and d.name.startswith("step-")])
        protected = set(ckpts[-self.config.save_total_limit :])
        if best_step is not None:
            protected.add(self.ckpt_root / f"step-{best_step:06d}")
        for d in ckpts:
            if d not in protected:
                shutil.rmtree(d, ignore_errors=True)

    def run(self, *, resume: bool = False) -> dict[str, Any]:
        """Monitor all stages, including initialization failures before the first step."""
        self._run_start = self._phase_start = time.perf_counter()
        self._timed_phase = "initializing"
        self._durations = {}
        with Sampler(self.out_dir) as sampler:
            self.sampler = sampler
            try:
                return self._run(resume=resume)
            except Exception as exc:
                self._update_status(state="failed", phase="error", error=str(exc))
                raise
            finally:
                sampler.backend = None

    def _run(self, *, resume: bool) -> dict[str, Any]:
        if self.config.lora_layers is not None:
            if self.spec.model_type.startswith("deepseek_v41"):
                raise ValueError("Explicit layer selection is not supported on the external DeepSeek layer-39 trainer")
            if max(self.config.lora_layers) >= self.spec.num_layers:
                raise ValueError("Requested LoRA layer outside model")
        if self.config.stq_resident_gb and (
            not self.spec.model_type.startswith("qwen4") or self.spec.native_quant != "stq_4"
        ):
            raise ValueError("Decoded weight caching requires a Qwen4 STQ suffix")
        deepseek_options = (
            self.config.deepseek_group_size != 1
            or self.config.deepseek_expert_cache_gb is not None
            or self.config.deepseek_skip_prompt_experts
        )
        if deepseek_options and not self.spec.model_type.startswith("deepseek_v41"):
            raise ValueError("DeepSeek execution options need a DeepSeek V4.1 pack")
        if self.spec.model_type.startswith("deepseek_v41"):
            if (
                self.config.phone_gradient
                or self.config.native_workspace
                or self.config.early_stopping_patience
                or self.config.eigen_swa
                or self.config.rank_teleport
            ):
                raise ValueError(
                    "The external DeepSeek trainer cannot run native jobs, browser tiles, validation patience, Eigen-SWA, or rank teleportation"
                )
            if self.spec.native_quant not in ("stq_175", "stq_270") or not Path(self.config.model).expanduser().is_dir():
                raise ValueError("Use a local DeepSeek V4.1 Flash Sushi STQ pack (1.75 bpw or 2.7 bpw)")
            from .backends.deepseek_stq import train
            try:
                return train(self, resume=resume)
            except Exception as exc:
                self._update_status(state="failed", error=str(exc))
                raise
        if self.spec.model_type.startswith(("inkling2", "qwen4", "mistral5")):
            if self.config.backend == "torch" and self.spec.native_quant:
                raise ValueError("Use --backend mlx for the native Qwen4, Qwen Next, Inkling, and Mistral 5 loaders")
            if self.config.train_full_suffix and self.spec.native_quant:
                raise ValueError("Packed weights are frozen. Use LoRA for suffix training.")
            if self.config.backend == "auto":
                self.config.backend = "mlx"
        if self.spec.model_type.startswith("mistral5") and self.config.objective == "looped_sft":
            raise ValueError("Mistral 5 does not use looped recurrent blocks; choose --objective sft or dpo.")
        if self.spec.model_type.startswith("inkling2"):
            fixed = self.spec.min_safe_boundary
            if self.config.objective != "sft" or self.config.boundary_layer not in (None, fixed):
                raise ValueError(f"Inkling 2 requires text SFT at boundary {fixed}")
            if self.spec.native_quant == "mlx_affine4":
                raise ValueError("Use publisher Inkling 2 weights. The oQ4e layout needs its own loader.")
            self.config.boundary_layer = fixed
        if resume:
            latest_pre = self._latest_checkpoint()
            if latest_pre is not None:
                saved_pre = json.loads((latest_pre / "state.json").read_text())
                saved_sig_pre = saved_pre.get("structural_signature")
                if saved_sig_pre is not None:
                    req_k = (
                        int(self.config.boundary_layer)
                        if self.config.boundary_layer is not None
                        else int(saved_sig_pre["boundary_layer"])
                    )
                    req_sig_pre = _structural_signature(self.config, req_k)
                    if saved_sig_pre != req_sig_pre:
                        raise ValueError(
                            f"Refusing --resume from {latest_pre}: structural config changed "
                            f"(checkpoint={saved_sig_pre} vs requested={req_sig_pre}). "
                            f"Use --warmstart-from to start a new surgical run."
                        )

        if self.stop_flag_path.exists():
            self.stop_flag_path.unlink()

        self.config.save(self.out_dir / "run_config.json")
        self._update_status(
            state="initializing",
            phase="loading_tokenizer_and_data",
            hidden_size=self.spec.hidden_size,
            vocab_size=self.spec.vocab_size,
            model=self.config.model,
            objective=self.config.objective,
            output_dir=str(self.out_dir),
            hardware=self.hardware.to_dict(),
        )

        # Keep shards in shared HuggingFace Hub cache by default for zero-rework multi-round training!
        # Only stage into an isolated workspace scratch folder when `--purge-prefix-shards` is explicitly enabled.
        is_local_model = Path(self.config.model).expanduser().exists()
        staging_dir: str | None = None
        if not is_local_model and self.config.cache.purge_prefix_shards:
            slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", self.config.model).strip("-")[:60] or "model"
            staging_dir = str(self.workspace_root / ".layerstream_staging" / slug)

        backend = (self.resident and self.resident.backend) or create_backend(
            self.config.backend,
            self.config.model,
            evict_page_cache=self.config.cache.evict_os_page_cache,
            local_cache_dir=staging_dir,
            target_memory_gb=self.config.target_memory_gb,
            reserve_memory_gb=self.config.reserve_memory_gb,
        )
        self.sampler.backend = backend
        if self.config.cache_only and self.config.stq_resident_gb and backend.name == "mlx":
            backend.prefix_stq_gb = self.config.stq_resident_gb
        self.spec = backend.spec
        tokenizer = (self.resident and self.resident.tokenizer) or SimpleTokenizerAdapter.load(
            backend.streamer.model_dir, vocab_size_hint=self.spec.vocab_size
        )
        if self.resident:
            self.resident.backend, self.resident.tokenizer = backend, tokenizer
        dataset = prepare_dataset(
            self.config.data,
            tokenizer,
            val_data_path=self.config.val_data,
            objective=self.config.objective,
            max_seq_len=self.config.max_seq_len,
            seed=self.config.seed,
        )
        data_summary = dataset.summary()
        _atomic_write_json(self.out_dir / "dataset_summary.json", data_summary)

        # Compute Fit Plan & Preflight Audit
        plan = self.compute_plan(dataset)
        if self.config.boundary_layer is None:
            self.config.boundary_layer = plan.boundary_layer
        if self.config.quant_mode == "auto":
            self.config.quant_mode = plan.quant_mode
        if self.config.pin_suffix_layers is None:
            self.config.pin_suffix_layers = plan.pinned_suffix_layers
        if self.config.freeze_readout_layers == 0 and plan.freeze_readout_layers > 0:
            self.config.freeze_readout_layers = plan.freeze_readout_layers

        boundary_k = int(self.config.boundary_layer)
        if self.config.lora_layers is not None and min(self.config.lora_layers) < boundary_k:
            raise ValueError("A requested LoRA layer is inside the frozen prefix")
        if self.spec.model_type.startswith("qwen4"):
            text_cfg = backend.streamer.config.get("text_config", backend.streamer.config)
            if any(i > boundary_k for i in (text_cfg.get("ple_layer_ids") or [])):
                raise ValueError("Choose a boundary after the final Qwen n-gram lookup layer")
        requested_stem_gb = (
            self.config.cache.stem_ram_cache_gb
            if self.config.cache.stem_ram_cache_gb is not None
            else plan.stem_ram_cache_gb
        )
        eff_total_ram_gb = (
            min(self.hardware.host_ram_total_gb, float(self.config.target_memory_gb))
            if self.config.target_memory_gb is not None
            else self.hardware.host_ram_total_gb
        )
        audit = audit_training_configuration(
            num_layers=self.spec.num_layers,
            boundary_layer=boundary_k,
            objective=self.config.objective,
            lora_rank=self.config.lora_rank,
            freeze_readout_layers=self.config.freeze_readout_layers,
            loop_core_span=self.config.loop_core_span,
            steps=self.config.steps,
            learning_rate=self.config.learning_rate,
            gate_lr_mult=self.config.gate_lr_mult,
            warmup_ratio=self.config.warmup_ratio,
            freeze_lora_steps=self.config.freeze_lora_steps,
            stem_ram_cache_gb=requested_stem_gb,
            unified_memory=self.hardware.unified_memory,
            total_ram_gb=eff_total_ram_gb,
        )
        stem_ram_gb = audit.safe_stem_ram_cache_gb
        plan.notes.extend(audit.warnings)

        # Write full run MANIFEST.json provenance (`REVIEW` §8.5)
        provenance = _collect_provenance(self.config, dataset, self.out_dir)
        provenance["preflight_audit"] = {
            "max_gate_sum_lr": audit.max_gate_sum_lr,
            "max_possible_tanh_gs": audit.max_possible_tanh_gs,
            "safe_stem_ram_cache_gb": stem_ram_gb,
            "warnings": audit.warnings,
        }
        _atomic_write_json(self.out_dir / "MANIFEST.json", provenance)
        _atomic_write_json(self.out_dir / "fit_plan.json", plan.to_dict())
        self._emit_event("plan_ready", {"plan": plan.to_dict(), "dataset": data_summary, "audit": provenance["preflight_audit"]})

        # Open Space-Efficient Packed Boundary Cache (.lscache) — shared across multi-round runs by default!
        model_sha = backend.streamer.identity_sha256(boundary_k)
        cache_dir = (
            Path(self.config.cache.cache_dir).expanduser()
            if self.config.cache.cache_dir
            else default_shared_cache_dir(
                self.workspace_root,
                self.config.model,
                model_sha,
                boundary_k,
                self.config.cache.cache_dtype,
            )
        )
        self.config.cache.cache_dir = str(cache_dir)
        source_index = None
        if self.replica and self.config.require_cache:
            source_index = json.loads((cache_dir / "index.json").read_text())["entries"]
            cache_dir = Path(self.replica)
        self.config.save(self.out_dir / "run_config.json")
        binding = {
            "model_sha256": model_sha,
            "boundary_layer": boundary_k,
            "hidden_size": self.spec.hidden_size,
            "backend_family": "hf-causal-lm",
        }
        cache: PackedBoundaryCache | None = None
        try:
            with _cache_access(cache_dir, self.config.require_cache):
                cache = PackedBoundaryCache(
                    cache_dir,
                    binding,
                    cache_dtype=self.config.cache.cache_dtype,
                    group_size=self.config.cache.group_size,
                    disk_quota_gb=self.config.cache.disk_quota_gb,
                    pack_shard_max_mb=self.config.cache.pack_shard_max_mb,
                    stem_ram_cache_gb=stem_ram_gb,
                )

                if is_local_model and (not self.config.require_cache or (cache.dir / "source_files.json").is_file()):
                    _check_local_weights(cache, backend.streamer, allow_write=not self.config.require_cache)
                all_examples = dataset.train + dataset.val
                self._update_status(
                    state="running",
                    phase="precaching_frozen_layers",
                    boundary_layer=boundary_k,
                    num_layers=self.spec.num_layers,
                    plan=plan.to_dict(),
                    dataset=data_summary,
                )

                t_cache0 = time.perf_counter()

                def _on_cache_progress(p: dict[str, Any]) -> None:
                    self._update_status(phase="precaching_frozen_layers", precache_progress=p)
                    self._emit_event("precache_progress", p)

                if self.config.require_cache:
                    missing = [ex.example_id for ex in all_examples if not cache.has(ex.cache_key)]
                    if missing:
                        raise ValueError(f"Missing {len(missing)} boundary rows, first is {missing[0]}")
                    verified_unique: set[str] = set()
                    for ex in all_examples:
                        if cache.entries[ex.cache_key].quant_meta["mode"] != self.config.cache.cache_dtype:
                            raise ValueError("Cache precision mismatch. Use the producer's --cache-dtype.")
                        if source_index is not None:
                            entry = cache.entries[ex.cache_key]
                            source = source_index.get(ex.cache_key, {})
                            if (
                                source.get("sha256") != entry.sha256
                                or source.get("quant_meta") != entry.quant_meta
                            ):
                                raise ValueError("Worker replica differs from shared cache. Refresh the replica.")
                        if ex.cache_key not in verified_unique:
                            cache.verify_entry(ex.cache_key)
                            verified_unique.add(ex.cache_key)
                precache_stats = backend.precache_prefix(
                    all_examples,
                    cache,
                    boundary_k,
                    purge_during_stream=self.config.cache.purge_prefix_shards,
                    on_progress=_on_cache_progress,
                )
            precache_stats["elapsed_sec"] = round(time.perf_counter() - t_cache0, 3)

            purge_stats = None
            if self.config.cache.purge_prefix_shards:
                # Final sweep for any remaining exclusive prefix shards; combine with incremental purges
                rem_purge = backend.streamer.purge_prefix_shards(boundary_k)
                all_purged = list(precache_stats.get("purged_shards", [])) + rem_purge["purged_shards"]
                purge_stats = {"purged_shards": all_purged, "freed_bytes": rem_purge["freed_bytes"]}
                self._emit_event("prefix_shards_purged", purge_stats)

            cache_summary = cache.summary()
            self._emit_event("precache_complete", {"stats": precache_stats, "cache": cache_summary, "purged": purge_stats})

            if self.config.cache_only:
                return self._update_status(
                    state="completed",
                    phase="cache_ready",
                    cache=cache_summary,
                    step=0,
                    precache=precache_stats,
                )

            # Materialize ONLY suffix layers K..N-1 + norm + lm_head
            self._update_status(phase="loading_trainable_suffix", cache=cache_summary)
            suffix_info = (
                self.resident.setup(backend, boundary_k, self.config)
                if self.resident
                else backend.setup_suffix(boundary_k, self.config)
            )
            self._emit_event("suffix_ready", suffix_info)

            if self.config.warmstart_from and not resume:
                ws_audit = backend.warmstart_weights(self.config.warmstart_from)
                self._emit_event("warmstart_loaded", ws_audit)

            # Restore checkpoint with structural parity guard (`REVIEW` §5.3 & §13.3)
            start_step = 0
            best_val_nll: float | None = None
            best_step: int | None = None
            stock_t1_cache: dict[str, Any] | None = None
            expected_sig = _structural_signature(self.config, boundary_k)
            stale_validations = 0
            early_stopped = False

            val_subset = dataset.val[: self.config.eval.max_eval_samples] if dataset.val else []
            validation_key = _validation_key(self.config, val_subset, binding, backend.name)
            if resume:
                latest = self._latest_checkpoint()
                if latest is not None:
                    saved_state = json.loads((latest / "state.json").read_text())
                    saved_sig = saved_state.get("structural_signature")
                    if saved_sig is not None and saved_sig != expected_sig:
                        raise ValueError(
                            f"Refusing --resume from {latest}: structural config changed "
                            f"(checkpoint={saved_sig} vs requested={expected_sig}). "
                            f"Use --warmstart-from to start a new surgical run."
                        )
                    ckpt_meta = backend.load_checkpoint(latest)
                    start_step = int(ckpt_meta.get("step", 0))
                    if ckpt_meta.get("validation_key") == validation_key:
                        stale_validations = ckpt_meta.get("stale_validations", 0)
                        best_val_nll = ckpt_meta.get("best_val_nll")
                        best_step = ckpt_meta.get("best_step")
                        stock_t1_cache = ckpt_meta.get("stock_t1_cache")
                    elif val_subset:
                        self._emit_event("validation_cache_invalidated", {"step": start_step})
                    self._emit_event("resumed_checkpoint", {"checkpoint": str(latest), "start_step": start_step})

            # Build independent-cursor TokenBudgetScheduler (`--pass-tokens`, `--long-row-tokens`)
            if self.config.objective == "dpo":
                pair_groups: dict[str, list[TokenizedExample]] = {}
                for ex in dataset.train:
                    pair_groups.setdefault(ex.pair_id or ex.example_id, []).append(ex)
                unit_list: list[list[TokenizedExample]] = list(pair_groups.values())
            else:
                unit_list = [[ex] for ex in dataset.train]

            units_per_step = max(1, self.config.batch_size * self.config.grad_accum_steps)
            expected_tokens = sum(ex.seq_len for ex in dataset.train) * units_per_step / len(unit_list)

            if self.config.objective == "dpo":
                self._update_status(phase="caching_dpo_reference_logprobs")
                suffix_files_sig: dict[str, list[Any]] = {}
                if is_local_model:
                    for sname in sorted(set(backend.streamer.weight_map.values())):
                        sp = backend.streamer.model_dir / sname
                        if sp.is_file():
                            sst = sp.stat()
                            suffix_files_sig[sname] = [sst.st_size, sst.st_mtime_ns]
                cache.bind_reference_context(
                    {
                        "binding": binding,
                        "backend": backend.name,
                        "quant_mode": self.config.quant_mode,
                        "rco_target_bpw": round(float(self.config.rco_target_bpw), 4),
                        "cache_dtype": self.config.cache.cache_dtype,
                        "group_size": int(self.config.cache.group_size),
                        "ce_chunk_tokens": int(self.config.ce_chunk_tokens),
                        "suffix_files": suffix_files_sig,
                    }
                )
                rem_steps = max(0, self.config.steps - start_step)
                eval_seed_rows = val_subset if val_subset else dataset.train[:2]
                if rem_steps * units_per_step < len(unit_list):
                    preview_sched = TokenBudgetScheduler(
                        unit_list,
                        seed=self.config.seed,
                        ret_frac=self.config.ret_frac,
                        pass_tokens=0,
                        long_row_tokens=self.config.long_row_tokens,
                        long_row_max_passes=self.config.long_row_max_passes,
                        pack_bfd=bool(getattr(self.config, "pack_bfd", False)),
                    )
                    if start_step > 0:
                        preview_sched.fast_forward(start_step, units_per_step)
                    scheduled_train: list[TokenizedExample] = []
                    for st_i in range(start_step + 1, self.config.steps + 1):
                        mbs_p, _ = preview_sched.next_step_microbatches(st_i, units_per_step, max_train_passes=1)
                        for mb_p in mbs_p:
                            scheduled_train.extend(mb_p)
                    needed_dpo_rows = scheduled_train + eval_seed_rows
                else:
                    needed_dpo_rows = dataset.train + eval_seed_rows

                n_refs = backend.cache_reference_logprobs(
                    needed_dpo_rows, cache, chunk_tokens=self.config.ce_chunk_tokens
                )
                if not self.replica:
                    cache.flush_ref_logprobs(blocking=not self.config.require_cache)
                self._emit_event("dpo_refs_cached", {"computed_rows": n_refs})

            tracker = ExternalTrackerBridge(
                self.config.tracker, project=self.out_dir.name, config_dict=self.config.to_dict()
            )

            # Compute & cache Stock T=1 validation NLL once (`stock_t1_cache`, reused on every subsequent eval!)
            track_questions = self.config.objective == "sft" and bool(val_subset)
            if track_questions:
                from .datasets import question_bank

                bank = question_bank(dataset.train, val_subset[:32])
                _atomic_write_json(self.out_dir / "questions.json", bank)
                if len(dataset.train) <= 10000:
                    _atomic_write_json(
                        self.out_dir / "attribution.json",
                        {
                            "bank": bank["id"],
                            "rows": [
                                dict(
                                    key=ex.cache_key,
                                    id=ex.example_id,
                                    prompt=ex.prompt_text[-180:],
                                    answer=ex.response_text[:140],
                                )
                                for ex in dataset.train
                            ],
                        },
                    )
            if val_subset and stock_t1_cache is None:
                self._update_status(phase="validating")
                previous = getattr(self.resident, "stock_validation", None)
                if previous is not None and previous[0] == validation_key:
                    stock_t1_cache = previous[1]
                    self._emit_event("stock_validation_reused", {"key": validation_key})
                elif self.config.objective == "dpo" and all(
                    cache.get_ref_logprob(ex.cache_key, labels=ex.labels) is not None for ex in val_subset
                ):
                    tot_ref_nll = sum(
                        -float(cache.get_ref_logprob(ex.cache_key, labels=ex.labels) or 0.0) for ex in val_subset
                    )
                    tot_ref_sup = sum(ex.supervised_tokens for ex in val_subset)
                    mean_ref_nll = tot_ref_nll / max(1, tot_ref_sup)
                    stock_t1_cache = {
                        "nll": round(mean_ref_nll, 6),
                        "perplexity": round(math.exp(min(20.0, mean_ref_nll)), 4),
                        "supervised_tokens": tot_ref_sup,
                        "adapter_enabled": False,
                        "loop_depth": 1,
                    }
                    if self.resident is not None:
                        self.resident.stock_validation = (validation_key, stock_t1_cache)
                else:
                    stock_t1_cache = backend.evaluate_nll(
                        val_subset,
                        cache,
                        chunk_tokens=self.config.ce_chunk_tokens,
                        adapter_enabled=False,
                        track_questions=track_questions,
                        loop_depth=1,
                    )
                    if self.resident is not None:
                        self.resident.stock_validation = (validation_key, stock_t1_cache)
                if start_step == 0:
                    best_val_nll = stock_t1_cache["nll"]
                    self._emit_event("validation", {"step": 0, "stock_t1": True, **stock_t1_cache})
                    tracker.log(
                        {"val/nll": stock_t1_cache["nll"], "val/perplexity": stock_t1_cache["perplexity"]},
                        step=0,
                    )

            scheduler = TokenBudgetScheduler(
                unit_list,
                seed=self.config.seed,
                ret_frac=self.config.ret_frac,
                pass_tokens=self.config.pass_tokens if self.config.objective != "dpo" else 0,
                long_row_tokens=self.config.long_row_tokens,
                long_row_max_passes=self.config.long_row_max_passes,
                pack_bfd=bool(getattr(self.config, "pack_bfd", False)),
            )
            if start_step > 0:
                scheduler.fast_forward(start_step, units_per_step)

            self._update_status(
                state="running",
                phase="training",
                step=start_step,
                total_steps=self.config.steps,
                suffix=suffix_info,
            )

            stopped_early = False
            last_step = start_step
            val_record = None
            val_row_nlls: list[dict[str, Any]] | None = None
            final_depth_sweep = None
            supports_per_example = backend.name in ("torch", "mlx")

            try:
                for step in range(start_step + 1, self.config.steps + 1):
                    t_step0 = time.perf_counter()
                    microbatches, sampled_depth = scheduler.next_step_microbatches(
                        step,
                        units_per_step,
                        max_train_passes=self.config.max_train_passes if self.config.objective == "looped_sft" else 1,
                        min_train_passes=self.config.min_train_passes,
                        t2_prob=self.config.t2_prob,
                    )
                    flat_step_examples = [ex for mb in microbatches for ex in mb]

                    step_metrics = backend.train_step(
                        flat_step_examples,
                        cache,
                        step=step,
                        total_steps=self.config.steps,
                        config=self.config,
                        sampled_depth=sampled_depth,
                    )
                    step_sec = max(1e-6, time.perf_counter() - t_step0)
                    tok_per_sec = round(step_metrics["supervised_tokens"] / step_sec, 1)
                    step_record = {
                        "step": step,
                        "total_steps": self.config.steps,
                        "sampled_depth": sampled_depth,
                        "microbatches": len(microbatches),
                        "sup_epochs": scheduler.sup_epochs,
                        "step_sec": round(step_sec, 3),
                        "row_ids": [ex.cache_key for ex in flat_step_examples],
                        "input_tokens": sum(ex.seq_len for ex in flat_step_examples),
                        "expected_input_tokens": round(expected_tokens, 2),
                        "tok_per_sec": tok_per_sec,
                        "stem_cache": cache.l1_cache.stats(),
                        **step_metrics,
                    }
                    self._emit_event("train_step", step_record)
                    tracker.log(
                        {
                            "train/loss": step_metrics["loss"],
                            "train/grad_norm": step_metrics["grad_norm"],
                            "train/lr": step_metrics["lr"],
                            "train/tok_per_sec": tok_per_sec,
                        },
                        step=step,
                    )
                    last_step = step

                    # Periodic + mandatory final-step validation (`final_states_multi` + `stock_t1_cache`)
                    val_record = None
                    val_row_nlls = None
                    final_depth_sweep = None
                    if val_subset and (
                        step % max(1, self.config.eval.eval_every_steps) == 0 or step == self.config.steps
                    ):
                        self._update_status(phase="validating", step=step)
                        if self.config.objective == "looped_sft":
                            multi = backend.evaluate_multi_depth_nll(
                                val_subset,
                                cache,
                                sorted(set([1] + list(self.config.eval.loop_eval_depths))),
                                chunk_tokens=self.config.ce_chunk_tokens,
                                cached_stock_t1=stock_t1_cache,
                            )
                            final_depth_sweep = multi
                            by_d = multi["by_depth"]
                            primary_key = str(max(int(k) for k in by_d))
                            val_record = {
                                **by_d[primary_key],
                                "nll_by_T": {k: v["nll"] for k, v in by_d.items()},
                                "anchor_only_t2": multi.get("anchor_only_t2"),
                                "loop_gain_t2": multi.get("loop_gain_t2"),
                                "state_gain_t2": multi.get("state_gain_t2"),
                            }
                        else:
                            need_rows = bool(
                                supports_per_example and self.config.eigen_swa and self.config.objective == "dpo"
                            )
                            eval_kw: dict[str, Any] = {"return_per_example": True} if need_rows else {}
                            raw_vr = backend.evaluate_nll(
                                val_subset,
                                cache,
                                chunk_tokens=self.config.ce_chunk_tokens,
                                adapter_enabled=True,
                                track_questions=track_questions,
                                **eval_kw,
                            )
                            val_row_nlls = raw_vr.pop("row_nlls", None)
                            val_record = raw_vr
                        improved = best_val_nll is None or val_record["nll"] < best_val_nll
                        stale_validations = 0 if improved else stale_validations + 1
                        patience = self.config.early_stopping_patience
                        early_stopped = 0 < patience <= stale_validations and step < self.config.steps
                        if best_val_nll is None or val_record["nll"] <= best_val_nll:
                            best_val_nll = val_record["nll"]
                            best_step = step
                        self._emit_event("validation", {"step": step, "best_val_nll": best_val_nll, **val_record})
                        tracker.log(
                            {"val/nll": val_record["nll"], "val/perplexity": val_record["perplexity"]},
                            step=step,
                        )

                    stop_requested = self.stop_flag_path.exists() or early_stopped
                    if (
                        stop_requested
                        or step % max(1, self.config.save_every_steps) == 0
                        or step == self.config.steps
                    ):
                        self._update_status(phase="checkpointing", step=step)
                        ckpt_dir = self.ckpt_root / f"step-{step:06d}"
                        backend.save_checkpoint(
                            ckpt_dir,
                            {
                                "step": step,
                                "total_steps": self.config.steps,
                                "best_val_nll": best_val_nll,
                                "best_step": best_step,
                                "loss": step_metrics["loss"],
                                "structural_signature": expected_sig,
                                "stale_validations": stale_validations,
                                "stock_t1_cache": stock_t1_cache,
                                "validation_key": validation_key,
                                "rows_digest_sha256": provenance["rows_digest_sha256"],
                            },
                        )
                        self._prune_old_checkpoints(best_step)
                        self._emit_event("checkpoint_saved", {"step": step, "path": str(ckpt_dir)})

                    prev_latest_val = (getattr(self, "_status_cache", None) or {}).get("latest_val")
                    self._update_status(
                        state="running",
                        phase="training",
                        step=step,
                        total_steps=self.config.steps,
                        latest_metrics=step_record,
                        latest_val=val_record or prev_latest_val or None,
                        best_val_nll=best_val_nll,
                        best_step=best_step,
                    )

                    if stop_requested:
                        stopped_early = not early_stopped
                        self.stop_flag_path.unlink(missing_ok=True)
                        self._emit_event("early_stopped" if early_stopped else "safe_stop_completed", {"step": step})
                        break

                if self.config.objective == "dpo" and not self.replica:
                    cache.flush_ref_logprobs(blocking=not self.config.require_cache)

                # Zero-FLOP Curvature-Conditioned Eigen-SWA Readout (with optional validation safety gate)
                eigen_swa_report: dict[str, Any] | None = None
                if self.config.eigen_swa and backend.eigen_swa_ready():
                    self._update_status(phase="eigen_swa_readout", step=last_step)
                    cand_dir = self.out_dir / "eigen_swa_candidate_adapters"

                    def _compute_dpo_gate_loss(
                        cached_rows: list[dict[str, Any]] | None = None,
                    ) -> float | None:
                        row_lookup: dict[int, dict[str, Any]] = {}
                        if cached_rows is not None and len(cached_rows) == len(val_subset):
                            for ex_obj, r_info in zip(val_subset, cached_rows):
                                row_lookup[id(ex_obj)] = r_info
                        pair_map: dict[str, dict[str, TokenizedExample]] = {}
                        for ex in val_subset:
                            pid = ex.pair_id or ex.example_id
                            pair_map.setdefault(pid, {})["chosen" if ex.is_chosen else "rejected"] = ex
                        valid_p = [p for p in pair_map.values() if "chosen" in p and "rejected" in p]
                        if valid_p:
                            dpo_losses: list[float] = []
                            beta = float(self.config.dpo_beta)
                            for p in valid_p:
                                ec, er = p["chosen"], p["rejected"]
                                rc = cache.get_ref_logprob(ec.cache_key, labels=ec.labels)
                                rr = cache.get_ref_logprob(er.cache_key, labels=er.labels)
                                if rc is None:
                                    rc = cache.get_ref_logprob(ec.cache_key)
                                if rr is None:
                                    rr = cache.get_ref_logprob(er.cache_key)
                                if rc is None or rr is None:
                                    return None
                                hit_c = row_lookup.get(id(ec))
                                hit_r = row_lookup.get(id(er))
                                if hit_c is not None and hit_r is not None:
                                    lpc = -float(hit_c["nll_sum"])
                                    lpr = -float(hit_r["nll_sum"])
                                else:
                                    vc = backend.evaluate_nll(
                                        [ec], cache, chunk_tokens=self.config.ce_chunk_tokens, adapter_enabled=True
                                    )
                                    vr = backend.evaluate_nll(
                                        [er], cache, chunk_tokens=self.config.ce_chunk_tokens, adapter_enabled=True
                                    )
                                    lpc = -float(vc["nll"]) * max(1, int(vc["supervised_tokens"]))
                                    lpr = -float(vr["nll"]) * max(1, int(vr["supervised_tokens"]))
                                margin = beta * ((lpc - float(rc)) - (lpr - float(rr)))
                                # Numerically stable -log(sigmoid(margin)) = softplus(-margin)
                                dpo_losses.append(
                                    float(-margin + math.log1p(math.exp(margin)))
                                    if margin < 0.0
                                    else float(math.log1p(math.exp(-margin)))
                                )
                            return float(sum(dpo_losses) / len(dpo_losses))
                        chosen_only = [ex for ex in val_subset if ex.is_chosen]
                        if chosen_only:
                            if row_lookup and all(id(ex) in row_lookup for ex in chosen_only):
                                c_nll = sum(float(row_lookup[id(ex)]["nll_sum"]) for ex in chosen_only)
                                c_sup = sum(int(row_lookup[id(ex)]["supervised_tokens"]) for ex in chosen_only)
                                return float(round(c_nll / max(1, c_sup), 6))
                            vc_only = backend.evaluate_nll(
                                chosen_only, cache, chunk_tokens=self.config.ce_chunk_tokens, adapter_enabled=True
                            )
                            return float(vc_only["nll"])
                        return None

                    if val_subset and val_record is None:
                        if self.config.objective == "looped_sft":
                            final_depth_sweep = backend.evaluate_multi_depth_nll(
                                val_subset,
                                cache,
                                sorted(set([1] + list(self.config.eval.loop_eval_depths))),
                                chunk_tokens=self.config.ce_chunk_tokens,
                                cached_stock_t1=stock_t1_cache,
                            )
                            by_d0 = final_depth_sweep["by_depth"]
                            pk0 = str(max(int(k) for k in by_d0))
                            val_record = {
                                **by_d0[pk0],
                                "nll_by_T": {k: v["nll"] for k, v in by_d0.items()},
                                "anchor_only_t2": final_depth_sweep.get("anchor_only_t2"),
                                "loop_gain_t2": final_depth_sweep.get("loop_gain_t2"),
                                "state_gain_t2": final_depth_sweep.get("state_gain_t2"),
                            }
                        else:
                            eval_kw0: dict[str, Any] = (
                                {"return_per_example": True}
                                if (supports_per_example and self.config.objective == "dpo")
                                else {}
                            )
                            raw_vr0 = backend.evaluate_nll(
                                val_subset,
                                cache,
                                chunk_tokens=self.config.ce_chunk_tokens,
                                adapter_enabled=True,
                                track_questions=track_questions,
                                **eval_kw0,
                            )
                            val_row_nlls = raw_vr0.pop("row_nlls", None)
                            val_record = raw_vr0

                    raw_dpo_gate = (
                        _compute_dpo_gate_loss(val_row_nlls)
                        if (val_subset and self.config.objective == "dpo")
                        else None
                    )
                    raw_snapshot = backend.snapshot_trainable_weights()
                    eswa_stats = backend.apply_eigen_swa()
                    if val_subset and val_record is not None:
                        raw_nll = float(val_record["nll"])
                        eswa_row_nlls: list[dict[str, Any]] | None = None
                        if self.config.objective == "looped_sft":
                            eswa_multi = backend.evaluate_multi_depth_nll(
                                val_subset,
                                cache,
                                sorted(set([1] + list(self.config.eval.loop_eval_depths))),
                                chunk_tokens=self.config.ce_chunk_tokens,
                                cached_stock_t1=stock_t1_cache,
                            )
                            eswa_by_d = eswa_multi["by_depth"]
                            eswa_pk = str(max(int(k) for k in eswa_by_d))
                            eswa_val = {
                                **eswa_by_d[eswa_pk],
                                "nll_by_T": {k: v["nll"] for k, v in eswa_by_d.items()},
                                "anchor_only_t2": eswa_multi.get("anchor_only_t2"),
                                "loop_gain_t2": eswa_multi.get("loop_gain_t2"),
                                "state_gain_t2": eswa_multi.get("state_gain_t2"),
                            }
                        else:
                            eswa_multi = None
                            eval_kw1: dict[str, Any] = (
                                {"return_per_example": True}
                                if (supports_per_example and self.config.objective == "dpo")
                                else {}
                            )
                            eswa_val = backend.evaluate_nll(
                                val_subset,
                                cache,
                                chunk_tokens=self.config.ce_chunk_tokens,
                                adapter_enabled=True,
                                track_questions=track_questions,
                                **eval_kw1,
                            )
                            eswa_row_nlls = eswa_val.pop("row_nlls", None)
                        eswa_nll = float(eswa_val["nll"])
                        eswa_dpo_gate = (
                            _compute_dpo_gate_loss(eswa_row_nlls) if self.config.objective == "dpo" else None
                        )
                        if self.config.objective == "dpo" and raw_dpo_gate is not None and eswa_dpo_gate is not None:
                            gate_metric = "dpo_loss"
                            raw_gate_val = raw_dpo_gate
                            eswa_gate_val = eswa_dpo_gate
                        else:
                            gate_metric = "val_nll"
                            raw_gate_val = raw_nll
                            eswa_gate_val = eswa_nll

                        delta_gate = eswa_gate_val - raw_gate_val
                        delta_nll = eswa_nll - raw_nll
                        accepted = (not self.config.eigen_swa_val_gate) or (eswa_gate_val <= raw_gate_val)
                        if accepted:
                            if cand_dir.exists():
                                shutil.rmtree(cand_dir, ignore_errors=True)
                            val_record = eswa_val
                            final_depth_sweep = eswa_multi
                            if self.config.objective != "dpo" and (
                                best_val_nll is None or eswa_nll <= best_val_nll
                            ):
                                best_val_nll = eswa_nll
                                best_step = last_step
                        else:
                            alt_cfg = dataclasses.replace(self.config, export_sushi_fold=False)
                            backend.export_adapters(cand_dir, alt_cfg)
                            backend.restore_trainable_weights(raw_snapshot)
                        eigen_swa_report = {
                            **eswa_stats,
                            "val_gated": bool(self.config.eigen_swa_val_gate),
                            "gate_metric": gate_metric,
                            "accepted": accepted,
                            "raw_val_nll": round(raw_nll, 6),
                            "eigen_swa_val_nll": round(eswa_nll, 6),
                            "delta_nll": round(delta_nll, 6),
                            **(
                                {
                                    "raw_dpo_loss": round(raw_dpo_gate, 6),
                                    "eigen_swa_dpo_loss": round(eswa_dpo_gate, 6),
                                    "delta_dpo_loss": round(delta_gate, 6),
                                }
                                if (raw_dpo_gate is not None and eswa_dpo_gate is not None)
                                else {}
                            ),
                        }
                    else:
                        if cand_dir.exists():
                            shutil.rmtree(cand_dir, ignore_errors=True)
                        eigen_swa_report = {
                            **eswa_stats,
                            "val_gated": False,
                            "accepted": True,
                        }
                    self._emit_event("eigen_swa_readout", {"step": last_step, **eigen_swa_report})

                # Export Universal Adapters (PEFT + MLX-LM + Sushi + Fused BF16 Pairs) & Run Evaluation
                self._update_status(phase="exporting")
                export_manifest = backend.export_adapters(self.export_root, self.config)
                from .verify import seal_export

                seal_export(
                    self.export_root,
                    self.config,
                    export_manifest,
                    backend=backend.name,
                    validation_key=validation_key if val_subset else None,
                )
                export_manifest["launch_commands"] = build_engine_launch_commands(self.config, export_manifest)
                _atomic_write_json(self.out_dir / "export_manifest.json", export_manifest)

                self._update_status(phase="evaluating")
                builtin_eval = run_builtin_evaluation(
                    backend,
                    tokenizer,
                    dataset.val or dataset.train[:2],
                    cache,
                    self.config,
                    include_generations=not stopped_early,
                    cached_stock_t1=stock_t1_cache,
                    # Reset every step. Never reuse a prior validation after an update.
                    cached_final_sft=(
                        val_record if (val_subset and self.config.objective in ("sft", "dpo")) else None
                    ),
                    cached_final_depths=final_depth_sweep,
                    on_generation=self._update_status,
                )
                ext_eval = None
                if self.config.eval.engine != "builtin" and not stopped_early:
                    self._update_status(phase="external_evaluation")
                    ext_eval = run_external_engine_evaluation(
                        self.config, export_manifest, self.out_dir, val_examples=dataset.val
                    )

                eval_report = {
                    "step": last_step,
                    "builtin": builtin_eval,
                    "external": ext_eval,
                    "exports": export_manifest,
                    **({"eigen_swa": eigen_swa_report} if eigen_swa_report is not None else {}),
                }
                _atomic_write_json(self.out_dir / "eval_report.json", eval_report)
                self._emit_event("evaluation_complete", eval_report)

                final_state = "stopped" if stopped_early else "completed"
                return self._update_status(
                    state=final_state,
                    early_stopped=early_stopped,
                    phase="idle",
                    step=last_step,
                    best_val_nll=best_val_nll,
                    best_step=best_step,
                    **({"latest_val": val_record} if val_record is not None else {}),
                    precache=precache_stats,
                    suffix=suffix_info,
                    exports=export_manifest,
                    eval_report=eval_report,
                    cache=cache.summary(),
                )
            except Exception as exc:
                self._emit_event("error", {"error": str(exc)})
                self._update_status(state="failed", phase="error", error=str(exc))
                raise
            finally:
                tracker.finish()
        finally:
            if cache is not None:
                cache.close()
