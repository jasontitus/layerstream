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
from .backends import create_backend, resolve_backend_name
from .backends.base import reference_adapter_digest, reference_row
from .config import RunConfig, resolve_model_spec
from .data import PreparedDataset, SimpleTokenizerAdapter, TokenizedExample, prepare_dataset
from .datasets import METRICS, pair_key, question_bank, row_key
from .evaluator import (
    build_engine_launch_commands,
    run_builtin_evaluation,
    run_external_engine_evaluation,
    validation_subset,
)
from .hardware import FitPlan, detect_hardware, plan_training_fit
from .loss import DpoScoringSpec, compute_dpo_pair_loss_and_weights, normalized_span_shares, ordered_pairs
from .optimizations import TokenBudgetScheduler, audit_training_configuration
from .quant_cache import PackedBoundaryCache, ReferenceContextHandle, acquire_cache_lock, default_shared_cache_dir
from .shards import prefix_identity_sha256, shard_digests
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


def _legacy_structure(cfg: RunConfig, boundary_k: int) -> dict[str, Any]:
    """Exact unversioned receipt, before adding scoring or execution identity."""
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
        **(
            {
                "sft_kl_weight": round(float(cfg.sft_kl_weight), 6),
                "sft_kl_topk": int(cfg.sft_kl_topk),
            }
            if float(getattr(cfg, "sft_kl_weight", 0.0)) > 0.0
            else {}
        ),
    }


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _model_fingerprint(backend, k, cache_dir):
    """Bind every policy tensor to its shard's full content, including a purged prefix."""
    stream = backend.streamer
    files = _check_source_files(_producer_dir(cache_dir), stream, boundary_layer=k, allow_write=False)
    return _sha([k, getattr(stream, "config", {}), stream.weight_map, files])


def _tokenizer_fingerprint(directory, tokenizer):
    digest = hashlib.sha256()
    for name in ("tokenizer.json", "tokenizer-compat/tokenizer.json", "tekken.json", "tokenizer.model",
                 "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json",
                 "merges.txt", "spiece.model", "tiktoken.model"):
        path = directory / name
        if path.is_file():
            digest.update(name.encode())
            with path.open("rb") as f:
                digest.update(hashlib.file_digest(f, "sha256").digest())
    return _sha([digest.hexdigest(), type(tokenizer.impl).__qualname__, tokenizer.eos_ids, tokenizer.bos_token_id])


_LEGACY_DISPATCH = ("LAYERSTREAM_STQ_FUSED", "LAYERSTREAM_FAST_ROUTING", "LAYERSTREAM_FAST_GDP",
                    "LAYERSTREAM_FAST_MOE", "LAYERSTREAM_FAST_CE")


def _dispatch_flags():
    names = {"STQ_DECODE", "LAYERSTREAM_STQ_FUSED", "LAYERSTREAM_DISABLE_FAST_CE_METAL",
             "LAYERSTREAM_MOE_CHUNK_PAIRS", "LAYERSTREAM_INKLING_EXPERTS", "LAYERSTREAM_CPU_OPTIM"}
    return {k: v for k, v in os.environ.items() if k in names or k.startswith("LAYERSTREAM_FAST_")}


def _execution_fingerprint(backend, cfg):
    scoring = backend.scoring_fingerprint(cfg)
    if backend.name == "torch":
        scoring["device"] = str(backend.device)
    return dict(scoring, dispatch=_dispatch_flags(), ce_chunk_tokens=cfg.ce_chunk_tokens)


def _structural_signature(cfg: RunConfig, boundary_k: int, *, backend=None, tokenizer=None,
                          encoding_version=2) -> dict[str, Any]:
    sig = _legacy_structure(cfg, boundary_k)
    if cfg.span_shares is not None:
        sig["span_shares"] = normalized_span_shares(cfg.span_shares)
    sig.update(sig_version=3, encoding_version=encoding_version, model=cfg.model,
               backend=backend.name if backend else resolve_backend_name(cfg.backend),
               quant_mode=cfg.quant_mode, rco_target_bpw=cfg.rco_target_bpw,
               cache_dtype=cfg.cache.cache_dtype, group_size=cfg.cache.group_size,
               lora_dropout=cfg.lora_dropout, per_doc_ce=cfg.per_doc_ce,
               scheduler={name: getattr(cfg, name) for name in (
                   "seed", "batch_size", "grad_accum_steps", "ret_frac", "pass_tokens",
                   "pack_bfd", "long_row_tokens", "long_row_max_passes",
               )})
    if cfg.objective == "looped_sft":
        depths = sorted({1, *cfg.eval.loop_eval_depths})
        sig.update(min_train_passes=cfg.min_train_passes, max_train_passes=cfg.max_train_passes,
                   t2_prob=cfg.t2_prob, kl_weight=cfg.kl_weight, kl_topk=cfg.kl_topk,
                   anchor_dropout=cfg.anchor_dropout, partial_anchor_dropout=cfg.partial_anchor_dropout,
                   prog_margin_w=cfg.prog_margin_w, prog_margin_d1=cfg.prog_margin_d1,
                   prog_margin_prev=cfg.prog_margin_prev, loop_eval_depths=depths,
                   primary_depth=depths[-1])
    if backend is not None:
        sig.update(model_sha256=_model_fingerprint(backend, boundary_k, cfg.cache.cache_dir),
                   tokenizer_sha256=_tokenizer_fingerprint(backend.streamer.model_dir, tokenizer),
                   architecture=backend.spec.model_type, trainable_geometry=_sha(backend.checkpoint_geometry()),
                   scoring=_execution_fingerprint(backend, cfg))
    donor = reference_adapter_digest(cfg, boundary_layer=boundary_k) if cfg.warmstart_from else None
    sig.update(baseline_kind="warmstart" if donor else "frozen",
               baseline_policy_id=_sha([cfg.model, sig.get("model_sha256"), sig.get("scoring"), donor]))
    if cfg.objective == "dpo":
        spec = DpoScoringSpec.from_config(cfg)
        sig.update(dpo_beta=spec.beta, dpo_norm=spec.norm, dpo_nll_weight=spec.nll_weight,
                   dpo_ref_source=spec.ref_source)
        if spec.ref_source == "warmstart":
            sig.update(ref_adapter_digest=donor,
                       ref_adapter_path=str(Path(cfg.warmstart_from).expanduser().resolve()))
    return sig


def _rows_digest(dataset: PreparedDataset, version: int) -> str:
    if version == 1:
        keys = "\n".join(ex.cache_key for ex in dataset.train + dataset.val)
        return hashlib.sha256(keys.encode()).hexdigest()
    if version != 2:
        raise ValueError("Unsupported dataset provenance version")
    digest = hashlib.sha256(json.dumps([version, METRICS, len(dataset.train)]).encode())
    for split in (dataset.train, dataset.val):
        for ex in split:
            digest.update(row_key(ex).encode())
    return digest.hexdigest()


def _create_backend(cfg, workspace):
    staging = None
    if not Path(cfg.model).expanduser().exists() and cfg.cache.purge_prefix_shards:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", cfg.model).strip("-")[:60] or "model"
        staging = str(workspace / ".layerstream_staging" / slug)
    return create_backend(cfg.backend, cfg.model, evict_page_cache=cfg.cache.evict_os_page_cache,
                          local_cache_dir=staging, target_memory_gb=cfg.target_memory_gb,
                          reserve_memory_gb=cfg.reserve_memory_gb)


def _cache_binding(backend, k, directory=None, *, allow_write=False):
    files = _check_source_files(directory, backend.streamer, boundary_layer=k, allow_write=allow_write)
    return dict(model_sha256=prefix_identity_sha256(backend.streamer, k, files),
                source_sha256=_sha(files), boundary_layer=k,
                hidden_size=backend.spec.hidden_size, backend_family="hf-causal-lm")


def _check_legacy_data(root, dataset, rows, *, training_preview):
    """An input-only digest needs independent evidence of every training target."""
    # The original tiny-group preview can itself be a complete label receipt,
    # but only if the historical split forced *every* training row into it.
    if training_preview and len(rows) == len(dataset.train) == (2 if dataset.objective == "dpo" else 1) and all(
        a is b and a.span_mask is None for a, b in zip(rows, dataset.train, strict=True)
    ):
        return
    path = root / "questions.json"
    bank = json.loads(path.read_text()) if path.is_file() else {}
    if bank.get("version") == 2:
        ids = question_bank(dataset.train, [])["train_ids"]
        if ids and ids == bank.get("train_ids"):
            return
    elif "version" not in bank and bank.get("train_ids") and dataset.objective != "dpo":
        # First-target receipts are sufficient only for contiguous suffix
        # labels, never for role masks with gaps or weighted supervision.
        ids = []
        for row in dataset.train:
            first = next(i for i, label in enumerate(row.labels) if label != -100)
            if (row.labels[first:] != row.input_ids[first:] or row.span_mask is not None
                    or "tekken-chat" in row.renderer):
                break
            ids.append(hashlib.sha256(f"{row.cache_key}:{first}".encode()).hexdigest()[:24])
        if len(ids) == len(dataset.train) and ids == bank["train_ids"]:
            return
    raise ValueError("Cannot verify legacy training supervision for every row. Use --warmstart-from.")


def resume_preflight(cfg: RunConfig):
    """Resolve the actual policy before any launcher replaces the previous run's receipts."""
    from .attribution import validate_resume_trace
    from .zero_regression_gate import check_no_holdout_sentinel_in_ancestors

    root = Path(cfg.output_dir).expanduser().resolve()
    latest = max((p for p in (root / "checkpoints").glob("step-*") if p.name[5:].isdigit()),
                 key=lambda p: int(p.name[5:]), default=None)
    if latest is None or not (latest / "state.json").is_file():
        raise ValueError("Cannot resume without a readable checkpoint")
    state = json.loads((latest / "state.json").read_text())
    saved = state.get("structural_signature")
    if not isinstance(saved, dict) or state.get("step") != int(latest.name[5:]):
        raise ValueError("Invalid checkpoint step or structural signature")
    error = f"Refusing --resume from {latest}: structural config changed. Use --warmstart-from."
    version = saved.get("sig_version", 1)
    if version not in (1, 2, 3):
        raise ValueError(error)
    fields = RunConfig.load_fields(root / "run_config.json")
    if version == 1 and saved["objective"] == "dpo":
        beta = fields.get("dpo_beta")
        if type(beta) not in (int, float) or not math.isfinite(beta) or beta <= 0:
            raise ValueError("Cannot recover historical dpo_beta from saved run_config.json")
        fields.update(dpo_norm="sum", dpo_nll_weight=0., dpo_ref_source="stock")
    old = RunConfig(**fields)
    k = saved["boundary_layer"]
    if cfg.boundary_layer is None:
        cfg.boundary_layer = k
    if cfg.quant_mode == "auto":
        cfg.quant_mode = old.quant_mode
    if cfg.pin_suffix_layers is None:
        cfg.pin_suffix_layers = old.pin_suffix_layers
    if cfg.cache.cache_dir is None:
        cfg.cache.cache_dir = old.cache.cache_dir
    if cfg.backend == "auto" and resolve_model_spec(cfg.model).model_type.startswith(("inkling2", "qwen4", "mistral5")):
        cfg.backend = "mlx"
    cfg.backend = resolve_backend_name(cfg.backend)
    if (old.model != cfg.model or old.boundary_layer != k or cfg.boundary_layer != k
            or old.quant_mode != cfg.quant_mode or old.pin_suffix_layers != cfg.pin_suffix_layers
            or cfg.cache_only or (cfg.backend == "torch" and cfg.train_full_suffix)):
        raise ValueError(error)
    encoding = saved.get("encoding_version", 1 if version == 1 else 2)
    if version < 3:
        historical = _legacy_structure(old, k)
        if version == 2:
            historical["sig_version"] = 2
            if old.objective == "dpo":
                historical.update(dpo_beta=old.dpo_beta, dpo_norm=old.dpo_norm,
                                  dpo_nll_weight=old.dpo_nll_weight, dpo_ref_source=old.dpo_ref_source)
        # Only a checkpoint-bound full policy digest can establish the old base.
        # The metadata-only validation key and sampled cache receipt cannot.
        historical["model_sha256"] = saved.get("model_sha256")
        if not historical["model_sha256"]:
            raise ValueError("Cannot verify historical model content. Use --warmstart-from.")
        if historical != saved or _structural_signature(old, k) != _structural_signature(cfg, k):
            raise ValueError(error)
    else:
        if "span_shares" in saved:
            saved["span_shares"] = tuple(saved["span_shares"])
        if any(saved.get(key) != value for key, value in _structural_signature(cfg, k, encoding_version=encoding).items()
               if key != "baseline_policy_id"):
            raise ValueError(error)

    workspace = root.parent.parent if root.parent.name == "runs" else root.parent
    backend = _create_backend(cfg, workspace)
    cache_binding = _cache_binding(backend, k, _producer_dir(cfg.cache.cache_dir))
    tokenizer = SimpleTokenizerAdapter.load(backend.streamer.model_dir, vocab_size_hint=backend.spec.vocab_size)
    for path in (cfg.data, cfg.val_data):
        if path:
            check_no_holdout_sentinel_in_ancestors(Path(path))
    dataset = prepare_dataset(cfg.data, tokenizer, val_data_path=cfg.val_data, objective=cfg.objective,
                              max_seq_len=cfg.max_seq_len, seed=cfg.seed, legacy_v1=encoding == 1)
    rows_version = state.get("rows_digest_version", 1)
    if type(rows_version) is not int or rows_version not in (1, 2):
        raise ValueError("Unsupported dataset supervision receipt. Use --warmstart-from.")
    if state.get("rows_digest_sha256") != _rows_digest(dataset, rows_version):
        raise ValueError(f"Refusing --resume from {latest}: training/validation dataset changed")
    rows = _validation_rows(cfg, dataset)
    receipt_rows = rows
    if version < 3:
        binding = dict(model_sha256=backend.streamer.legacy_identity_sha256(k), boundary_layer=k,
                       hidden_size=backend.spec.hidden_size, backend_family="hf-causal-lm")
        receipt_rows = dataset.val[:old.eval.max_eval_samples] if version == 1 else _validation_rows(old, dataset)
        if state.get("validation_key") != _validation_key(old, receipt_rows, binding, backend.name, version=version):
            raise ValueError("Incompatible legacy validation split, supervision or execution binding. Use --warmstart-from.")
    if rows_version < 2:
        _check_legacy_data(root, dataset, receipt_rows,
                           training_preview="val_data" in fields and not old.val_data and not cfg.val_data)
    size = state["validation_size"] if "validation_size" in state else len(_validation_rows(old, dataset))
    if len(rows) != size:
        raise ValueError("Validation bank measurement dimensions changed on resume")
    bank = _validation_bank(cfg, dataset, rows)
    if cfg.require_cache:
        if not cfg.cache.cache_dir:
            raise ValueError("Missing boundary cache directory for resume")
        directory = Path(cfg.cache.cache_dir).expanduser()
        with _cache_access(directory, True), PackedBoundaryCache(
            directory, cache_binding, cache_dtype=cfg.cache.cache_dtype,
            group_size=cfg.cache.group_size, require_cache=True,
        ) as cache:
            _validate_cache(backend, cache, dataset.train + dataset.val, cfg, None)
    suffix_info = backend.setup_suffix(k, cfg)
    expected = _structural_signature(cfg, k, backend=backend, tokenizer=tokenizer, encoding_version=encoding)
    if version < 3:
        if saved["model_sha256"] != expected["model_sha256"]:
            raise ValueError("Historical model content changed. Use --warmstart-from.")
    else:
        if saved != expected:
            raise ValueError(error)
        binding = _scoring_binding(cache_binding, expected)
        if state.get("validation_key") != _validation_key(cfg, rows, binding, backend.name):
            raise ValueError("Validation rows, supervision or execution changed on resume")
    backend.validate_checkpoint(latest)
    validate_resume_trace(root, expected, proposed=bank, rows=rows, committed_step=state["step"],
                          freeze_lora_steps=cfg.freeze_lora_steps)
    return latest, expected, dataset, backend, tokenizer, suffix_info


def _scoring_binding(binding, signature):
    return dict(binding, scoring=signature["scoring"], policy_model_sha256=signature["model_sha256"])


def _validation_key(
    cfg: RunConfig, rows: list[TokenizedExample], binding: dict, backend: str, *, version: int = 3
) -> str:
    """A token cache hit alone says nothing about the supervised mask, kernel flags, or question order."""
    if version < 3:
        exec_flags = {k: os.environ.get(k, "") for k in _LEGACY_DISPATCH}
    else:
        exec_flags = binding["scoring"]["dispatch"] if "scoring" in binding else _dispatch_flags()
    context = [
        __version__,
        binding,
        backend,
        cfg.model,
        cfg.quant_mode,
        cfg.rco_target_bpw,
        cfg.cache.cache_dtype,
        cfg.cache.group_size,
        cfg.ce_chunk_tokens,
        exec_flags,
    ]
    if version in (2, 3):
        context.extend([version, METRICS, cfg.objective])
        if cfg.objective == "dpo":
            spec = DpoScoringSpec.from_config(cfg)
            context.extend([spec.norm, spec.span_shares])
    elif version != 1:
        raise ValueError("Unsupported validation schema")
    digest = hashlib.sha256(json.dumps(context, sort_keys=True).encode())
    for ex in rows:
        key = row_key(ex) if version >= 2 else json.dumps([ex.cache_key, ex.labels], separators=(",", ":"))
        digest.update(key.encode())
    return digest.hexdigest()


def _collect_provenance(cfg: RunConfig, dataset: PreparedDataset, out_dir: Path) -> dict[str, Any]:
    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(out_dir), stderr=subprocess.DEVNULL, text=True, timeout=1.5
        ).strip()
    except Exception:
        pass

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
        "rows_digest_version": 2,
        "rows_digest_sha256": _rows_digest(dataset, 2),
        "train_rows": len(dataset.train),
        "val_rows": len(dataset.val),
        "config": cfg.to_dict(),
    }


def _compute_dpo_gate_loss(
    spec: DpoScoringSpec, examples: list[TokenizedExample], rows: list[dict[str, Any]],
    cache: PackedBoundaryCache, ctx: ReferenceContextHandle, *, questions: list | None = None,
) -> float:
    """Score each validation pair exactly once, using only its labeled, bound references."""
    if ctx is None or (ctx.norm, ctx.ref_source, ctx.span_shares) != (spec.norm, spec.ref_source, spec.span_shares):
        raise ValueError("DPO gate requires matching bound reference context")
    pairs = ordered_pairs(examples)
    if (not pairs or not rows or len(rows) != len(examples)
            or len({c.pair_id for c, _ in pairs}) != len(pairs)
            or len({pair_key(c, r) for c, r in pairs}) != len(pairs)):
        raise ValueError("Missing, duplicate or incomplete DPO validation pairs")
    losses = []
    for i, (chosen, rejected) in enumerate(pairs):
        c, r = rows[2 * i:2 * i + 2]
        for ex, record in ((chosen, c), (rejected, r)):
            if (record.get("cache_key", ex.cache_key) != ex.cache_key
                    or record.get("example_id", ex.example_id) != ex.example_id
                    or any(record.get(k) is None or not math.isfinite(record[k])
                           for k in ("dpo_score", "dpo_anchor_nll"))):
                raise ValueError("Missing, misaligned or nonfinite DPO evaluation scores")
        rc = cache.get_ref_logprob(chosen.cache_key, **reference_row(chosen, ctx))
        rr = cache.get_ref_logprob(rejected.cache_key, **reference_row(rejected, ctx))
        if rc is None or rr is None:
            raise ValueError("Missing DPO validation reference")
        pair = compute_dpo_pair_loss_and_weights(
            spec, c["dpo_score"], r["dpo_score"], rc, rr, c["dpo_anchor_nll"]
        )
        losses.append(pair.loss)
        if questions is not None and i < 32:
            questions.append({**c, "pair_id": chosen.pair_id, "dpo_margin": pair.margin})
    loss = math.fsum(value / len(pairs) for value in losses)
    if not math.isfinite(loss):
        raise ValueError("Nonfinite DPO gate loss")
    return loss


def _validation_rows(cfg, dataset):
    if cfg.cache_only:
        return []
    return validation_subset(dataset.val, cfg.objective, cfg.eval.max_eval_samples)


def _validation_bank(cfg, dataset, rows):
    # Historical tiny DPO demos used a training preview, not a held-out bank.
    dpo = cfg.objective == "dpo"
    if not rows or cfg.objective not in ("sft", "dpo") or (dpo and rows[0] is dataset.train[0]):
        return None
    bank = question_bank(dataset.train, rows if dpo else rows[:32])
    if dpo and any(q["overlap"] for q in bank["rows"]):
        raise ValueError("DPO validation overlaps training")
    if len(bank["rows"]) > 32:
        bank["rows"] = bank["rows"][:32]
        bank["id"] = question_bank([], rows[:64])["id"]
    return bank


def _stock_rows(data, examples, *, storing):
    """Never carry source-file positions across semantic validation cache hits."""
    field = "row_nlls" if "row_nlls" in data else "questions"
    rows = data.get(field)
    if not rows:
        return data
    result = []
    for row, ex in zip(rows, examples):
        if "example_id" not in row and "row_key" not in row:
            if data.get("validation_version") == 3:
                return None
            result.append(row)
            continue
        record = dict(row)
        key = row_key(ex)
        if storing:
            if record.pop("example_id") != ex.example_id:
                raise ValueError("Misaligned stock validation example")
            record["row_key"] = key
        else:
            if record.pop("row_key", None) != key:
                return None
            record["example_id"] = ex.example_id
        result.append(record)
    return {**data, field: result}


def _valid_stock(data, count, *, dpo, track, detailed):
    """Never reuse a partial validation journal or an adapter-enabled measurement."""
    def finite(x):
        return type(x) in (float, int) and math.isfinite(x)

    if (not isinstance(data, dict) or data.get("adapter_enabled") is not False
            or not finite(data.get("nll")) or not finite(data.get("perplexity"))):
        return False
    if detailed and data.get("validation_version") != 3:
        return False
    if not track:
        return True
    rows = data.get("row_nlls" if dpo else "questions")
    if not isinstance(rows, list) or len(rows) != (count if dpo else min(32, count)):
        return False
    for row in rows:
        if not isinstance(row, dict) or not finite(row.get("nll")) or type(row.get("exact")) is not bool:
            return False
        if detailed and (not row.keys() >= set(METRICS)
                         or not finite(row["nll_sum"]) or not finite(row["supervised_tokens"])
                         or any(row[k] is not None and not finite(row[k]) for k in METRICS[3:-1])
                         or (dpo and (row["dpo_score"] is None or row["dpo_anchor_nll"] is None))):
            return False
    return True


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


def _producer_dir(cache_dir):
    if cache_dir:
        directory = Path(cache_dir).expanduser()
        markers = ("binding.json", "index.json", "source_files.json")
        if any((directory / name).exists() for name in markers) or any(directory.glob("pack_*.bin")):
            return directory
    return None


def _source_files(streamer):
    return shard_digests(streamer, set(streamer.weight_map.values()))


def _check_local_weights(cache, streamer, *, allow_write: bool = True):
    _check_source_files(cache.dir, streamer, boundary_layer=cache.binding.get("boundary_layer"),
                        allow_write=allow_write)


def _check_source_files(directory, streamer, *, allow_write, boundary_layer=None):
    files = _source_files(streamer)
    names = set(streamer.weight_map.values())
    missing = names - files.keys()
    marker = directory / "source_files.json" if directory is not None else None
    binding = None
    if directory is not None and (directory / "binding.json").is_file():
        binding = json.loads((directory / "binding.json").read_text()).get("binding")
        if not isinstance(binding, dict):
            raise ValueError("Invalid cache binding for producer receipt")
        if boundary_layer is None:
            boundary_layer = binding.get("boundary_layer")
    if marker is not None and marker.is_file():
        previous = json.loads(marker.read_text())
        if (not isinstance(previous, dict) or previous.keys() != names
                or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in previous.values())):
            raise ValueError("Incomplete or invalid producer receipt in source_files.json")
        if any(previous[name] != digest for name, digest in files.items()):
            raise ValueError("Local model weights changed. Choose a fresh --cache-dir.")
        if boundary_layer is not None:
            if (not binding or binding.get("source_sha256") != _sha(previous)
                    or binding.get("boundary_layer") != boundary_layer):
                raise ValueError("Cache binding does not authenticate producer receipt")
        if missing:
            if not binding or boundary_layer is None or (
                binding.get("model_sha256") != prefix_identity_sha256(streamer, boundary_layer, previous)
            ):
                raise ValueError("Unverified purged prefix producer receipt")
            if not missing <= streamer.exclusive_prefix_names(boundary_layer):
                raise ValueError("Missing non-prefix model shard")
        return previous
    # Never re-sign a populated boundary cache, even under an exclusive writer lock.
    if marker is not None and (not allow_write or boundary_layer is not None and _producer_dir(directory)):
        raise ValueError("Missing producer receipt: source_files.json. Rebuild the boundary cache.")
    if missing:
        raise ValueError("Missing model shards without a verified producer receipt")
    if marker is not None:
        _atomic_write_json(marker, files)
    return files


def _validate_cache(backend, cache, examples, cfg, source_index):
    verified = set()
    for ex in examples:
        if ex.cache_key in verified:
            continue
        if not cache.has(ex.cache_key):
            raise ValueError(f"Missing boundary row {ex.example_id}")
        entry = cache.entries[ex.cache_key]
        if entry.quant_meta["mode"] != cfg.cache.cache_dtype:
            raise ValueError("Cache precision mismatch. Use the producer's --cache-dtype.")
        if source_index is not None:
            source = source_index.get(ex.cache_key, {})
            if source.get("sha256") != entry.sha256 or source.get("quant_meta") != entry.quant_meta:
                raise ValueError("Worker replica differs from shared cache. Refresh the replica.")
        cache.verify_entry(ex.cache_key)
        verified.add(ex.cache_key)
    if hasattr(backend, "validate_prefix_cache"):
        backend.validate_prefix_cache(examples, cache, cfg.boundary_layer)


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
            freeze_readout_layers=self.config.freeze_readout_layers,
            train_full_suffix=self.config.train_full_suffix,
            max_seq_len=self.config.max_seq_len,
            batch_size=self.config.batch_size,
            est_num_examples=max(1, est_n),
            avg_tokens_per_example=avg_tok,
            purge_prefix_shards=self.config.cache.purge_prefix_shards,
        )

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
        checked = resume_preflight(self.config) if resume else None
        self._run_start = self._phase_start = time.perf_counter()
        self._timed_phase = "initializing"
        self._durations = {}
        with Sampler(self.out_dir) as sampler:
            self.sampler = sampler
            try:
                return self._run(resume=resume, checked=checked)
            except Exception as exc:
                self._update_status(state="failed", phase="error", error=str(exc))
                raise
            finally:
                sampler.backend = None

    def _run(self, *, resume: bool, checked) -> dict[str, Any]:
        latest, saved_sig, dataset, backend, tokenizer, suffix_info = checked or (None,) * 6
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

        backend = backend or (self.resident and self.resident.backend) or _create_backend(self.config, self.workspace_root)
        self.config.backend = backend.name
        self.sampler.backend = backend
        if self.config.cache_only and self.config.stq_resident_gb and backend.name == "mlx":
            backend.prefix_stq_gb = self.config.stq_resident_gb
        self.spec = backend.spec
        tokenizer = tokenizer or (self.resident and self.resident.tokenizer) or SimpleTokenizerAdapter.load(
            backend.streamer.model_dir, vocab_size_hint=self.spec.vocab_size
        )
        if self.resident:
            self.resident.backend, self.resident.tokenizer = backend, tokenizer
        from .zero_regression_gate import check_no_holdout_sentinel_in_ancestors

        check_no_holdout_sentinel_in_ancestors(Path(self.config.data))
        if self.config.val_data:
            check_no_holdout_sentinel_in_ancestors(Path(self.config.val_data))
        dataset = dataset or prepare_dataset(
            self.config.data,
            tokenizer,
            val_data_path=self.config.val_data,
            objective=self.config.objective,
            max_seq_len=self.config.max_seq_len,
            seed=self.config.seed,
        )
        dpo = self.config.objective == "dpo"
        spec = DpoScoringSpec.from_config(self.config) if dpo else None
        val_subset = _validation_rows(self.config, dataset)
        bank = _validation_bank(self.config, dataset, val_subset)
        track_questions = bank is not None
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
        if not resume and self.config.freeze_readout_layers == 0 and plan.freeze_readout_layers > 0:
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
        cache_dir = (
            Path(self.config.cache.cache_dir).expanduser()
            if self.config.cache.cache_dir
            else default_shared_cache_dir(
                self.workspace_root,
                self.config.model,
                backend.streamer.identity_sha256(boundary_k),
                boundary_k,
                self.config.cache.cache_dtype,
            )
        )
        self.config.cache.cache_dir = str(cache_dir)
        source_index = None
        if self.replica and self.config.require_cache:
            with _cache_access(cache_dir, True):
                _cache_binding(backend, boundary_k, cache_dir)
                source_index = json.loads((cache_dir / "index.json").read_text())["entries"]
            cache_dir = Path(self.replica)
        self.config.save(self.out_dir / "run_config.json")
        cache: PackedBoundaryCache | None = None
        try:
            with _cache_access(cache_dir, self.config.require_cache):
                binding = _cache_binding(backend, boundary_k, cache_dir, allow_write=not self.config.require_cache)
                cache = PackedBoundaryCache(
                    cache_dir,
                    binding,
                    cache_dtype=self.config.cache.cache_dtype,
                    group_size=self.config.cache.group_size,
                    disk_quota_gb=self.config.cache.disk_quota_gb,
                    pack_shard_max_mb=self.config.cache.pack_shard_max_mb,
                    stem_ram_cache_gb=stem_ram_gb,
                    require_cache=self.config.require_cache,
                )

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
                    _validate_cache(backend, cache, all_examples, self.config, source_index)
                    precache_stats = dict(newly_cached=0, reused=len(all_examples), boundary_layer=boundary_k)
                else:
                    precache_stats = backend.precache_prefix(
                        all_examples, cache, boundary_k,
                        purge_during_stream=self.config.cache.purge_prefix_shards,
                        on_progress=_on_cache_progress,
                    )
                    _check_local_weights(cache, backend.streamer, allow_write=False)
            precache_stats["elapsed_sec"] = round(time.perf_counter() - t_cache0, 3)

            purge_stats = None
            if self.config.cache.purge_prefix_shards and not self.config.require_cache:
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
            suffix_info = suffix_info or (
                self.resident.setup(backend, boundary_k, self.config)
                if self.resident
                else backend.setup_suffix(boundary_k, self.config)
            )
            self._emit_event("suffix_ready", suffix_info)

            expected_sig = saved_sig or _structural_signature(
                self.config, boundary_k, backend=backend, tokenizer=tokenizer
            )
            scoring_binding = _scoring_binding(binding, expected_sig)

            def load_initial_policy():
                ws_audit = backend.warmstart_weights(self.config.warmstart_from)
                self._emit_event("warmstart_loaded", ws_audit)
                if isinstance(ws_audit, dict):
                    if int(ws_audit.get("copied", 0)) <= 0:
                        raise ValueError(
                            f"Warmstart from {self.config.warmstart_from!r} copied 0 parameters ({ws_audit}); "
                            "refusing to silently train from scratch!"
                        )
                    if dpo and spec.ref_source == "warmstart" and ws_audit.get("skipped_missing"):
                        raise ValueError("Incomplete warmstart reference mapping")
                    mismatch = ws_audit.get("skipped_shape_mismatch") or ws_audit.get("skipped_mismatch")
                    if mismatch:
                        raise ValueError(
                            f"Warmstart from {self.config.warmstart_from!r} encountered shape mismatches: "
                            f"{mismatch[:5]}"
                        )

            if self.config.warmstart_from and latest is None and not self.config.train_full_suffix:
                load_initial_policy()

            # Read metadata first. Restore step-N weights only after frozen measurements.
            start_step = 0
            best_val_nll: float | None = None
            best_step: int | None = None
            stock_t1_cache: dict[str, Any] | None = None
            stale_validations = 0
            early_stopped = False

            validation_key = _validation_key(self.config, val_subset, scoring_binding, backend.name)
            if latest is not None:
                ckpt_meta = json.loads((latest / "state.json").read_text())
                start_step = int(ckpt_meta.get("step", 0))
                if ckpt_meta.get("validation_key") == validation_key:
                    stale_validations = ckpt_meta.get("stale_validations", 0)
                    best_val_nll = ckpt_meta.get("best_val_nll")
                    best_step = ckpt_meta.get("best_step")
                    stock_t1_cache = ckpt_meta.get("stock_t1_cache")
                elif val_subset:
                    self._emit_event("validation_cache_invalidated", {"step": start_step})

            # Build independent-cursor TokenBudgetScheduler (`--pass-tokens`, `--long-row-tokens`)
            if self.config.objective == "dpo":
                unit_list = [list(pair) for pair in ordered_pairs(dataset.train)]
            else:
                unit_list = [[ex] for ex in dataset.train]

            units_per_step = max(1, self.config.batch_size * self.config.grad_accum_steps)
            expected_tokens = sum(ex.seq_len for ex in dataset.train) * units_per_step / len(unit_list)

            if self.config.objective == "dpo":
                self._update_status(phase="caching_dpo_reference_logprobs")
                ctx = cache.bind_reference_context(
                    {
                        "binding": scoring_binding,
                        "backend": backend.name,
                        "quant_mode": self.config.quant_mode,
                        "rco_target_bpw": round(float(self.config.rco_target_bpw), 4),
                        "cache_dtype": self.config.cache.cache_dtype,
                        "group_size": int(self.config.cache.group_size),
                        "ce_chunk_tokens": int(self.config.ce_chunk_tokens),
                    },
                    dpo_norm=spec.norm, span_shares=self.config.span_shares,
                    dpo_ref_source=spec.ref_source, ref_adapter_digest=expected_sig.get("ref_adapter_digest"),
                )
                backend.configure_references(self.config, ctx)
                rem_steps = max(0, self.config.steps - start_step)
                if not self.config.train_full_suffix and rem_steps * units_per_step < len(unit_list):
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
                    needed_dpo_rows = scheduled_train + val_subset
                else:
                    needed_dpo_rows = dataset.train + val_subset

                n_refs = backend.cache_reference_logprobs(
                    needed_dpo_rows, cache, chunk_tokens=self.config.ce_chunk_tokens
                )
                flush = cache.flush_ref_logprobs()
                self._emit_event("dpo_refs_cached", {"computed_rows": n_refs, "flush": flush._asdict()})
            elif self.config.objective == "sft" and float(self.config.sft_kl_weight) > 0.0:
                if self.config.train_full_suffix:
                    raise ValueError("sft_kl_weight > 0 requires LoRA SFT (frozen base suffix)")
                self._update_status(phase="caching_sft_kl_topk_references")
                from .sft_kl_anchor import SFTKLTopKStore, compute_sft_kl_context_sha16
                from .shards import tensor_layer_index

                suffix_shards: set[str] = set()
                for tname, sname in backend.streamer.weight_map.items():
                    lidx = tensor_layer_index(tname)
                    if lidx is None or int(lidx) >= boundary_k:
                        suffix_shards.add(sname)
                ctx_sha16 = compute_sft_kl_context_sha16(
                    cache_binding=scoring_binding,
                    backend_name=backend.name,
                    boundary_layer=boundary_k,
                    quant_mode=self.config.quant_mode,
                    rco_target_bpw=self.config.rco_target_bpw,
                    requested_topk=self.config.sft_kl_topk,
                    model_dir=backend.streamer.model_dir,
                    shard_filenames=suffix_shards,
                )
                cache_writable = (not self.config.require_cache) and (not self.replica)
                kl_store = SFTKLTopKStore(
                    cache_dir=cache.dir,
                    run_out_dir=self.out_dir,
                    context_sha16=ctx_sha16,
                    requested_topk=self.config.sft_kl_topk,
                    cache_writable=cache_writable,
                )
                if not hasattr(backend, "bind_sft_kl_store") or not hasattr(backend, "cache_sft_kl_topk"):
                    raise ValueError(f"Backend {backend.name!r} does not implement SFT Top-K KL anchoring")
                backend.bind_sft_kl_store(kl_store)

                rem_steps_kl = max(0, self.config.steps - start_step)
                if rem_steps_kl * units_per_step < len(unit_list):
                    preview_sched_kl = TokenBudgetScheduler(
                        unit_list,
                        seed=self.config.seed,
                        ret_frac=self.config.ret_frac,
                        pass_tokens=self.config.pass_tokens,
                        long_row_tokens=self.config.long_row_tokens,
                        long_row_max_passes=1,
                        pack_bfd=bool(getattr(self.config, "pack_bfd", False)),
                    )
                    if start_step > 0:
                        preview_sched_kl.fast_forward(start_step, units_per_step)
                    needed_sft_kl_rows: list[TokenizedExample] = []
                    seen_kl_keys: set[tuple[str, int]] = set()
                    for st_i in range(start_step + 1, self.config.steps + 1):
                        mbs_p, _ = preview_sched_kl.next_step_microbatches(st_i, units_per_step, max_train_passes=1)
                        for mb_p in mbs_p:
                            for ex_p in mb_p:
                                tag_p = (ex_p.cache_key, id(ex_p))
                                if tag_p not in seen_kl_keys:
                                    seen_kl_keys.add(tag_p)
                                    needed_sft_kl_rows.append(ex_p)
                else:
                    needed_sft_kl_rows = list(dataset.train)

                n_kl_refs = backend.cache_sft_kl_topk(
                    needed_sft_kl_rows,
                    cache,
                    requested_topk=self.config.sft_kl_topk,
                    chunk_tokens=self.config.ce_chunk_tokens,
                )
                self._emit_event(
                    "sft_kl_refs_cached",
                    {
                        "computed_rows": n_kl_refs,
                        "sft_kl_weight": float(self.config.sft_kl_weight),
                        "sft_kl_topk": int(self.config.sft_kl_topk),
                        "context_sha16": ctx_sha16,
                    },
                )

            tracker = ExternalTrackerBridge(
                self.config.tracker, project=self.out_dir.name, config_dict=self.config.to_dict()
            )

            trace_identity = {k: expected_sig[k] for k in ("baseline_kind", "baseline_policy_id")}
            journal_rows = None
            bank_path = self.out_dir / "questions.json"
            if track_questions and latest is not None and bank_path.is_file():
                journal_rows = json.loads(bank_path.read_text())["rows"]
            if track_questions and latest is None:
                bank.update(trace_identity, baseline_model=self.config.model,
                            baseline_warmstart_from=self.config.warmstart_from)
                _atomic_write_json(bank_path, bank)
                if len(unit_list) <= 10000:
                    previews = []
                    for unit in unit_list:
                        ex = unit[0]
                        preview = dict(key=ex.cache_key, id=ex.example_id,
                                       prompt=ex.prompt_text[-180:], answer=ex.response_text[:140])
                        if dpo:
                            preview.update(key=pair_key(*unit), id=ex.pair_id,
                                           rejected=unit[1].response_text[:140])
                        previews.append(preview)
                    _atomic_write_json(self.out_dir / "attribution.json", {"bank": bank["id"], "rows": previews})

            def measure(enabled):
                return backend.evaluate_nll(
                    val_subset, cache, chunk_tokens=self.config.ce_chunk_tokens,
                    adapter_enabled=enabled, track_questions=track_questions and not dpo,
                    **({"loop_depth": 1} if not enabled else {}),
                    **({"return_per_example": True, "scoring_spec": spec} if dpo else {}),
                )

            def policy_record(raw):
                record = dict(raw)
                if dpo:
                    questions = []
                    record["dpo_loss"] = _compute_dpo_gate_loss(
                        spec, val_subset, record.pop("row_nlls", None), cache, ctx, questions=questions
                    )
                    record["questions"] = questions
                # Gate scoring uses current positions. The journal retains
                # the original local IDs even when skipped rows are renumbered.
                if journal_rows is not None:
                    for question, local in zip(record["questions"], journal_rows, strict=True):
                        for key in ("example_id", "pair_id"):
                            if key in local:
                                question[key] = local[key]
                return record

            def validate_policy():
                if self.config.objective != "looped_sft":
                    return policy_record(measure(True)), None
                multi = backend.evaluate_multi_depth_nll(
                    val_subset, cache, expected_sig["loop_eval_depths"],
                    chunk_tokens=self.config.ce_chunk_tokens, cached_stock_t1=stock_t1_cache,
                )
                by_depth = multi["by_depth"]
                return {
                    **by_depth[str(expected_sig["primary_depth"])],
                    "nll_by_T": {k: v["nll"] for k, v in by_depth.items()},
                    "anchor_only_t2": multi.get("anchor_only_t2"),
                    "loop_gain_t2": multi.get("loop_gain_t2"),
                    "state_gain_t2": multi.get("state_gain_t2"),
                }, multi

            def restore_stock(data):
                if _valid_stock(data, len(val_subset), dpo=dpo, track=track_questions or dpo,
                                detailed=backend.name in ("mlx", "torch")):
                    return _stock_rows(data, val_subset, storing=False)
                return None

            selection_key = "dpo_loss" if dpo else "nll"
            stock_t1_cache = restore_stock(stock_t1_cache)
            if val_subset and stock_t1_cache is None:
                self._update_status(phase="validating")
                stock_val_disk = (
                    Path(cache.dir)
                    / f"stock_val_{validation_key[:24]}_{self.config.objective}_q{int(track_questions)}.json"
                )
                previous = getattr(self.resident, "stock_validation", None)
                if previous is not None and previous[0] == validation_key:
                    stock_t1_cache = restore_stock(previous[1])
                if stock_t1_cache is not None:
                    self._emit_event("stock_validation_reused", {"key": validation_key, "source": "resident"})
                elif stock_val_disk.is_file():
                    try:
                        payload = json.loads(stock_val_disk.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        payload = None
                    if isinstance(payload, dict) and payload.get("validation_key") == validation_key:
                        stock_t1_cache = restore_stock(payload.get("data"))
                        if stock_t1_cache is not None:
                            self._emit_event("stock_validation_reused", {"key": validation_key, "source": "disk"})
                if stock_t1_cache is None:
                    # A scalar sum reference cannot supply code metrics, even for stock/sum.
                    stock_t1_cache = measure(False)
                    if backend.name in ("mlx", "torch"):
                        stock_t1_cache["validation_version"] = 3
                    if not self.config.require_cache and not self.replica:
                        try:
                            _atomic_write_json(stock_val_disk, {
                                "validation_key": validation_key,
                                "data": _stock_rows(stock_t1_cache, val_subset, storing=True),
                            })
                        except OSError as exc:
                            self._emit_event("stock_validation_write_failed", {"error": str(exc)})
            stock_receipt = _stock_rows(stock_t1_cache, val_subset, storing=True) if stock_t1_cache else None
            if self.resident is not None:
                self.resident.stock_validation = (validation_key, stock_receipt)

            if latest is not None:
                backend.load_checkpoint(latest)
                self._emit_event("resumed_checkpoint", {
                    "checkpoint": str(latest), "start_step": start_step, **trace_identity,
                })
            elif self.config.warmstart_from and self.config.train_full_suffix:
                load_initial_policy()
            if val_subset and start_step == 0:
                baseline = policy_record(measure(True) if self.config.warmstart_from else stock_t1_cache)
                best_val_nll = baseline[selection_key]
                self._emit_event("validation", {
                    **baseline, "step": 0, "stock_t1": trace_identity["baseline_kind"] == "frozen",
                    **trace_identity,
                })
                tracker.log({"val/nll": baseline["nll"], "val/perplexity": baseline["perplexity"]}, step=0)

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
            final_depth_sweep = None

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
                        **({"pair_keys": [pair_key(c, r) for c, r in ordered_pairs(flat_step_examples)]} if dpo else {}),
                        "input_tokens": sum(ex.seq_len for ex in flat_step_examples),
                        "expected_input_tokens": round(expected_tokens, 2),
                        "tok_per_sec": tok_per_sec,
                        "stem_cache": cache.l1_cache.stats(),
                        **step_metrics,
                        "eligible_update": bool(
                            (self.config.train_full_suffix or step > self.config.freeze_lora_steps)
                            and step_metrics.get("lora_lr", step_metrics["lr"]) > 0
                        ),
                        **trace_identity,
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
                    final_depth_sweep = None
                    if val_subset and (
                        step % max(1, self.config.eval.eval_every_steps) == 0 or step == self.config.steps
                    ):
                        self._update_status(phase="validating", step=step)
                        val_record, final_depth_sweep = validate_policy()
                        selection_loss = val_record[selection_key]
                        improved = best_val_nll is None or selection_loss < best_val_nll
                        stale_validations = 0 if improved else stale_validations + 1
                        patience = self.config.early_stopping_patience
                        early_stopped = 0 < patience <= stale_validations and step < self.config.steps
                        if best_val_nll is None or selection_loss <= best_val_nll:
                            best_val_nll = selection_loss
                            best_step = step
                        self._emit_event("validation", {
                            "step": step, "best_val_nll": best_val_nll, **val_record, **trace_identity,
                        })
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
                                **{k: expected_sig[k] for k in ("ref_adapter_path", "ref_adapter_digest") if k in expected_sig},
                                "rows_digest_version": 2,
                                "tokenizer_dir": str(backend.streamer.model_dir),
                                "stale_validations": stale_validations,
                                "stock_t1_cache": stock_receipt,
                                "validation_key": validation_key,
                                "validation_size": len(val_subset),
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

                # Zero-FLOP Curvature-Conditioned Eigen-SWA Readout (with optional validation safety gate)
                eigen_swa_report: dict[str, Any] | None = None
                if self.config.eigen_swa and backend.eigen_swa_ready():
                    self._update_status(phase="eigen_swa_readout", step=last_step)
                    cand_dir = self.out_dir / "eigen_swa_candidate_adapters"

                    if val_subset and val_record is None:
                        val_record, final_depth_sweep = validate_policy()
                    raw_snapshot = backend.snapshot_trainable_weights()
                    eswa_stats = backend.apply_eigen_swa()
                    if val_subset and val_record is not None:
                        try:
                            eswa_val, eswa_multi = validate_policy()
                        except Exception:
                            backend.restore_trainable_weights(raw_snapshot)
                            raise
                        raw_nll = float(val_record["nll"])
                        eswa_nll = float(eswa_val["nll"])
                        gate_metric = "dpo_loss" if dpo else "val_nll"
                        raw_gate_val = val_record[selection_key]
                        eswa_gate_val = eswa_val[selection_key]
                        delta_gate = eswa_gate_val - raw_gate_val
                        delta_nll = eswa_nll - raw_nll
                        accepted = (not self.config.eigen_swa_val_gate) or (eswa_gate_val <= raw_gate_val)
                        if accepted:
                            if cand_dir.exists():
                                shutil.rmtree(cand_dir, ignore_errors=True)
                            val_record = eswa_val
                            final_depth_sweep = eswa_multi
                            if best_val_nll is None or eswa_gate_val <= best_val_nll:
                                best_val_nll = eswa_gate_val
                                best_step = last_step
                        else:
                            alt_cfg = dataclasses.replace(self.config, export_sushi_fold=False)
                            try:
                                backend.export_adapters(cand_dir, alt_cfg)
                            finally:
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
                                    "raw_dpo_loss": round(raw_gate_val, 6),
                                    "eigen_swa_dpo_loss": round(eswa_gate_val, 6),
                                    "delta_dpo_loss": round(delta_gate, 6),
                                }
                                if dpo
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
                status = cache.close()
                if not status.ok:
                    self._emit_event("reference_flush_failed", {"error": status.error})
