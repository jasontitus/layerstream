"""Replay a finished SFT run from just the exported adapter and its boundary cache."""

import json
import math
from pathlib import Path

from .backends import create_backend
from .config import RunConfig
from .data import SimpleTokenizerAdapter, prepare_dataset
from .datasets import question_bank
from .quant_cache import PackedBoundaryCache


def verify_adapter(directory: Path, tolerance: float = 1e-4) -> dict:
    cfg = RunConfig.load(directory / "run_config.json")
    if cfg.objective != "sft" or cfg.train_full_suffix or not cfg.lora_rank:
        raise ValueError("Adapter verification requires suffix LoRA SFT")
    expected = json.loads((directory / "eval_report.json").read_text())["builtin"]
    backend = create_backend(
        cfg.backend,
        cfg.model,
        target_memory_gb=cfg.target_memory_gb,
        reserve_memory_gb=cfg.reserve_memory_gb,
    )
    if backend.name != "mlx":
        raise ValueError("This verifier reads MLX adapters")
    tok = SimpleTokenizerAdapter.load(backend.streamer.model_dir, backend.spec.vocab_size)
    dataset = prepare_dataset(
        cfg.data, tok, val_data_path=cfg.val_data, seed=cfg.seed, max_seq_len=cfg.max_seq_len
    )
    rows = dataset.val or dataset.train
    rows = rows[: expected["num_evaluated"]]
    bank_file = directory / "questions.json"
    if bank_file.is_file():
        recorded = json.loads(bank_file.read_text())
        if question_bank([], rows[:32])["id"] != recorded["id"]:
            raise ValueError("Validation questions or supervision changed since training")
    k = cfg.boundary_layer
    cache = PackedBoundaryCache(
        cfg.cache.cache_dir,
        {
            "backend_family": "hf-causal-lm",
            "boundary_layer": k,
            "hidden_size": backend.spec.hidden_size,
            "model_sha256": backend.streamer.identity_sha256(k),
        },
        cache_dtype=cfg.cache.cache_dtype,
        group_size=cfg.cache.group_size,
    )
    for row in rows:
        cache.get(row.cache_key, verify_checksum=True)
    backend.setup_suffix(k, cfg)
    audit = backend.warmstart_weights(directory / "exported_adapters" / "mlx_adapter")
    if not audit["copied"] or audit["skipped_missing"] or audit["skipped_shape_mismatch"]:
        raise ValueError(f"Incomplete exported adapter: {audit}")
    result = {"loaded_tensors": audit["copied"], "rows": len(rows)}
    for label in ("base", "adapter"):
        reference = expected[label]
        recorded_questions = reference.get("questions", [])
        actual = backend.evaluate_nll(
            rows,
            cache,
            chunk_tokens=cfg.ce_chunk_tokens,
            adapter_enabled=label == "adapter",
            track_questions=bool(recorded_questions),
        )
        if recorded_questions:
            got = actual["questions"]
            if len(got) != len(recorded_questions):
                raise ValueError(f"{label} question count changed")
            for idx, (a, b) in enumerate(zip(got, recorded_questions, strict=True), 1):
                if a["exact"] != b["exact"] or not math.isclose(
                    a["nll"], b["nll"], abs_tol=tolerance, rel_tol=0
                ):
                    raise ValueError(f"{label} question {idx} failed verification")
            result[label + "_questions_verified"] = len(got)
        if actual["supervised_tokens"] != reference["supervised_tokens"] or not math.isclose(
            actual["nll"], reference["nll"], abs_tol=tolerance, rel_tol=0
        ):
            raise ValueError(f"{label} verification failed: {actual} vs {reference}")
        result[label + "_nll"] = actual["nll"]
    result["peak_gib"] = backend.peak_memory_gb()
    return result
