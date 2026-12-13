"""Measure an empty boundary cache, strict replay and fresh MLX question scoring.

Each phase starts in a fresh process. Only the final two scoring passes share
a loaded suffix with the Studio rescore. No attempt is made to flush OS caches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def elapsed(start):
    return round(time.perf_counter() - start, 4)


def train(cfg, rows):
    from layerstream.trainer import LayerStreamTrainer

    trainer = LayerStreamTrainer(cfg)
    plan = trainer.compute_plan()
    peak = max(plan.precache_peak_gb, plan.training_peak_gb)
    if not plan.fits_in_memory or peak > trainer.hardware.accelerator_free_gb:
        raise RuntimeError("Insufficient free memory or failed fit plan")
    if shutil.disk_usage(cfg.output_dir).free < (plan.cache_disk_gb + 2) * 2**30:
        raise RuntimeError("Insufficient scratch space")
    status = trainer.run()
    if status["state"] != "completed" or status["step"] != cfg.steps:
        raise RuntimeError("Training incomplete")
    cache = status["precache"]
    if (cache["reused"], cache["newly_cached"]) != (
        (2 * rows, 0) if cfg.require_cache else (0, 2 * rows)
    ):
        raise RuntimeError(f"Unexpected cache reuse {cache}")
    events = [
        json.loads(line) for line in (trainer.out_dir / "events.jsonl").read_text().splitlines()
    ]
    steps = [event for event in events if event["event"] == "train_step"]
    if len(steps) != cfg.steps:
        raise RuntimeError("Missing training events")
    scores = status["eval_report"]["builtin"]
    return dict(
        fit={
            k: status["plan"][k]
            for k in (
                "machine_budget_gb",
                "usable_compute_gb",
                "precache_peak_gb",
                "training_peak_gb",
                "cache_disk_gb",
                "boundary_layer",
                "fits_in_memory",
            )
        },
        precache=cache,
        training_peak_mlx_gib=max(s["peak_memory_gb"] for s in steps),
        steps_s=[s["step_sec"] for s in steps],
        losses=[s["loss"] for s in steps],
        scores={"base": scores["base"], "final": status["latest_val"]},
        exported_adapter_sha256=hashlib.sha256(
            (trainer.export_root / "mlx_adapter/adapters.safetensors").read_bytes()
        ).hexdigest(),
    )


def rescore(cfg, rows, start):
    from layerstream import studio_eval
    from layerstream.telemetry import Sampler

    run = Path(cfg.output_dir)
    job = run / "evaluations" / "fresh"
    job.mkdir(parents=True)
    # Capture the actual Studio score arguments so the warm passes use the
    # same backend, validation ordering and checked cache as the fresh job.
    with (
        Sampler(job) as sampler,
        patch.object(studio_eval, "score", wraps=studio_eval.score) as score,
    ):
        report = studio_eval.evaluate(
            run, job, dict(checkpoints=["final"], limit=rows), lambda **kw: None, sampler
        )
        first = elapsed(start)
        if (
            report["rows"] != rows
            or report["overlap"]
            or report["dropped"]
            or score.call_count != 2
        ):
            raise RuntimeError("Incomplete or overlapping validation bank")
        backend, cache, examples = score.call_args.args[:3]
        repeats = []
        for _ in range(2):
            result = {}
            for name in ("base", "final"):
                t = time.perf_counter()
                record = backend.evaluate_nll(
                    examples,
                    cache,
                    chunk_tokens=cfg.ce_chunk_tokens,
                    adapter_enabled=name == "final",
                    track_questions=True,
                )
                record["seconds"] = elapsed(t)
                result[name] = record
            repeats.append(result)
    return dict(
        fresh_pair_s=first,
        fresh=report["scores"],
        warm=repeats,
        validation_digest=report["digest"],
        evaluation_peak_mlx_gib=backend.peak_memory_gb(),
    )


def worker(root, phase, rows, start):
    from layerstream.backends.mlx_backend import MLXStreamingBackend
    from layerstream.config import RunConfig

    cfg = RunConfig.load(root / ("build.json" if phase == "build" else "replay.json"))
    loaded = []
    original = MLXStreamingBackend._load_single_layer

    def load(backend, layer_idx, *args, **kwargs):
        if layer_idx < cfg.boundary_layer:
            if phase != "build":
                raise RuntimeError(f"Unexpected prefix load in {phase}")
            loaded.append(layer_idx)
        return original(backend, layer_idx, *args, **kwargs)

    with patch.object(MLXStreamingBackend, "_load_single_layer", load):
        result = rescore(cfg, rows, start) if phase == "rescore" else train(cfg, rows)
    if phase == "build" and loaded != list(range(cfg.boundary_layer)):
        raise RuntimeError("Expected exactly one pass over frozen layers")
    result.update(
        prefix_layers_loaded=len(loaded),
        peak_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 4),
    )
    (root / f"{phase}-results.json").write_text(json.dumps(result, allow_nan=False))


def prepare(root, args):
    from layerstream.config import EvalConfig, RunConfig

    cfg = RunConfig.load(args.template / "run_config.json")
    if (
        cfg.backend != "mlx"
        or cfg.objective != "sft"
        or cfg.train_full_suffix
        or not cfg.val_data
        or not cfg.boundary_layer
        or cfg.lora_dropout
        or not Path(cfg.model).expanduser().is_dir()
    ):
        raise ValueError("Use a local MLX SFT run with separate JSONL validation and no dropout")
    for key in ("data", "val_data"):
        path = Path(getattr(cfg, key)).expanduser()
        with path.open() as source:
            lines = [next(source) for _ in range(args.rows)]
        dest = root / f"{key}.jsonl"
        dest.write_text("".join(lines))
        setattr(cfg, key, str(dest))
    cfg.model = str(Path(cfg.model).expanduser().resolve())
    cfg.cache.cache_dir = str(root / "boundaries")
    cfg.cache.stem_ram_cache_gb = 0
    cfg.cache.purge_prefix_shards = cfg.cache_only = cfg.phone_gradient = False
    cfg.native_workspace = cfg.warmstart_from = None
    cfg.tracker = "jsonl"
    cfg.target_memory_gb = 24
    cfg.steps = cfg.save_every_steps = args.steps
    cfg.early_stopping_patience = 0
    cfg.batch_size = cfg.grad_accum_steps = 1
    cfg.eval = EvalConfig(
        engine="builtin",
        eval_every_steps=args.steps,
        max_eval_samples=args.rows,
        compare_generations=False,
    )
    for phase in ("build", "replay"):
        cfg.require_cache = phase == "replay"
        cfg.output_dir = str(root / phase)
        cfg.validate()
        cfg.save(root / f"{phase}.json")


def compare(results, rows):
    fresh = results["rescore"]["fresh"]
    if fresh["final"]["sha256"] != results["replay"]["exported_adapter_sha256"]:
        raise RuntimeError("Studio restored a different adapter")
    pairs = [results["build"]["scores"], results["replay"]["scores"], *results["rescore"]["warm"]]
    diffs = {}
    for label in ("base", "final"):
        scores = [pair[label] for pair in pairs]
        if any(
            len(s["questions"]) != rows
            or s["supervised_tokens"] != fresh[label]["supervised_tokens"]
            for s in scores
        ):
            raise RuntimeError("Incomplete scores or changed supervision")
        diffs[label] = dict(
            replay_minus_build_nll=scores[1]["nll"] - scores[0]["nll"],
            fresh_minus_replay_nll=fresh[label]["nll"] - scores[1]["nll"],
            max_warm_vs_fresh_nll=max(abs(s["nll"] - fresh[label]["nll"]) for s in scores[2:]),
            max_warm_question_drift=max(
                abs(a["nll"] - b["nll"])
                for a, b in zip(scores[2]["questions"], scores[3]["questions"], strict=True)
            ),
            max_replay_vs_warm_question_drift=max(
                abs(a["nll"] - b["nll"])
                for s in scores[2:]
                for a, b in zip(scores[1]["questions"], s["questions"], strict=True)
            ),
        )
    return diffs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=ROOT / "runs/question-bank-distance")
    parser.add_argument("--rows", type=int, choices=range(2, 5), default=2, help="Rows per split")
    parser.add_argument("--steps", type=int, choices=range(2, 9), default=2)
    parser.add_argument("--max-drift", type=float, help="Optional maximum absolute NLL drift")
    args = parser.parse_args()
    if args.max_drift is not None and (args.max_drift < 0 or not math.isfinite(args.max_drift)):
        parser.error("Drift threshold must be nonnegative and finite")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    results = {"rows_per_split": args.rows, "steps": args.steps}
    with tempfile.TemporaryDirectory(prefix="layerstream-cache-cycle-") as tmp:
        root = Path(tmp).resolve()
        prepare(root, args)
        for phase in ("build", "replay", "rescore"):
            print(f"Starting {phase}", file=sys.stderr, flush=True)
            start = time.perf_counter()
            proc = multiprocessing.get_context("spawn").Process(
                target=worker, args=(root, phase, args.rows, start)
            )
            proc.start()
            proc.join()
            if proc.exitcode:
                raise RuntimeError(f"{phase} worker exited with code {proc.exitcode}")
            result = json.loads((root / f"{phase}-results.json").read_text())
            result["wall_s"] = elapsed(start)
            results[phase] = result
            pack = {
                p.name: (p.stat().st_size, p.stat().st_mtime_ns)
                for p in (root / "boundaries").glob("pack_*.bin")
            }
            if phase == "build":
                original = pack
                results["packed_bytes"] = sum(size for size, _ in pack.values())
            if not pack or pack != original:
                raise RuntimeError("Missing or modified boundary pack")
            print(f"{phase} finished in {result['wall_s']} s", file=sys.stderr, flush=True)
        results["drift"] = compare(results, args.rows)
    print(json.dumps(results, indent=2, allow_nan=False))
    if args.max_drift is not None and any(
        abs(v) > args.max_drift for d in results["drift"].values() for v in d.values()
    ):
        raise SystemExit("NLL drift exceeded requested threshold")


if __name__ == "__main__":
    main()
