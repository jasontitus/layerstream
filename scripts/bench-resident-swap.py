"""Measure real cached A/B/A training in the resident MLX worker with fixed questions."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from layerstream import warm  # noqa: E402
from layerstream.config import EvalConfig, RunConfig  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=ROOT / "runs/question-bank-distance")
    parser.add_argument("--steps", type=int, choices=range(2, 17), default=4)
    parser.add_argument("--questions", type=int, choices=range(1, 33), default=2)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    cfg = RunConfig.load(args.template / "run_config.json")
    if not cfg.val_data or not cfg.cache.cache_dir:
        parser.error("Use an existing local MLX run with separate train and validation sets")
    cfg.model = str(Path(cfg.model).expanduser().resolve())
    cfg.val_data = str(Path(cfg.val_data).expanduser().resolve())
    cfg.cache.cache_dir = str(Path(cfg.cache.cache_dir).expanduser().resolve())
    cfg.cache.purge_prefix_shards = False
    cfg.tracker = "jsonl"
    cfg.target_memory_gb = 24
    cfg.steps = cfg.save_every_steps = args.steps
    cfg.batch_size = cfg.grad_accum_steps = 1
    cfg.early_stopping_patience = 0
    cfg.eval = EvalConfig(
        engine="builtin",
        eval_every_steps=args.steps,
        max_eval_samples=args.questions,
        compare_generations=False,
    )
    rows = [line for line in Path(cfg.data).read_text().splitlines() if line.strip()]
    if not warm.compatible(cfg) or len(rows) < 4:
        parser.error("Use a warm-compatible cached Qwen4 run with at least four training examples")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for i, name in enumerate(("a", "b", "repeat_a")):
            out = root / name
            out.mkdir()
            cfg.output_dir = str(out)
            path = out / "input.jsonl"
            path.write_text("\n".join(rows[i % 2 :: 2]) + "\n")
            cfg.data = str(path)
            cfg.save(out / "source.json")
            t = time.monotonic()
            warm.run_job(ROOT, out / "source.json", None)
            wall = time.monotonic() - t
            status = json.loads((out / "status.json").read_text())
            bank = json.loads((out / "questions.json").read_text())
            if (
                status["state"] != "completed"
                or status["precache"]["newly_cached"]
                or status["suffix"]["resident_reuse"] != (i != 0)
                or any(q["overlap"] for q in bank["rows"])
                or len(bank["rows"]) != args.questions
            ):
                raise RuntimeError("Unexpected cache, validation, or resident state")
            events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
            steps = [e for e in events if e["event"] == "train_step"]
            if len(steps) != cfg.steps:
                raise RuntimeError("Incomplete training")
            score = status["latest_val"]
            results[name] = dict(
                wall_s=round(wall, 4),
                bank=bank["id"],
                train_rows=bank["train_count"],
                steps_s=[e["step_sec"] for e in steps],
                losses=[e["loss"] for e in steps],
                nll=score["nll"],
                questions=score["questions"],
                base=status["eval_report"]["builtin"]["base"]["nll"],
                adapter_sha256=hashlib.sha256(
                    (out / "exported_adapters/mlx_adapter/adapters.safetensors").read_bytes()
                ).hexdigest(),
            )
    print(json.dumps(results, indent=2))
    if (
        len({r["bank"] for r in results.values()}) != 1
        or len({r["base"] for r in results.values()}) != 1
    ):
        raise RuntimeError("Question bank or baseline changed")
    if any(
        results["a"][key] != results["repeat_a"][key]
        for key in ("adapter_sha256", "questions", "losses")
    ):
        raise RuntimeError("Restoring the original dataset changed training results")
    if results["a"]["adapter_sha256"] == results["b"]["adapter_sha256"]:
        raise RuntimeError("Changing the data did not affect the adapter")


if __name__ == "__main__":
    main()
