#!/usr/bin/env python3
"""Queue and execute a paired 4-arm x 3-seed MLX A/B benchmark of LoRA Eigen-SWA & Rank Teleportation.

Waits with zero GPU usage until the active M5 Max workload (e.g. Sushi / X-Ray factory / kbench)
is completely finished, acquires `with_gpu_lock.sh` when available, pre-caches frozen prefix
activations once, runs all 12 paired arms (`baseline`, `eigen_swa`, `rank_teleport`, `both`
across seeds `42, 137, 2026`), verifies every exported adapter via `verify_adapter`, and writes
`AB_REPORT.md` and `ab_results.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
GPU_LOCK_SCRIPT = Path.home() / "experiments" / "mlx-stq-trainer" / "tools" / "with_gpu_lock.sh"
SUSHI_LOG = Path("/tmp/sushi_m5_xray_t1_factory.log")
XRAY_JOBS_DIR = Path.home() / "xray_m41_factory" / "jobs"
GPU_LOCK_PATH = Path("/tmp/sushi-gpu.lock.d")
GPU_LOCK_QUEUE = Path("/tmp/sushi-gpu.lock.d.queue")


def inspect_host_busy_state(*, sushi_idle_grace_sec: float = 1200.0) -> tuple[bool, str]:
    """Return `(is_busy, reason)` without touching Metal or competing for locks."""
    my_pid = os.getpid()

    # 1. Check active GPU lock symlink or queued waiters
    if GPU_LOCK_PATH.exists() or GPU_LOCK_PATH.is_symlink():
        return True, f"GPU lock held ({GPU_LOCK_PATH})"
    if GPU_LOCK_QUEUE.is_dir():
        try:
            queued = []
            for p in GPU_LOCK_QUEUE.iterdir():
                if p.name.startswith("."):
                    continue
                if p.is_symlink() and os.readlink(p) == "done":
                    continue
                queued.append(p.name)
            if queued:
                return True, f"GPU lock queue non-empty ({len(queued)} entries)"
        except OSError:
            pass

    # 2. Check active worker/scorer/training processes
    try:
        ps_out = subprocess.check_output(["ps", "-ax", "-o", "pid=,command="], text=True, timeout=5)
    except Exception as exc:
        return True, f"ps check failed: {exc}"

    sushi_alive = False
    for line in ps_out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_str, cmd = parts
        try:
            pid = int(pid_str)
        except ValueError:
            continue
        if pid == my_pid or "run_queued_eigen_swa_ab.py" in cmd:
            continue
        if "sushi --serve" in cmd:
            sushi_alive = True
            continue
        for marker in (
            "m5-local-gen",
            "m5_metal41_kbench_scorer.py",
            "gpu-lock.sh acquire",
            "with_gpu_lock.sh",
            "loop_sft_train.py",
            "run_stage_next_ds1214",
            "run_stage_next_mistral5",
            "produce_b20_stq270",
            "m5_stage4_cooperative_loop_sft_train",
        ):
            if marker in cmd:
                return True, f"active worker process pid={pid} ({marker})"

    # 3. Check active TCP connections on Sushi port 50543
    try:
        lsof_out = subprocess.run(
            ["lsof", "-nP", "-iTCP:50543", "-sTCP:ESTABLISHED"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        if "ESTABLISHED" in lsof_out:
            return True, "active TCP request ESTABLISHED on Sushi port 50543"
    except Exception:
        pass

    # 4. If Sushi server is still resident, require `sushi_idle_grace_sec` of quiet logs & job queue
    now = time.time()
    if XRAY_JOBS_DIR.is_dir():
        try:
            in_files = list(XRAY_JOBS_DIR.glob("*_in.jsonl"))
            for f in in_files:
                age = now - f.stat().st_mtime
                if age < sushi_idle_grace_sec:
                    return True, f"pending X-Ray batch file {f.name} (age {int(age)}s)"
        except OSError:
            pass

    if sushi_alive and SUSHI_LOG.is_file():
        try:
            age = now - SUSHI_LOG.stat().st_mtime
            if age < sushi_idle_grace_sec:
                return (
                    True,
                    f"Sushi factory server alive and active {int(age)}s ago "
                    f"(< {int(sushi_idle_grace_sec)}s idle grace)",
                )
        except OSError:
            pass

    return False, "host idle and ready"


def build_multi_domain_benchmark(suite_dir: Path) -> tuple[Path, Path]:
    """Build a deterministic 96-row (72 train / 24 val) 6-domain SFT benchmark."""
    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []

    for idx in range(16):
        # Domain 1: Modular arithmetic
        a, b, m = 17 + idx * 6, 23 + idx * 4, 19 + (idx % 5) * 2
        ans1 = (a * b + idx) % m
        row1 = {
            "prompt": f"[Math] Compute ({a} * {b} + {idx}) mod {m}. Reply with 'Answer: <int>'.",
            "completion": f"Step 1: {a} * {b} = {a * b}. Step 2: {a * b} + {idx} = {a * b + idx}. "
            f"Step 3: ({a * b + idx}) mod {m} = {ans1}.\nAnswer: {ans1}",
        }
        # Domain 2: Python complexity & invariants
        n_val = (idx + 3) * 4
        edges = n_val * (n_val - 1) // 2
        row2 = {
            "prompt": f"[Graph] How many undirected edges are in a complete graph K_{n_val}? Format: 'Edges: <int>'.",
            "completion": f"A complete graph on n={n_val} vertices has n*(n-1)/2 = {n_val}*{n_val - 1}/2 = {edges} edges.\nEdges: {edges}",
        }
        # Domain 3: Systems / byte-stride math
        rows_m, cols_m = 32 + idx * 8, 64
        nbytes = rows_m * cols_m * 2
        row3 = {
            "prompt": f"[Systems] Compute the byte footprint of a contiguous [{rows_m}, {cols_m}] bfloat16 tensor. Format: 'Bytes: <int>'.",
            "completion": f"Elements = {rows_m} * {cols_m} = {rows_m * cols_m}. At 2 bytes/element (bf16), footprint = {nbytes}.\nBytes: {nbytes}",
        }
        # Domain 4: SQL / relational cardinality
        left_n, match_k = 10 + idx * 3, 2 + (idx % 4)
        joined = left_n * match_k
        row4 = {
            "prompt": f"[SQL] Table A has {left_n} rows; each key matches {match_k} rows in Table B. How many rows does A INNER JOIN B return? Format: 'Rows: <int>'.",
            "completion": f"Each of the {left_n} rows in A joins with {match_k} rows in B, yielding {left_n} * {match_k} = {joined} rows.\nRows: {joined}",
        }
        # Domain 5: Bitwise / hex Masks
        shift = 3 + (idx % 9)
        mask_val = (1 << shift) - 1
        row5 = {
            "prompt": f"[Bitwise] What is the decimal value of the low-{shift}-bit mask `(1 << {shift}) - 1`? Format: 'Mask: <int>'.",
            "completion": f"2^{shift} = {1 << shift}, so (1 << {shift}) - 1 = {mask_val}.\nMask: {mask_val}",
        }
        # Domain 6: Sequence recurrence
        x0, d_step, terms = 5 + idx, 3 + (idx % 4), 6
        s_sum = terms * x0 + d_step * (terms * (terms - 1) // 2)
        row6 = {
            "prompt": f"[Series] Sum the first {terms} terms of the arithmetic sequence starting at {x0} with step {d_step}. Format: 'Sum: <int>'.",
            "completion": f"S = {terms}*{x0} + {d_step}*{terms * (terms - 1) // 2} = {s_sum}.\nSum: {s_sum}",
        }

        group = [row1, row2, row3, row4, row5, row6]
        if idx < 12:
            train_rows.extend(group)
        else:
            val_rows.extend(group)

    train_path = suite_dir / "dataset_train.jsonl"
    val_path = suite_dir / "dataset_val.jsonl"
    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n")
    val_path.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n")
    return train_path, val_path


def resolve_local_qwen_model() -> str:
    """Resolve locally cached Qwen2.5-0.5B-Instruct snapshot if present to avoid network traffic."""
    hf_snaps = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--Qwen--Qwen2.5-0.5B-Instruct"
        / "snapshots"
    )
    if hf_snaps.is_dir():
        for snap in sorted(hf_snaps.iterdir()):
            if (snap / "config.json").is_file():
                return str(snap)
    return "Qwen/Qwen2.5-0.5B-Instruct"


def run_ab_suite(suite_dir: Path, *, steps: int = 60, seeds: tuple[int, ...] = (42, 137, 2026)) -> dict[str, Any]:
    suite_dir.mkdir(parents=True, exist_ok=True)
    train_path, val_path = build_multi_domain_benchmark(suite_dir)
    cache_dir = suite_dir / "shared_cache"
    model_ref = resolve_local_qwen_model()

    def _run_cmd(argv: list[str]) -> None:
        if GPU_LOCK_SCRIPT.is_file():
            full_cmd = [str(GPU_LOCK_SCRIPT), "layerstream-eigen-swa-ab", "--", *argv]
        else:
            full_cmd = argv
        env = dict(os.environ)
        src_path = str(REPO_ROOT / "src")
        env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
        proc = subprocess.run(full_cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Command failed (rc={proc.returncode}): {' '.join(argv)}\n"
                f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )

    # 1. Pre-cache frozen prefix activations once (`K=16`)
    precache_out = suite_dir / "precache_only"
    _run_cmd(
        [
            str(PYTHON_BIN),
            "-m",
            "layerstream.cli",
            "train",
            "--model",
            model_ref,
            "--data",
            str(train_path),
            "--val-data",
            str(val_path),
            "--output",
            str(precache_out),
            "--backend",
            "mlx",
            "--boundary-layer",
            "16",
            "--target-memory-gb",
            "12",
            "--cache-dir",
            str(cache_dir),
            "--cache-only",
        ]
    )

    arms: list[tuple[str, list[str]]] = [
        ("baseline", []),
        ("eigen_swa", ["--eigen-swa"]),
        ("rank_teleport", ["--rank-teleport", "--teleport-every", "10"]),
        ("both", ["--eigen-swa", "--rank-teleport", "--teleport-every", "10"]),
    ]

    records: list[dict[str, Any]] = []
    for seed in seeds:
        for arm_name, extra_flags in arms:
            run_dir = suite_dir / f"arm_{arm_name}_seed{seed}"
            cfg_path = suite_dir / f"cfg_{arm_name}_seed{seed}.json"
            cfg_payload = {
                "model": model_ref,
                "data": str(train_path),
                "val_data": str(val_path),
                "output_dir": str(run_dir),
                "backend": "mlx",
                "boundary_layer": 16,
                "target_memory_gb": 12.0,
                "lora_rank": 16,
                "lora_alpha": 32.0,
                "steps": int(steps),
                "batch_size": 1,
                "grad_accum_steps": 2,
                "learning_rate": 3e-4,
                "save_every_steps": int(steps),
                "require_cache": True,
                "seed": int(seed),
                "cache": {"cache_dir": str(cache_dir), "cache_dtype": "fp8"},
                "eval": {"eval_every_steps": 15, "compare_generations": False},
            }
            cfg_path.write_text(json.dumps(cfg_payload, indent=2))

            t0 = time.perf_counter()
            _run_cmd(
                [
                    str(PYTHON_BIN),
                    "-m",
                    "layerstream.cli",
                    "train",
                    "--config",
                    str(cfg_path),
                    *extra_flags,
                ]
            )
            wall_s = time.perf_counter() - t0

            # Cryptographic + NLL replay verification
            _run_cmd([str(PYTHON_BIN), "-m", "layerstream.cli", "verify", str(run_dir)])

            eval_rep = json.loads((run_dir / "eval_report.json").read_text())
            base_nll = float(eval_rep["builtin"]["base"]["nll"])
            final_nll = float(eval_rep["builtin"]["adapter"]["nll"])
            final_ppl = float(eval_rep["builtin"]["adapter"]["perplexity"])
            eswa_info = eval_rep.get("eigen_swa")

            step_times: list[float] = []
            teleport_jumps = 0
            for line in (run_dir / "events.jsonl").read_text().splitlines():
                ev = json.loads(line)
                if ev.get("event") == "train_step":
                    step_times.append(float(ev["step_sec"]))
                    if "rank_teleport" in ev:
                        teleport_jumps += 1

            records.append(
                {
                    "arm": arm_name,
                    "seed": seed,
                    "base_nll": round(base_nll, 6),
                    "final_nll": round(final_nll, 6),
                    "final_perplexity": round(final_ppl, 4),
                    "nll_reduction_pct": round(100.0 * (base_nll - final_nll) / max(base_nll, 1e-9), 3),
                    "wall_sec": round(wall_s, 3),
                    "median_step_ms": round(
                        1000.0 * sorted(step_times)[len(step_times) // 2], 2
                    )
                    if step_times
                    else None,
                    "teleport_jumps": teleport_jumps,
                    "eigen_swa": eswa_info,
                    "verified": True,
                }
            )

    summary_by_arm: dict[str, Any] = {}
    base_by_seed = {r["seed"]: r["final_nll"] for r in records if r["arm"] == "baseline"}
    for arm_name, _ in arms:
        arm_recs = [r for r in records if r["arm"] == arm_name]
        mean_nll = sum(r["final_nll"] for r in arm_recs) / len(arm_recs)
        mean_wall = sum(r["wall_sec"] for r in arm_recs) / len(arm_recs)
        mean_step_ms = sum(r["median_step_ms"] or 0.0 for r in arm_recs) / len(arm_recs)
        paired_deltas = [r["final_nll"] - base_by_seed[r["seed"]] for r in arm_recs]
        wins = sum(1 for d in paired_deltas if d < -1e-6)
        ties = sum(1 for d in paired_deltas if abs(d) <= 1e-6)
        summary_by_arm[arm_name] = {
            "runs": len(arm_recs),
            "mean_val_nll": round(mean_nll, 6),
            "mean_paired_delta_vs_baseline": round(sum(paired_deltas) / len(paired_deltas), 6),
            "wins_ties_losses_vs_baseline": f"{wins}W-{ties}T-{len(arm_recs) - wins - ties}L",
            "mean_wall_sec": round(mean_wall, 3),
            "mean_median_step_ms": round(mean_step_ms, 2),
        }

    payload = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": "Apple M5 Max (128 GB Unified Memory)",
        "model": "Qwen/Qwen2.5-0.5B-Instruct (boundary K=16, LoRA r=16, alpha=32)",
        "steps": steps,
        "seeds": list(seeds),
        "summary_by_arm": summary_by_arm,
        "runs": records,
    }
    (suite_dir / "ab_results.json").write_text(json.dumps(payload, indent=2))

    md_lines = [
        "# LoRA Eigen-SWA & Rank-Gauge Teleportation Paired A/B Benchmark",
        "",
        f"- **Completed (UTC):** `{payload['completed_at_utc']}`",
        f"- **Hardware:** `{payload['hardware']}`",
        f"- **Model & Geometry:** `{payload['model']}` (`steps={steps}`, `batch_size=1`, `grad_accum=2`, `12/12` `layerstream verify` PASS)",
        "",
        "## Summary Across Seeds (`42, 137, 2026`)",
        "",
        "| Arm | Mean Held-Out Val NLL | Paired `ΔNLL` vs. Baseline | W-T-L vs. Baseline | Median Step (`ms`) | Mean Wall (`s`) |",
        "| :--- | ---: | ---: | :---: | ---: | ---: |",
    ]
    for arm_name, s in summary_by_arm.items():
        md_lines.append(
            f"| `{arm_name}` | `{s['mean_val_nll']:.6f}` | `{s['mean_paired_delta_vs_baseline']:+.6f}` | "
            f"`{s['wins_ties_losses_vs_baseline']}` | `{s['mean_median_step_ms']:.2f}` | `{s['mean_wall_sec']:.2f}` |"
        )
    md_lines.extend(
        [
            "",
            "## Per-Seed Breakdown",
            "",
            "| Seed | Arm | Base NLL | Final Val NLL | Eigen-SWA Readout `ΔNLL` | Accepted | Teleport Jumps | Median Step (`ms`) |",
            "| ---: | :--- | ---: | ---: | ---: | :---: | ---: | ---: |",
        ]
    )
    for r in records:
        es = r["eigen_swa"] or {}
        es_d = f"{es['delta_nll']:+.6f}" if "delta_nll" in es else "n/a"
        es_acc = str(es.get("accepted", "n/a"))
        md_lines.append(
            f"| `{r['seed']}` | `{r['arm']}` | `{r['base_nll']:.6f}` | `{r['final_nll']:.6f}` | "
            f"`{es_d}` | `{es_acc}` | `{r['teleport_jumps']}` | `{r['median_step_ms']:.2f}` |"
        )
    (suite_dir / "AB_REPORT.md").write_text("\n".join(md_lines) + "\n")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "runs" / "eigen_swa_ab_suite"),
        help="Output directory for queued A/B suite results",
    )
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--poll-seconds", type=float, default=60.0)
    ap.add_argument("--sushi-idle-grace-seconds", type=float, default=1200.0)
    ap.add_argument("--check-only", action="store_true", help="Print current host busy state and exit")
    ap.add_argument("--run-now", action="store_true", help="Skip idle wait and run immediately")
    args = ap.parse_args()

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    status_file = out_dir / "queue_status.json"

    def _log(msg: str, state: str, **extra: Any) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        line = f"[{ts}] [{state}] {msg}"
        print(line, flush=True)
        status_file.write_text(
            json.dumps({"updated_at_utc": ts, "state": state, "message": msg, **extra}, indent=2)
        )

    busy, reason = inspect_host_busy_state(sushi_idle_grace_sec=args.sushi_idle_grace_seconds)
    if args.check_only:
        print(json.dumps({"busy": busy, "reason": reason}, indent=2))
        return 0

    if not args.run_now:
        _log(f"Queued A/B watcher started (initial check: busy={busy}, reason={reason})", "queued", busy=busy, reason=reason)
        consecutive_idle = 0
        while True:
            busy, reason = inspect_host_busy_state(
                sushi_idle_grace_sec=args.sushi_idle_grace_seconds
            )
            if not busy:
                consecutive_idle += 1
                if consecutive_idle >= 2:
                    _log("Host confirmed idle across 2 consecutive checks; launching paired A/B suite.", "running")
                    break
            else:
                consecutive_idle = 0
                _log(f"Waiting for active job to finish: {reason}", "waiting", reason=reason)
            time.sleep(max(5.0, float(args.poll_seconds)))

    try:
        result = run_ab_suite(out_dir, steps=args.steps)
        _log(
            "Paired 12-run Eigen-SWA & Rank Teleportation A/B suite completed.",
            "completed",
            summary_by_arm=result["summary_by_arm"],
            report_md=str(out_dir / "AB_REPORT.md"),
        )
        return 0
    except Exception as exc:
        _log(f"A/B suite failed: {exc}", "failed", error=str(exc))
        raise


if __name__ == "__main__":
    sys.exit(main())
