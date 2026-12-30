#!/usr/bin/env python3
"""Fail-fast 2-phase WiSE-FT capability screen on `128 GB Apple M5 Max` for `Mistral 5 Nano (95B-A7B)`.

Phase 1 (~12 min fail-fast gate):
  - Boot M5 Max Sushi with `--rem-lora` (`--prefix-cache-disk off`).
  - Generate `Hardest-5 (k=4 + 1T)` into `<run_dir>/screen_<arm>/probe5q_k4`.
  - Stop Sushi cleanly and score `Hardest-5 (k=4 + 1T)` uncontended on M5 Max.
  - Print full `k=1` and `k=4` metrics. If `k=4` `verified_fast_with_1t_repair_at_k < --fail-fast-min-hardest5`,
    print `[FAIL-FAST]` and exit 0 immediately (Rule 6: zero wasted compute).

Phase 2 (only if Phase 1 passes):
  - Reboot M5 Max Sushi with `--rem-lora`.
  - Generate `ANE Hybrid 8 (k=4)`, `val_m4_20 (k=1 + 1T)`, and `Embedded CPU 12 (k=1)`.
  - Stop Sushi cleanly.
  - Score `Embedded CPU 12 (k=1)` locally (`PATH=/opt/homebrew/bin:$PATH`), `ANE Hybrid 8 (k=4)` on
    `192.168.70.62` under `/tmp/m1_mini_ane8_score.lock` (`fcntl.flock`), and `val_m4_20 (k=1)` on M5 Max.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path("/Users/jasontitus/experiments/layerstream")
DEFAULT_SCRATCH = Path(
    "/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch"
)
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(DEFAULT_SCRATCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_stage_next_vs_baseline import (  # noqa: E402
    generate_kbench_suite_with_repair,
    score_val_m4_20_uncontended_on_m5_max,
)
from run_ane_mastery_training_both_adapters import (  # noqa: E402
    ensure_m5_sushi_yielded_for_scoring,
    load_kbench_jsonl,
)
from run_mistral5_surgical_layerstream import (  # noqa: E402
    M5_HOST,
    M5_PORT,
    _boot_m5_mistral5,
    _log,
    _stop_m5_mistral5,
)
from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS  # noqa: E402

LOCK_PATH = Path("/tmp/m1_mini_ane8_score.lock")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--rem-lora", required=True)
    ap.add_argument("--fail-fast-min-hardest5", type=int, default=1)
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    arm = args.arm
    run_name = run_dir.name
    tag = f"screen_m5_{arm}"
    model_lbl = f"Mistral 5 Nano (95B-A7B) {run_name} {arm}"

    screen_d = run_dir / f"screen_{arm}"
    p5_d = screen_d / "probe5q_k4"
    ane_d = screen_d / "holdout_ane_hybrid_8"
    val_d = screen_d / "val_m4_20_k1"
    emb_d = screen_d / "holdout_cpu_xray_embedded_12_k1"
    for d in (p5_d, ane_d, val_d, emb_d):
        d.mkdir(parents=True, exist_ok=True)

    valm4_items = load_kbench_jsonl(DEFAULT_SCRATCH / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_tids = [str(it["task_id"]) for it in probe_items]

    # Phase 1: fail-fast gate on Hardest-5 (k=4 + 1T)
    _log(tag, f"=== PHASE 1: Hardest-5 (k=4 + 1T) fail-fast gate for {model_lbl} ===")
    api, mod = _boot_m5_mistral5(args.rem_lora, port=M5_PORT)
    try:
        _log(tag, "[1/1] Generating Hardest-5 (k=4 + 1T) on M5 Max...")
        generate_kbench_suite_with_repair(
            items=probe_items,
            suite_dir=p5_d,
            suite_name="probe5q",
            arm_tag=f"{run_name}_{arm}_p5k4",
            api_base=api,
            served_model=mod,
            m5_host=M5_HOST,
            metal_std="metal4.0",
            k_max=4,
            max_workers=1,
            max_tokens=12288,
            reasoning_budget_tokens=1536,
        )
    finally:
        _stop_m5_mistral5(M5_PORT)

    _log(tag, "Scoring Hardest-5 (k=4 + 1T) uncontended on M5 Max...")
    with ensure_m5_sushi_yielded_for_scoring(M5_HOST, f"{run_name}_{arm}_p5"):
        pc = score_val_m4_20_uncontended_on_m5_max(
            p5_d,
            arm_tag=f"{run_name}_{arm}_p5k4",
            task_ids=probe_tids,
            m5_host=M5_HOST,
            val36_kbench_local=DEFAULT_SCRATCH / "val36_kbench",
            k_max=4,
            margin=1.15,
        )
    (p5_d / "probe5q_5t_scaling_curve.json").write_text(json.dumps(pc, indent=2) + "\n", encoding="utf-8")
    curve = pc.get("scaling_curve", pc)
    k1 = curve.get("k=1", {})
    k4 = curve.get("k=4", {})
    _log(tag, f"Hardest-5 k=1: {json.dumps(k1)}")
    _log(tag, f"Hardest-5 k=4: {json.dumps(k4)}")

    k4_vf = int(k4.get("verified_fast_with_1t_repair_at_k") or 0)
    if k4_vf < args.fail_fast_min_hardest5:
        _log(
            tag,
            f"[FAIL-FAST] Hardest-5 k=4 verified_fast_with_1t_repair_at_k={k4_vf}/5 "
            f"< min={args.fail_fast_min_hardest5}; stopping immediately (zero wasted compute).",
        )
        return 0

    # Phase 2: full screen (ANE Hybrid 8 k=4, val_m4_20 k=1 + 1T, Embedded CPU 12 k=1)
    _log(tag, f"=== PHASE 2 PASSED GATE ({k4_vf}/5): running remaining 3 suites ===")
    api, mod = _boot_m5_mistral5(args.rem_lora, port=M5_PORT)
    try:
        _log(tag, "[1/3] Generating ANE Hybrid 8 (k=4) on M5 Max...")
        subprocess.run(
            [
                sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                "--out-dir", str(ane_d), "--api-base", api, "--served-model", mod,
                "--model-label", model_lbl, "--k", "4", "--generate-only",
            ],
            check=True,
        )
        _log(tag, "[2/3] Generating val_m4_20 (k=1 + 1T) on M5 Max...")
        generate_kbench_suite_with_repair(
            items=valm4_items,
            suite_dir=val_d,
            suite_name="val_m4_20",
            arm_tag=f"{run_name}_{arm}_k1",
            api_base=api,
            served_model=mod,
            m5_host=M5_HOST,
            metal_std="metal4.0",
            k_max=1,
            max_workers=1,
            max_tokens=12288,
            reasoning_budget_tokens=1536,
        )
        _log(tag, "[3/3] Generating Embedded CPU X-Ray 12 (k=1) on M5 Max...")
        subprocess.run(
            [
                sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                "--out-dir", str(emb_d), "--api-base", api, "--served-model", mod,
                "--model-label", model_lbl, "--k", "1", "--max-workers", "1", "--generate-only",
            ],
            check=True,
        )
    finally:
        _stop_m5_mistral5(M5_PORT)

    _log(tag, "Scoring Embedded CPU X-Ray 12 (k=1) locally with ld.lld on PATH...")
    env = {**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"}
    subprocess.run(
        [
            sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
            "--out-dir", str(emb_d), "--model-label", model_lbl, "--k", "1", "--score-only",
        ],
        env=env,
        check=True,
    )

    _log(tag, f"Acquiring {LOCK_PATH} to score ANE Hybrid 8 (k=4) on M1 mini (192.168.70.62)...")
    with LOCK_PATH.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        _log(tag, "Lock acquired; scoring ANE Hybrid 8 on M1 mini...")
        try:
            subprocess.run(
                [
                    sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                    "--out-dir", str(ane_d), "--model-label", model_lbl, "--k", "4", "--score-only",
                    "--ane-host", "192.168.70.62", "--ane-python", "/tmp/xray_ane_venv/bin/python",
                ],
                check=True,
            )
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    _log(tag, "Scoring val_m4_20 (k=1) uncontended on M5 Max...")
    with ensure_m5_sushi_yielded_for_scoring(M5_HOST, f"{run_name}_{arm}_valm4"):
        vc = score_val_m4_20_uncontended_on_m5_max(
            val_d,
            arm_tag=f"{run_name}_{arm}_k1",
            task_ids=valm4_tids,
            m5_host=M5_HOST,
            val36_kbench_local=DEFAULT_SCRATCH / "val36_kbench",
            k_max=1,
            margin=1.15,
        )
    (val_d / "val_m4_20_k1_summary.json").write_text(json.dumps(vc, indent=2) + "\n", encoding="utf-8")
    _log(tag, f"val_m4_20 (k=1): {json.dumps(vc.get('scaling_curve', vc))[:500]}")

    _log(tag, "FAIL-FAST 2-PHASE M5 SCREEN COMPLETE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
