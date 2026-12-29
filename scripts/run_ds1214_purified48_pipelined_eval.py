#!/usr/bin/env python3
"""Pipelined Multi-Mac Full-Suite Holdout Evaluator for `DeepSeek-V4.1-Flash-1214`
(`purified48_v2_cleanstock_wiseft_045_step-000016`, gate-eligible `5/8` vs. Stock `4/8`, `0` regressions, `0` caps).

Overlaps generation on `128 GB Apple M5 Max` with hardware scoring on the idle minis:
  1. Suite 1 (`holdout_ane_hybrid_8`, `k=4`): generate on `M5 Max` -> immediately score async on `8 GB M1 mini`.
  2. Suite 2 (`cpu_xray_holdout_12`, `k=4`): generate on `M5 Max` + time live on `24 GB M4 Pro mini` (concurrent w/ M1!).
  3. Suite 3 (`holdout_cpu_xray_embedded_12`, `k=4`): generate on `M5 Max` -> score async (QEMU + arm64 ABBA).
  4. Suite 4 (`holdout_universal_hybrid_8`, `k=4`): generate on `M5 Max` -> wait for M1 ANE scorer -> score async on BOTH `M1 mini` + `M4 Pro mini`.
  5. Suite 5 (`val_m4_20` 20t + `Hardest-5`, `k=4 + 1T`): generate on `M5 Max` -> stop Sushi -> score uncontended on `M5 Max`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch")
LOCAL_PY = os.path.abspath(str(REPO_ROOT / ".venv/bin/python"))

for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(DEFAULT_SCRATCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_stage_next_vs_baseline import (  # noqa: E402
    generate_kbench_suite_with_repair,
    score_val_m4_20_uncontended_on_m5_max,
)
from pull_beamster_ds1214_and_prepare_eval import boot_latest_sushi_ds1214  # noqa: E402
from run_ane_mastery_training_both_adapters import (  # noqa: E402
    ensure_m5_sushi_yielded_for_scoring,
    load_kbench_jsonl,
)
from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi  # noqa: E402
from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS  # noqa: E402
from run_zero_regression_fleet_supervisor import _ssh_py  # noqa: E402

M5_HOST = "192.168.71.52"
M4_HOST = "192.168.70.210"
M1_HOST = "192.168.70.62"
ANE_PY = "/tmp/xray_ane_venv/bin/python"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] [ds1214-pipe] {msg}", flush=True)


def _wait_m5_ext_waiters_clear() -> None:
    while True:
        w = _ssh_py(
            M5_HOST,
            "import glob, json; print(json.dumps({'n': len(glob.glob('/tmp/sushi-gpu.ext_waiters.d/ext_waiter_*'))}))",
            timeout=15,
        )
        if int(w.get("n") or 0) == 0:
            return
        time.sleep(5.0)


def _wait_proc(name: str, proc: subprocess.Popen[Any] | None, log_fh: Any | None) -> int:
    if proc is None:
        return 0
    rc = proc.wait()
    if log_fh is not None:
        try:
            log_fh.close()
        except Exception:
            pass
    _log(f"Background scorer {name} finished with rc={rc}")
    return rc


def main() -> int:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bundle-path",
        default="/Users/jasontitus/xray_ds1214_purified48_v2_m5/exports/purified48_v2_cleanstock_wiseft_045_step-000016",
    )
    ap.add_argument(
        "--model-label",
        default="DeepSeek-V4.1-Flash-1214 (STQ 2.7bpw, purified48_v2 WiSE-FT 0.45)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_SCRATCH / "layerstream_ablation_v1/ds1214_purified48_v2/full_eval_wiseft_045",
    )
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    label = str(args.model_label)
    bundle = str(args.bundle_path)

    ane_dir = out / "holdout_ane_hybrid_8"
    cpu12_dir = out / "cpu_xray_holdout_12"
    emb12_dir = out / "holdout_cpu_xray_embedded_12"
    uhyb_dir = out / "holdout_universal_hybrid_8"
    valm4_dir = out / "val_m4_20"

    ane_proc: subprocess.Popen[Any] | None = None
    ane_log: Any | None = None
    emb_proc: subprocess.Popen[Any] | None = None
    emb_log: Any | None = None
    uhyb_proc: subprocess.Popen[Any] | None = None
    uhyb_log: Any | None = None
    scorer_rcs: dict[str, int] = {}

    valm4_items = load_kbench_jsonl(DEFAULT_SCRATCH / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    probe_tids = [str(it["task_id"]) for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]

    need_gen = not (
        (ane_dir / "ane_hybrid_8_summary.json").is_file()
        and (cpu12_dir / "cpu12_k1_to_k8_scaling_curve.json").is_file()
        and (emb12_dir / "embedded_cpu_xray_12_summary.json").is_file()
        and (uhyb_dir / "universal_hybrid_8_summary.json").is_file()
        and (valm4_dir / "val_m4_20_20t_scaling_curve.json").is_file()
    )

    if need_gen:
        _wait_m5_ext_waiters_clear()
        _log(f"Booting single Sushi session on 128 GB M5 Max ({M5_HOST}:50549) bundle={bundle}")
        stop_remote_sushi(M5_HOST, "/tmp/sushi_m5_ds_cpu.pid", 50549)
        m5_api, m5_model = boot_latest_sushi_ds1214(
            M5_HOST, 50549, bundle, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True
        )
        try:
            # Suite 1: ANE Hybrid 8 -> generate on M5 Max, then immediately score async on 8 GB M1 mini!
            if not (ane_dir / "ane_hybrid_8_summary.json").is_file():
                ane_dir.mkdir(parents=True, exist_ok=True)
                if not (ane_dir / "generations.jsonl").is_file():
                    _log("Suite 1/5: Generating holdout_ane_hybrid_8 (k=4) on M5 Max...")
                    subprocess.run(
                        [
                            LOCAL_PY, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                            "--out-dir", str(ane_dir),
                            "--api-base", m5_api,
                            "--served-model", m5_model,
                            "--model-label", label,
                            "--k", "4",
                            "--generate-only",
                        ],
                        check=True,
                    )
                _log("Suite 1/5: Spawning async ANE Hybrid 8 scorer on 8 GB M1 mini (192.168.70.62)...")
                ane_log = (ane_dir / "score.log").open("w", encoding="utf-8")
                ane_proc = subprocess.Popen(
                    [
                        LOCAL_PY, "-u", str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir", str(ane_dir),
                        "--model-label", label,
                        "--k", "4",
                        "--score-only",
                        "--ane-host", M1_HOST,
                        "--ane-python", ANE_PY,
                        "--m31-metal-host", M1_HOST,
                    ],
                    stdout=ane_log,
                    stderr=subprocess.STDOUT,
                )

            # Suite 2: Modern CPU X-Ray 12 -> generate on M5 Max + score live on 24 GB M4 Pro mini!
            if not (cpu12_dir / "cpu12_k1_to_k8_scaling_curve.json").is_file():
                _log("Suite 2/5: Running cpu_xray_holdout_12 (k=4, M5 Max gen + 24 GB M4 Pro live timing)...")
                cpu12_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [
                        LOCAL_PY, str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                        "--api-base", m5_api,
                        "--model", label,
                        "--served-model", m5_model,
                        "--mini-host", M4_HOST,
                        "--scratch-dir", str(DEFAULT_SCRATCH),
                        "--k-max", "4",
                        "--max-gen-workers", "2",
                        "--out-dir", str(cpu12_dir),
                    ],
                    check=True,
                )

            # Suite 3: Embedded CPU X-Ray 12 -> generate on M5 Max, then score async (QEMU + arm64 ABBA)
            if not (emb12_dir / "embedded_cpu_xray_12_summary.json").is_file():
                emb12_dir.mkdir(parents=True, exist_ok=True)
                if not (emb12_dir / "generations.jsonl").is_file():
                    _log("Suite 3/5: Generating holdout_cpu_xray_embedded_12 (k=4) on M5 Max...")
                    subprocess.run(
                        [
                            LOCAL_PY, str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                            "--out-dir", str(emb12_dir),
                            "--api-base", m5_api,
                            "--served-model", m5_model,
                            "--model-label", label,
                            "--k", "4",
                            "--max-workers", "2",
                            "--generate-only",
                        ],
                        check=True,
                    )
                _log("Suite 3/5: Spawning async Embedded CPU X-Ray 12 scorer (QEMU + arm64 ABBA)...")
                emb_log = (emb12_dir / "score.log").open("w", encoding="utf-8")
                emb_proc = subprocess.Popen(
                    [
                        LOCAL_PY, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                        "--out-dir", str(emb12_dir),
                        "--model-label", label,
                        "--k", "4",
                        "--score-only",
                    ],
                    stdout=emb_log,
                    stderr=subprocess.STDOUT,
                )

            # Suite 4: Universal Hybrid 8 -> generate on M5 Max, wait for M1 ANE scorer, then score async on M1 + M4 Pro!
            if not (uhyb_dir / "universal_hybrid_8_summary.json").is_file():
                uhyb_dir.mkdir(parents=True, exist_ok=True)
                if not (uhyb_dir / "generations.jsonl").is_file():
                    _log("Suite 4/5: Generating holdout_universal_hybrid_8 (k=4) on M5 Max...")
                    subprocess.run(
                        [
                            LOCAL_PY, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                            "--out-dir", str(uhyb_dir),
                            "--api-base", m5_api,
                            "--served-model", m5_model,
                            "--model-label", label,
                            "--k", "4",
                            "--max-workers", "2",
                            "--generate-only",
                        ],
                        check=True,
                    )
                scorer_rcs["ane_hybrid_8"] = _wait_proc("ane_hybrid_8", ane_proc, ane_log)
                ane_proc = None
                ane_log = None
                _log("Suite 4/5: Spawning async Universal Hybrid 8 scorer on M1 mini + M4 Pro mini...")
                uhyb_log = (uhyb_dir / "score.log").open("w", encoding="utf-8")
                uhyb_proc = subprocess.Popen(
                    [
                        LOCAL_PY, "-u", str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                        "--out-dir", str(uhyb_dir),
                        "--model-label", label,
                        "--k", "4",
                        "--score-only",
                        "--m1-host", M1_HOST,
                        "--modern-host", M4_HOST,
                    ],
                    stdout=uhyb_log,
                    stderr=subprocess.STDOUT,
                )

            # Suite 5: Metal 4 / NAX val_m4_20 (20t, k=4 + 1T) generation on M5 Max
            if not (valm4_dir / "val_m4_20_20t_scaling_curve.json").is_file():
                _log("Suite 5/5: Generating val_m4_20 (20t, k=4 + 1T) on M5 Max...")
                generate_kbench_suite_with_repair(
                    items=valm4_items,
                    suite_dir=valm4_dir,
                    suite_name="val_m4_20",
                    arm_tag="ds1214_p48v2_w045",
                    api_base=m5_api,
                    served_model=m5_model,
                    m5_host=M5_HOST,
                    metal_std="metal4.0",
                    k_max=4,
                    max_workers=2,
                    max_tokens=12288,
                    reasoning_budget_tokens=1536,
                )
        finally:
            _log("Stopping Sushi on M5 Max to free GPU for uncontended val_m4_20 scoring...")
            stop_remote_sushi(M5_HOST, "/tmp/sushi_m5_ds_cpu.pid", 50549)

    # Uncontended val_m4_20 + Hardest-5 scoring on 128 GB M5 Max
    if not (valm4_dir / "val_m4_20_20t_scaling_curve.json").is_file():
        _log("Scoring val_m4_20 (20t) + Hardest-5 (5t) uncontended on 128 GB M5 Max...")
        with ensure_m5_sushi_yielded_for_scoring(M5_HOST, "ds1214_p48v2_valm4_045"):
            vc = score_val_m4_20_uncontended_on_m5_max(
                valm4_dir,
                arm_tag="ds1214_p48v2_w045_valm4",
                task_ids=valm4_tids,
                m5_host=M5_HOST,
                val36_kbench_local=DEFAULT_SCRATCH / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
            (valm4_dir / "val_m4_20_20t_scaling_curve.json").write_text(json.dumps(vc, indent=2) + "\n", encoding="utf-8")
            p5 = score_val_m4_20_uncontended_on_m5_max(
                valm4_dir,
                arm_tag="ds1214_p48v2_w045_p5",
                task_ids=probe_tids,
                m5_host=M5_HOST,
                val36_kbench_local=DEFAULT_SCRATCH / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
            (valm4_dir / "probe5q_scaling_curve.json").write_text(json.dumps(p5, indent=2) + "\n", encoding="utf-8")

    # Wait for any remaining background scorers
    if ane_proc is not None:
        scorer_rcs["ane_hybrid_8"] = _wait_proc("ane_hybrid_8", ane_proc, ane_log)
    if emb_proc is not None:
        scorer_rcs["embedded_cpu_12"] = _wait_proc("embedded_cpu_12", emb_proc, emb_log)
    if uhyb_proc is not None:
        scorer_rcs["universal_hybrid_8"] = _wait_proc("universal_hybrid_8", uhyb_proc, uhyb_log)

    summary_paths = {
        "ane_hybrid_8": ane_dir / "ane_hybrid_8_summary.json",
        "cpu_xray_12": cpu12_dir / "cpu12_k1_to_k8_scaling_curve.json",
        "embedded_cpu_12": emb12_dir / "embedded_cpu_xray_12_summary.json",
        "universal_hybrid_8": uhyb_dir / "universal_hybrid_8_summary.json",
        "val_m4_20": valm4_dir / "val_m4_20_20t_scaling_curve.json",
        "hardest_5": valm4_dir / "probe5q_scaling_curve.json",
    }
    collected: dict[str, Any] = {"model_label": label, "bundle_path": bundle, "scorer_rcs": scorer_rcs, "suites": {}}
    for name, sp in summary_paths.items():
        if sp.is_file():
            try:
                collected["suites"][name] = json.loads(sp.read_text(encoding="utf-8"))
            except Exception as exc:
                collected["suites"][name] = {"error": str(exc)}
        else:
            collected["suites"][name] = {"missing": str(sp)}

    out_sum = out / "all_suites_summary.json"
    out_sum.write_text(json.dumps(collected, indent=2) + "\n", encoding="utf-8")
    _log(f"ALL SUITES COMPLETE! Wrote {out_sum} (scorer_rcs={scorer_rcs})")
    return 0 if all(rc == 0 for rc in scorer_rcs.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
