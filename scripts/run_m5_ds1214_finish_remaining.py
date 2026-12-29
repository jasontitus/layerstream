#!/usr/bin/env python3
"""Resume and complete `DeepSeek-V4.1-Flash-1214` (`winner_alpha_045`: Zero-Reg WiSE-FT 0.45) on `128 GB Apple M5 Max`
from `holdout_ane_hybrid_8` (`--score-only` on already-generated rollouts) through `holdout_cpu_xray_embedded_12`,
`holdout_anemll_nax_apple7_12`, `cpu_xray_holdout_12`, `val_m4_20`, and `dev40` (`k=4 + 1T`).

Cooperates cleanly with `ext_waiters.d` on `128 GB M5 Max` and `cross_process_bench_hosts_lock()` on `M1 mini` / `M4 Pro mini`.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch")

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
from run_universal_hybrid_stage7_stage8_both_adapters import cross_process_bench_hosts_lock  # noqa: E402
from run_zero_regression_fleet_supervisor import _ssh_py, _update_host_progress  # noqa: E402


def _refresh_charts(scratch_dir: Path) -> None:
    ana_py = Path("/opt/homebrew/anaconda3/bin/python3")
    if not ana_py.is_file():
        ana_py = Path(sys.executable)
    subprocess.run(
        [str(ana_py), str(scratch_dir / "build_deepseek_mistral_comparative_charts.py")],
        env={**os.environ, "MPLCONFIGDIR": "/tmp/mpl_cache_xray"},
        check=False,
        timeout=90,
    )


def _wait_m5_ext_waiters_clear(m5_host: str) -> None:
    while True:
        w = _ssh_py(
            m5_host,
            "import glob, json; print(json.dumps({'n': len(glob.glob('/tmp/sushi-gpu.ext_waiters.d/ext_waiter_*'))}))",
            timeout=15,
        )
        if int(w.get("n") or 0) == 0:
            return
        time.sleep(5.0)


def main() -> int:
    for sig_name in ("SIGHUP",):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except Exception:
                pass

    scratch_dir = DEFAULT_SCRATCH
    zr_dir = scratch_dir / "zero_regression_v1"
    m5_host = "192.168.71.52"
    mini_host = "192.168.70.210"
    m1_host = "192.168.70.62"
    ane_python = "/tmp/xray_ane_venv/bin/python"

    wkey, wtag_ds = "0.45", "045"
    bpath = f"/Users/jasontitus/xray_ds1214_zero_reg_v1_m5/exports/zeroreg_v1_cleanstock_wiseft_{wtag_ds}_step-000036"
    wdir_ds = zr_dir / f"ds1214_eval/winner_alpha_{wtag_ds}"
    wdir_ds.mkdir(parents=True, exist_ok=True)

    valm4_items_ds = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
    valm4_tids_ds = [str(it["task_id"]) for it in valm4_items_ds]
    probe_tids_ds = [str(it["task_id"]) for it in valm4_items_ds if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    dev40_items_ds = load_kbench_jsonl(scratch_dir / "runpod_panels/dev40_panel.jsonl")
    dev40_tids_ds = [str(it["task_id"]) for it in dev40_items_ds]

    # 1. Score already-generated `holdout_ane_hybrid_8` (`32` samples already in `generations.jsonl`!)
    if not (wdir_ds / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
        gen_ane = wdir_ds / "holdout_ane_hybrid_8/generations.jsonl"
        if not (gen_ane.is_file() and sum(1 for l in gen_ane.read_text().splitlines() if l.strip()) >= 8):
            _wait_m5_ext_waiters_clear(m5_host)
            m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
            try:
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir",
                        str(wdir_ds / "holdout_ane_hybrid_8"),
                        "--api-base",
                        m5_a,
                        "--served-model",
                        m5_m,
                        "--model-label",
                        f"DeepSeek-V4.1-Flash-1214 (Zero-Reg WiSE-FT {wkey})",
                        "--k",
                        "4",
                        "--generate-only",
                    ],
                    check=True,
                )
            finally:
                stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
        with cross_process_bench_hosts_lock():
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                    "--out-dir",
                    str(wdir_ds / "holdout_ane_hybrid_8"),
                    "--model-label",
                    f"DeepSeek-V4.1-Flash-1214 (Zero-Reg WiSE-FT {wkey})",
                    "--k",
                    "4",
                    "--score-only",
                    "--ane-host",
                    m1_host,
                    "--ane-python",
                    ane_python,
                    "--m31-metal-host",
                    m1_host,
                ],
                check=True,
            )
        _refresh_charts(scratch_dir)

    # 2. Embedded CPU X-Ray-12
    if not (wdir_ds / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").is_file():
        _wait_m5_ext_waiters_clear(m5_host)
        _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_embedded12", f"Evaluating DS1214 WiSE-FT {wkey} on holdout_cpu_xray_embedded_12")
        m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                    "--out-dir",
                    str(wdir_ds / "holdout_cpu_xray_embedded_12"),
                    "--api-base",
                    m5_a,
                    "--served-model",
                    m5_m,
                    "--model-label",
                    f"DeepSeek-V4.1-Flash-1214 (Zero-Reg WiSE-FT {wkey})",
                    "--k",
                    "4",
                    "--max-workers",
                    "3",
                    "--generate-only",
                ],
                check=True,
            )
        finally:
            stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                "--out-dir",
                str(wdir_ds / "holdout_cpu_xray_embedded_12"),
                "--model-label",
                f"DeepSeek-V4.1-Flash-1214 (Zero-Reg WiSE-FT {wkey})",
                "--k",
                "4",
                "--score-only",
            ],
            check=True,
        )
        _refresh_charts(scratch_dir)

    # 3. NAX + M3.1 + CPU-12 (`holdout_anemll_nax_apple7_12`)
    if not (wdir_ds / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file():
        if not (wdir_ds / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file():
            _wait_m5_ext_waiters_clear(m5_host)
            _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_anemll12", f"Evaluating DS1214 WiSE-FT {wkey} on holdout_anemll_nax_apple7_12")
            m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
            try:
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                        "--out-dir",
                        str(wdir_ds / "holdout_anemll_nax_apple7_12"),
                        "--api-base",
                        m5_a,
                        "--model",
                        m5_m,
                        "--k",
                        "4",
                        "--max-tokens",
                        "10240",
                    ],
                    check=True,
                )
            finally:
                stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"ds1214_zr_ane12_{wtag_ds}"):
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                    "--out-dir",
                    str(wdir_ds / "holdout_anemll_nax_apple7_12"),
                    "--k",
                    "4",
                    "--score-only",
                    "--score-host",
                    m5_host,
                ],
                check=True,
            )
        _refresh_charts(scratch_dir)

    # 4. Modern CPU X-Ray-12 (`cpu_xray_holdout_12`)
    if not (wdir_ds / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
        _wait_m5_ext_waiters_clear(m5_host)
        _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_cpu12", f"Evaluating DS1214 WiSE-FT {wkey} on cpu_xray_holdout_12")
        m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                    "--api-base",
                    m5_a,
                    "--model",
                    f"DeepSeek-V4.1-Flash-1214 (beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw, Zero-Reg WiSE-FT {wkey})",
                    "--served-model",
                    m5_m,
                    "--mini-host",
                    mini_host,
                    "--scratch-dir",
                    str(scratch_dir),
                    "--k-max",
                    "4",
                    "--max-gen-workers",
                    "3",
                    "--out-dir",
                    str(wdir_ds / "cpu_xray_holdout_12"),
                ],
                check=True,
            )
        finally:
            stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
        _refresh_charts(scratch_dir)

    # 5. `val_m4_20` (`k=4 + 1T`)
    if not (wdir_ds / "val_m4_20/val_m4_20_20t_scaling_curve.json").is_file():
        _wait_m5_ext_waiters_clear(m5_host)
        _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_valm4_20", f"Evaluating DS1214 WiSE-FT {wkey} on val_m4_20")
        m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
        try:
            generate_kbench_suite_with_repair(
                items=valm4_items_ds,
                suite_dir=wdir_ds / "val_m4_20",
                suite_name="val_m4_20",
                arm_tag=f"ds1214_zr_w{wtag_ds}",
                api_base=m5_a,
                served_model=m5_m,
                m5_host=m5_host,
                metal_std="metal4.0",
                k_max=4,
                max_workers=3,
                max_tokens=12288,
                reasoning_budget_tokens=1536,
            )
        finally:
            stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"ds1214_zr_valm4_{wtag_ds}"):
            vc_ds = score_val_m4_20_uncontended_on_m5_max(
                wdir_ds / "val_m4_20",
                arm_tag=f"ds1214_zr_w{wtag_ds}_valm4",
                task_ids=valm4_tids_ds,
                m5_host=m5_host,
                val36_kbench_local=scratch_dir / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
            (wdir_ds / "val_m4_20/val_m4_20_20t_scaling_curve.json").write_text(json.dumps(vc_ds, indent=2) + "\n", encoding="utf-8")
            p5_ds = score_val_m4_20_uncontended_on_m5_max(
                wdir_ds / "val_m4_20",
                arm_tag=f"ds1214_zr_w{wtag_ds}_p5",
                task_ids=probe_tids_ds,
                m5_host=m5_host,
                val36_kbench_local=scratch_dir / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
            (wdir_ds / "val_m4_20/probe5q_5t_scaling_curve.json").write_text(json.dumps(p5_ds, indent=2) + "\n", encoding="utf-8")
        _refresh_charts(scratch_dir)

    # 6. `dev40` (`Pass@1` first -> `k=4 + 1T`)
    dev_ds_p = wdir_ds / "dev40/val_m4_20_k1_to_k8_scaling_curve.json"
    if not (dev_ds_p.is_file() and "k=4" in json.loads(dev_ds_p.read_text())):
        _wait_m5_ext_waiters_clear(m5_host)
        _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_dev40_k1", f"Evaluating DS1214 WiSE-FT {wkey} on dev40 (Pass@1 first)")
        m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
        try:
            generate_kbench_suite_with_repair(
                items=dev40_items_ds,
                suite_dir=wdir_ds / "dev40",
                suite_name="dev40",
                arm_tag=f"ds1214_zr_w{wtag_ds}_dev40",
                api_base=m5_a,
                served_model=m5_m,
                m5_host=m5_host,
                metal_std="metal3.1",
                k_max=1,
                max_workers=3,
                max_tokens=12288,
                reasoning_budget_tokens=1536,
            )
        finally:
            stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"ds1214_zr_dev40_k1_{wtag_ds}"):
            dc1 = score_val_m4_20_uncontended_on_m5_max(
                wdir_ds / "dev40",
                arm_tag=f"ds1214_zr_w{wtag_ds}_dev40_k1",
                task_ids=dev40_tids_ds,
                m5_host=m5_host,
                val36_kbench_local=scratch_dir / "val36_kbench",
                k_max=1,
                margin=1.15,
            )
            dev_ds_p.write_text(json.dumps(dc1, indent=2) + "\n", encoding="utf-8")
        _refresh_charts(scratch_dir)

        _wait_m5_ext_waiters_clear(m5_host)
        _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_dev40_k4", f"Evaluating DS1214 WiSE-FT {wkey} on dev40 (k=4)")
        m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
        try:
            generate_kbench_suite_with_repair(
                items=dev40_items_ds,
                suite_dir=wdir_ds / "dev40",
                suite_name="dev40",
                arm_tag=f"ds1214_zr_w{wtag_ds}_dev40",
                api_base=m5_a,
                served_model=m5_m,
                m5_host=m5_host,
                metal_std="metal3.1",
                k_max=4,
                max_workers=3,
                max_tokens=12288,
                reasoning_budget_tokens=1536,
            )
        finally:
            stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"ds1214_zr_dev40_k4_{wtag_ds}"):
            dc4 = score_val_m4_20_uncontended_on_m5_max(
                wdir_ds / "dev40",
                arm_tag=f"ds1214_zr_w{wtag_ds}_dev40_k4",
                task_ids=dev40_tids_ds,
                m5_host=m5_host,
                val36_kbench_local=scratch_dir / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
            dev_ds_p.write_text(json.dumps(dc4, indent=2) + "\n", encoding="utf-8")
        _refresh_charts(scratch_dir)

    _update_host_progress(scratch_dir, "128GB_M5_Max", "completed_all_ds1214", "DS1214 WiSE-FT 0.45 ALL 8 SUITES COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
