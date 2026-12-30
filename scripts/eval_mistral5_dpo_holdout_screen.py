#!/usr/bin/env python3
"""Head-to-head real holdout screen for Mistral 5 Nano (95B-A7B) Clean-Stock DPO checkpoints.

Supports running concurrently on `128 GB Apple M5 Max` (`--host-mode m5`) and
`64 GB Apple M2 Max` (`--host-mode m2`), serializing `8 GB Apple M1 Mac mini` scoring
via an exclusive `fcntl.flock` on `/tmp/m1_mini_ane8_score.lock`.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path("/Users/jasontitus/experiments/layerstream")
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mine_mistral5_gold22_non_ane_m2 import _stop_local_mistral5  # noqa: E402
from run_layerstream_4pillar_ablation_and_eval import _boot_local_mistral5  # noqa: E402
from run_mistral5_surgical_layerstream import (  # noqa: E402
    M5_BASE,
    M5_HOST,
    M5_PORT,
    _boot_m5_mistral5,
    _log,
    _stop_m5_mistral5,
)

LOCK_PATH = Path("/tmp/m1_mini_ane8_score.lock")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--host-mode", choices=("m5", "m2"), required=True)
    ap.add_argument("--ane-k", type=int, default=4)
    ap.add_argument("--emb-k", type=int, default=1)
    ap.add_argument("--m2-port", type=int, default=18427)
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    ad_local = run_dir / args.arm
    if not ad_local.is_dir():
        raise FileNotFoundError(f"Missing adapter directory: {ad_local}")

    tag = f"screen_{run_dir.name}_{args.arm}_{args.host_mode}"
    model_lbl = f"Mistral 5 Nano (95B-A7B) {run_dir.name} {args.arm}"
    screen_dir = run_dir / f"screen_{args.arm}"
    ane_d = screen_dir / "holdout_ane_hybrid_8"
    emb_d = screen_dir / f"holdout_cpu_xray_embedded_12_k{args.emb_k}"
    ane_d.mkdir(parents=True, exist_ok=True)
    emb_d.mkdir(parents=True, exist_ok=True)

    if args.host_mode == "m5":
        rem_ad = f"{M5_BASE}/ws/gate/{run_dir.name}_{args.arm}"
        subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ad}"], check=True)
        subprocess.run(["rsync", "-az", f"{ad_local}/", f"{M5_HOST}:{rem_ad}/"], check=True, timeout=60)
        api, mod = _boot_m5_mistral5(rem_ad, port=M5_PORT)
        stopper = lambda: _stop_m5_mistral5(M5_PORT)
    else:
        api, mod = _boot_local_mistral5(ad_local, port=args.m2_port)
        stopper = lambda: _stop_local_mistral5(args.m2_port)

    try:
        if args.ane_k > 0:
            _log(tag, f"[1/2] Generating ANE Hybrid 8 (k={args.ane_k}) on {args.host_mode.upper()} ({api})...")
            subprocess.run(
                [
                    sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                    "--out-dir", str(ane_d), "--api-base", api, "--served-model", mod,
                    "--model-label", model_lbl, "--k", str(args.ane_k), "--generate-only",
                ],
                check=True,
            )
        if args.emb_k > 0:
            _log(tag, f"[2/2] Generating Embedded CPU X-Ray 12 (k={args.emb_k}) on {args.host_mode.upper()} ({api})...")
            subprocess.run(
                [
                    sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                    "--out-dir", str(emb_d), "--api-base", api, "--served-model", mod,
                    "--model-label", model_lbl, "--k", str(args.emb_k), "--max-workers", "1", "--generate-only",
                ],
                check=True,
            )
    finally:
        stopper()

    if args.emb_k > 0:
        _log(tag, f"Scoring Embedded CPU X-Ray 12 (k={args.emb_k}) locally with ld.lld on PATH...")
        env = {**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"}
        subprocess.run(
            [
                sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                "--out-dir", str(emb_d), "--model-label", model_lbl, "--k", str(args.emb_k), "--score-only",
            ],
            env=env, check=True,
        )

    if args.ane_k > 0:
        _log(tag, f"Acquiring {LOCK_PATH} to score ANE Hybrid 8 (k={args.ane_k}) on M1 mini (192.168.70.62)...")
        with LOCK_PATH.open("w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            _log(tag, "Lock acquired; scoring ANE Hybrid 8 on M1 mini...")
            try:
                subprocess.run(
                    [
                        sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir", str(ane_d), "--model-label", model_lbl, "--k", str(args.ane_k), "--score-only",
                        "--ane-host", "192.168.70.62", "--ane-python", "/tmp/xray_ane_venv/bin/python",
                    ],
                    check=True,
                )
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    _log(tag, "ALL SCREENS COMPLETE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
