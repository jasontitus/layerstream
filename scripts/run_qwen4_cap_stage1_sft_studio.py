#!/usr/bin/env python3
"""Capability-First Stage-1 Deeper Clean-Stock SFT + LayerStream Attribution (`Qwen4-35B-A3B` on Mac Studio).

Mirrors `scripts/run_mistral5_cap_stage1_sft_m5.py`:
  - Zero-poison corpus (~250+ rows): `qwen4_round3_explicit_rc_train.jsonl` (240 rows, 0 poison)
    + missing unique rows from `cleanstock_gold36_sft.jsonl` (`ds6_ane_gold`) and `verified_l2c_pool.jsonl`.
  - Deeper higher-capacity LoRA: `--boundary-layer 24 --pin-suffix-layers 16 --freeze-readout-layers 2
    --lora-rank 32 --lora-alpha 64` (16 trainable layers out of 40, 2x rank!).
  - Fresh `K=24` FP8 cache `/private/tmp/qwen4_ablation_v1/caches/qwen4_K24_fp8`.
  - 1 full epoch (`--batch-size 1 --grad-accum 4 --steps 64 --lr 2.5e-5 --eval-every 4`).
  - Native `layerstream attribution` on both `code_head_nll` and `nll`.
  - Direct capability screen (NO brittle k=1 compile-gate cutoff!): `ANE Hybrid 8 (k=4)` + `Embedded CPU 12 (k=1)`.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path("/Users/jasontitus/experiments/layerstream")
DEFAULT_SCRATCH = Path(
    "/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch"
)
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(DEFAULT_SCRATCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from layerstream.zero_regression_gate import export_clean_stock_wiseft_qwen4_lora  # noqa: E402
from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi  # noqa: E402
from run_layerstream_4pillar_ablation_and_eval import (  # noqa: E402
    ABL_DIR,
    LOCAL_PY,
    STUDIO_HOST,
    _boot_studio_qwen4,
)
from run_mistral5_cap_stage1_sft_m5 import _is_poisoned, _log_val_curve  # noqa: E402
from run_mistral5_onpolicy_dpo import _read_jsonl  # noqa: E402
from run_zero_regression_fleet_supervisor import QWEN4_ALL_14_LEAF_LORA_TARGETS  # noqa: E402

STUDIO_PORT = 50547
STUDIO_PID = "/tmp/sushi_studio_qwen4.pid"
REM_BASE = "/tmp/qwen4_ablation_v1/surgical_ws"
K24_CACHE = "/private/tmp/qwen4_ablation_v1/caches/qwen4_K24_fp8"
LOC_WS = ABL_DIR / "qwen4_surgical_ws"
LOC_DATA = LOC_WS / "data"
VAL_SFT = LOC_DATA / "qwen4_val_sft.jsonl"
LOCK_PATH = Path("/tmp/m1_mini_ane8_score.lock")
TAG = "qwen4_cap_k24_sft"


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"[{ts}] [{TAG}] {msg}", flush=True)


def _build_corpus(out_path: Path, evict_from: Path | None = None) -> list[dict[str, Any]]:
    sources = [
        ("q4_r3", DEFAULT_SCRATCH / "zero_regression_v1/qwen4_round3_explicit_rc_train.jsonl"),
        ("gold36", ABL_DIR / "surgical_ws/data/cleanstock_gold36_sft.jsonl"),
        ("l2c22", ABL_DIR / "surgical_ws/data/verified_l2c_pool.jsonl"),
    ]
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    rejected: dict[str, int] = {}
    pillars: dict[str, int] = {}
    val_gids: set[str] = set()
    val_users: set[str] = set()
    if VAL_SFT.is_file():
        for vr in _read_jsonl(VAL_SFT):
            if vr.get("group_id"):
                val_gids.add(str(vr["group_id"]))
            vm = vr.get("messages") or []
            if len(vm) >= 2:
                val_users.add(str(vm[1].get("content") or "").strip()[:200])
    for src_name, src_p in sources:
        if not src_p.is_file():
            _log(f"WARN: missing source {src_p}")
            continue
        for i, raw in enumerate(_read_jsonl(src_p)):
            msgs = raw.get("messages") or []
            if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                rejected["bad_msgs"] = rejected.get("bad_msgs", 0) + 1
                continue
            gid = str(raw.get("group_id") or raw.get("id") or raw.get("task_id") or f"{src_name}_{i}")
            if gid in seen:
                continue
            user_pfx = str(msgs[1].get("content") or "").strip()[:200]
            if gid in val_gids or (user_pfx and user_pfx in val_users):
                rejected["val_overlap"] = rejected.get("val_overlap", 0) + 1
                continue
            asst = str(msgs[-1].get("content") or "")
            if not asst.strip():
                rejected["empty_code"] = rejected.get("empty_code", 0) + 1
                continue
            reason = _is_poisoned(asst)
            if reason is not None:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            seen.add(gid)
            pil = str(raw.get("pillar") or raw.get("domain") or "unk")
            pillars[pil] = pillars.get(pil, 0) + 1
            kept.append({"group_id": gid, "pillar": pil, "messages": msgs})

    out_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kept), encoding="utf-8")
    _log(f"Built {len(kept)} zero-poison rows -> {out_path.name} (rejected={rejected})")
    _log(f"Pillars: {pillars}")
    return kept


def _run_native_attr(run_dir: Path, metric: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    cp = subprocess.run(
        [LOCAL_PY, "-m", "layerstream.cli", "attribution", str(run_dir), "--workspace", str(LOC_WS), "--metric", metric],
        env=env, capture_output=True, text=True, timeout=120,
    )
    if cp.returncode == 0 and cp.stdout.strip():
        data = json.loads(cp.stdout)
        (run_dir / f"attribution_{metric}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        er = data.get("example_ranking") or {}
        _log(f"Native attribution ({metric}): harmful={len(er.get('harmful') or [])} helpful={len(er.get('helpful') or [])}")
    else:
        _log(f"Attribution ({metric}) note: rc={cp.returncode} err={cp.stderr[:160]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="qwen4_cap_k24_sft_s1")
    ap.add_argument("--boundary-layer", type=int, default=24)
    ap.add_argument("--pin-suffix-layers", type=int, default=16)
    ap.add_argument("--freeze-readout-layers", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--span-shares", default="0.0,0.0,1.0")
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--cache-dir", default=K24_CACHE)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--skip-screen", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.0)
    args = ap.parse_args()

    train_p = LOC_DATA / f"{args.run_name}.jsonl"
    kept = _build_corpus(train_p)
    if args.build_only:
        return 0
    if not VAL_SFT.is_file():
        raise FileNotFoundError(f"Missing {VAL_SFT}")

    loc_run = LOC_WS / "runs" / args.run_name
    if loc_run.exists():
        shutil.rmtree(loc_run)
    loc_run.mkdir(parents=True, exist_ok=True)

    rem_data = f"{REM_BASE}/data"
    rem_run = f"{REM_BASE}/runs/{args.run_name}"
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", STUDIO_HOST, f"mkdir -p {REM_BASE}/runs {rem_data} {REM_BASE}/gate {args.cache_dir}"],
        check=True,
    )
    subprocess.run(["rsync", "-az", str(train_p), str(VAL_SFT), f"{STUDIO_HOST}:{rem_data}/"], check=True, timeout=60)

    save_every = max(1, args.steps // 2)
    rem_cmd = (
        f"rm -rf {rem_run} && mkdir -p {rem_run}; "
        "export PYTHONPATH=/tmp/qwen4_round3_studio/pydeps:$HOME/experiments/layerstream/src "
        "LAYERSTREAM_STQ_FUSED=1 LAYERSTREAM_NEON_CODEC=1 LAYERSTREAM_PREFETCH_CACHE=1 "
        "LAYERSTREAM_CPU_OPTIM=1 LAYERSTREAM_FAST_ROUTING=1 LAYERSTREAM_FAST_GDP=1 "
        "LAYERSTREAM_FAST_MOE=1 LAYERSTREAM_FAST_CE=1; "
        "$HOME/experiments/inkling-adaptive-loop/.venv/bin/python -m layerstream.cli train "
        "--model $HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw "
        f"--data {rem_data}/{train_p.name} "
        f"--val-data {rem_data}/{VAL_SFT.name} "
        f"--output {rem_run} "
        "--backend mlx --objective sft "
        f"--boundary-layer {args.boundary_layer} --pin-suffix-layers {args.pin_suffix_layers} "
        f"--freeze-readout-layers {args.freeze_readout_layers} "
        f"--lora-rank {args.lora_rank} --lora-alpha {args.lora_alpha} "
        f"--lora-targets {QWEN4_ALL_14_LEAF_LORA_TARGETS} "
        f"--per-doc-ce mean --span-shares {args.span_shares} "
        f"--steps {args.steps} --batch-size 1 --grad-accum {args.grad_accum} --lr {args.lr} "
        "--max-seq-len 8192 --ce-chunk-tokens 64 --quant-mode auto "
        f"--cache-dir {args.cache_dir} --cache-dtype fp8 "
        f"--save-every {save_every} --eval-every {args.eval_every} --eval-engine builtin"
    )
    _log(
        f"Launching DEEPER CLEAN-STOCK SFT ({len(kept)} rows, K={args.boundary_layer}, pin={args.pin_suffix_layers}, "
        f"rank={args.lora_rank}, steps={args.steps}, ga={args.grad_accum}, lr={args.lr}, eval_every={args.eval_every}) on Mac Studio..."
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", STUDIO_HOST, rem_cmd], check=True)
    subprocess.run(["rsync", "-az", "--exclude", "checkpoints", f"{STUDIO_HOST}:{rem_run}/", f"{loc_run}/"], check=True, timeout=180)

    st = json.loads((loc_run / "status.json").read_text(encoding="utf-8"))
    if st.get("state") != "completed":
        raise RuntimeError(f"Qwen4 Stage-1 SFT failed: state={st.get('state')!r}")

    v0, vbest, vlast = _log_val_curve(loc_run)
    _log(f"Train COMPLETE: v0={v0} best={vbest} final={vlast} status_best={st.get('best_val_nll')}")
    _run_native_attr(loc_run, "code_head_nll")
    _run_native_attr(loc_run, "nll")

    src_ad = loc_run / "exported_adapters/sushi_adapter"
    for a_v in (0.75, 1.0):
        lbl = f"alpha_{int(round(a_v * 100)):03d}"
        export_clean_stock_wiseft_qwen4_lora(src_ad, loc_run / lbl, a_v)

    if args.alpha > 0.0:
        sel_a = args.alpha
    elif vbest is not None and vlast is not None and vlast > vbest + 0.005:
        sel_a = 0.75
    else:
        sel_a = 1.0
    sel_lbl = f"alpha_{int(round(sel_a * 100)):03d}"
    _log(f"Selected {sel_lbl} for direct capability screen (ANE8 k=4 + Emb12 k=1)...")

    if args.skip_screen:
        return 0

    rem_ad = f"{REM_BASE}/gate/{args.run_name}_{sel_lbl}"
    subprocess.run(["ssh", "-o", "BatchMode=yes", STUDIO_HOST, f"mkdir -p {rem_ad}"], check=True)
    subprocess.run(["rsync", "-az", f"{loc_run / sel_lbl}/", f"{STUDIO_HOST}:{rem_ad}/"], check=True, timeout=60)

    screen_d = loc_run / f"screen_{sel_lbl}"
    ane_d = screen_d / "holdout_ane_hybrid_8"
    emb_d = screen_d / "holdout_cpu_xray_embedded_12_k1"
    ane_d.mkdir(parents=True, exist_ok=True)
    emb_d.mkdir(parents=True, exist_ok=True)
    model_lbl = f"Qwen4-35B-A3B {args.run_name} {sel_lbl}"

    api, mod = _boot_studio_qwen4(rem_ad, port=STUDIO_PORT)
    try:
        _log("[1/2] Generating ANE Hybrid 8 (k=4) on Mac Studio...")
        subprocess.run(
            [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
             "--out-dir", str(ane_d), "--api-base", api, "--served-model", mod,
             "--model-label", model_lbl, "--k", "4", "--generate-only"],
            check=True,
        )
        _log("[2/2] Generating Embedded CPU X-Ray 12 (k=1) on Mac Studio...")
        subprocess.run(
            [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
             "--out-dir", str(emb_d), "--api-base", api, "--served-model", mod,
             "--model-label", model_lbl, "--k", "1", "--max-workers", "1", "--generate-only"],
            check=True,
        )
    finally:
        stop_remote_sushi(STUDIO_HOST, STUDIO_PID, STUDIO_PORT)

    _log("Scoring Embedded CPU X-Ray 12 (k=1) locally...")
    env = {**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"}
    subprocess.run(
        [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
         "--out-dir", str(emb_d), "--model-label", model_lbl, "--k", "1", "--score-only"],
        env=env, check=True,
    )

    _log("Scoring ANE Hybrid 8 (k=4) on M1 mini (192.168.70.62)...")
    with LOCK_PATH.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            subprocess.run(
                [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                 "--out-dir", str(ane_d), "--model-label", model_lbl, "--k", "4", "--score-only",
                 "--ane-host", "192.168.70.62", "--ane-python", "/tmp/xray_ane_venv/bin/python"],
                check=True,
            )
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    _log("QWEN4 CAPABILITY-FIRST STAGE-1 + SCREEN COMPLETE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
