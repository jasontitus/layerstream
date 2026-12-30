#!/usr/bin/env python3
"""100% Compiler-Verified 4-Pillar Real-Trace SFT + Attribution + Screen (`Qwen4-35B-A3B` on Mac Studio).

Reuses the exact compiler-verified 348-row 4-pillar corpus from `mistral5_unified_4p_v2_k48_s1.jsonl`
(`164/164` Metal Xcode 27.3, `14/14` ObjC-ARC, `59/59` C/C++, `57/57` Py AST, `0` sealed leaks) and
the proven `K=24, pin=16, freeze_readout=2, rank=32, --span-shares 0.0,0.0,1.0` config that just
lifted `Qwen4-35B-A3B` from `12.5% -> 50.0%` (`1.6314x` geomean, beating DeepSeek!) on `ANE Hybrid 8`.

Gates:
  - Fail-closed remote Mac Studio `Qwen4` tokenizer + `prepare_dataset` + `span_weights("0.0,0.0,1.0")`.
  - Zero `train`/`val16` overlap.
  - Direct 4-pillar screen on `alpha_100`: `ANE Hybrid 8 (k=4)` + `Embedded CPU 12 (k=1)` + `Hardest-5 (k=4 + 1T, rb=2048)`.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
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

from eval_stage_next_vs_baseline import (  # noqa: E402
    generate_kbench_suite_with_repair,
    score_val_m4_20_uncontended_on_m5_max,
)
from layerstream.zero_regression_gate import export_clean_stock_wiseft_qwen4_lora  # noqa: E402
from run_ane_mastery_training_both_adapters import (  # noqa: E402
    ensure_m5_sushi_yielded_for_scoring,
    load_kbench_jsonl,
)
from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi  # noqa: E402
from run_layerstream_4pillar_ablation_and_eval import (  # noqa: E402
    ABL_DIR,
    M5_HOST,
    STUDIO_HOST,
    _boot_studio_qwen4,
)
from run_mistral5_cap_stage1_sft_m5 import _log_val_curve  # noqa: E402
from run_mistral5_onpolicy_dpo import _read_jsonl  # noqa: E402
from run_qwen4_cap_stage1_sft_studio import (  # noqa: E402
    K24_CACHE,
    LOC_DATA,
    LOC_WS,
    LOCK_PATH,
    REM_BASE,
    STUDIO_PID,
    STUDIO_PORT,
    _run_native_attr,
)
from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS  # noqa: E402
from run_zero_regression_fleet_supervisor import QWEN4_ALL_14_LEAF_LORA_TARGETS  # noqa: E402

TAG = "qwen4_unified_4p_v2"
SRC_TRAIN = ABL_DIR / "surgical_ws/data/mistral5_unified_4p_v2_k48_s1.jsonl"
SRC_VAL16 = ABL_DIR / "surgical_ws/data/val16_kbench_4pillar.jsonl"
THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"[{ts}] [{TAG}] {msg}", flush=True)


def _sanitize_for_qwen4(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        msgs = []
        for m in r.get("messages") or []:
            nm = {"role": str(m.get("role") or ""), "content": str(m.get("content") or "")}
            if nm["role"] == "assistant":
                rc = m.get("reasoning_content")
                if rc:
                    nm["reasoning_content"] = str(rc)
                    # Prevent Qwen4's strict renderer ("Ambiguous Qwen4 reasoning") error
                    if "<think>" in nm["content"]:
                        nm["content"] = THINK_BLOCK_RE.sub("", nm["content"])
            msgs.append(nm)
        out.append({
            "group_id": str(r.get("group_id") or r.get("task_id") or r.get("id") or ""),
            "pillar": str(r.get("pillar") or r.get("domain") or "unk"),
            "source": str(r.get("source") or ""),
            "messages": msgs,
        })
    return out


def _prepare_and_check_remote(train_p: Path, val16_p: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tr_rows = _sanitize_for_qwen4(_read_jsonl(SRC_TRAIN))
    va_rows = _sanitize_for_qwen4(_read_jsonl(SRC_VAL16))

    # Strict 0-overlap checks
    tr_gids = {r["group_id"] for r in tr_rows if r["group_id"]}
    va_gids = {r["group_id"] for r in va_rows if r["group_id"]}
    tr_pfxs = {m["content"].strip()[:200] for r in tr_rows for m in r["messages"] if m["role"] == "user" and m["content"].strip()}
    va_pfxs = {m["content"].strip()[:200] for r in va_rows for m in r["messages"] if m["role"] == "user" and m["content"].strip()}
    assert not (tr_gids & va_gids), f"Train/val16 gid overlap: {tr_gids & va_gids}"
    assert not (tr_pfxs & va_pfxs), "Train/val16 user prompt prefix overlap detected!"

    train_p.parent.mkdir(parents=True, exist_ok=True)
    train_p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in tr_rows), encoding="utf-8")
    val16_p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in va_rows), encoding="utf-8")
    _log(f"Prepared Qwen4 corpus: train={len(tr_rows)} -> {train_p.name}, val16={len(va_rows)} -> {val16_p.name} (0 overlap)")

    rem_data = f"{REM_BASE}/data"
    subprocess.run(["ssh", "-o", "BatchMode=yes", STUDIO_HOST, f"mkdir -p {REM_BASE}/runs {rem_data} {REM_BASE}/gate {K24_CACHE}"], check=True)
    subprocess.run(["rsync", "-az", str(train_p), str(val16_p), f"{STUDIO_HOST}:{rem_data}/"], check=True, timeout=60)

    _log("Running fail-closed remote Mac Studio Qwen4 tokenizer + span_weights('0.0,0.0,1.0') gate...")
    gate_cmd = f"""
export PYTHONPATH=/tmp/qwen4_round3_studio/pydeps:$HOME/experiments/layerstream/src
$HOME/experiments/inkling-adaptive-loop/.venv/bin/python - <<'PY'
import math
from pathlib import Path
from layerstream.data import SimpleTokenizerAdapter, prepare_dataset
from layerstream.loss import _targets, normalized_span_shares

model = str(Path.home() / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw")
tok = SimpleTokenizerAdapter.load(model)
shares = normalized_span_shares("0.0,0.0,1.0")
for label, fp in [("train", "{rem_data}/{train_p.name}"), ("val16", "{rem_data}/{val16_p.name}")]:
    ds = prepare_dataset(fp, tok, max_seq_len=8192)
    bad = []
    for i, ex in enumerate(ds.train):
        t = _targets(ex.labels, ex.span_mask, ex.think_end_ids)
        try:
            w = t.span_weights(shares)
        except Exception as exc:
            bad.append((i, ex.group_id, str(exc)))
            continue
        if w is not None and not (math.isfinite(float(w.sum())) and float(w.sum()) > 0.0):
            bad.append((i, ex.group_id, f"sum={{float(w.sum())}}"))
    print(f"{{label}}: tokenized={{len(ds.train)}} dropped_overlong={{ds.dropped_overlong}} bad={{len(bad)}} {{bad[:5]}}")
    assert len(bad) == 0, f"{{label}} failed span_weights gate: {{bad[:5]}}"
print("REMOTE_QWEN4_GATE_PASSED")
PY
"""
    cp = subprocess.run(["ssh", "-o", "BatchMode=yes", STUDIO_HOST, gate_cmd], capture_output=True, text=True, check=False, timeout=180)
    print(cp.stdout, flush=True)
    if cp.returncode != 0 or "REMOTE_QWEN4_GATE_PASSED" not in cp.stdout:
        raise RuntimeError(f"Remote Qwen4 tokenizer gate failed (rc={cp.returncode}): {cp.stderr[:800]}")
    return tr_rows, va_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="qwen4_unified_4p_v2_k24_s1")
    ap.add_argument("--boundary-layer", type=int, default=24)
    ap.add_argument("--pin-suffix-layers", type=int, default=16)
    ap.add_argument("--freeze-readout-layers", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--skip-screen", action="store_true")
    args = ap.parse_args()

    train_p = LOC_DATA / f"{args.run_name}.jsonl"
    val16_p = LOC_DATA / "qwen4_val16_kbench_4pillar.jsonl"
    tr_rows, va_rows = _prepare_and_check_remote(train_p, val16_p)
    if args.build_only:
        _log("BUILD-ONLY & REMOTE QWEN4 GATE 100% PASSED!")
        return 0

    steps = math.ceil(len(tr_rows) / max(1, args.grad_accum))
    save_every = max(1, steps // 2)

    loc_run = LOC_WS / "runs" / args.run_name
    if loc_run.exists():
        shutil.rmtree(loc_run)
    loc_run.mkdir(parents=True, exist_ok=True)

    rem_data = f"{REM_BASE}/data"
    rem_run = f"{REM_BASE}/runs/{args.run_name}"
    rem_cmd = (
        f"rm -rf {rem_run} && mkdir -p {rem_run}; "
        "export PYTHONPATH=/tmp/qwen4_round3_studio/pydeps:$HOME/experiments/layerstream/src "
        "LAYERSTREAM_STQ_FUSED=1 LAYERSTREAM_NEON_CODEC=1 LAYERSTREAM_PREFETCH_CACHE=1 "
        "LAYERSTREAM_CPU_OPTIM=1 LAYERSTREAM_FAST_ROUTING=1 LAYERSTREAM_FAST_GDP=1 "
        "LAYERSTREAM_FAST_MOE=1 LAYERSTREAM_FAST_CE=1; "
        "$HOME/experiments/inkling-adaptive-loop/.venv/bin/python -m layerstream.cli train "
        "--model $HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw "
        f"--data {rem_data}/{train_p.name} "
        f"--val-data {rem_data}/{val16_p.name} "
        f"--output {rem_run} "
        "--backend mlx --objective sft "
        f"--boundary-layer {args.boundary_layer} --pin-suffix-layers {args.pin_suffix_layers} "
        f"--freeze-readout-layers {args.freeze_readout_layers} "
        f"--lora-rank {args.lora_rank} --lora-alpha {args.lora_alpha} "
        f"--lora-targets {QWEN4_ALL_14_LEAF_LORA_TARGETS} "
        "--per-doc-ce mean --span-shares 0.0,0.0,1.0 "
        f"--steps {steps} --batch-size 1 --grad-accum {args.grad_accum} --lr {args.lr} "
        "--max-seq-len 8192 --ce-chunk-tokens 64 --quant-mode auto "
        f"--cache-dir {K24_CACHE} --cache-dtype fp8 "
        f"--save-every {save_every} --eval-every {args.eval_every} --eval-engine builtin"
    )
    _log(
        f"Launching QWEN4 UNIFIED 4-PILLAR v2 SFT ({len(tr_rows)} rows, val={len(va_rows)}, "
        f"K={args.boundary_layer}, pin={args.pin_suffix_layers}, freeze_readout={args.freeze_readout_layers}, "
        f"rank={args.lora_rank}, steps={steps}, ga={args.grad_accum}, lr={args.lr}, eval_every={args.eval_every}) on Mac Studio..."
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", STUDIO_HOST, rem_cmd], check=True)
    subprocess.run(["rsync", "-az", "--exclude", "checkpoints", f"{STUDIO_HOST}:{rem_run}/", f"{loc_run}/"], check=True, timeout=180)

    st = json.loads((loc_run / "status.json").read_text(encoding="utf-8"))
    if st.get("state") != "completed":
        raise RuntimeError(f"Qwen4 unified v2 SFT failed: state={st.get('state')!r}")

    v0, vbest, vlast = _log_val_curve(loc_run)
    _log(f"Train COMPLETE: v0={v0} best={vbest} final={vlast} status_best={st.get('best_val_nll')}")
    _run_native_attr(loc_run, "code_head_nll")
    _run_native_attr(loc_run, "nll")

    src_ad = loc_run / "exported_adapters/sushi_adapter"
    for a_v in (0.50, 0.75, 1.0):
        lbl = f"alpha_{int(round(a_v * 100)):03d}"
        export_clean_stock_wiseft_qwen4_lora(src_ad, loc_run / lbl, a_v)

    if args.skip_screen:
        return 0

    sel_lbl = "alpha_100"
    rem_ad = f"{REM_BASE}/gate/{args.run_name}_{sel_lbl}"
    subprocess.run(["ssh", "-o", "BatchMode=yes", STUDIO_HOST, f"mkdir -p {rem_ad}"], check=True)
    subprocess.run(["rsync", "-az", f"{loc_run / sel_lbl}/", f"{STUDIO_HOST}:{rem_ad}/"], check=True, timeout=60)

    screen_d = loc_run / f"screen_{sel_lbl}"
    ane_d = screen_d / "holdout_ane_hybrid_8"
    emb_d = screen_d / "holdout_cpu_xray_embedded_12_k1"
    p5_d = screen_d / "probe5q_k4"
    for d in (ane_d, emb_d, p5_d):
        d.mkdir(parents=True, exist_ok=True)
    model_lbl = f"Qwen4-35B-A3B {args.run_name} {sel_lbl}"

    valm4_items = load_kbench_jsonl(DEFAULT_SCRATCH / "stage2_metal/val_m4_20.jsonl")
    probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_tids = [str(it["task_id"]) for it in probe_items]

    api, mod = _boot_studio_qwen4(rem_ad)
    try:
        _log("[1/3] Generating ANE Hybrid 8 (k=4) on Mac Studio...")
        subprocess.run(
            [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
             "--out-dir", str(ane_d), "--api-base", api, "--served-model", mod,
             "--model-label", model_lbl, "--k", "4", "--generate-only"],
            check=True,
        )
        _log("[2/3] Generating Embedded CPU X-Ray 12 (k=1) on Mac Studio...")
        subprocess.run(
            [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
             "--out-dir", str(emb_d), "--api-base", api, "--served-model", mod,
             "--model-label", model_lbl, "--k", "1", "--max-workers", "1", "--generate-only"],
            check=True,
        )
        _log("[3/3] Generating Hardest-5 (k=4 + 1T, rb=2048) on Mac Studio...")
        generate_kbench_suite_with_repair(
            items=probe_items, suite_dir=p5_d, suite_name="probe5q",
            arm_tag=f"{args.run_name}_{sel_lbl}_p5k4_rb2048", api_base=api, served_model=mod,
            m5_host=M5_HOST, metal_std="metal4.0", k_max=4, max_workers=1,
            max_tokens=12288, reasoning_budget_tokens=2048,
        )
    finally:
        stop_remote_sushi(STUDIO_HOST, STUDIO_PID)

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

    _log("Scoring Hardest-5 (k=4 + 1T, rb=2048) uncontended on M5 Max...")
    with ensure_m5_sushi_yielded_for_scoring(M5_HOST, f"{args.run_name}_{sel_lbl}_p5"):
        pc = score_val_m4_20_uncontended_on_m5_max(
            p5_d, arm_tag=f"{args.run_name}_{sel_lbl}_p5k4_rb2048", task_ids=probe_tids,
            m5_host=M5_HOST, val36_kbench_local=DEFAULT_SCRATCH / "val36_kbench",
            k_max=4, margin=1.15,
        )
    (p5_d / "probe5q_5t_scaling_curve.json").write_text(json.dumps(pc, indent=2) + "\n", encoding="utf-8")
    _log(f"Hardest-5 (k=4 + 1T, rb=2048): {json.dumps(pc.get('scaling_curve', pc))}")
    _log("QWEN4 UNIFIED 4-PILLAR v2 COMPLETE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
