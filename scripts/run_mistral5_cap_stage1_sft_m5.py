#!/usr/bin/env python3
"""Capability-First Stage-1 Deeper Clean-Stock SFT + LayerStream Attribution (`Mistral 5 Nano (95B-A7B)`).

Moves past tiny 15-layer DPO nudges (`val_nll -0.003`) to genuine capability injection:
  - Zero-poison corpus (~235–250 rows): `mistral5_round4_explicit_rc_train.jsonl` + missing unique rows
    from `cleanstock_gold36_sft.jsonl` (`ds6_ane_gold`) and `verified_l2c_pool.jsonl` (`lin->conv`).
  - 3.2x higher trainable capacity: `--boundary-layer 48 --pin-suffix-layers 24 --lora-rank 32 --lora-alpha 64`
    (fresh dedicated `K=48` FP8 cache dir: `/tmp/mistral5_vnext/caches/m5_K48_fp8`).
  - 1 full epoch (`--batch-size 1 --grad-accum 4 --steps 60 --lr 2.5e-5 --eval-every 4`).
  - Native `layerstream attribution` on both `code_head_nll` and `nll`.
  - Fast 35-min capability screen (NO 2h `dev40`!): `ANE Hybrid 8 (k=4)` + `val_m4_20 (k=1)` + `Embedded CPU 12 (k=1)`.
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
from run_layerstream_4pillar_ablation_and_eval import LOCAL_PY  # noqa: E402
from run_mistral5_onpolicy_dpo import _read_jsonl  # noqa: E402
from run_mistral5_surgical_layerstream import (  # noqa: E402
    ABL_DIR,
    M5_BASE,
    M5_HOST,
    M5_MODEL,
    M5_PORT,
    _boot_m5_mistral5,
    _log,
    _stop_m5_mistral5,
)
from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS  # noqa: E402

LOC_WS = ABL_DIR / "surgical_ws"
LOC_DATA = LOC_WS / "data"
M5_PY = "$HOME/experiments/layerstream/.venv/bin/python"
K48_CACHE = "/tmp/mistral5_vnext/caches/m5_K48_fp8"
LOCK_PATH = Path("/tmp/m1_mini_ane8_score.lock")
VAL10_PATH = LOC_DATA / "surgical_val10_l2c_sft.jsonl"
TAG = "cap_k48_sft"


def _is_poisoned(asst: str) -> str | None:
    if "</think><think>" in asst:
        return "double_think"
    if "mb.linear" in asst:
        return "mb.linear"
    if re.search(r"mb\.conv\([^)]*\bstride\s*=", asst):
        return "stride="
    if re.search(r"mb\.transpose\([^)]*\baxes\s*=", asst):
        return "axes="
    if "release]" in asst:
        return "release]"
    if "IOSurfaceRelease" in asst:
        return "IOSurfaceRelease"
    if "dispatch_release" in asst:
        return "dispatch_release"
    return None


def _load_sealed_firewall() -> tuple[set[str], set[str]]:
    sealed_files = [
        DEFAULT_SCRATCH / "stage2_metal/val_m4_20.jsonl",
        DEFAULT_SCRATCH / "runpod_panels/dev40_panel.jsonl",
        DEFAULT_SCRATCH / "stage2_metal/val_holdout_cpu_xray_12.jsonl",
        REPO_ROOT / "benchmarks/holdout_ane_hybrid_8/holdout_ane_hybrid_8.jsonl",
        REPO_ROOT / "benchmarks/holdout_universal_hybrid_8/holdout_universal_hybrid_8.jsonl",
        REPO_ROOT / "benchmarks/holdout_cpu_xray_embedded_12/holdout_cpu_xray_embedded_12.jsonl",
        REPO_ROOT / "benchmarks/holdout_anemll_nax_apple7_12/holdout_anemll_nax_apple7_12.jsonl",
    ]
    ids: set[str] = set()
    pfxs: set[str] = set()
    for fp in sealed_files:
        if not fp.is_file():
            raise FileNotFoundError(f"Missing sealed holdout file for firewall: {fp}")
        for r in _read_jsonl(fp):
            for k in ("task_id", "id", "group_id"):
                if r.get(k):
                    ids.add(str(r[k]))
            pms = r.get("prompt_messages") or r.get("messages") or []
            if len(pms) >= 2 and isinstance(pms[1], dict):
                txt = str(pms[1].get("content") or "").strip()[:200]
                if txt:
                    pfxs.add(txt)
            elif r.get("prompt"):
                txt = str(r["prompt"]).strip()[:200]
                if txt:
                    pfxs.add(txt)
    _log(TAG, f"Loaded 7-suite decontamination firewall: {len(ids)} sealed IDs, {len(pfxs)} prompt prefixes")
    return ids, pfxs


def _build_corpus(
    out_path: Path,
    evict_from: Path | None = None,
    include_mega: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if include_mega:
        sources = [
            ("round4", DEFAULT_SCRATCH / "zero_regression_v1/mistral5_round4_explicit_rc_train.jsonl"),
            ("stage5", DEFAULT_SCRATCH / "stage5_nax_ane_prepared/mistral5_stage5_nax_ane_train.jsonl"),
            ("stage6", DEFAULT_SCRATCH / "ane_xray_mastery_pack/mistral5_stage6_ane_xray_train.jsonl"),
            ("stage8", DEFAULT_SCRATCH / "mastery240_pack/mistral5_stage8_mastery240_train.jsonl"),
            ("gold36", LOC_DATA / "cleanstock_gold36_sft.jsonl"),
            ("l2c22", LOC_DATA / "verified_l2c_pool.jsonl"),
        ]
    else:
        sources = [
            ("round4", DEFAULT_SCRATCH / "zero_regression_v1/mistral5_round4_explicit_rc_train.jsonl"),
            ("gold36", LOC_DATA / "cleanstock_gold36_sft.jsonl"),
            ("l2c22", LOC_DATA / "verified_l2c_pool.jsonl"),
        ]
    bad_gids: set[str] = set()
    if evict_from is not None:
        attr_p = evict_from / "attribution_code_head_nll.json"
        ev_p = evict_from / "events.jsonl"
        if attr_p.is_file() and ev_p.is_file():
            attr = json.loads(attr_p.read_text(encoding="utf-8"))
            hks = {
                str(r["key"])
                for r in (attr.get("example_ranking") or {}).get("harmful") or []
                if float(r.get("marginal_metric_delta") or 0.0) > 0.0
            }
            if hks:
                from layerstream.data import SimpleTokenizerAdapter, prepare_dataset
                prev_data = LOC_DATA / f"{evict_from.name}.jsonl"
                if prev_data.is_file():
                    tok = SimpleTokenizerAdapter.load(
                        Path.home() / ".sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi"
                    )
                    bundle = prepare_dataset(prev_data, tok, objective="sft", max_seq_len=8192, split_validation=False)
                    bad_gids = {str(ex.group_id) for ex in bundle.train if ex.cache_key in hks and ex.group_id}
                    _log(TAG, f"Evicting {len(bad_gids)} harmful group_ids from {evict_from.name}: {sorted(bad_gids)[:12]}")

    sealed_ids, sealed_pfxs = _load_sealed_firewall()
    seen_gids: set[str] = set()
    seen_users: set[str] = set()
    kept: list[dict[str, Any]] = []
    rejected: dict[str, int] = {}
    pillars: dict[str, int] = {}
    val_gids: set[str] = set()
    val_users: set[str] = set()
    if VAL10_PATH.is_file():
        for vr in _read_jsonl(VAL10_PATH):
            if vr.get("group_id"):
                val_gids.add(str(vr["group_id"]))
            vm = vr.get("messages") or []
            if len(vm) >= 2:
                val_users.add(str(vm[1].get("content") or "").strip()[:200])
    for src_name, src_p in sources:
        if not src_p.is_file():
            _log(TAG, f"WARN: missing source {src_p}")
            continue
        for i, raw in enumerate(_read_jsonl(src_p)):
            msgs = raw.get("messages") or []
            if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                rejected["bad_msgs"] = rejected.get("bad_msgs", 0) + 1
                continue
            gid = str(raw.get("group_id") or raw.get("id") or raw.get("task_id") or f"{src_name}_{i}")
            tid = str(raw.get("task_id") or "")
            user_pfx = str(msgs[1].get("content") or "").strip()[:200]
            if gid in bad_gids:
                rejected["evicted"] = rejected.get("evicted", 0) + 1
                continue
            if gid in sealed_ids or (tid and tid in sealed_ids) or (user_pfx and user_pfx in sealed_pfxs):
                rejected["sealed_leak"] = rejected.get("sealed_leak", 0) + 1
                continue
            if gid in val_gids or (user_pfx and user_pfx in val_users):
                rejected["val_overlap"] = rejected.get("val_overlap", 0) + 1
                continue
            if gid in seen_gids or (user_pfx and user_pfx in seen_users):
                rejected["dup"] = rejected.get("dup", 0) + 1
                continue
            asst = str(msgs[-1].get("content") or "")
            if not asst.strip():
                rejected["empty_code"] = rejected.get("empty_code", 0) + 1
                continue
            reason = _is_poisoned(asst)
            if reason is not None:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            seen_gids.add(gid)
            if user_pfx:
                seen_users.add(user_pfx)
            pil = str(raw.get("pillar") or raw.get("domain") or "unk")
            pillars[pil] = pillars.get(pil, 0) + 1
            kept.append({"group_id": gid, "pillar": pil, "messages": msgs})

    out_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kept), encoding="utf-8")
    _log(TAG, f"Built {len(kept)} zero-poison decontaminated rows -> {out_path.name} (rejected={rejected})")
    _log(TAG, f"Pillars: {pillars}")
    return kept, pillars


def _run_native_attr(run_dir: Path, metric: str) -> int:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    cp = subprocess.run(
        [LOCAL_PY, "-m", "layerstream.cli", "attribution", str(run_dir), "--workspace", str(LOC_WS), "--metric", metric],
        env=env, capture_output=True, text=True, timeout=120,
    )
    if cp.returncode == 0 and cp.stdout.strip():
        data = json.loads(cp.stdout)
        (run_dir / f"attribution_{metric}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        er = data.get("example_ranking") or {}
        nh = len(er.get("harmful") or [])
        np = len(er.get("helpful") or [])
        _log(TAG, f"Native attribution ({metric}): harmful={nh} helpful={np}")
        return nh
    _log(TAG, f"Attribution ({metric}) note: rc={cp.returncode} err={cp.stderr[:160]}")
    return 0


def _log_val_curve(run_dir: Path) -> tuple[float | None, float | None, float | None]:
    ev_p = run_dir / "events.jsonl"
    pts = []
    if ev_p.is_file():
        for ln in ev_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            ev = json.loads(ln)
            if ev.get("event") == "validation":
                vn = ev.get("mean_nll") if ev.get("mean_nll") is not None else ev.get("nll")
                rows = ev.get("row_nlls") or ev.get("questions") or []
                cn = [float(q["code_head_nll"]) for q in rows if q.get("code_head_nll") is not None]
                mc = round(sum(cn) / len(cn), 5) if cn else None
                if vn is not None:
                    pts.append((ev.get("step"), round(float(vn), 5), mc))
    if pts:
        _log(TAG, f"Validation (step, val_nll, code_head_nll): {pts}")
        best_vn = min(p[1] for p in pts)
        return pts[0][1], best_vn, pts[-1][1]
    return None, None, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="mistral5_cap_k48_sft_s1")
    ap.add_argument("--boundary-layer", type=int, default=48)
    ap.add_argument("--pin-suffix-layers", type=int, default=24)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--span-shares", default="0.0,0.0,1.0")
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--cache-dir", default=K48_CACHE)
    ap.add_argument("--evict-from", type=Path, default=None)
    ap.add_argument("--include-mega-corpora", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--skip-screen", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.0, help="0 = auto (0.75 if final_vn > best_vn + 0.005 else 1.0)")
    args = ap.parse_args()

    train_p = LOC_DATA / f"{args.run_name}.jsonl"
    kept, _ = _build_corpus(train_p, evict_from=args.evict_from, include_mega=args.include_mega_corpora)
    if args.build_only:
        return 0
    if not VAL10_PATH.is_file():
        raise FileNotFoundError(f"Missing {VAL10_PATH}")

    steps = args.steps if args.steps > 0 else math.ceil(len(kept) / max(1, args.grad_accum))

    loc_run = LOC_WS / "runs" / args.run_name
    if loc_run.exists():
        shutil.rmtree(loc_run)
    loc_run.mkdir(parents=True, exist_ok=True)

    rem_ws = f"{M5_BASE}/ws"
    rem_data = f"{rem_ws}/data"
    rem_run = f"{rem_ws}/runs/{args.run_name}"
    subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ws}/runs {rem_data} {rem_ws}/gate {args.cache_dir}"], check=True)
    subprocess.run(["rsync", "-az", str(train_p), str(VAL10_PATH), f"{M5_HOST}:{rem_data}/"], check=True, timeout=60)

    save_every = max(1, steps // 2)
    rem_cmd = (
        f"rm -rf {rem_run} && mkdir -p {rem_run}; "
        "export PYTHONPATH=$HOME/experiments/layerstream/src "
        "LAYERSTREAM_STQ_FUSED=1 LAYERSTREAM_NEON_CODEC=1 LAYERSTREAM_PREFETCH_CACHE=1 LAYERSTREAM_CPU_OPTIM=1; "
        f"{M5_PY} -m layerstream.cli train "
        f"--model {M5_MODEL} "
        f"--data {rem_data}/{train_p.name} "
        f"--val-data {rem_data}/{VAL10_PATH.name} "
        f"--output {rem_run} "
        "--backend mlx --objective sft "
        f"--boundary-layer {args.boundary_layer} --pin-suffix-layers {args.pin_suffix_layers} "
        f"--quant-mode mxfp4 --lora-rank {args.lora_rank} --lora-alpha {args.lora_alpha} "
        f"--per-doc-ce mean --span-shares {args.span_shares} "
        f"--steps {steps} --batch-size 1 --grad-accum {args.grad_accum} --lr {args.lr} "
        "--max-seq-len 8192 --ce-chunk-tokens 64 "
        f"--cache-dir {args.cache_dir} --cache-dtype fp8 "
        f"--save-every {save_every} --eval-every {args.eval_every} --eval-engine builtin"
    )
    _log(
        TAG,
        f"Launching DEEPER CLEAN-STOCK SFT ({len(kept)} rows, K={args.boundary_layer}, pin={args.pin_suffix_layers}, "
        f"rank={args.lora_rank}, steps={steps}, ga={args.grad_accum}, lr={args.lr}, eval_every={args.eval_every}) on M5 Max...",
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, rem_cmd], check=True)
    subprocess.run(["rsync", "-az", "--exclude", "checkpoints", f"{M5_HOST}:{rem_run}/", f"{loc_run}/"], check=True, timeout=180)

    st = json.loads((loc_run / "status.json").read_text(encoding="utf-8"))
    if st.get("state") != "completed":
        raise RuntimeError(f"Training failed: state={st.get('state')!r}")

    v0, vbest, vlast = _log_val_curve(loc_run)
    _log(TAG, f"Train COMPLETE: v0={v0} best={vbest} final={vlast} status_best={st.get('best_val_nll')}")
    _run_native_attr(loc_run, "code_head_nll")
    _run_native_attr(loc_run, "nll")

    src_ad = loc_run / "exported_adapters/sushi_adapter"
    # Always export both alpha_075 and alpha_100 so M2 Max can screen the second alpha in parallel!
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
    _log(TAG, f"Selected {sel_lbl} for fast 35-min capability screen (ANE8 k=4 + val_m4_20 k=1 + Emb12 k=1)...")

    if args.skip_screen:
        return 0

    rem_ad = f"{rem_ws}/gate/{args.run_name}_{sel_lbl}"
    subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ad}"], check=True)
    subprocess.run(["rsync", "-az", f"{loc_run / sel_lbl}/", f"{M5_HOST}:{rem_ad}/"], check=True, timeout=60)

    screen_d = loc_run / f"screen_{sel_lbl}"
    ane_d = screen_d / "holdout_ane_hybrid_8"
    val_d = screen_d / "val_m4_20_k1"
    p5_d = screen_d / "probe5q_k4"
    emb_d = screen_d / "holdout_cpu_xray_embedded_12_k1"
    for d in (ane_d, val_d, p5_d, emb_d):
        d.mkdir(parents=True, exist_ok=True)
    model_lbl = f"Mistral 5 Nano (95B-A7B) {args.run_name} {sel_lbl}"

    valm4_items = load_kbench_jsonl(DEFAULT_SCRATCH / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_tids = [str(it["task_id"]) for it in probe_items]

    api, mod = _boot_m5_mistral5(rem_ad, port=M5_PORT)
    try:
        _log(TAG, "[1/4] Generating ANE Hybrid 8 (k=4) on M5 Max...")
        subprocess.run(
            [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
             "--out-dir", str(ane_d), "--api-base", api, "--served-model", mod,
             "--model-label", model_lbl, "--k", "4", "--generate-only"],
            check=True,
        )
        _log(TAG, "[2/4] Generating Hardest-5 (k=4 + 1T) on M5 Max...")
        generate_kbench_suite_with_repair(
            items=probe_items, suite_dir=p5_d, suite_name="probe5q",
            arm_tag=f"{args.run_name}_{sel_lbl}_p5k4", api_base=api, served_model=mod,
            m5_host=M5_HOST, metal_std="metal4.0", k_max=4, max_workers=1,
            max_tokens=12288, reasoning_budget_tokens=1536,
        )
        _log(TAG, "[3/4] Generating val_m4_20 (k=1) on M5 Max...")
        generate_kbench_suite_with_repair(
            items=valm4_items, suite_dir=val_d, suite_name="val_m4_20",
            arm_tag=f"{args.run_name}_{sel_lbl}_k1", api_base=api, served_model=mod,
            m5_host=M5_HOST, metal_std="metal4.0", k_max=1, max_workers=1,
            max_tokens=12288, reasoning_budget_tokens=1536,
        )
        _log(TAG, "[4/4] Generating Embedded CPU X-Ray 12 (k=1) on M5 Max...")
        subprocess.run(
            [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
             "--out-dir", str(emb_d), "--api-base", api, "--served-model", mod,
             "--model-label", model_lbl, "--k", "1", "--max-workers", "1", "--generate-only"],
            check=True,
        )
    finally:
        _stop_m5_mistral5(M5_PORT)

    _log(TAG, "Scoring Embedded CPU X-Ray 12 (k=1) locally...")
    env = {**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"}
    subprocess.run(
        [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
         "--out-dir", str(emb_d), "--model-label", model_lbl, "--k", "1", "--score-only"],
        env=env, check=True,
    )

    _log(TAG, "Scoring ANE Hybrid 8 (k=4) on M1 mini (192.168.70.62)...")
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

    _log(TAG, "Scoring Hardest-5 (k=4) + val_m4_20 (k=1) uncontended on M5 Max...")
    with ensure_m5_sushi_yielded_for_scoring(M5_HOST, f"{args.run_name}_{sel_lbl}_m4"):
        pc = score_val_m4_20_uncontended_on_m5_max(
            p5_d, arm_tag=f"{args.run_name}_{sel_lbl}_p5k4", task_ids=probe_tids,
            m5_host=M5_HOST, val36_kbench_local=DEFAULT_SCRATCH / "val36_kbench",
            k_max=4, margin=1.15,
        )
        (p5_d / "probe5q_5t_scaling_curve.json").write_text(json.dumps(pc, indent=2) + "\n", encoding="utf-8")
        _log(TAG, f"Hardest-5 (k=4): {json.dumps(pc.get('scaling_curve', pc))[:500]}")

        vc = score_val_m4_20_uncontended_on_m5_max(
            val_d, arm_tag=f"{args.run_name}_{sel_lbl}_k1", task_ids=valm4_tids,
            m5_host=M5_HOST, val36_kbench_local=DEFAULT_SCRATCH / "val36_kbench",
            k_max=1, margin=1.15,
        )
        (val_d / "val_m4_20_k1_summary.json").write_text(json.dumps(vc, indent=2) + "\n", encoding="utf-8")
        _log(TAG, f"val_m4_20 (k=1): {json.dumps(vc.get('scaling_curve', vc))[:500]}")

    _log(TAG, "CAPABILITY-FIRST STAGE-1 + 35-MIN SCREEN COMPLETE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
