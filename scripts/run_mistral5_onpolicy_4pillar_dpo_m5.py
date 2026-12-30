#!/usr/bin/env python3
"""Clean-Stock Multi-Pillar On-Policy DPO Trainer + Native Attribution + Gate + Eval (128 GB M5 Max).

Follows ALL AGENTS.md LayerStream guardrails:
  1. High-res `--eval-every 2` (configurable) with multi-pillar unsealed canary bank (`V3_VAL`).
  2. Native `layerstream attribution` on BOTH `dpo_margin` and `code_head_nll`.
  3. Clean-Stock WiSE-FT over-cook guard (`alpha_050` if `final_mean_dpo_margin > 1.2`, else `alpha_100`).
  4. Fast 8-task 4-pillar Clean-Stock dev gate (`_check_8task_4pillar_gate`, `regressions == 0` check)
     before running any holdouts!
  5. Supports `--evict-from <prior_run_dir>` to deterministically evict harmful `dpo_margin` pairs
     via `events.jsonl` `pair_keys -> row_ids -> group_id`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

REPO_ROOT = Path("/Users/jasontitus/experiments/layerstream")
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from layerstream.zero_regression_gate import export_clean_stock_wiseft_qwen4_lora  # noqa: E402
from run_layerstream_4pillar_ablation_and_eval import (  # noqa: E402
    LOCAL_PY,
    _adapter_signature,
    _check_8task_4pillar_gate,
    _compute_gate_verdicts,
    _try_reuse_stock_summary,
)
from run_mistral5_onpolicy_dpo import _read_jsonl  # noqa: E402
from run_mistral5_surgical_layerstream import (  # noqa: E402
    ABL_DIR,
    M5_BASE,
    M5_CACHE,
    M5_HOST,
    M5_MODEL,
    M5_PORT,
    STOCK_SUMMARY_PATH,
    V3_VAL,
    _boot_m5_mistral5,
    _log,
    _stop_m5_mistral5,
)

LOC_WS = ABL_DIR / "surgical_ws"
LOC_DATA = LOC_WS / "data"
M5_PY = "$HOME/experiments/layerstream/.venv/bin/python"
LOCAL_MODEL = Path.home() / ".sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi"


def _evict_harmful_gids(prior_run_dir: Path, data_rows: list[dict[str, Any]], metric: str = "dpo_margin") -> set[str]:
    attr_p = prior_run_dir / f"attribution_{metric}.json"
    ev_p = prior_run_dir / "events.jsonl"
    if not attr_p.is_file() or not ev_p.is_file():
        return set()
    attr = json.loads(attr_p.read_text(encoding="utf-8"))
    harmful_keys = {
        str(row["key"])
        for row in (attr.get("example_ranking") or {}).get("harmful") or []
        if float(row.get("marginal_metric_delta") or 0.0) > 0.0
    }
    harmful_keys.discard("")
    if not harmful_keys:
        return set()

    # Map pair_keys -> exact row_ids (cache_keys) slice rks[2*i:2*i+2] via prior_run_dir/events.jsonl
    expanded_keys = set(harmful_keys)
    for ln in ev_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        ev = json.loads(ln)
        if ev.get("event") == "train_step":
            pks = ev.get("pair_keys") or []
            rks = ev.get("row_ids") or []
            if len(rks) == 2 * len(pks):
                for i, pk in enumerate(pks):
                    if str(pk) in harmful_keys:
                        for rk in rks[2 * i : 2 * i + 2]:
                            expanded_keys.add(str(rk))
            else:
                for pk in pks:
                    if str(pk) in harmful_keys:
                        for rk in rks:
                            expanded_keys.add(str(rk))

    from layerstream.data import SimpleTokenizerAdapter, prepare_dataset

    tmp_p = LOC_DATA / "_tmp_evict_lookup.jsonl"
    tmp_p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data_rows), encoding="utf-8")
    try:
        tok = SimpleTokenizerAdapter.load(LOCAL_MODEL)
        bundle = prepare_dataset(
            tmp_p,
            tok,
            objective="dpo",
            max_seq_len=8192,
            split_validation=False,
        )
        harmful_gids = {
            str(ex.group_id)
            for ex in bundle.train
            if ex.cache_key in expanded_keys and ex.group_id
        }
    finally:
        tmp_p.unlink(missing_ok=True)
    return harmful_gids


def _run_native_attr(run_dir: Path, metric: str, tag: str) -> dict[str, Any]:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    cp = subprocess.run(
        [
            LOCAL_PY, "-m", "layerstream.cli", "attribution", str(run_dir),
            "--workspace", str(LOC_WS), "--metric", metric,
        ],
        env=env, capture_output=True, text=True, timeout=90,
    )
    if cp.returncode == 0 and cp.stdout.strip():
        data = json.loads(cp.stdout)
        (run_dir / f"attribution_{metric}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        er = data.get("example_ranking") or {}
        _log(tag, f"Native attribution ({metric}): harmful={len(er.get('harmful') or [])} helpful={len(er.get('helpful') or [])}")
        return data
    _log(tag, f"Attribution ({metric}) note: rc={cp.returncode} err={cp.stderr[:160]}")
    return {}


def _log_trajectory(run_dir: Path, tag: str) -> float | None:
    ev_p = run_dir / "events.jsonl"
    traj: list[tuple[Any, float, float | None]] = []
    if ev_p.is_file():
        for ln in ev_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            ev = json.loads(ln)
            if ev.get("event") == "validation":
                rows = ev.get("row_nlls") or ev.get("questions") or []
                margins = [float(q["dpo_margin"]) for q in rows if q.get("dpo_margin") is not None]
                mm = round(sum(margins) / len(margins), 4) if margins else None
                vn = ev.get("mean_nll") if ev.get("mean_nll") is not None else ev.get("nll")
                if mm is not None:
                    traj.append((ev.get("step"), mm, round(float(vn), 5) if vn is not None else None))
    if traj:
        _log(tag, f"Validation (step, mean_dpo_margin, val_nll): {traj}")
        return float(traj[-1][1])
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="Filenames in surgical_ws/data or full paths")
    ap.add_argument("--filter-l2c-errors-only", action="store_true")
    ap.add_argument("--steps", type=int, default=0, help="0 = auto ceil(n_pairs / grad_accum)")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--dpo-beta", type=float, default=1.5)
    ap.add_argument("--dpo-nll-weight", type=float, default=0.50)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.0, help="0 = auto (0.50 if margin>1.2 else 1.0)")
    ap.add_argument("--evict-from", type=Path, default=None)
    ap.add_argument("--evict-metrics", nargs="+", default=["dpo_margin", "code_head_nll"])
    ap.add_argument("--run-gate", action="store_true")
    ap.add_argument("--run-ane8-k4", action="store_true")
    ap.add_argument("--run-emb12-k1", action="store_true")
    args = ap.parse_args()

    tag = args.run_name
    seen_gids: set[str] = set()
    combined: list[dict[str, Any]] = []
    for pf in args.pairs:
        p = Path(pf)
        if not p.is_file():
            p = LOC_DATA / pf
        if not p.is_file():
            raise FileNotFoundError(f"Missing pairs file: {pf}")
        rows = _read_jsonl(p)
        for r in rows:
            gid = str(r.get("group_id") or "")
            if not gid or gid in seen_gids:
                continue
            if args.filter_l2c_errors_only and p.name == "onpolicy_l2c18_dpo.jsonl":
                rej = str((r.get("rejected") or [{}])[-1].get("content") or "")
                if not ("mb.linear" in rej or "axes=" in rej or "stride=" in rej or "mb.div" in rej):
                    continue
            seen_gids.add(gid)
            combined.append(r)

    if args.evict_from is not None:
        bad: set[str] = set()
        for em in args.evict_metrics:
            b = _evict_harmful_gids(args.evict_from, combined, metric=em)
            if b:
                _log(tag, f"Evicting harmful {em} group_ids from {args.evict_from.name}: {sorted(b)}")
                bad.update(b)
        if bad:
            combined = [r for r in combined if str(r.get("group_id")) not in bad]

    if len(combined) < 4:
        raise RuntimeError(f"Too few pairs ({len(combined)}) after filtering")

    pillars: dict[str, int] = {}
    for r in combined:
        pl = str(r.get("pillar") or "unk")
        pillars[pl] = pillars.get(pl, 0) + 1
    train_p = LOC_DATA / f"{args.run_name}.jsonl"
    train_p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in combined), encoding="utf-8")
    _log(tag, f"Built {len(combined)} unique DPO pairs {pillars} -> {train_p.name}")

    steps = args.steps if args.steps > 0 else max(1, (len(combined) + args.grad_accum - 1) // args.grad_accum)
    save_every = max(1, steps // 2)

    loc_run = LOC_WS / "runs" / args.run_name
    if loc_run.exists():
        shutil.rmtree(loc_run)
    loc_run.mkdir(parents=True, exist_ok=True)

    rem_ws = f"{M5_BASE}/ws"
    rem_data = f"{rem_ws}/data"
    rem_run = f"{rem_ws}/runs/{args.run_name}"
    subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ws}/runs {rem_data} {rem_ws}/gate"], check=True)
    subprocess.run(["rsync", "-az", str(train_p), str(V3_VAL), f"{M5_HOST}:{rem_data}/"], check=True, timeout=60)

    rem_cmd = (
        f"rm -rf {rem_run} && mkdir -p {rem_run}; "
        "export PYTHONPATH=$HOME/experiments/layerstream/src "
        "LAYERSTREAM_STQ_FUSED=1 LAYERSTREAM_NEON_CODEC=1 LAYERSTREAM_PREFETCH_CACHE=1 LAYERSTREAM_CPU_OPTIM=1; "
        f"{M5_PY} -m layerstream.cli train "
        f"--model {M5_MODEL} "
        f"--data {rem_data}/{train_p.name} "
        f"--val-data {rem_data}/{V3_VAL.name} "
        f"--output {rem_run} "
        "--backend mlx --objective dpo "
        "--boundary-layer 57 --pin-suffix-layers 15 "
        "--quant-mode mxfp4 --lora-rank 16 --lora-alpha 32 "
        f"--dpo-beta {args.dpo_beta} --dpo-norm span --span-shares 0.15,0.05,0.80 "
        f"--dpo-nll-weight {args.dpo_nll_weight} --dpo-ref-source stock "
        f"--steps {steps} --batch-size 1 --grad-accum {args.grad_accum} --lr {args.lr} "
        "--max-seq-len 8192 --ce-chunk-tokens 64 "
        f"--cache-dir {M5_CACHE} --cache-dtype fp8 "
        f"--save-every {save_every} --eval-every {args.eval_every} --eval-engine builtin"
    )
    _log(tag, f"Launching CLEAN-STOCK DPO (n={len(combined)}, steps={steps}, ga={args.grad_accum}, lr={args.lr}, beta={args.dpo_beta}, nll_w={args.dpo_nll_weight}, eval_every={args.eval_every}) on M5 Max...")
    subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, rem_cmd], check=True)
    subprocess.run(["rsync", "-az", "--exclude", "checkpoints", f"{M5_HOST}:{rem_run}/", f"{loc_run}/"], check=True, timeout=180)

    st = json.loads((loc_run / "status.json").read_text(encoding="utf-8"))
    if st.get("state") != "completed":
        raise RuntimeError(f"Training failed: state={st.get('state')!r}")

    final_margin = _log_trajectory(loc_run, tag)
    _log(tag, f"Train COMPLETE: best_val_nll={st.get('best_val_nll')} final_mean_dpo_margin={final_margin}")
    _run_native_attr(loc_run, "dpo_margin", tag)
    _run_native_attr(loc_run, "code_head_nll", tag)

    if args.alpha > 0.0:
        alpha = args.alpha
    elif final_margin is not None and final_margin > 1.2:
        alpha = 0.50
    else:
        alpha = 1.0
    label = f"alpha_{int(round(alpha * 100)):03d}"
    _log(tag, f"Exporting Clean-Stock WiSE-FT {label} (final_margin={final_margin})...")
    src_ad = loc_run / "exported_adapters/sushi_adapter"
    ad_eval = loc_run / label
    export_clean_stock_wiseft_qwen4_lora(src_ad, ad_eval, alpha)
    rem_ad = f"{rem_ws}/gate/{args.run_name}_{label}"
    subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ad}"], check=True)
    subprocess.run(["rsync", "-az", f"{ad_eval}/", f"{M5_HOST}:{rem_ad}/"], check=True, timeout=60)

    if not (args.run_gate or args.run_ane8_k4 or args.run_emb12_k1):
        return 0

    ane_d = loc_run / "holdout_ane_hybrid_8"
    emb_d = loc_run / "holdout_cpu_xray_embedded_12_k1"
    model_lbl = f"Mistral 5 Nano (95B-A7B) {args.run_name} {label}"

    api, mod = _boot_m5_mistral5(rem_ad, port=M5_PORT)
    try:
        if args.run_gate:
            gate_dir = loc_run / "live_gate_m5"
            gate_dir.mkdir(parents=True, exist_ok=True)
            gate_results: dict[str, Any] = {"stock": _try_reuse_stock_summary(STOCK_SUMMARY_PATH, tag)}
            gate_results[label] = _check_8task_4pillar_gate(
                api, mod, f"{args.run_name}_{label}", gate_dir / label,
                adapter_sig=_adapter_signature(ad_eval), max_tokens=8192, reasoning_budget_tokens=2048,
            )
            verdicts = _compute_gate_verdicts(gate_results)
            (loc_run / "gate_comparison.json").write_text(json.dumps({"arms": gate_results, "verdicts": verdicts}, indent=2) + "\n", encoding="utf-8")
            v = verdicts.get(label) or {}
            _log(tag, f"Gate {label}: passed={gate_results[label]['passed']}/8 per_pillar={gate_results[label]['per_pillar_passed']} verdict={v}")
            # Rule 6 Fail-Fast Cutoff: abort holdouts on regression!
            if v.get("regressions"):
                _log(tag, f"FAIL-FAST CUTOFF: regressions={v.get('regressions')} — skipping holdouts!")
                return 0

        if args.run_emb12_k1:
            emb_d.mkdir(parents=True, exist_ok=True)
            _log(tag, f"Generating Embedded CPU X-Ray 12 (k=1) for {label}...")
            subprocess.run(
                [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                 "--out-dir", str(emb_d), "--api-base", api, "--served-model", mod,
                 "--model-label", model_lbl, "--k", "1", "--max-workers", "1", "--generate-only"],
                check=True,
            )
        if args.run_ane8_k4:
            ane_d.mkdir(parents=True, exist_ok=True)
            _log(tag, f"Generating ANE Hybrid 8 (k=4) for {label}...")
            subprocess.run(
                [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                 "--out-dir", str(ane_d), "--api-base", api, "--served-model", mod,
                 "--model-label", model_lbl, "--k", "4", "--generate-only"],
                check=True,
            )
    finally:
        _stop_m5_mistral5(M5_PORT)

    if args.run_emb12_k1 and emb_d.is_dir():
        _log(tag, "Scoring Embedded CPU X-Ray 12 (k=1) locally...")
        env = {**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"}
        subprocess.run(
            [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
             "--out-dir", str(emb_d), "--model-label", model_lbl, "--k", "1", "--score-only"],
            env=env, check=True,
        )
    if args.run_ane8_k4 and ane_d.is_dir():
        _log(tag, "Scoring ANE Hybrid 8 (k=4) on M1 mini (192.168.70.62)...")
        subprocess.run(
            [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
             "--out-dir", str(ane_d), "--model-label", model_lbl, "--k", "4", "--score-only",
             "--ane-host", "192.168.70.62", "--ane-python", "/tmp/xray_ane_venv/bin/python"],
            check=True,
        )
    _log(tag, "ALL DONE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
