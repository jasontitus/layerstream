#!/usr/bin/env python3
"""On-Policy LayerStream vNext Span-Weighted RPO/DPO Driver for Qwen4-35B-A3B on 128 GB Mac Studio.

Reuses all exact hardware verifiers, strict failure-only pair construction, and matched
`max_tokens=8192 / rbt=2048` 8-Task 4-Pillar Gate from `run_mistral5_onpolicy_dpo.py`:
  1. Boot Qwen4-35B-A3B Sushi on Studio (port 50547) with the selected K=28 SFT rollout adapter.
  2. Mine failure-only on-policy rollouts across all 48 train + 12 canary prompts (per-row cached).
  3. Run warm-`.lscache` LayerStream vNext RPO/DPO on Studio (`--dpo-norm span`,
     `--span-shares 0.15,0.05,0.80`, `--dpo-nll-weight 0.12`, `--dpo-ref-source stock`,
     `--dpo-beta 0.05`) using fresh authenticated cache dir `qwen4_K28_fp8_vnext`.
  4. Gate Clean-Stock WiSE-FT `{0.30, 0.50, 0.75, 1.00}` reusing verified Stock `4/8`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path(
    "/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch"
)
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(DEFAULT_SCRATCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from layerstream.fast_tournament import EvalProtocolSpec, validate_matched_eval_protocol  # noqa: E402
from layerstream.zero_regression_gate import export_clean_stock_wiseft_qwen4_lora  # noqa: E402
from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi  # noqa: E402
from run_layerstream_4pillar_ablation_and_eval import (  # noqa: E402
    ABL_DIR,
    CANARY_12,
    COMBINED_48,
    STUDIO_HOST,
    _adapter_signature,
    _boot_studio_qwen4,
    _check_8task_4pillar_gate,
    _compute_gate_verdicts,
    _try_reuse_stock_summary,
)
from run_mistral5_onpolicy_dpo import _mine_split, _read_jsonl  # noqa: E402
from run_zero_regression_fleet_supervisor import QWEN4_ALL_14_LEAF_LORA_TARGETS  # noqa: E402

STUDIO_PORT = 50547
STUDIO_PID = "/tmp/sushi_studio_qwen4.pid"


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"[{ts}] [qwen4-dpo] {msg}", flush=True)


def main() -> int:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-remote-dir", default="/tmp/qwen4_ablation_v1/qwen4_k28_clean48_2ep")
    ap.add_argument("--sft-local-dir", default=str(ABL_DIR / "qwen4_k28_clean48_2ep"))
    ap.add_argument("--work-tag", default="qwen4_k28_onpolicy_rpo_v1")
    ap.add_argument("--rollout-alpha-tag", default="050")
    ap.add_argument("--dpo-beta", type=float, default=0.05)
    ap.add_argument("--dpo-norm", default="span", choices=("sum", "mean", "span"))
    ap.add_argument("--span-shares", default="0.15,0.05,0.80")
    ap.add_argument("--dpo-nll-weight", type=float, default=0.12)
    ap.add_argument("--dpo-ref-source", default="stock", choices=("stock", "warmstart"))
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--lr", type=float, default=5.0e-6)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--alphas", default="0.30,0.50,0.75,1.00")
    ap.add_argument("--rem-cache-dir", default="/private/tmp/qwen4_ablation_v1/caches/qwen4_K28_fp8_vnext")
    ap.add_argument(
        "--reuse-stock-summary",
        default=str(ABL_DIR / "qwen4_fast_k36/live_gate/stock/gate_summary.json"),
    )
    args = ap.parse_args()

    work = ABL_DIR / args.work_tag
    work.mkdir(parents=True, exist_ok=True)
    rem_base = f"/tmp/qwen4_ablation_v1/{args.work_tag}"
    rem_warmstart = f"{args.sft_remote_dir}/run_combined48/exported_adapters/sushi_adapter"
    rem_rollout = f"{args.sft_remote_dir}/wiseft_{args.rollout_alpha_tag}"
    alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]

    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", STUDIO_HOST, f"mkdir -p {rem_base}/data {args.rem_cache_dir}"],
        check=True, timeout=20,
    )

    # Stage 1: Mine Qwen4 on-policy failures across all 48 train + 12 canary prompts
    dpo_train_p = work / "onpolicy_dpo_train.jsonl"
    dpo_val_p = work / "onpolicy_dpo_val.jsonl"
    mining_report_p = work / "dpo_mining_report.json"
    if (
        dpo_train_p.is_file() and dpo_train_p.stat().st_size > 0
        and dpo_val_p.is_file() and dpo_val_p.stat().st_size > 0
        and mining_report_p.is_file() and mining_report_p.stat().st_size > 0
    ):
        train_pairs = _read_jsonl(dpo_train_p)
        val_pairs = _read_jsonl(dpo_val_p)
        _log(
            f"Stage 1 skipped (reusing existing mined files in {work}): "
            f"train_pairs={len(train_pairs)}, val_pairs={len(val_pairs)}"
        )
    else:
        train_rows = _read_jsonl(COMBINED_48)
        val_rows = _read_jsonl(CANARY_12)
        rollout_sig = f"qwen4_k28_wiseft_{args.rollout_alpha_tag}"
        mine_dir = work / "mined_rollouts"

        _log(f"Stage 1: Mining Qwen4 failures on Studio ({STUDIO_HOST}:{STUDIO_PORT}) using {rem_rollout}...")
        api_r, mod_r = _boot_studio_qwen4(rem_rollout, port=STUDIO_PORT)
        try:
            train_pairs, train_sum = _mine_split(api_r, mod_r, train_rows, "train", mine_dir, rollout_sig)
            val_pairs, val_sum = _mine_split(api_r, mod_r, val_rows, "val", mine_dir, rollout_sig)
        finally:
            stop_remote_sushi(STUDIO_HOST, STUDIO_PID, STUDIO_PORT)

        dpo_train_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_pairs), encoding="utf-8")
        dpo_val_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_pairs), encoding="utf-8")
        mining_report = {
            "rollout_adapter": rem_rollout,
            "rollout_adapter_sig": rollout_sig,
            "train": train_sum,
            "val": val_sum,
        }
        mining_report_p.write_text(json.dumps(mining_report, indent=2) + "\n", encoding="utf-8")
        _log(f"Stage 1 mining complete: train_pairs={len(train_pairs)}, val_pairs={len(val_pairs)}")
    if len(train_pairs) < 6 or len(val_pairs) < 2:
        raise RuntimeError(f"Insufficient failure-mined Qwen4 pairs: train={len(train_pairs)}, val={len(val_pairs)}")

    # Stage 2: Sync DPO JSONLs and run LayerStream vNext span-weighted RPO/DPO on Studio
    subprocess.run(
        ["rsync", "-az", str(dpo_train_p), str(dpo_val_p), f"{STUDIO_HOST}:{rem_base}/data/"],
        check=True, timeout=60,
    )
    loc_r = work / "run_rpo_k28"
    rem_r = f"{rem_base}/run_rpo_k28"
    if not ((loc_r / "status.json").is_file() and json.loads((loc_r / "status.json").read_text()).get("state") == "completed"):
        _log(
            f"Stage 2: Launching Studio LayerStream vNext RPO/DPO (K=28, pin=12, norm={args.dpo_norm}, "
            f"span_shares={args.span_shares}, nll_weight={args.dpo_nll_weight}, beta={args.dpo_beta}, "
            f"steps={args.steps}, lr={args.lr}, cache={args.rem_cache_dir})..."
        )
        rem_cmd = (
            f"rm -rf {rem_r}; "
            "export PYTHONPATH=/tmp/qwen4_round3_studio/pydeps:$HOME/experiments/layerstream/src "
            "LAYERSTREAM_STQ_FUSED=1 LAYERSTREAM_NEON_CODEC=1 LAYERSTREAM_PREFETCH_CACHE=1 "
            "LAYERSTREAM_CPU_OPTIM=1 LAYERSTREAM_FAST_ROUTING=1 LAYERSTREAM_FAST_GDP=1 "
            "LAYERSTREAM_FAST_MOE=1 LAYERSTREAM_FAST_CE=1; "
            "$HOME/experiments/inkling-adaptive-loop/.venv/bin/python -m layerstream.cli train "
            "--model $HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw "
            f"--data {rem_base}/data/onpolicy_dpo_train.jsonl "
            f"--val-data {rem_base}/data/onpolicy_dpo_val.jsonl "
            f"--output {rem_r} "
            "--backend mlx --objective dpo "
            "--boundary-layer 28 --pin-suffix-layers 12 --freeze-readout-layers 2 "
            "--lora-rank 16 --lora-alpha 32 "
            f"--lora-targets {QWEN4_ALL_14_LEAF_LORA_TARGETS} "
            f"--warmstart-from {rem_warmstart} "
            f"--dpo-beta {args.dpo_beta} --dpo-norm {args.dpo_norm} "
            f"--span-shares {args.span_shares} --dpo-nll-weight {args.dpo_nll_weight} "
            f"--dpo-ref-source {args.dpo_ref_source} "
            f"--steps {args.steps} --batch-size 1 --grad-accum 2 --lr {args.lr} "
            "--max-seq-len 8192 --ce-chunk-tokens 64 --quant-mode auto "
            f"--cache-dir {args.rem_cache_dir} --cache-dtype fp8 "
            f"--save-every 12 --eval-every {args.eval_every} --eval-engine builtin"
        )
        subprocess.run(["ssh", "-o", "BatchMode=yes", STUDIO_HOST, rem_cmd], check=True)
        loc_r.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["rsync", "-az", "--exclude", "checkpoints", f"{STUDIO_HOST}:{rem_r}/", f"{loc_r}/"],
            check=True, timeout=180,
        )

    st = json.loads((loc_r / "status.json").read_text(encoding="utf-8"))
    if st.get("state") != "completed":
        raise RuntimeError(f"Qwen4 RPO/DPO did not complete: state={st.get('state')!r}")
    dropped = int((st.get("dataset") or {}).get("dropped_overlong") or 0)
    if dropped != 0:
        raise RuntimeError(f"Qwen4 RPO/DPO dropped_overlong={dropped} (expected 0)")
    _log(f"Stage 2 complete! best_val_nll={st.get('best_val_nll')} best_step={st.get('best_step')} dropped_overlong=0")

    # Non-fatal attribution summaries
    for metric_name in ("dpo_margin", "code_head_nll"):
        try:
            cp = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", STUDIO_HOST,
                 f"PYTHONPATH=/tmp/qwen4_round3_studio/pydeps:$HOME/experiments/layerstream/src "
                 f"$HOME/experiments/inkling-adaptive-loop/.venv/bin/python -m layerstream.cli attribution {rem_r} --metric {metric_name}"],
                capture_output=True, text=True, timeout=60,
            )
            if cp.returncode == 0 and cp.stdout.strip():
                (work / f"attribution_{metric_name}.json").write_text(cp.stdout, encoding="utf-8")
        except Exception as exc:
            _log(f"Non-fatal attribution ({metric_name}) skipped: {exc}")

    # Stage 3: Matched max_tokens=8192 / rbt=2048 8-Task 4-Pillar Gate
    src_ad = loc_r / "exported_adapters/sushi_adapter"
    gate_dir = work / "live_gate"
    gate_results: dict[str, Any] = {}
    stock_spec = EvalProtocolSpec(
        arm_name="stock", backend="studio-sushi", model_id="qwen4",
        max_tokens=8192, reasoning_effort=None, reasoning_budget_tokens=2048,
    )
    reused_stock = _try_reuse_stock_summary(args.reuse_stock_summary, "qwen4-dpo")
    if reused_stock is not None:
        gate_results["stock"] = reused_stock
    else:
        api_s, mod_s = _boot_studio_qwen4(None, port=STUDIO_PORT)
        try:
            gate_results["stock"] = _check_8task_4pillar_gate(
                api_s, mod_s, "qwen4_stock", gate_dir / "stock",
                adapter_sig="stock", max_tokens=8192, reasoning_budget_tokens=2048,
            )
        finally:
            stop_remote_sushi(STUDIO_HOST, STUDIO_PID, STUDIO_PORT)

    cand_specs = []
    for alpha in alphas:
        atag = f"{int(round(alpha * 100)):03d}"
        ad_out = work / f"wiseft_{atag}"
        export_clean_stock_wiseft_qwen4_lora(src_ad, ad_out, alpha)
        subprocess.run(["ssh", "-o", "BatchMode=yes", STUDIO_HOST, f"mkdir -p {rem_base}/wiseft_{atag}"], check=True)
        subprocess.run(["rsync", "-az", f"{ad_out}/", f"{STUDIO_HOST}:{rem_base}/wiseft_{atag}/"], check=True, timeout=60)
        cand_specs.append(EvalProtocolSpec(
            arm_name=f"a{atag}", backend="studio-sushi", model_id="qwen4",
            max_tokens=8192, reasoning_effort=None, reasoning_budget_tokens=2048,
        ))
    validate_matched_eval_protocol(stock_spec, cand_specs, forbid_reasoning_budget_prosthetic=False)

    for alpha in alphas:
        atag = f"{int(round(alpha * 100)):03d}"
        ad_out = work / f"wiseft_{atag}"
        api_c, mod_c = _boot_studio_qwen4(f"{rem_base}/wiseft_{atag}", port=STUDIO_PORT)
        try:
            gate_results[f"alpha_{atag}"] = _check_8task_4pillar_gate(
                api_c, mod_c, f"qwen4_rpo_a{atag}", gate_dir / f"alpha_{atag}",
                adapter_sig=_adapter_signature(ad_out), max_tokens=8192, reasoning_budget_tokens=2048,
            )
        finally:
            stop_remote_sushi(STUDIO_HOST, STUDIO_PID, STUDIO_PORT)
        (work / "gate_comparison.json").write_text(json.dumps(gate_results, indent=2) + "\n", encoding="utf-8")

    verdicts = _compute_gate_verdicts(gate_results)
    out_obj = {"arms": gate_results, "verdicts": verdicts, "mining_summary": mining_report}
    (work / "gate_comparison.json").write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    _log(f"Stage 3 Qwen4 vNext RPO/DPO Gate COMPLETE! Verdicts: {verdicts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
