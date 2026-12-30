#!/usr/bin/env python3
"""Stage-2 Combined 4-Pillar Warmstart DPO Polish (`Mistral 5 Nano (95B-A7B)` on `128 GB Apple M5 Max`).

Warmstarts directly from `mistral5_unified_4p_v2_k48_s1/checkpoints/step-000087` with
`--dpo-ref-source warmstart` on top of the exact same `K=48, pin=24, freeze_readout=2, rank=32`
cache (`/tmp/mistral5_vnext/caches/m5_K48_fp8`).

Dataset:
  1. `canonical_verified_traces_v2/canonical_metal4_dpo_pairs_v2.jsonl` (30 Xcode-27.3-verified
     Metal 4.0 MPP / Metal 4.1 NAX / Metal 3 pairs; 2 val16 hits moved to `val10_dpo_4pillar.jsonl`,
     1 `V3_VAL` hit excluded -> 27 train pairs).
  2. `mistral5_cs_onpolicy_4p51_dpo_r2.jsonl` (47 clean attribution-evicted ANE/ObjC/CPU/Metal pairs;
     `compute_units=ct.ComputeUnit.CPU_AND_NE` normalized on ANE MIL `chosen` completions).
  3. `val10_dpo_4pillar.jsonl`: 8 pairs from `V3_VAL` + 2 real-kbench Metal 4/NAX pairs
     (`attn_out_low_q8_0`, `attn_out_low_q4k`).

Fail-closed gates:
  - 8-suite decontamination firewall (148 sealed IDs, 135 prefixes) + `val10_dpo_4pillar.jsonl` exclusion.
  - Zero corrupt stringified prompts (`"[{'role':"` or `'[{"role":'`).
  - `SimpleTokenizerAdapter.load` + `prepare_dataset(..., objective="dpo")` + `ordered_pairs(...)`
    on both `train` and `val10`.
  - Post-train native `layerstream attribution` on `dpo_margin`, `code_head_nll`, and `nll`.
  - Exported `sushi_adapter/adapter.safetensors` verified to have 0 keys in frozen blocks 70/71.
  - Matched-budget (`reasoning_budget_tokens=2048`) Phase 1 (`Hardest-5 k=4+1T`) fail-fast screen
    followed by Phase 2 (`ANE8 k=4`, `val_m4_20 k=1+1T rb=2048`, `Emb12 k=1`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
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

from layerstream.data import SimpleTokenizerAdapter, prepare_dataset  # noqa: E402
from layerstream.loss import _targets, normalized_span_shares, ordered_pairs  # noqa: E402
from layerstream.zero_regression_gate import export_clean_stock_wiseft_qwen4_lora  # noqa: E402
from run_ane_mastery_training_both_adapters import load_kbench_jsonl  # noqa: E402
from run_mistral5_cap_stage1_sft_m5 import (  # noqa: E402
    K48_CACHE,
    LOC_DATA,
    LOC_WS,
    M5_BASE,
    M5_HOST,
    M5_MODEL,
    M5_PY,
    _log,
    _read_jsonl,
)
from run_mistral5_onpolicy_4pillar_dpo_m5 import _log_trajectory, _run_native_attr  # noqa: E402
from run_mistral5_real_kbench_m4_m5 import _clean_messages, _load_8suite_firewall  # noqa: E402
from run_mistral5_surgical_layerstream import V3_VAL  # noqa: E402
from run_mistral5_unified_4p_v2_m5 import (  # noqa: E402
    _normalize_ane_mil_compute_units,
    _screen_phase1_hardest5,
    _screen_phase2_full,
)
from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS  # noqa: E402

TAG = "unified_4p_v2_dpo_s2"
CANON_M4_DPO_PATH = DEFAULT_SCRATCH / "canonical_verified_traces_v2/canonical_metal4_dpo_pairs_v2.jsonl"
ONPOLICY_R2_DPO_PATH = LOC_DATA / "mistral5_cs_onpolicy_4p51_dpo_r2.jsonl"
LOCAL_MODEL = Path.home() / ".sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi"
DEFAULT_DONOR = f"{M5_BASE}/ws/runs/mistral5_unified_4p_v2_k48_s1/checkpoints/step-000087"
VAL10_DPO_PATH = LOC_DATA / "val10_dpo_4pillar.jsonl"

METAL4_VAL_HOLDOUT_IDS = {"attn_out_low_q8_0", "attn_out_low_q4k"}
METAL4_V3_DUP_IDS = {"dilconv_causal_gemm_f32"}


def _prompt_prefix(msgs: list[dict[str, Any]]) -> str:
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "user":
            return str(m.get("content") or "").strip()[:200]
    return ""


def _prompt_sha256(msgs: list[dict[str, Any]]) -> str:
    non_asst = [
        {"role": str(m.get("role") or ""), "content": str(m.get("content") or "")}
        for m in msgs
        if isinstance(m, dict) and m.get("role") != "assistant"
    ]
    blob = json.dumps(non_asst, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _check_no_corrupt_prompts(msgs: list[dict[str, Any]], label: str) -> None:
    for m in msgs:
        c = str(m.get("content") or "")
        if "[{'role':" in c or '[{"role":' in c:
            raise RuntimeError(f"Corrupt stringified prompt detected in {label}")


def _convert_canonical_m4_row(r: dict[str, Any]) -> dict[str, Any]:
    prompt_msgs = _clean_messages([dict(m) for m in (r.get("prompt_messages") or [])])
    if len(prompt_msgs) < 1:
        raise RuntimeError(f"Empty prompt_messages in canonical Metal4 row {r.get('task_id') or r.get('id')}")
    chosen_txt = str(r.get("chosen") or "").strip()
    rejected_txt = str(r.get("rejected") or "").strip()
    if not chosen_txt or not rejected_txt:
        raise RuntimeError(f"Empty chosen/rejected in canonical Metal4 row {r.get('task_id') or r.get('id')}")
    chosen_msgs = prompt_msgs + [{"role": "assistant", "content": chosen_txt}]
    rejected_msgs = prompt_msgs + [{"role": "assistant", "content": rejected_txt}]
    _check_no_corrupt_prompts(chosen_msgs, f"canon_m4:{r.get('task_id')}:chosen")
    _check_no_corrupt_prompts(rejected_msgs, f"canon_m4:{r.get('task_id')}:rejected")
    return {
        "group_id": str(r.get("task_id") or r.get("id")),
        "pillar": str(r.get("domain") or "metal4_mpp_msl"),
        "rejected_error": str(r.get("rejected_status") or "compile_error"),
        "chosen": chosen_msgs,
        "rejected": rejected_msgs,
    }


def _build_dpo_datasets(train_out: Path, val_out: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sealed_ids, sealed_pfxs = _load_8suite_firewall()
    rejected_counts: dict[str, int] = {}

    # 1. Build val10_dpo_4pillar.jsonl = V3_VAL (8 pairs) + 2 canonical Metal4 val16 pairs
    val_rows: list[dict[str, Any]] = []
    val_gids: set[str] = set()
    val_pfxs: set[str] = set()

    for r in _read_jsonl(V3_VAL):
        chosen = _clean_messages(r["chosen"])
        rejected = _clean_messages(r["rejected"])
        _check_no_corrupt_prompts(chosen, f"v3_val:{r.get('group_id')}:chosen")
        _check_no_corrupt_prompts(rejected, f"v3_val:{r.get('group_id')}:rejected")
        gid = str(r.get("group_id") or "")
        item = {
            "group_id": gid,
            "pillar": str(r.get("pillar") or "unk"),
            "rejected_error": str(r.get("rejected_error") or "val"),
            "chosen": chosen,
            "rejected": rejected,
        }
        val_rows.append(item)
        if gid:
            val_gids.add(gid)
        pfx = _prompt_prefix(chosen)
        if pfx:
            val_pfxs.add(pfx)

    canon_m4_raw = _read_jsonl(CANON_M4_DPO_PATH)
    m4_train_candidates: list[dict[str, Any]] = []
    for r in canon_m4_raw:
        item = _convert_canonical_m4_row(r)
        gid = item["group_id"]
        if gid in METAL4_VAL_HOLDOUT_IDS:
            if gid not in val_gids:
                val_rows.append(item)
                val_gids.add(gid)
                pfx = _prompt_prefix(item["chosen"])
                if pfx:
                    val_pfxs.add(pfx)
            continue
        if gid in METAL4_V3_DUP_IDS:
            rejected_counts["canon_m4_v3_dup"] = rejected_counts.get("canon_m4_v3_dup", 0) + 1
            continue
        m4_train_candidates.append(item)

    # Check val10 has 0 sealed leaks
    for vr in val_rows:
        if vr["group_id"] in sealed_ids or _prompt_prefix(vr["chosen"]) in sealed_pfxs:
            raise RuntimeError(f"Sealed holdout leak inside val10_dpo_4pillar: {vr['group_id']}")

    # 2. Build train set from 27 canonical Metal4 pairs + 47 clean on-policy ANE/ObjC/CPU/Metal pairs
    train_rows: list[dict[str, Any]] = []
    seen_gids: set[str] = set()
    seen_hashes: set[str] = set()
    cu_injected_total = 0

    def _try_add(item: dict[str, Any], *, normalize_mil: bool = False) -> None:
        nonlocal cu_injected_total
        gid = str(item.get("group_id") or "")
        chosen = _clean_messages(item["chosen"])
        rejected = _clean_messages(item["rejected"])
        _check_no_corrupt_prompts(chosen, f"train:{gid}:chosen")
        _check_no_corrupt_prompts(rejected, f"train:{gid}:rejected")

        if normalize_mil:
            asst, n_inj = _normalize_ane_mil_compute_units(chosen[-1]["content"])
            cu_injected_total += n_inj
            chosen[-1]["content"] = asst

        if not chosen[-1]["content"].strip() or not rejected[-1]["content"].strip():
            rejected_counts["empty_asst"] = rejected_counts.get("empty_asst", 0) + 1
            return
        if gid in sealed_ids or _prompt_prefix(chosen) in sealed_pfxs:
            rejected_counts["sealed_leak"] = rejected_counts.get("sealed_leak", 0) + 1
            return
        if gid in val_gids or _prompt_prefix(chosen) in val_pfxs:
            rejected_counts["val10_overlap"] = rejected_counts.get("val10_overlap", 0) + 1
            return
        if gid in seen_gids:
            rejected_counts["dup_gid"] = rejected_counts.get("dup_gid", 0) + 1
            return
        ph = _prompt_sha256(chosen)
        if ph in seen_hashes:
            rejected_counts["dup_prompt_sha"] = rejected_counts.get("dup_prompt_sha", 0) + 1
            return
        seen_gids.add(gid)
        seen_hashes.add(ph)
        train_rows.append(
            {
                "group_id": gid,
                "pillar": str(item.get("pillar") or "unk"),
                "rejected_error": str(item.get("rejected_error") or "unknown"),
                "chosen": chosen,
                "rejected": rejected,
            }
        )

    for item in m4_train_candidates:
        _try_add(item, normalize_mil=False)

    for r in _read_jsonl(ONPOLICY_R2_DPO_PATH):
        pil = str(r.get("pillar") or "")
        is_mil = pil in {"ane_mil_l2c", "ane_mil_orth", "ds6_ane_gold", "coreml_mil_ane"}
        _try_add(r, normalize_mil=is_mil)

    train_out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in train_rows), encoding="utf-8")
    val_out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in val_rows), encoding="utf-8")

    train_pillars: dict[str, int] = {}
    for r in train_rows:
        train_pillars[r["pillar"]] = train_pillars.get(r["pillar"], 0) + 1
    val_pillars: dict[str, int] = {}
    for r in val_rows:
        val_pillars[r["pillar"]] = val_pillars.get(r["pillar"], 0) + 1

    _log(TAG, f"Built train DPO: {len(train_rows)} pairs -> {train_out.name} (cu_injected={cu_injected_total}, rejected={rejected_counts})")
    _log(TAG, f"  train pillars: {train_pillars}")
    _log(TAG, f"Built val10 DPO: {len(val_rows)} pairs -> {val_out.name}")
    _log(TAG, f"  val10 pillars: {val_pillars}")
    return train_rows, val_rows


def _run_dpo_pretrain_gates(train_p: Path, val_p: Path) -> None:
    _log(TAG, "PRE-TRAIN GATE: Verifying SimpleTokenizerAdapter + prepare_dataset(objective='dpo') + ordered_pairs + span_weights('0.0,0.0,1.0')...")
    tok = SimpleTokenizerAdapter.load(LOCAL_MODEL)
    shares = normalized_span_shares("0.0,0.0,1.0")
    for label, fp in [("train", train_p), ("val10", val_p)]:
        bundle = prepare_dataset(
            fp,
            tok,
            objective="dpo",
            max_seq_len=8192,
            split_validation=False,
        )
        pairs = ordered_pairs(bundle.train)
        for i, (c, r) in enumerate(pairs):
            for side, ex in (("chosen", c), ("rejected", r)):
                t = _targets(ex.labels, ex.span_mask, ex.think_end_ids)
                w = t.span_weights(shares)
                if w is not None and not (math.isfinite(float(w.sum())) and float(w.sum()) > 0.0):
                    raise RuntimeError(f"Invalid span_weights in {label} pair {i} ({c.group_id}, {side})")
        _log(
            TAG,
            f"  {label}: rows={len(bundle.train)} pairs={len(pairs)} "
            f"dropped_overlong={bundle.dropped_overlong} 0 invalid pairs/span_weights!",
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="mistral5_unified_4p_v2_dpo_s2_k48")
    ap.add_argument("--donor", default=DEFAULT_DONOR)
    ap.add_argument("--boundary-layer", type=int, default=48)
    ap.add_argument("--pin-suffix-layers", type=int, default=24)
    ap.add_argument("--freeze-readout-layers", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--dpo-beta", type=float, default=1.2)
    ap.add_argument("--dpo-nll-weight", type=float, default=0.25)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=8e-6)
    ap.add_argument("--steps", type=int, default=0, help="0 = auto ceil(n_pairs / grad_accum)")
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--skip-screen", action="store_true")
    args = ap.parse_args()

    train_p = LOC_DATA / f"{args.run_name}.jsonl"
    val_p = VAL10_DPO_PATH
    train_rows, val_rows = _build_dpo_datasets(train_p, val_p)
    _run_dpo_pretrain_gates(train_p, val_p)
    if args.build_only:
        _log(TAG, "BUILD-ONLY & DPO PRE-TRAIN GATES 100% PASSED!")
        return 0

    if len(train_rows) < 20 or len(val_rows) < 8:
        raise RuntimeError(f"Unexpected dataset size: train={len(train_rows)} val={len(val_rows)}")

    steps = args.steps if args.steps > 0 else math.ceil(len(train_rows) / max(1, args.grad_accum))
    save_every = max(1, steps // 2)

    loc_run = LOC_WS / "runs" / args.run_name
    if loc_run.exists():
        shutil.rmtree(loc_run)
    loc_run.mkdir(parents=True, exist_ok=True)

    rem_ws = f"{M5_BASE}/ws"
    rem_data = f"{rem_ws}/data"
    rem_run = f"{rem_ws}/runs/{args.run_name}"
    subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ws}/runs {rem_data} {rem_ws}/gate {K48_CACHE}"], check=True)
    subprocess.run(["rsync", "-az", str(train_p), str(val_p), f"{M5_HOST}:{rem_data}/"], check=True, timeout=60)

    rem_cmd = (
        f"rm -rf {rem_run} && mkdir -p {rem_run}; "
        "export PYTHONPATH=$HOME/experiments/layerstream/src "
        "LAYERSTREAM_STQ_FUSED=1 LAYERSTREAM_NEON_CODEC=1 LAYERSTREAM_PREFETCH_CACHE=1 LAYERSTREAM_CPU_OPTIM=1; "
        f"{M5_PY} -m layerstream.cli train "
        f"--model {M5_MODEL} "
        f"--data {rem_data}/{train_p.name} "
        f"--val-data {rem_data}/{val_p.name} "
        f"--output {rem_run} "
        "--backend mlx --objective dpo "
        f"--warmstart-from {args.donor} "
        "--dpo-ref-source warmstart "
        f"--boundary-layer {args.boundary_layer} --pin-suffix-layers {args.pin_suffix_layers} "
        f"--freeze-readout-layers {args.freeze_readout_layers} "
        f"--quant-mode mxfp4 --lora-rank {args.lora_rank} --lora-alpha {args.lora_alpha} "
        f"--dpo-beta {args.dpo_beta} --dpo-norm span --span-shares 0.0,0.0,1.0 "
        f"--dpo-nll-weight {args.dpo_nll_weight} "
        f"--steps {steps} --batch-size 1 --grad-accum {args.grad_accum} --lr {args.lr} "
        "--max-seq-len 8192 --ce-chunk-tokens 64 "
        f"--cache-dir {K48_CACHE} --cache-dtype fp8 "
        f"--save-every {save_every} --eval-every {args.eval_every} --eval-engine builtin"
    )
    _log(
        TAG,
        f"Launching WARMSTART STAGE-2 4-PILLAR DPO (pairs={len(train_rows)}, val={len(val_rows)}, "
        f"K={args.boundary_layer}, pin={args.pin_suffix_layers}, freeze_readout={args.freeze_readout_layers}, "
        f"rank={args.lora_rank}, beta={args.dpo_beta}, nll_w={args.dpo_nll_weight}, "
        f"steps={steps}, ga={args.grad_accum}, lr={args.lr}, eval_every={args.eval_every}) on M5 Max...",
    )
    _log(TAG, f"  donor={args.donor}")
    subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, rem_cmd], check=True)
    subprocess.run(["rsync", "-az", "--exclude", "checkpoints", f"{M5_HOST}:{rem_run}/", f"{loc_run}/"], check=True, timeout=180)

    st = json.loads((loc_run / "status.json").read_text(encoding="utf-8"))
    if st.get("state") != "completed":
        raise RuntimeError(f"Training failed: state={st.get('state')!r}")

    final_margin = _log_trajectory(loc_run, TAG)
    _log(TAG, f"Train COMPLETE: best_val_nll={st.get('best_val_nll')} final_mean_dpo_margin={final_margin}")
    _run_native_attr(loc_run, "dpo_margin", TAG)
    _run_native_attr(loc_run, "code_head_nll", TAG)
    _run_native_attr(loc_run, "nll", TAG)

    src_ad = loc_run / "exported_adapters/sushi_adapter"
    from safetensors import safe_open
    with safe_open(str(src_ad / "adapter.safetensors"), framework="numpy") as f:
        bad_keys = [k for k in f.keys() if k.startswith("blocks.70.") or k.startswith("blocks.71.")]
    assert not bad_keys, f"Frozen readout blocks leaked into adapter: {bad_keys}"
    _log(TAG, "Verified exported sushi_adapter has 0 keys in frozen readout blocks 70/71.")

    for a_v in (0.50, 0.75, 1.0):
        lbl = f"alpha_{int(round(a_v * 100)):03d}"
        export_clean_stock_wiseft_qwen4_lora(src_ad, loc_run / lbl, a_v)

    if args.skip_screen:
        return 0

    for lbl in ("alpha_075", "alpha_100"):
        rem_ad = f"{rem_ws}/gate/{args.run_name}_{lbl}"
        subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ad}"], check=True)
        subprocess.run(["rsync", "-az", f"{loc_run / lbl}/", f"{M5_HOST}:{rem_ad}/"], check=True, timeout=60)

    valm4_items = load_kbench_jsonl(DEFAULT_SCRATCH / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_tids = [str(it["task_id"]) for it in probe_items]

    chosen_arm = None
    for arm in ("alpha_075", "alpha_100"):
        rem_ad = f"{rem_ws}/gate/{args.run_name}_{arm}"
        p5 = _screen_phase1_hardest5(
            run_dir=loc_run, run_name=args.run_name, rem_ad=rem_ad, arm=arm,
            probe_items=probe_items, probe_tids=probe_tids,
        )
        if p5 >= 2:
            chosen_arm = arm
            break

    if chosen_arm is None:
        _log(TAG, "[FAIL-FAST] Neither alpha_075 nor alpha_100 reached >=2/5 on Hardest-5 (rb=2048); stopping before Phase 2.")
        return 0

    _screen_phase2_full(
        run_dir=loc_run, run_name=args.run_name,
        rem_ad=f"{rem_ws}/gate/{args.run_name}_{chosen_arm}",
        arm=chosen_arm, valm4_items=valm4_items, valm4_tids=valm4_tids,
    )
    _log(TAG, f"STAGE-2 COMBINED 4-PILLAR DPO COMPLETE (winner={chosen_arm})!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
