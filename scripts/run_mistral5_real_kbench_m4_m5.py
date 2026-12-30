#!/usr/bin/env python3
"""1-Pillar Real-`kbench` Metal 4 + NAX LayerStream SFT + Attribution + Fail-Fast Screen (`Mistral 5 Nano (95B-A7B)`).

Why this run exists:
  - Prior `mega_k48_codeonly_s1` had `0` real `kbench` Metal 4/NAX rows (only synthetic templates) and
    omitted `--freeze-readout-layers 2`.
  - Uses real, hardware-verified `kbench` Metal 4/NAX/Metal 3 rows already on disk with 100%
    `reasoning_content` + ` ```metal ` + ` ```json `:
      1. `stage_next_prep/prepared_datasets/ds1214_stage_next_train.jsonl` (all M4/NAX + up to 45 strided M3)
      2. `ds1214_stage6_purified_prep/ds1214_stage6_purified_train.jsonl` (all M4/NAX)
    (Drops corrupt `metal4_41_verified_sft.jsonl` where `msgs[1]['content']` concatenated stringified dicts.)
  - Strict 8-suite decontamination firewall (7 suites + `val_m3_36.jsonl`) + `VAL10` exclusion.
  - Builds `val16_kbench_4pillar.jsonl` (`VAL10` + 6 unsealed real-`kbench` M4/NAX canaries removed from train).
  - Trains with `--freeze-readout-layers 2 --span-shares 0.0,0.0,1.0 --kl-weight 0.2 --kl-topk 64`
    reusing the warm `K=48` FP8 cache on `128 GB Apple M5 Max`.
  - Fail-fast screens `alpha_075` (and `alpha_050` if `alpha_075 < 2/5`) on `Hardest-5 (k=4 + 1T)`,
    promoting to `val_m4_20 (k=1 + 1T)` only when `>= 2/5` verified fast.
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

from eval_stage_next_vs_baseline import (  # noqa: E402
    generate_kbench_suite_with_repair,
    score_val_m4_20_uncontended_on_m5_max,
)
from layerstream.zero_regression_gate import export_clean_stock_wiseft_qwen4_lora  # noqa: E402
from run_ane_mastery_training_both_adapters import (  # noqa: E402
    ensure_m5_sushi_yielded_for_scoring,
    load_kbench_jsonl,
)
from run_mistral5_cap_stage1_sft_m5 import (  # noqa: E402
    K48_CACHE,
    LOC_DATA,
    LOC_WS,
    M5_BASE,
    M5_HOST,
    M5_MODEL,
    M5_PORT,
    M5_PY,
    VAL10_PATH,
    _boot_m5_mistral5,
    _is_poisoned,
    _load_sealed_firewall,
    _log,
    _log_val_curve,
    _read_jsonl,
    _run_native_attr,
    _stop_m5_mistral5,
)
from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS  # noqa: E402

TAG = "real_kbench_m4"
VAL16_PATH = LOC_DATA / "val16_kbench_4pillar.jsonl"

SRC_STAGE_NEXT = DEFAULT_SCRATCH / "stage_next_prep/prepared_datasets/ds1214_stage_next_train.jsonl"
SRC_STAGE6 = DEFAULT_SCRATCH / "ds1214_stage6_purified_prep/ds1214_stage6_purified_train.jsonl"
VAL_M3_36 = DEFAULT_SCRATCH / "stage2_metal/val_m3_36.jsonl"


def _load_8suite_firewall() -> tuple[set[str], set[str]]:
    ids, pfxs = _load_sealed_firewall()
    if not VAL_M3_36.is_file():
        raise FileNotFoundError(f"Missing {VAL_M3_36}")
    added_ids = 0
    added_pfxs = 0
    for r in _read_jsonl(VAL_M3_36):
        tid = r.get("task_id")
        if tid and str(tid) not in ids:
            ids.add(str(tid))
            added_ids += 1
        pms = r.get("prompt_messages") or []
        if len(pms) >= 2 and isinstance(pms[1], dict):
            txt = str(pms[1].get("content") or "").strip()[:200]
            if txt and txt not in pfxs:
                pfxs.add(txt)
                added_pfxs += 1
    _log(TAG, f"8-suite firewall (+val_m3_36): {len(ids)} sealed IDs (+{added_ids}), {len(pfxs)} prefixes (+{added_pfxs})")
    return ids, pfxs


def _evenly_strided(items: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    if k == 1:
        return [items[len(items) // 2]]
    out: list[dict[str, Any]] = []
    used: set[int] = set()
    for i in range(k):
        idx = int(round(i * (len(items) - 1) / (k - 1)))
        while idx in used and idx + 1 < len(items):
            idx += 1
        if idx not in used:
            used.add(idx)
            out.append(items[idx])
    return out


def _clean_messages(raw_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for m in raw_msgs:
        role = str(m.get("role") or "")
        msg: dict[str, Any] = {"role": role, "content": str(m.get("content") or "")}
        if role == "assistant":
            rc = m.get("reasoning_content")
            if rc:
                msg["reasoning_content"] = str(rc)
        cleaned.append(msg)
    return cleaned


def _prompt_transcript_sha256(msgs: list[dict[str, Any]]) -> str:
    """Hash full non-assistant prompt transcript plus first 200 chars of any intermediate assistant turn."""
    h = hashlib.sha256()
    for m in msgs[:-1]:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "").strip()
        if role == "assistant":
            h.update(f"\n<{role}>:{content[:200]}\n".encode("utf-8"))
        else:
            h.update(f"\n<{role}>:{content}\n".encode("utf-8"))
    return h.hexdigest()


def _is_single_turn(msgs: list[dict[str, Any]]) -> bool:
    return sum(1 for m in msgs if m.get("role") == "user") == 1


def _build_real_kbench_corpus(
    train_out: Path,
    val16_out: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sealed_ids, sealed_pfxs = _load_8suite_firewall()
    val10_rows = _read_jsonl(VAL10_PATH)
    val10_gids: set[str] = set()
    val10_pfxs: set[str] = set()
    for r in val10_rows:
        gid = str(r.get("group_id") or r.get("task_id") or r.get("id") or "")
        if gid:
            val10_gids.add(gid)
        msgs = r.get("messages") or []
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "user":
                pfx = str(m.get("content") or "").strip()[:200]
                if pfx:
                    val10_pfxs.add(pfx)

    seen_hashes: set[str] = set()
    rejected: dict[str, int] = {}
    pool: list[dict[str, Any]] = []

    def _passes_common(raw: dict[str, Any]) -> tuple[bool, str | None, str]:
        msgs = raw.get("messages") or []
        if len(msgs) < 2:
            return False, "short_msgs", ""
        for m in msgs:
            if "[{'role':" in str(m.get("content") or ""):
                return False, "corrupt_prompt", ""
        asst = str(msgs[-1].get("content") or "")
        if not asst.strip():
            return False, "empty_asst", ""
        if "```metal" not in asst or "```json" not in asst:
            return False, "missing_fence", ""
        reason = _is_poisoned(asst)
        if reason is not None:
            return False, f"poison:{reason}", ""
        gid = str(raw.get("task_id") or raw.get("group_id") or raw.get("id") or "")
        if gid and gid in sealed_ids:
            return False, "sealed_leak", ""
        if gid and gid in val10_gids:
            return False, "val10_overlap", ""
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "user":
                pfx = str(m.get("content") or "").strip()[:200]
                if pfx and pfx in sealed_pfxs:
                    return False, "sealed_leak", ""
                if pfx and pfx in val10_pfxs:
                    return False, "val10_overlap", ""
        thash = _prompt_transcript_sha256(msgs)
        if thash in seen_hashes:
            return False, "dup", ""
        return True, None, thash

    def _consider(src_tag: str, raw: dict[str, Any], allowed_pillars: set[str] | None) -> bool:
        pil = str(raw.get("pillar") or raw.get("domain") or "unk")
        if allowed_pillars is not None and pil not in allowed_pillars:
            return False
        ok, why, thash = _passes_common(raw)
        if not ok:
            if why:
                rejected[why] = rejected.get(why, 0) + 1
            return False
        seen_hashes.add(thash)
        msgs = raw.get("messages") or []
        gid = str(raw.get("task_id") or raw.get("group_id") or raw.get("id") or "")
        pool.append({
            "group_id": gid or f"{src_tag}_{len(pool)}",
            "source": src_tag,
            "pillar": pil,
            "messages": _clean_messages(msgs),
        })
        return True

    # 1. Priority 1: ds1214_stage_next_train.jsonl (all M4/NAX + up to 45 evenly strided M3)
    sn_m3_candidates: list[dict[str, Any]] = []
    for r in _read_jsonl(SRC_STAGE_NEXT):
        pil = str(r.get("pillar") or r.get("domain") or "unk")
        if pil in ("metal4_mpp_msl", "metal4_1_nax_msl"):
            _consider("stage_next", r, allowed_pillars={"metal4_mpp_msl", "metal4_1_nax_msl"})
        elif pil == "metal3_msl":
            sn_m3_candidates.append(r)
    sn_m3_candidates.sort(key=lambda r: (str(r.get("task_id") or r.get("group_id") or r.get("id") or ""), _prompt_transcript_sha256(r.get("messages") or [])))
    sn_m3_valid = [r for r in sn_m3_candidates if _passes_common(r)[0]]
    # Dedup valid M3 candidates before striding
    sn_m3_uniq = []
    tmp_hashes: set[str] = set()
    for r in sn_m3_valid:
        th = _prompt_transcript_sha256(r.get("messages") or [])
        if th not in tmp_hashes:
            tmp_hashes.add(th)
            sn_m3_uniq.append(r)
    for r in _evenly_strided(sn_m3_uniq, 45):
        _consider("stage_next_m3", r, allowed_pillars={"metal3_msl"})

    # 2. Priority 2: ds1214_stage6_purified_train.jsonl (all M4/NAX)
    for r in _read_jsonl(SRC_STAGE6):
        _consider("stage6", r, allowed_pillars={"metal4_mpp_msl", "metal4_1_nax_msl"})

    # Deterministically carve out 6 unsealed single-turn real-kbench canaries (3 mpp + 3 nax) for val16
    # picking unique group_ids and removing ALL rows (Turn-1 + Turn-2 repair) sharing any canary gid.
    def _pick_single_turn_by_gid(pillar: str, k: int) -> list[dict[str, Any]]:
        seen: set[str] = set()
        cands: list[dict[str, Any]] = []
        for r in sorted(pool, key=lambda x: x["group_id"]):
            if r["pillar"] == pillar and _is_single_turn(r["messages"]) and r["group_id"] not in seen:
                seen.add(r["group_id"])
                cands.append(r)
        return _evenly_strided(cands, k)

    canary_rows = _pick_single_turn_by_gid("metal4_mpp_msl", 3) + _pick_single_turn_by_gid("metal4_1_nax_msl", 3)
    canary_gids = {r["group_id"] for r in canary_rows}
    canary_pfxs = {
        str(m.get("content") or "").strip()[:200]
        for r in canary_rows for m in r["messages"]
        if isinstance(m, dict) and m.get("role") == "user"
    }
    train_rows = [
        r for r in pool
        if r["group_id"] not in canary_gids
        and not any(
            str(m.get("content") or "").strip()[:200] in canary_pfxs
            for m in r["messages"]
            if isinstance(m, dict) and m.get("role") == "user"
        )
    ]
    dropped_mt_canary = len(pool) - len(train_rows) - len(canary_rows)
    if dropped_mt_canary:
        rejected["canary_gid_or_pfx_siblings"] = dropped_mt_canary

    val16_rows = list(val10_rows) + canary_rows

    # Strict 0-overlap assertions
    tr_gids = {r["group_id"] for r in train_rows}
    tr_pfxs = {
        str(m.get("content") or "").strip()[:200]
        for r in train_rows for m in r["messages"]
        if isinstance(m, dict) and m.get("role") == "user"
    }
    va_gids = {str(r.get("group_id") or r.get("task_id") or r.get("id") or "") for r in val16_rows}
    va_pfxs = {
        str(m.get("content") or "").strip()[:200]
        for r in val16_rows for m in r["messages"]
        if isinstance(m, dict) and m.get("role") == "user"
    }
    assert not (tr_gids & va_gids), f"Train/val16 gid overlap: {tr_gids & va_gids}"
    assert not (tr_pfxs & va_pfxs), "Train/val16 user prompt prefix overlap detected!"
    assert not (tr_gids & sealed_ids), f"Train/sealed gid leak: {tr_gids & sealed_ids}"
    assert not (tr_pfxs & sealed_pfxs), "Train/sealed prompt prefix leak detected!"
    assert not any("[{'role':" in str(m.get("content") or "") for r in train_rows for m in r["messages"]), "Corrupt prompt leaked into train!"

    train_out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in train_rows), encoding="utf-8")
    val16_out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in val16_rows), encoding="utf-8")

    by_pillar: dict[str, int] = {}
    by_source: dict[str, int] = {}
    n_rc = 0
    n_fences = 0
    for r in train_rows:
        by_pillar[r["pillar"]] = by_pillar.get(r["pillar"], 0) + 1
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
        if r["messages"][-1].get("reasoning_content"):
            n_rc += 1
        a = r["messages"][-1]["content"]
        if "```metal" in a and "```json" in a:
            n_fences += 1
    _log(
        TAG,
        f"Built train={len(train_rows)} -> {train_out.name}, val16={len(val16_rows)} -> {val16_out.name} "
        f"(rejected={rejected})",
    )
    _log(TAG, f"Train pillars={by_pillar} sources={by_source} with_rc={n_rc}/{len(train_rows)} with_metal+json={n_fences}/{len(train_rows)}")
    _log(TAG, f"val16 added 6 real-kbench canaries: {[(r['group_id'], r['pillar']) for r in canary_rows]}")
    return train_rows, val16_rows


def _screen_arm_on_m5(
    *,
    run_dir: Path,
    run_name: str,
    rem_ad: str,
    arm: str,
    valm4_items: list[dict[str, Any]],
    valm4_tids: list[str],
    probe_items: list[dict[str, Any]],
    probe_tids: list[str],
    promote_min_hardest5: int = 2,
) -> tuple[int, int | None]:
    screen_d = run_dir / f"screen_{arm}"
    p5_d = screen_d / "probe5q_k4"
    val_d = screen_d / "val_m4_20_k1"
    p5_d.mkdir(parents=True, exist_ok=True)
    val_d.mkdir(parents=True, exist_ok=True)

    _log(TAG, f"=== SCREEN {arm}: Hardest-5 (k=4 + 1T) on M5 Max ===")
    api, mod = _boot_m5_mistral5(rem_ad, port=M5_PORT)
    try:
        generate_kbench_suite_with_repair(
            items=probe_items, suite_dir=p5_d, suite_name="probe5q",
            arm_tag=f"{run_name}_{arm}_p5k4", api_base=api, served_model=mod,
            m5_host=M5_HOST, metal_std="metal4.0", k_max=4, max_workers=1,
            max_tokens=12288, reasoning_budget_tokens=1536,
        )
    finally:
        _stop_m5_mistral5(M5_PORT)

    with ensure_m5_sushi_yielded_for_scoring(M5_HOST, f"{run_name}_{arm}_p5"):
        pc = score_val_m4_20_uncontended_on_m5_max(
            p5_d, arm_tag=f"{run_name}_{arm}_p5k4", task_ids=probe_tids,
            m5_host=M5_HOST, val36_kbench_local=DEFAULT_SCRATCH / "val36_kbench",
            k_max=4, margin=1.15,
        )
    (p5_d / "probe5q_5t_scaling_curve.json").write_text(json.dumps(pc, indent=2) + "\n", encoding="utf-8")
    pcurve = pc.get("scaling_curve", pc)
    k4_vf = int((pcurve.get("k=4") or {}).get("verified_fast_with_1t_repair_at_k") or 0)
    _log(TAG, f"[{arm}] Hardest-5 k=1: {json.dumps(pcurve.get('k=1') or {})}")
    _log(TAG, f"[{arm}] Hardest-5 k=4: {json.dumps(pcurve.get('k=4') or {})}")

    if k4_vf < promote_min_hardest5:
        _log(TAG, f"[{arm}] Hardest-5 k=4={k4_vf}/5 < {promote_min_hardest5}; skipping val_m4_20.")
        return k4_vf, None

    _log(TAG, f"[{arm}] PASSED Hardest-5 ({k4_vf}/5 >= {promote_min_hardest5}) -> running val_m4_20 (k=1 + 1T)!")
    api, mod = _boot_m5_mistral5(rem_ad, port=M5_PORT)
    try:
        generate_kbench_suite_with_repair(
            items=valm4_items, suite_dir=val_d, suite_name="val_m4_20",
            arm_tag=f"{run_name}_{arm}_k1", api_base=api, served_model=mod,
            m5_host=M5_HOST, metal_std="metal4.0", k_max=1, max_workers=1,
            max_tokens=12288, reasoning_budget_tokens=1536,
        )
    finally:
        _stop_m5_mistral5(M5_PORT)

    with ensure_m5_sushi_yielded_for_scoring(M5_HOST, f"{run_name}_{arm}_valm4"):
        vc = score_val_m4_20_uncontended_on_m5_max(
            val_d, arm_tag=f"{run_name}_{arm}_k1", task_ids=valm4_tids,
            m5_host=M5_HOST, val36_kbench_local=DEFAULT_SCRATCH / "val36_kbench",
            k_max=1, margin=1.15,
        )
    (val_d / "val_m4_20_k1_summary.json").write_text(json.dumps(vc, indent=2) + "\n", encoding="utf-8")
    vcurve = vc.get("scaling_curve", vc)
    v1_vf = int((vcurve.get("k=1") or {}).get("verified_fast_with_1t_repair_at_k") or 0)
    _log(TAG, f"[{arm}] val_m4_20 k=1: {json.dumps(vcurve.get('k=1') or {})}")
    return k4_vf, v1_vf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="mistral5_real_kbench_m4_k48_s1")
    ap.add_argument("--boundary-layer", type=int, default=48)
    ap.add_argument("--pin-suffix-layers", type=int, default=24)
    ap.add_argument("--freeze-readout-layers", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.8e-5)
    ap.add_argument("--span-shares", default="0.0,0.0,1.0")
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--kl-weight", type=float, default=0.2)
    ap.add_argument("--kl-topk", type=int, default=64)
    ap.add_argument("--cache-dir", default=K48_CACHE)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--skip-screen", action="store_true")
    args = ap.parse_args()

    train_p = LOC_DATA / f"{args.run_name}.jsonl"
    train_rows, val16_rows = _build_real_kbench_corpus(train_p, VAL16_PATH)
    if args.build_only:
        return 0

    steps = args.steps if args.steps > 0 else math.ceil(len(train_rows) / max(1, args.grad_accum))
    save_every = max(1, steps // 2)

    loc_run = LOC_WS / "runs" / args.run_name
    if loc_run.exists():
        shutil.rmtree(loc_run)
    loc_run.mkdir(parents=True, exist_ok=True)

    rem_ws = f"{M5_BASE}/ws"
    rem_data = f"{rem_ws}/data"
    rem_run = f"{rem_ws}/runs/{args.run_name}"
    subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ws}/runs {rem_data} {rem_ws}/gate {args.cache_dir}"], check=True)
    subprocess.run(["rsync", "-az", str(train_p), str(VAL16_PATH), f"{M5_HOST}:{rem_data}/"], check=True, timeout=60)

    rem_cmd = (
        f"rm -rf {rem_run} && mkdir -p {rem_run}; "
        "export PYTHONPATH=$HOME/experiments/layerstream/src "
        "LAYERSTREAM_STQ_FUSED=1 LAYERSTREAM_NEON_CODEC=1 LAYERSTREAM_PREFETCH_CACHE=1 LAYERSTREAM_CPU_OPTIM=1; "
        f"{M5_PY} -m layerstream.cli train "
        f"--model {M5_MODEL} "
        f"--data {rem_data}/{train_p.name} "
        f"--val-data {rem_data}/{VAL16_PATH.name} "
        f"--output {rem_run} "
        "--backend mlx --objective sft "
        f"--boundary-layer {args.boundary_layer} --pin-suffix-layers {args.pin_suffix_layers} "
        f"--freeze-readout-layers {args.freeze_readout_layers} "
        f"--quant-mode mxfp4 --lora-rank {args.lora_rank} --lora-alpha {args.lora_alpha} "
        f"--per-doc-ce mean --span-shares {args.span_shares} "
        f"--steps {steps} --batch-size 1 --grad-accum {args.grad_accum} --lr {args.lr} "
        "--max-seq-len 8192 --ce-chunk-tokens 64 "
        f"--cache-dir {args.cache_dir} --cache-dtype fp8 "
        f"--save-every {save_every} --eval-every {args.eval_every} --eval-engine builtin"
    )
    _log(
        TAG,
        f"Launching REAL-KBENCH M4/NAX SFT ({len(train_rows)} rows, val={len(val16_rows)}, K={args.boundary_layer}, "
        f"pin={args.pin_suffix_layers}, freeze_readout={args.freeze_readout_layers}, rank={args.lora_rank}, "
        f"steps={steps}, ga={args.grad_accum}, lr={args.lr}, eval_every={args.eval_every}) on M5 Max...",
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
    for a_v in (0.50, 0.75, 1.0):
        lbl = f"alpha_{int(round(a_v * 100)):03d}"
        export_clean_stock_wiseft_qwen4_lora(src_ad, loc_run / lbl, a_v)

    if args.skip_screen:
        return 0

    for lbl in ("alpha_075", "alpha_050"):
        rem_ad = f"{rem_ws}/gate/{args.run_name}_{lbl}"
        subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ad}"], check=True)
        subprocess.run(["rsync", "-az", f"{loc_run / lbl}/", f"{M5_HOST}:{rem_ad}/"], check=True, timeout=60)

    valm4_items = load_kbench_jsonl(DEFAULT_SCRATCH / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_tids = [str(it["task_id"]) for it in probe_items]

    p5_075, v1_075 = _screen_arm_on_m5(
        run_dir=loc_run, run_name=args.run_name,
        rem_ad=f"{rem_ws}/gate/{args.run_name}_alpha_075", arm="alpha_075",
        valm4_items=valm4_items, valm4_tids=valm4_tids,
        probe_items=probe_items, probe_tids=probe_tids,
        promote_min_hardest5=2,
    )
    if p5_075 < 2:
        _screen_arm_on_m5(
            run_dir=loc_run, run_name=args.run_name,
            rem_ad=f"{rem_ws}/gate/{args.run_name}_alpha_050", arm="alpha_050",
            valm4_items=valm4_items, valm4_tids=valm4_tids,
            probe_items=probe_items, probe_tids=probe_tids,
            promote_min_hardest5=2,
        )
    else:
        _log(TAG, f"DONE! alpha_075 won Hardest-5={p5_075}/5, val_m4_20 k=1+1T={v1_075}/20.")

    _log(TAG, "REAL-KBENCH METAL 4/NAX STAGE-1 + FAIL-FAST SCREEN COMPLETE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
