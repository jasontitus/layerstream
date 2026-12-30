#!/usr/bin/env python3
"""100% Compiler-Verified 4-Pillar Real-Trace SFT + Attribution + Matched-Budget Screen (`Mistral 5 Nano (95B-A7B)`).

Combines:
  1. Real-`kbench` Metal 4/NAX/Metal 3 (`mistral5_real_kbench_m4_k48_s1.jsonl`, minus the 10 rows flagged
     harmful by native `layerstream attribution` on `code_head_nll`) — zero synthetic Metal templates!
  2. Verified CPU + Embedded CPU (`canonical_verified_traces_v2/canonical_cpu_and_embedded_sft_v2.jsonl`,
     58/58 standalone C/C++ compiled, `refence_c_to_cpp` + `prepend_stdint_stddef`).
  3. Clean ANE CoreML MIL (`mb.conv` only, `0` `mb.linear`, `ct.ComputeUnit.CPU_AND_NE` normalized) +
     Verified ObjC-ARC / Universal Hybrid (`39/39` `clang -fobjc-arc` compiled).

Hard Gates:
  - Fail-closed `audit_and_purify_traces.py --audit --metal-host 192.168.71.52` (exit 0, `issues: {}`).
  - Fail-closed `SimpleTokenizerAdapter.load` + `prepare_dataset` + `span_weights("0.0,0.0,1.0")` check.
  - `--freeze-readout-layers 2` + post-export `has_70_71 == 0` assertion.
  - Matched-budget `reasoning_budget_tokens=2048` on `Hardest-5` & `val_m4_20` (matching Stock!).
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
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
from layerstream.data import SimpleTokenizerAdapter, prepare_dataset  # noqa: E402
from layerstream.loss import _targets, normalized_span_shares  # noqa: E402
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
    _boot_m5_mistral5,
    _is_poisoned,
    _log,
    _log_val_curve,
    _read_jsonl,
    _run_native_attr,
    _stop_m5_mistral5,
)
from run_mistral5_real_kbench_m4_m5 import (  # noqa: E402
    VAL16_PATH,
    _clean_messages,
    _load_8suite_firewall,
    _prompt_transcript_sha256,
)
from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS  # noqa: E402

TAG = "unified_4p_v2"
LOCK_PATH = Path("/tmp/m1_mini_ane8_score.lock")

M4_RUN_NAME = "mistral5_real_kbench_m4_k48_s1"
M4_RUN_DIR = LOC_WS / "runs" / M4_RUN_NAME
M4_DATA_PATH = LOC_DATA / f"{M4_RUN_NAME}.jsonl"
M4_ATTR_PATH = M4_RUN_DIR / "attribution_code_head_nll.json"

CANON_CPU_PATH = DEFAULT_SCRATCH / "canonical_verified_traces_v2/canonical_cpu_and_embedded_sft_v2.jsonl"

ANE_SOURCES = [
    ("stage7", DEFAULT_SCRATCH / "ane_xray_mastery_pack/ds1214_stage7_ane_xray_train.jsonl"),
    ("stage8_uhyb", DEFAULT_SCRATCH / "universal_hybrid_pack/ds1214_stage8_universal_hybrid_train.jsonl"),
    ("gold36", LOC_DATA / "cleanstock_gold36_sft.jsonl"),
    ("l2c22", LOC_DATA / "verified_l2c_pool.jsonl"),
]

ALLOWED_ANE_PILLARS = {
    "coreml_mil_ane",
    "ane_mil_l2c",
    "ane_mil_orth",
    "ds6_ane_gold",
    "objc_iosurface_ane",
    "universal_hybrid_objc",
    "univ_hybrid_objc",
    "hybrid_metal_ane",
}

FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)


def _inject_cpu_and_ne(py_code: str) -> tuple[str, bool]:
    """Safely inject `compute_units=ct.ComputeUnit.CPU_AND_NE` into `ct.convert(...)` calls missing it."""
    if "ct.convert(" not in py_code:
        return py_code, False
    out: list[str] = []
    i = 0
    changed = False
    needle = "ct.convert("
    while i < len(py_code):
        idx = py_code.find(needle, i)
        if idx < 0:
            out.append(py_code[i:])
            break
        out.append(py_code[i:idx])
        call_start = idx + len(needle)
        # Scan to matching closing paren, tracking quotes and nested parens
        depth = 1
        j = call_start
        in_str: str | None = None
        esc = False
        while j < len(py_code) and depth > 0:
            ch = py_code[j]
            if in_str is not None:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == in_str:
                    in_str = None
            else:
                if ch in ("'", '"'):
                    in_str = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            j += 1
        if depth != 0:
            out.append(py_code[idx:])
            return "".join(out), False
        args_str = py_code[call_start:j - 1]
        if "compute_units" in args_str:
            out.append(py_code[idx:j])
        else:
            sep = ", " if args_str.strip() else ""
            if args_str.rstrip().endswith(","):
                sep = " "
            injected = f"{needle}{args_str}{sep}compute_units=ct.ComputeUnit.CPU_AND_NE)"
            out.append(injected)
            changed = True
        i = j
    candidate = "".join(out)
    if not changed:
        return py_code, False
    try:
        ast.parse(candidate)
        return candidate, True
    except SyntaxError:
        return py_code, False


def _normalize_ane_mil_compute_units(asst: str) -> tuple[str, int]:
    injected = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal injected
        lg = m.group(1)
        body = m.group(2)
        if lg.lower() in ("python", "py") and "ct.convert(" in body:
            new_body, ch = _inject_cpu_and_ne(body)
            if ch:
                injected += 1
                return f"```{lg}\n{new_body}```"
        return m.group(0)

    return FENCE_RE.sub(_repl, asst), injected


def _load_evicted_m4_row_indices_and_gids() -> tuple[set[int], set[str]]:
    if not M4_ATTR_PATH.is_file():
        raise FileNotFoundError(f"Missing attribution file: {M4_ATTR_PATH}")
    attr = json.loads(M4_ATTR_PATH.read_text(encoding="utf-8"))
    prevs = attr.get("previews") or {}
    harmful = (attr.get("example_ranking") or {}).get("harmful") or []
    m4_rows = _read_jsonl(M4_DATA_PATH)
    bad_idxs: set[int] = set()
    bad_gids: set[str] = set()
    for h in harmful:
        k = str(h.get("key") or "")
        ids = (prevs.get(k) or {}).get("ids") or []
        for rid in ids:
            if isinstance(rid, str) and rid.startswith("row_"):
                idx = int(rid.split("_", 1)[1])
                bad_idxs.add(idx)
                if 0 <= idx < len(m4_rows):
                    bad_gids.add(str(m4_rows[idx].get("group_id") or ""))
    _log(TAG, f"Evicting {len(bad_idxs)} attribution-flagged harmful M4 rows: {sorted(bad_gids)}")
    return bad_idxs, bad_gids


def _build_unified_corpus(train_out: Path) -> list[dict[str, Any]]:
    sealed_ids, sealed_pfxs = _load_8suite_firewall()
    val16_rows = _read_jsonl(VAL16_PATH)
    val16_gids: set[str] = set()
    val16_pfxs: set[str] = set()
    for r in val16_rows:
        gid = str(r.get("group_id") or r.get("task_id") or r.get("id") or "")
        if gid:
            val16_gids.add(gid)
        for m in r.get("messages") or []:
            if isinstance(m, dict) and m.get("role") == "user":
                pfx = str(m.get("content") or "").strip()[:200]
                if pfx:
                    val16_pfxs.add(pfx)

    bad_m4_idxs, _ = _load_evicted_m4_row_indices_and_gids()
    seen_hashes: set[str] = set()
    rejected: dict[str, int] = {}
    cu_injected_total = 0
    rows: list[dict[str, Any]] = []

    def _try_add(src_tag: str, raw: dict[str, Any], *, force_pillar: str | None = None, normalize_mil: bool = False) -> bool:
        nonlocal cu_injected_total
        msgs_raw = raw.get("messages") or []
        if len(msgs_raw) < 2:
            rejected["short_msgs"] = rejected.get("short_msgs", 0) + 1
            return False
        msgs = _clean_messages(msgs_raw)
        # Ensure no raw <think> collision when reasoning_content is present
        if msgs[-1].get("reasoning_content") and "<think>" in msgs[-1]["content"]:
            rejected["rc_think_collision"] = rejected.get("rc_think_collision", 0) + 1
            return False
        for m in msgs:
            if "[{'role':" in m["content"] or '[{"role":' in m["content"]:
                rejected["corrupt_prompt"] = rejected.get("corrupt_prompt", 0) + 1
                return False
        asst = msgs[-1]["content"]
        if not asst.strip():
            rejected["empty_asst"] = rejected.get("empty_asst", 0) + 1
            return False
        if normalize_mil:
            asst, n_inj = _normalize_ane_mil_compute_units(asst)
            cu_injected_total += n_inj
            msgs[-1]["content"] = asst
        if _is_poisoned(asst) is not None:
            why = _is_poisoned(asst) or "poison"
            rejected[f"poison:{why}"] = rejected.get(f"poison:{why}", 0) + 1
            return False
        gid = str(raw.get("group_id") or raw.get("task_id") or raw.get("id") or f"{src_tag}_{len(rows)}")
        if gid in sealed_ids:
            rejected["sealed_leak"] = rejected.get("sealed_leak", 0) + 1
            return False
        if gid in val16_gids:
            rejected["val16_overlap"] = rejected.get("val16_overlap", 0) + 1
            return False
        for m in msgs:
            if m["role"] == "user":
                pfx = m["content"].strip()[:200]
                if pfx and pfx in sealed_pfxs:
                    rejected["sealed_leak"] = rejected.get("sealed_leak", 0) + 1
                    return False
                if pfx and pfx in val16_pfxs:
                    rejected["val16_overlap"] = rejected.get("val16_overlap", 0) + 1
                    return False
        th = _prompt_transcript_sha256(msgs)
        if th in seen_hashes:
            rejected["dup"] = rejected.get("dup", 0) + 1
            return False
        seen_hashes.add(th)
        pil = force_pillar or str(raw.get("pillar") or raw.get("domain") or "unk")
        rows.append({"group_id": gid, "source": src_tag, "pillar": pil, "messages": msgs})
        return True

    # 1. Real-kbench Metal 4/NAX/Metal 3 minus 10 attribution-harmful rows
    for idx, r in enumerate(_read_jsonl(M4_DATA_PATH)):
        if idx in bad_m4_idxs:
            rejected["attr_harmful_m4"] = rejected.get("attr_harmful_m4", 0) + 1
            continue
        _try_add(f"m4_clean:{r.get('source', 'm4')}", r)

    # 2. Canonical verified CPU + Embedded CPU
    for r in _read_jsonl(CANON_CPU_PATH):
        _try_add(f"canon_cpu:{r.get('canonical_source', 'cpu')}", r)

    # 3. Clean ANE CoreML MIL + Verified ObjC-ARC / Universal Hybrid (skip Metal-only rows!)
    for src_tag, fp in ANE_SOURCES:
        if not fp.is_file():
            raise FileNotFoundError(f"Missing ANE/Hybrid source: {fp}")
        for r in _read_jsonl(fp):
            pil = str(r.get("pillar") or r.get("domain") or "")
            if pil not in ALLOWED_ANE_PILLARS:
                continue
            asst = str((r.get("messages") or [{}])[-1].get("content") or "")
            # For hybrid_metal_ane, keep ONLY ObjC/Python-ANE rows (skip synthetic Metal-only templates)
            if pil == "hybrid_metal_ane":
                fences = {lg.lower() for lg, _ in FENCE_RE.findall(asst)}
                if not (fences & {"objc", "objective-c", "m", "mm", "python", "py"}):
                    rejected["skip_synth_metal_only"] = rejected.get("skip_synth_metal_only", 0) + 1
                    continue
            _try_add(src_tag, r, normalize_mil=True)

    train_out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    by_pil: dict[str, int] = {}
    for r in rows:
        by_pil[r["pillar"]] = by_pil.get(r["pillar"], 0) + 1
    _log(TAG, f"Built unified corpus: {len(rows)} rows -> {train_out.name} (cu_injected={cu_injected_total}, rejected={rejected})")
    _log(TAG, f"Pillars: {by_pil}")
    return rows


def _run_pretrain_gates(train_p: Path) -> None:
    _log(TAG, f"GATE 1/2: Running live fail-closed audit_and_purify_traces.py --audit on {train_p.name}...")
    cp = subprocess.run(
        [
            sys.executable, "-u", str(REPO_ROOT / "scripts/audit_and_purify_traces.py"),
            "--audit", str(train_p), "--metal-host", M5_HOST,
        ],
        check=False,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"FAIL-CLOSED audit gate failed (rc={cp.returncode}) on {train_p}")

    _log(TAG, "GATE 2/2: Verifying SimpleTokenizerAdapter + prepare_dataset + span_weights('0.0,0.0,1.0')...")
    model_dir = str(Path.home() / ".sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi")
    tok = SimpleTokenizerAdapter.load(model_dir)
    shares = normalized_span_shares("0.0,0.0,1.0")
    for label, fp in [("train", train_p), ("val16", VAL16_PATH)]:
        ds = prepare_dataset(str(fp), tok, max_seq_len=8192)
        for i, ex in enumerate(ds.train):
            t = _targets(ex.labels, ex.span_mask, ex.think_end_ids)
            w = t.span_weights(shares)
            if w is not None and not (math.isfinite(float(w.sum())) and float(w.sum()) > 0.0):
                raise RuntimeError(f"Invalid span_weights in {label} row {i} ({ex.group_id})")
        _log(TAG, f"  {label}: tokenized={len(ds.train)}, dropped_overlong={ds.dropped_overlong}, 0 invalid span_weights!")


def _verify_m4_alpha075_rb2048() -> None:
    rem_ad = f"{M5_BASE}/ws/gate/{M4_RUN_NAME}_alpha_075"
    val_d = M4_RUN_DIR / "screen_alpha_075_rb2048/val_m4_20_k1"
    val_d.mkdir(parents=True, exist_ok=True)
    valm4_items = load_kbench_jsonl(DEFAULT_SCRATCH / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]

    _log(TAG, "=== PRE-STEP: Matched-budget (rb=2048) val_m4_20 (k=1 + 1T) on real_kbench_m4_k48_s1 alpha_075 ===")
    api, mod = _boot_m5_mistral5(rem_ad, port=M5_PORT)
    try:
        generate_kbench_suite_with_repair(
            items=valm4_items, suite_dir=val_d, suite_name="val_m4_20",
            arm_tag=f"{M4_RUN_NAME}_a075_rb2048_k1", api_base=api, served_model=mod,
            m5_host=M5_HOST, metal_std="metal4.0", k_max=1, max_workers=1,
            max_tokens=12288, reasoning_budget_tokens=2048,
        )
    finally:
        _stop_m5_mistral5(M5_PORT)

    with ensure_m5_sushi_yielded_for_scoring(M5_HOST, f"{M4_RUN_NAME}_a075_rb2048"):
        vc = score_val_m4_20_uncontended_on_m5_max(
            val_d, arm_tag=f"{M4_RUN_NAME}_a075_rb2048_k1", task_ids=valm4_tids,
            m5_host=M5_HOST, val36_kbench_local=DEFAULT_SCRATCH / "val36_kbench",
            k_max=1, margin=1.15,
        )
    (val_d / "val_m4_20_k1_summary.json").write_text(json.dumps(vc, indent=2) + "\n", encoding="utf-8")
    _log(TAG, f"[m4_a075_rb2048] val_m4_20 k=1: {json.dumps(vc.get('scaling_curve', vc))}")


def _screen_phase1_hardest5(
    *,
    run_dir: Path,
    run_name: str,
    rem_ad: str,
    arm: str,
    probe_items: list[dict[str, Any]],
    probe_tids: list[str],
) -> int:
    p5_d = run_dir / f"screen_{arm}/probe5q_k4"
    p5_d.mkdir(parents=True, exist_ok=True)
    _log(TAG, f"=== PHASE 1 ({arm}): Hardest-5 (k=4 + 1T, rb=2048) on M5 Max ===")
    api, mod = _boot_m5_mistral5(rem_ad, port=M5_PORT)
    try:
        generate_kbench_suite_with_repair(
            items=probe_items, suite_dir=p5_d, suite_name="probe5q",
            arm_tag=f"{run_name}_{arm}_p5k4_rb2048", api_base=api, served_model=mod,
            m5_host=M5_HOST, metal_std="metal4.0", k_max=4, max_workers=1,
            max_tokens=12288, reasoning_budget_tokens=2048,
        )
    finally:
        _stop_m5_mistral5(M5_PORT)

    with ensure_m5_sushi_yielded_for_scoring(M5_HOST, f"{run_name}_{arm}_p5"):
        pc = score_val_m4_20_uncontended_on_m5_max(
            p5_d, arm_tag=f"{run_name}_{arm}_p5k4_rb2048", task_ids=probe_tids,
            m5_host=M5_HOST, val36_kbench_local=DEFAULT_SCRATCH / "val36_kbench",
            k_max=4, margin=1.15,
        )
    (p5_d / "probe5q_5t_scaling_curve.json").write_text(json.dumps(pc, indent=2) + "\n", encoding="utf-8")
    pcurve = pc.get("scaling_curve", pc)
    k4_vf = int((pcurve.get("k=4") or {}).get("verified_fast_with_1t_repair_at_k") or 0)
    _log(TAG, f"[{arm}] Hardest-5 k=1 (rb=2048): {json.dumps(pcurve.get('k=1') or {})}")
    _log(TAG, f"[{arm}] Hardest-5 k=4 (rb=2048): {json.dumps(pcurve.get('k=4') or {})}")
    return k4_vf


def _screen_phase2_full(
    *,
    run_dir: Path,
    run_name: str,
    rem_ad: str,
    arm: str,
    valm4_items: list[dict[str, Any]],
    valm4_tids: list[str],
) -> None:
    screen_d = run_dir / f"screen_{arm}"
    ane_d = screen_d / "holdout_ane_hybrid_8"
    val_d = screen_d / "val_m4_20_k1"
    emb_d = screen_d / "holdout_cpu_xray_embedded_12_k1"
    for d in (ane_d, val_d, emb_d):
        d.mkdir(parents=True, exist_ok=True)
    model_lbl = f"Mistral 5 Nano (95B-A7B) {run_name} {arm}"

    _log(TAG, f"=== PHASE 2 ({arm}): ANE8 (k=4) + val_m4_20 (k=1+1T, rb=2048) + Emb12 (k=1) ===")
    api, mod = _boot_m5_mistral5(rem_ad, port=M5_PORT)
    try:
        subprocess.run(
            [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
             "--out-dir", str(ane_d), "--api-base", api, "--served-model", mod,
             "--model-label", model_lbl, "--k", "4", "--generate-only"],
            check=True,
        )
        generate_kbench_suite_with_repair(
            items=valm4_items, suite_dir=val_d, suite_name="val_m4_20",
            arm_tag=f"{run_name}_{arm}_k1_rb2048", api_base=api, served_model=mod,
            m5_host=M5_HOST, metal_std="metal4.0", k_max=1, max_workers=1,
            max_tokens=12288, reasoning_budget_tokens=2048,
        )
        subprocess.run(
            [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
             "--out-dir", str(emb_d), "--api-base", api, "--served-model", mod,
             "--model-label", model_lbl, "--k", "1", "--max-workers", "1", "--generate-only"],
            check=True,
        )
    finally:
        _stop_m5_mistral5(M5_PORT)

    _log(TAG, f"[{arm}] Scoring Embedded CPU X-Ray 12 (k=1) locally...")
    env = {**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"}
    subprocess.run(
        [sys.executable, "-u", str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
         "--out-dir", str(emb_d), "--model-label", model_lbl, "--k", "1", "--score-only"],
        env=env, check=True,
    )

    _log(TAG, f"[{arm}] Scoring ANE Hybrid 8 (k=4) on M1 mini (192.168.70.62)...")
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

    _log(TAG, f"[{arm}] Scoring val_m4_20 (k=1, rb=2048) uncontended on M5 Max...")
    with ensure_m5_sushi_yielded_for_scoring(M5_HOST, f"{run_name}_{arm}_valm4"):
        vc = score_val_m4_20_uncontended_on_m5_max(
            val_d, arm_tag=f"{run_name}_{arm}_k1_rb2048", task_ids=valm4_tids,
            m5_host=M5_HOST, val36_kbench_local=DEFAULT_SCRATCH / "val36_kbench",
            k_max=1, margin=1.15,
        )
    (val_d / "val_m4_20_k1_summary.json").write_text(json.dumps(vc, indent=2) + "\n", encoding="utf-8")
    _log(TAG, f"[{arm}] val_m4_20 k=1 (rb=2048): {json.dumps(vc.get('scaling_curve', vc))}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="mistral5_unified_4p_v2_k48_s1")
    ap.add_argument("--boundary-layer", type=int, default=48)
    ap.add_argument("--pin-suffix-layers", type=int, default=24)
    ap.add_argument("--freeze-readout-layers", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.8e-5)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--verify-m4-rb2048-first", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--skip-screen", action="store_true")
    args = ap.parse_args()

    train_p = LOC_DATA / f"{args.run_name}.jsonl"
    train_rows = _build_unified_corpus(train_p)
    _run_pretrain_gates(train_p)
    if args.build_only:
        _log(TAG, "BUILD-ONLY & PRE-TRAIN GATES 100% PASSED!")
        return 0

    if args.verify_m4_rb2048_first:
        _verify_m4_alpha075_rb2048()

    steps = math.ceil(len(train_rows) / max(1, args.grad_accum))
    save_every = max(1, steps // 2)
    loc_run = LOC_WS / "runs" / args.run_name
    if loc_run.exists():
        shutil.rmtree(loc_run)
    loc_run.mkdir(parents=True, exist_ok=True)

    rem_ws = f"{M5_BASE}/ws"
    rem_data = f"{rem_ws}/data"
    rem_run = f"{rem_ws}/runs/{args.run_name}"
    subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ws}/runs {rem_data} {rem_ws}/gate {K48_CACHE}"], check=True)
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
        "--per-doc-ce mean --span-shares 0.0,0.0,1.0 "
        f"--steps {steps} --batch-size 1 --grad-accum {args.grad_accum} --lr {args.lr} "
        "--max-seq-len 8192 --ce-chunk-tokens 64 "
        f"--cache-dir {K48_CACHE} --cache-dtype fp8 "
        f"--save-every {save_every} --eval-every {args.eval_every} --eval-engine builtin"
    )
    _log(
        TAG,
        f"Launching UNIFIED 4-PILLAR v2 SFT ({len(train_rows)} rows, K={args.boundary_layer}, pin={args.pin_suffix_layers}, "
        f"freeze_readout={args.freeze_readout_layers}, rank={args.lora_rank}, steps={steps}, ga={args.grad_accum}, lr={args.lr}) on M5 Max...",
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

    for lbl in ("alpha_075", "alpha_050"):
        rem_ad = f"{rem_ws}/gate/{args.run_name}_{lbl}"
        subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ad}"], check=True)
        subprocess.run(["rsync", "-az", f"{loc_run / lbl}/", f"{M5_HOST}:{rem_ad}/"], check=True, timeout=60)

    valm4_items = load_kbench_jsonl(DEFAULT_SCRATCH / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_tids = [str(it["task_id"]) for it in probe_items]

    chosen_arm = None
    for arm in ("alpha_075", "alpha_050"):
        rem_ad = f"{rem_ws}/gate/{args.run_name}_{arm}"
        p5 = _screen_phase1_hardest5(
            run_dir=loc_run, run_name=args.run_name, rem_ad=rem_ad, arm=arm,
            probe_items=probe_items, probe_tids=probe_tids,
        )
        if p5 >= 2:
            chosen_arm = arm
            break

    if chosen_arm is None:
        _log(TAG, "[FAIL-FAST] Neither alpha_075 nor alpha_050 reached >=2/5 on Hardest-5 (rb=2048); stopping before Phase 2.")
        return 0

    _screen_phase2_full(
        run_dir=loc_run, run_name=args.run_name,
        rem_ad=f"{rem_ws}/gate/{args.run_name}_{chosen_arm}",
        arm=chosen_arm, valm4_items=valm4_items, valm4_tids=valm4_tids,
    )
    _log(TAG, f"UNIFIED 4-PILLAR v2 COMPLETE (winner={chosen_arm})!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
