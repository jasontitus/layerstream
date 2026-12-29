#!/usr/bin/env python3
"""Zero-Regression Fleet Supervisor (`$0.00` Local Apple Silicon Only).

Implements the adversarially audited Zero-Regression Training & Hard `regressions == 0`
Pareto WiSE-FT Pipeline across:
  1. `DeepSeek-V4.1-Flash-1214` (`beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw`) on `128 GB Apple M5 Max`:
     - Clean-Stock (`0.0` zero-gate / zero-LoRA) initialization (`--from-clean-stock`, zero chained drift),
     - `kl_on_all=True, kl_stride=1, lam_kl=0.10, ret_frac=0.25` (Stock `T=1` Top-64 KL anchor on 100% of rows),
     - 120-row 100%-`B20`-cached balanced corpus (`0.0s` B20 pre-cache, `55%` Metal 3.1/4.0 + 2T repairs,
       `22%` 5-lang CPU/general, `23%` ANE/IOSurface/Universal-Hybrid),
     - Clean-Stock WiSE-FT exports (`0.20, 0.30, 0.45, 0.65`) with `0.0` SVD error and `0` `entry.b` `alpha^2` bug.
  2. `Mistral 5 Nano (95B-A7B)` (`beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi`) on `64 GB Apple M2 Max`:
     - Clean-Stock (`0.0`) SFT with cached Stock Top-64+Tail Logit KL Anchor (`--sft-kl-weight 0.12 --sft-kl-topk 64`),
     - `--freeze-readout-layers 2`, `--span-shares 0.35,0.05,0.60`, 120-row 100%-`.lscache`-cached balanced corpus.
  3. `Qwen4-35B-A3B` (`beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw`) via new `Sushi Cooler --lora <dir>`:
     - Clean-Stock (`0.0`) SFT with cached Stock Top-64+Tail Logit KL Anchor (`--sft-kl-weight 0.12 --sft-kl-topk 64`)
       and zero-copy `export_clean_stock_wiseft_qwen4_lora` Pareto WiSE-FT sweep.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

_LOCAL_M2_GPU_LOCK = threading.Lock()
_PROGRESS_LOCK = threading.Lock()
_LIVE_PROGRESS_STATE: dict[str, Any] = {"updated_at": "", "hosts": {}}


def _update_host_progress(scratch_dir: Path, host_key: str, phase: str, detail: str = "") -> None:
    p = scratch_dir / "zero_regression_v1/live_fleet_progress.json"
    with _PROGRESS_LOCK:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        _LIVE_PROGRESS_STATE["updated_at"] = ts
        _LIVE_PROGRESS_STATE["hosts"][host_key] = {
            "phase": phase,
            "detail": detail,
            "ts": ts,
        }
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(_LIVE_PROGRESS_STATE, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from layerstream.zero_regression_gate import (  # noqa: E402
    canonical_task_stem,
    verify_zero_regression_training_corpus,
)

_CPP_LAMBDA_RE = re.compile(r"\[(?:=|&|[A-Za-z_][A-Za-z0-9_,\s&=]*)\]\s*\(")
_METAL4_ONLY_RE = re.compile(r"(?:#include\s*<metal_tensor>|MetalPerformancePrimitives\.h|\bmpp::tensor_ops\b|\bmatmul2d\s*<)")
_FENCED_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)


def _log(tag: str, msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] [{tag}] {msg}", flush=True)


def _ssh_py(host: str, py_code: str, *, stdin_text: str = "", timeout: int = 300, use_ml_venv: bool = False) -> dict[str, Any]:
    b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
    py_sel = (
        'PY=""; for c in "$HOME/experiments/layerstream/.venv/bin/python" "$HOME/experiments/inkling-adaptive-loop/.venv/bin/python" /opt/homebrew/bin/python3 python3; do '
        'if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi; done; '
        if use_ml_venv
        else "PY=python3; "
    )
    cp = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, f'{py_sel}"$PY" -c \'import base64; exec(base64.b64decode("{b64}").decode())\''],
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"_ssh_py({host}) exited {cp.returncode}:\nSTDERR:\n{cp.stderr[-1500:]}\nSTDOUT:\n{cp.stdout[-1000:]}")
    lines = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1]) if lines else {}


def get_all_7_protected_suite_paths(scratch_dir: Path) -> list[Path]:
    paths = [
        REPO_ROOT / "benchmarks/holdout_anemll_nax_apple7_12/holdout_anemll_nax_apple7_12.jsonl",
        REPO_ROOT / "benchmarks/holdout_ane_hybrid_8/holdout_ane_hybrid_8.jsonl",
        REPO_ROOT / "benchmarks/holdout_universal_hybrid_8/holdout_universal_hybrid_8.jsonl",
        scratch_dir / "stage2_metal/val_m4_20.jsonl",
        scratch_dir / "stage2_metal/val_m3_36.jsonl",
        scratch_dir / "stage2_metal/val_holdout_cpu_xray_12.jsonl",
        scratch_dir / "runpod_panels/dev40_panel.jsonl",
    ]
    emb12 = REPO_ROOT / "benchmarks/holdout_cpu_xray_embedded_12/holdout_cpu_xray_embedded_12.jsonl"
    if emb12.is_file():
        paths.append(emb12)
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing required holdout JSONL: {p}")
    return paths


def _row_passes_local_metal_hygiene(row: dict[str, Any]) -> bool:
    domain = str(row.get("domain") or row.get("xray_domain") or "").strip().lower()
    for m in (row.get("messages") or []):
        if not isinstance(m, dict):
            continue
        # Only check supervised assistant turns (bad draft in 2-turn repair intentionally has compiler bug!)
        if m.get("role") == "assistant" and m.get("supervise") is False:
            continue
        content = str(m.get("content") or "")
        for lang, blk in _FENCED_RE.findall(content):
            is_metal = lang.strip().lower() in ("metal", "msl") or (not lang and domain.startswith("metal"))
            if is_metal:
                if _CPP_LAMBDA_RE.search(blk):
                    return False
                if domain == "metal3_msl" and _METAL4_ONLY_RE.search(blk):
                    return False
    return True


def _select_balanced_cached_rows(
    *,
    micro24_rows: list[dict[str, Any]],
    base_stage_rows: list[dict[str, Any]],
    univ_stage_rows: list[dict[str, Any]],
    target_total: int = 120,
    seed: int = 20261226,
) -> list[dict[str, Any]]:
    """Build a 100%-cached balanced zero-regression mix (`~55%` Metal 1T+2T, `~22%` CPU/general, `~23%` ANE/Hybrid)."""
    rng = random.Random(seed)
    seen_ids: set[str] = set()
    selected: list[dict[str, Any]] = []

    def _try_add(r: dict[str, Any]) -> bool:
        rid = str(r.get("task_id") or r.get("id") or "")
        if not rid or rid in seen_ids or not _row_passes_local_metal_hygiene(r):
            return False
        seen_ids.add(rid)
        selected.append(r)
        return True

    # 1. Include all 12 cleanroom MSL-idiom 1T + 2T compiler-repair rows first
    for r in micro24_rows:
        if str(r.get("stage5_source") or "") == "msl_idiom_micro_shift" or str(r.get("id") or "").startswith("micro_msl_"):
            _try_add(r)

    # 2. Partition remaining cached rows into Metal (prioritizing 2T repairs!), CPU/general, and ANE/Universal-Hybrid
    metal_2t: list[dict[str, Any]] = []
    metal_1t: list[dict[str, Any]] = []
    cpu_gen: list[dict[str, Any]] = []
    ane_hyb: list[dict[str, Any]] = []

    for r in (*base_stage_rows, *univ_stage_rows):
        rid = str(r.get("task_id") or r.get("id") or "")
        if not rid or rid in seen_ids or not _row_passes_local_metal_hygiene(r):
            continue
        dom = str(r.get("domain") or r.get("xray_domain") or "").strip().lower()
        turns = int(r.get("turns") or (2 if len(r.get("messages", [])) >= 5 else 1))
        if dom.startswith("metal"):
            (metal_2t if turns >= 2 else metal_1t).append(r)
        elif dom in ("cpu-xray", "general-coding", "c11", "cpp20", "rust_safe", "zig", "python"):
            cpu_gen.append(r)
        else:
            ane_hyb.append(r)

    rng.shuffle(metal_2t)
    rng.shuffle(metal_1t)
    rng.shuffle(cpu_gen)
    rng.shuffle(ane_hyb)

    # Target quotas: ~66 Metal total (all micro12 + ~28 2T repairs + ~26 1T verified-fast), ~26 CPU/general, ~28 ANE/Hybrid
    for r in metal_2t:
        if sum(1 for x in selected if str(x.get("domain") or x.get("xray_domain") or "").startswith("metal")) >= 42:
            break
        _try_add(r)
    for r in metal_1t:
        if sum(1 for x in selected if str(x.get("domain") or x.get("xray_domain") or "").startswith("metal")) >= 66:
            break
        _try_add(r)
    for r in cpu_gen:
        if sum(1 for x in selected if str(x.get("domain") or x.get("xray_domain") or "") in ("cpu-xray", "general-coding")) >= 26:
            break
        _try_add(r)
    for r in ane_hyb:
        if len(selected) >= target_total:
            break
        _try_add(r)

    # Top off to `target_total` with remaining Metal rows if needed
    for r in (*metal_2t, *metal_1t, *cpu_gen):
        if len(selected) >= target_total:
            break
        _try_add(r)

    rng.shuffle(selected)
    return selected


def _pre_filter_clean_rows_against_7_suites(
    rows: list[dict[str, Any]],
    suite_paths: list[Path],
) -> list[dict[str, Any]]:
    """Keep ONLY rows that pass the full strict 7-suite (`136`-task, `<= 0.25` 8-gram, `eval_guard`) firewall."""
    # Evaluate row-by-row using a shared pre-built firewall verifier so we never weaken thresholds!
    clean: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for r in rows:
        rid = str(r.get("task_id") or r.get("id") or "")
        if not rid or rid in seen_ids or not _row_passes_local_metal_hygiene(r):
            continue
        seen_ids.add(rid)
        candidates.append(r)

    # Screen ALL turns (`user`, `assistant` including `supervise=False` Turn-1 drafts) for decontamination,
    # while Metal output-hygiene applies strictly to `is_supervised_assistant == True` (`[P1-3]`).
    from layerstream.eval_guard import Guard
    from layerstream.zero_regression_gate import (
        _CPP_CAPTURE_LAMBDA_RE,
        _C_BLOCK_COMMENT_RE,
        _C_LINE_COMMENT_RE,
        _GENERIC_ALLOWED_SYMBOLS,
        _METAL4_ONLY_TOKEN_RE,
        SEALED_EVAL_IDS,
        _extract_all_code_symbols,
        _extract_clean_text_and_code_blocks,
        _strip_shared_multitask_14gram_boilerplate,
        build_protected_8gram_set,
        code_8gram_containment,
    )

    protected_stems = {canonical_task_stem(tid) for tid in SEALED_EVAL_IDS}
    protected_symbols: set[str] = set()
    protected_code_blocks: list[str] = []
    raw_guard_prose: list[tuple[str, str, str]] = []
    for sp in suite_paths:
        for idx_ln, ln in enumerate(sp.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            rec = json.loads(ln)
            tid = str(rec.get("task_id") or rec.get("id") or f"{sp.stem}_{idx_ln}")
            fam = canonical_task_stem(str(rec.get("family") or tid))
            protected_stems.add(canonical_task_stem(tid))
            fn_explicit = str(rec.get("function_name") or "").strip()
            if len(fn_explicit) >= 5 and fn_explicit.lower() not in _GENERIC_ALLOWED_SYMBOLS:
                protected_symbols.add(fn_explicit)
            prose, cblocks = _extract_clean_text_and_code_blocks(rec)
            for _is_sup, _l, cb in cblocks:
                protected_symbols.update(_extract_all_code_symbols(cb))
                protected_code_blocks.append(cb)
            raw_guard_prose.append((tid, fam, prose))

    guard = Guard([
        {"question_id": tid, "question_content": q_txt}
        for tid, q_txt in _strip_shared_multitask_14gram_boilerplate(raw_guard_prose)
        if len(q_txt.split()) >= 5
    ])
    gram_set = build_protected_8gram_set(protected_code_blocks)

    for r in candidates:
        rid = str(r.get("task_id") or r.get("id") or "")
        if canonical_task_stem(rid) in protected_stems:
            continue
        prose, cblocks = _extract_clean_text_and_code_blocks(r)
        try:
            guard.check({"id": rid, "prompt": prose}, rid)
        except Exception:
            continue
        is_repo = str(r.get("trace_kind") or "").startswith("repo_")
        cap_8g = 0.35 if is_repo else 0.25
        dom = str(r.get("domain") or r.get("xray_domain") or "").strip().lower()
        ok = True
        for is_sup_asst, lang, cb in cblocks:
            if lang == "json":
                continue
            if _extract_all_code_symbols(cb) & protected_symbols:
                ok = False
                break
            if float(code_8gram_containment(cb, gram_set)) > cap_8g:
                ok = False
                break
            is_metal = lang in ("metal", "msl") or (not lang and dom.startswith("metal"))
            if is_sup_asst and is_metal:
                nc = _C_LINE_COMMENT_RE.sub("", _C_BLOCK_COMMENT_RE.sub("", cb))
                if _CPP_CAPTURE_LAMBDA_RE.search(nc) or (dom == "metal3_msl" and _METAL4_ONLY_TOKEN_RE.search(nc)):
                    ok = False
                    break
        if ok:
            clean.append(r)
    return clean


def prepare_zero_regression_corpora(scratch_dir: Path) -> dict[str, Any]:
    """Build & 7-suite (`136`-task) firewall-screen all 3 models' zero-regression corpora + unsealed Stage-A dev bank."""
    out_dir = scratch_dir / "zero_regression_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    suite_paths = get_all_7_protected_suite_paths(scratch_dir)

    def _load_jsonl(p: Path) -> list[dict[str, Any]]:
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def _is_qwen4_text_only_row(r: dict[str, Any]) -> bool:
        if r.get("has_tools") or r.get("tools"):
            return False
        msgs = r.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return False
        return all(
            isinstance(m, dict)
            and m.get("role") in ("system", "developer", "user", "assistant")
            and not m.get("tool_calls")
            for m in msgs
        )

    ds_pool_clean = _pre_filter_clean_rows_against_7_suites(
        _load_jsonl(scratch_dir / "rapid_5q_msl_ablation/ds1214_micro24_msl_idiom_train.jsonl")
        + _load_jsonl(scratch_dir / "ane_xray_mastery_pack/ds1214_stage7_ane_xray_train.jsonl")
        + _load_jsonl(scratch_dir / "universal_hybrid_pack/ds1214_stage8_universal_hybrid_train.jsonl")
        + _load_jsonl(scratch_dir / "mastery240_pack/ds1214_stage9_mastery240_train.jsonl"),
        suite_paths,
    )
    m5_pool_clean = _pre_filter_clean_rows_against_7_suites(
        _load_jsonl(scratch_dir / "rapid_5q_msl_ablation/mistral5_micro24_msl_idiom_train.jsonl")
        + _load_jsonl(scratch_dir / "ane_xray_mastery_pack/mistral5_stage6_ane_xray_train.jsonl")
        + _load_jsonl(scratch_dir / "universal_hybrid_pack/mistral5_stage7_universal_hybrid_train.jsonl")
        + _load_jsonl(scratch_dir / "mastery240_pack/mistral5_stage8_mastery240_train.jsonl"),
        suite_paths,
    )

    # 1. DeepSeek-V4.1-Flash-1214 120-row 100%-B20-cached zero-regression corpus (full unprojected rows audited!)
    ds_rows = _select_balanced_cached_rows(
        micro24_rows=[r for r in ds_pool_clean if str(r.get("id") or "").startswith("micro_msl_")],
        base_stage_rows=ds_pool_clean,
        univ_stage_rows=[],
        target_total=120,
        seed=20261226,
    )
    ds_train_p = out_dir / "ds1214_zero_reg_120_train.jsonl"
    ds_fw = verify_zero_regression_training_corpus(
        ds_rows,
        suite_paths,
        min_protected_tasks=136,
        train_path_for_sentinel_check=ds_train_p,
    )
    ds_train_p.write_text("".join(json.dumps(r) + "\n" for r in ds_rows), encoding="utf-8")

    # 2. Mistral 5 Nano (95B-A7B) 120-row 100%-lscache-cached zero-regression corpus + cached val split
    m5_rows = _select_balanced_cached_rows(
        micro24_rows=[r for r in m5_pool_clean if str(r.get("id") or "").startswith("micro_msl_")],
        base_stage_rows=m5_pool_clean,
        univ_stage_rows=[],
        target_total=120,
        seed=20261227,
    )
    m5_train_p = out_dir / "mistral5_zero_reg_120_train.jsonl"
    m5_fw = verify_zero_regression_training_corpus(
        m5_rows,
        suite_paths,
        min_protected_tasks=136,
        train_path_for_sentinel_check=m5_train_p,
    )
    m5_train_p.write_text("".join(json.dumps(r) + "\n" for r in m5_rows), encoding="utf-8")

    m5_val_src = scratch_dir / "rapid_5q_msl_ablation/mistral5_micro_val.jsonl"
    m5_val_p = out_dir / "mistral5_zero_reg_val.jsonl"
    val_candidates = _pre_filter_clean_rows_against_7_suites(
        _load_jsonl(m5_val_src) if m5_val_src.is_file() else [],
        suite_paths,
    )
    if len(val_candidates) < 4:
        m5_used_ids = {str(r.get("task_id") or r.get("id")) for r in m5_rows}
        val_candidates.extend([r for r in m5_pool_clean if str(r.get("task_id") or r.get("id")) not in m5_used_ids][:6])
    val_rows = val_candidates[:6]
    verify_zero_regression_training_corpus(
        val_rows,
        suite_paths,
        min_protected_tasks=136,
        train_path_for_sentinel_check=m5_val_p,
    )
    m5_val_p.write_text("".join(json.dumps(r) + "\n" for r in val_rows), encoding="utf-8")

    # 3. Qwen4-35B-A3B (`Sushi --lora`) 96-row text-only (`[P2-3]`) balanced zero-regression corpus + 6-row val split
    q4_pool_text_only = [r for r in ds_pool_clean if _is_qwen4_text_only_row(r)]
    q4_all = _select_balanced_cached_rows(
        micro24_rows=[r for r in q4_pool_text_only if str(r.get("id") or "").startswith("micro_msl_")],
        base_stage_rows=q4_pool_text_only,
        univ_stage_rows=[],
        target_total=102,
        seed=20261228,
    )
    q4_train_rows = q4_all[:96]
    q4_val_rows = q4_all[96:102]
    q4_train_p = out_dir / "qwen4_zero_reg_96_train.jsonl"
    q4_val_p = out_dir / "qwen4_zero_reg_val.jsonl"
    q4_fw = verify_zero_regression_training_corpus(
        q4_train_rows + q4_val_rows,
        suite_paths,
        min_protected_tasks=136,
        train_path_for_sentinel_check=q4_train_p,
    )
    q4_train_p.write_text("".join(json.dumps(r) + "\n" for r in q4_train_rows), encoding="utf-8")
    q4_val_p.write_text("".join(json.dumps(r) + "\n" for r in q4_val_rows), encoding="utf-8")

    # 4. Stage-A Unsealed Stratified Dev Gate (`16` unsealed Metal 3.1 + Metal 4.0 tasks strictly disjoint from train & holdouts!)
    used_train_stems = {
        canonical_task_stem(str(r.get("task_id") or r.get("id") or ""))
        for r in (*ds_rows, *m5_rows, *q4_all)
    }
    protected_stems = set()
    for sp in suite_paths:
        for r in _load_jsonl(sp):
            protected_stems.add(canonical_task_stem(str(r.get("task_id") or r.get("id") or "")))

    unsealed_m3 = [
        r for r in _load_jsonl(scratch_dir / "stage2_metal/train_m3_398.jsonl")
        if canonical_task_stem(str(r.get("task_id") or "")) not in (used_train_stems | protected_stems)
    ]
    unsealed_m4 = [
        r for r in _load_jsonl(scratch_dir / "stage2_metal/train_m4_69.jsonl")
        if canonical_task_stem(str(r.get("task_id") or "")) not in (used_train_stems | protected_stems)
    ]
    rng_dev = random.Random(314159)
    rng_dev.shuffle(unsealed_m3)
    rng_dev.shuffle(unsealed_m4)
    stage_a_dev = unsealed_m3[:8] + unsealed_m4[:8]
    stage_a_p = out_dir / "stage_a_unsealed_dev16.jsonl"
    stage_a_p.write_text("".join(json.dumps(r) + "\n" for r in stage_a_dev), encoding="utf-8")

    def _summarize_mix(rows: list[dict[str, Any]]) -> dict[str, Any]:
        doms = Counter(str(r.get("domain") or r.get("xray_domain") or "?") for r in rows)
        turns = Counter(int(r.get("turns") or (2 if len(r.get("messages", [])) >= 5 else 1)) for r in rows)
        return {"rows": len(rows), "turns": dict(turns), "domains": dict(doms)}

    manifest = {
        "ok": True,
        "ds1214": {"train_jsonl": str(ds_train_p), "mix": _summarize_mix(ds_rows), "firewall": ds_fw},
        "mistral5": {"train_jsonl": str(m5_train_p), "val_jsonl": str(m5_val_p), "mix": _summarize_mix(m5_rows), "firewall": m5_fw},
        "qwen4": {"train_jsonl": str(q4_train_p), "val_jsonl": str(q4_val_p), "mix": _summarize_mix(q4_train_rows), "firewall": q4_fw},
        "stage_a_unsealed_dev16": {
            "path": str(stage_a_p),
            "tasks": len(stage_a_dev),
            "m3_tasks": len(unsealed_m3[:8]),
            "m4_tasks": len(unsealed_m4[:8]),
            "task_ids": [str(r.get("task_id")) for r in stage_a_dev],
        },
    }
    (out_dir / "zero_regression_corpora_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def launch_m5_and_studio_zero_regression_workers(
    scratch_dir: Path,
    *,
    m5_host: str,
    studio_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
) -> dict[str, Any]:
    """Sync Zero-Regression code to M5 Max & Mac Studio, verify live Metal GPU pytest on M5 Max,
    and immediately start detached cooperative Zero-Regression Clean-Stock LoopSFT on 128 GB M5 Max
    + detached Studio parallel eval/Qwen4 probe!"""
    manifest_p = scratch_dir / "zero_regression_v1/zero_regression_corpora_manifest.json"
    if not manifest_p.is_file():
        prepare_zero_regression_corpora(scratch_dir)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    # 1. Sync updated LayerStream (`src/`, `scripts/`, `tests/test_zero_regression_kl_and_pareto.py`) & `mlx-stq-trainer/src/exl3_mlx/loop_sft.py` to M5 Max
    _log("m5-sync", f"Syncing Zero-Regression KL Anchor & Pareto Gate to 128 GB M5 Max ({m5_host})...")
    for sub in ("src", "scripts"):
        subprocess.run(
            ["rsync", "-az", "--exclude", "__pycache__", f"{REPO_ROOT / sub}/", f"{m5_host}:experiments/layerstream/{sub}/"],
            check=True,
            timeout=90,
        )
    subprocess.run(
        [
            "scp", "-q",
            str(REPO_ROOT / "tests/test_zero_regression_kl_and_pareto.py"),
            f"{m5_host}:experiments/layerstream/tests/test_zero_regression_kl_and_pareto.py",
        ],
        check=True,
        timeout=30,
    )
    local_stq_loop = Path.home() / "experiments/mlx-stq-trainer/src/exl3_mlx/loop_sft.py"
    if local_stq_loop.is_file():
        subprocess.run(
            ["scp", "-q", str(local_stq_loop), f"{m5_host}:experiments/mlx-stq-trainer/src/exl3_mlx/loop_sft.py"],
            check=True,
            timeout=30,
        )

    # 2. Run live Metal GPU `test_zero_regression_kl_and_pareto.py` on M5 Max + inspect M5 Max active processes & Qwen4 pack!
    m5_preflight_py = r"""
import json, subprocess
from pathlib import Path

home = Path.home()
ls = home / "experiments/layerstream"
py = str(ls / ".venv/bin/python")
pt = subprocess.run(
    [py, "-m", "pytest", "-q", "tests/test_zero_regression_kl_and_pareto.py"],
    cwd=str(ls),
    capture_output=True,
    text=True,
)
ps = subprocess.run(["ps", "-axo", "pid=,pcpu=,comm=,args="], capture_output=True, text=True).stdout
active = [
    ln.strip() for ln in ps.splitlines()
    if any(k in ln for k in ("sushi", "loop_sft_train", "run_stage_next", "layerstream"))
    and "grep" not in ln and "pytest" not in ln
][:15]
qwen4_cands = [
    str(p) for p in (
        home / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw",
        home / ".sushi/models/beamster--Qwen4-35B-A3B-Sushi-STQ-4bpw",
        ls / "models/Qwen4-35B-A3B-Sushi-STQ-4bpw",
    ) if p.is_dir()
]
print(json.dumps({
    "pytest_rc": pt.returncode,
    "pytest_out": (pt.stdout + "\n" + pt.stderr).strip()[-600:],
    "active_procs_before": active,
    "qwen4_packs": qwen4_cands,
}))
"""
    m5_pre = _ssh_py(m5_host, m5_preflight_py, timeout=90, use_ml_venv=True)
    if m5_pre.get("pytest_rc") != 0:
        raise RuntimeError(f"Live Metal GPU pytest failed on M5 Max:\n{m5_pre.get('pytest_out')}")
    _log("m5-pytest", f"Live Metal GPU pytest on 128 GB M5 Max PASSED: {m5_pre.get('pytest_out')}")

    # 3. Push 7-suite-verified 120-row DS1214 Zero-Regression corpus & launch detached cooperative Clean-Stock + kl_on_all LoopSFT on M5 Max!
    m5_zr_root = "/Users/jasontitus/xray_ds1214_zero_reg_v1_m5"
    subprocess.run(["ssh", "-o", "BatchMode=yes", m5_host, f"mkdir -p {m5_zr_root}/data {m5_zr_root}/logs"], check=True, timeout=20)
    subprocess.run(
        ["scp", "-q", manifest["ds1214"]["train_jsonl"], f"{m5_host}:{m5_zr_root}/data/ds1214_zero_reg_120_train.jsonl"],
        check=True,
        timeout=30,
    )

    m5_launch_py = f"""
import json, subprocess, time
from pathlib import Path

root = Path({m5_zr_root!r})
done_p = root / "stage4_balanced_run/ZEROREG_V1_COMPLETE.json"
ps = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout
pids = [
    int(l.strip().split(None, 1)[0])
    for l in ps.splitlines()
    if "m5_stage4_cooperative_loop_sft_train.py" in l and {m5_zr_root!r} in l
]
s4_root = "/Users/jasontitus/xray_ds1214_stage4_m5"
s9_root = "/Users/jasontitus/xray_ds1214_stage9_mastery240_m5"
py_bin = "/Users/jasontitus/experiments/layerstream/.venv/bin/python"

if not done_p.is_file() and not pids:
    cmd = [
        py_bin, "-u",
        "/Users/jasontitus/experiments/layerstream/scripts/m5_stage4_cooperative_loop_sft_train.py",
        "--py-bin", py_bin,
        "--clean-train-jsonl", f"{{root}}/data/ds1214_zero_reg_120_train.jsonl",
        "--root", str(root),
        "--from-clean-stock",
        "--kl-on-all",
        "--kl-stride", "1",
        "--ret-frac", "0.25",
        "--lam-kl", "0.10",
        "--lora-lr", "1.1e-5",
        "--steps", "36",
        "--rows-per-step", "4",
        "--ckpt-every", "12",
        "--stage-tag", "zeroreg_v1",
        "--clean-stock-wiseft-alphas", "0.20,0.30,0.45,0.65",
        "--start-floor-gb", "20.0",
        "--stop-floor-gb", "18.0",
        "--lock-job", "m5-ds1214-zeroreg-v1",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_micro12_msl_m5/entries_stage4_balanced",
        "--existing-entry-root", f"{{s9_root}}/entries_stage4_balanced",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_stage8_universal_hybrid_m5/entries_stage4_balanced",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_stage7_ane_mastery_m5/entries_stage4_balanced",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_stage6_purified_m5/entries_stage4_balanced",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_stage5_m5/entries_stage4_balanced",
        "--existing-entry-root", f"{{s4_root}}/entries_stage4_balanced",
        "--holdout-bench-jsonl", f"{{s4_root}}/holdouts/all_sealed_holdouts_code_only.jsonl",
        "--holdout-jsonl", f"{{s4_root}}/holdouts/dev40_panel.jsonl",
        "--holdout-jsonl", f"{{s4_root}}/holdouts/val_m4_20.jsonl",
        "--holdout-jsonl", f"{{s4_root}}/holdouts/val_m3_36.jsonl",
        "--holdout-jsonl", f"{{s4_root}}/holdouts/val_holdout_cpu_xray_12.jsonl",
        "--holdout-jsonl", f"{{s9_root}}/holdouts/holdout_anemll_nax_apple7_12.jsonl",
        "--holdout-jsonl", f"{{s9_root}}/holdouts/holdout_ane_hybrid_8.jsonl",
        "--holdout-jsonl", f"{{s9_root}}/holdouts/holdout_universal_hybrid_8.jsonl",
    ]
    lf = (root / "logs/supervisor.log").open("a", encoding="utf-8")
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    pids = [p.pid]
    time.sleep(3.0)

st_p = root / "logs/live_status.json"
st = json.loads(st_p.read_text()) if st_p.is_file() else {{}}
sup_tail = (root / "logs/supervisor.log").read_text(errors="replace")[-800:] if (root / "logs/supervisor.log").is_file() else ""
print(json.dumps({{"done": done_p.is_file(), "pids": pids, "live_status": st, "supervisor_tail": sup_tail}}))
"""
    # Ensure `m5_stage4_cooperative_loop_sft_train.py` forwards `--from-clean-stock`, `--kl-on-all`, `--kl-stride`, `--ret-frac`, `--clean-stock-wiseft-alphas`!
    m5_launch = _ssh_py(m5_host, m5_launch_py, timeout=45, use_ml_venv=True)

    # 4. Also check 128 GB Mac Studio M1 Ultra status & Qwen4 pack availability!
    studio_probe_py = r"""
import json, subprocess
from pathlib import Path
home = Path.home()
ps = subprocess.run(["ps", "-axo", "pid=,pcpu=,comm=,args="], capture_output=True, text=True).stdout
active = [
    ln.strip() for ln in ps.splitlines()
    if any(k in ln for k in ("sushi", "layerstream")) and "grep" not in ln
][:15]
qwen4_cands = [
    str(p) for p in (
        home / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw",
        home / ".sushi/models/beamster--Qwen4-35B-A3B-Sushi-STQ-4bpw",
    ) if p.is_dir()
]
models_ls = [str(p.relative_to(home / ".sushi/models")) for p in sorted((home / ".sushi/models").glob("*/*"))] if (home / ".sushi/models").is_dir() else []
print(json.dumps({"active_procs": active, "qwen4_packs": qwen4_cands, "sushi_models": models_ls[:20]}))
"""
    studio_info = _ssh_py(studio_host, studio_probe_py, timeout=30)

    local_q4 = [
        str(p) for p in (
            Path.home() / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw",
            Path.home() / ".sushi/models/beamster--Qwen4-35B-A3B-Sushi-STQ-4bpw",
            REPO_ROOT / "models/Qwen4-35B-A3B-Sushi-STQ-4bpw",
        ) if p.is_dir()
    ]

    return {
        "ok": True,
        "m5_preflight": m5_pre,
        "m5_zero_reg_launch": m5_launch,
        "studio_probe": studio_info,
        "local_m2_qwen4_packs": local_q4,
    }


def deploy_sushi_qwen4_lora_across_3macs(
    scratch_dir: Path,
    *,
    m5_host: str,
    studio_host: str,
) -> dict[str, Any]:
    """Build Gate-2 PASS `Sushi + PR #1604 + Generalized Cooler --lora` (`Qwen4` + `Mistral 5` + shared `Linear.applyWithLora`)
    on M5 Max (`-Dcpu=native` + `-Dcpu=apple_m1`), run live Metal GPU `qwen4_lora` + `mistral5_lora` parity & 0-late-PSO tests,
    and atomically install `~/.local/bin/sushi` across all 3 Macs without disturbing active `sushi --serve` processes."""
    wt_src = scratch_dir / "sushi_pr_worktree"
    if not (wt_src / "src/qwen4/qwen4_lora.zig").is_file() or not (wt_src / "src/mistral5/mistral5_lora.zig").is_file():
        raise FileNotFoundError(f"Missing Generalized --lora source tree at {wt_src}")

    _log("sushi-gen-lora", f"Syncing Sushi + PR #1604 + Generalized Cooler --lora source tree to {m5_host}:/tmp/sushi_gen_lora_src...")
    subprocess.run(
        [
            "rsync", "-az", "--delete",
            "--exclude", ".git",
            "--exclude", "zig-out*",
            "--exclude", ".zig-cache*",
            f"{wt_src}/",
            f"{m5_host}:/tmp/sushi_gen_lora_src/",
        ],
        check=True,
        timeout=120,
    )

    m5_build_py = r"""
import glob, json, os, plistlib, shutil, subprocess
from pathlib import Path

home = Path.home()
srepo = home / "experiments/sushi"
src_dir = Path("/tmp/sushi_gen_lora_src")

plists = sorted(glob.glob("/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/ToolchainInfo.plist"))
tc_id = plistlib.loads(Path(plists[-1]).read_bytes())["Identifier"] if plists else ""
menv = os.environ.copy()
menv["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{home / '.local/bin'}:{menv.get('PATH', '')}"
menv["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
if tc_id:
    menv["TOOLCHAINS"] = f"{tc_id} com.apple.dt.toolchain.XcodeDefault"

if (srepo / ".zig-toolchain").exists() and not (src_dir / ".zig-toolchain").exists():
    os.symlink(str(srepo / ".zig-toolchain"), str(src_dir / ".zig-toolchain"))

zig_bin = str(src_dir / ".zig-toolchain/zig") if (src_dir / ".zig-toolchain/zig").is_file() else (shutil.which("zig", path=menv["PATH"]) or "/opt/homebrew/bin/zig")
tag = "z20261227-pr1604-genlora"
dest_m5 = home / f".local/share/sushi/v2.0.0-head-{tag}"
dest_m1u = home / f".local/share/sushi/v2.0.0-head-{tag}-apple_m1"

for dst, cpu_flag in ((dest_m5, "native"), (dest_m1u, "apple_m1")):
    if not (dst / "bin/sushi").is_file():
        if dst.exists():
            shutil.rmtree(dst)
        subprocess.run(
            ["nice", "-n", "15", zig_bin, "build", "-Doptimize=ReleaseFast", f"-Dcpu={cpu_flag}", "-Dgit-sha=genlora+pr1604", "--prefix", str(dst)],
            cwd=str(src_dir), env=menv, check=True, capture_output=True, text=True, timeout=600,
        )

# Run live Metal GPU `qwen4_lora` + `mistral5_lora` parity & 0-late-PSO tests under `nice -n 15` (< 15 MB synthetic GPU fixtures!)
test_q4 = subprocess.run(
    ["nice", "-n", "15", zig_bin, "build", "test", "-Dmodel=qwen4", "-Dtest-step=test-qwen", "-Dtest-filter=qwen4_lora"],
    cwd=str(src_dir), env=menv, capture_output=True, text=True, timeout=240,
)
if test_q4.returncode != 0:
    raise RuntimeError(f"Live Metal GPU qwen4_lora test failed ({test_q4.returncode}):\n{test_q4.stdout}\n{test_q4.stderr}")

test_m5 = subprocess.run(
    ["nice", "-n", "15", zig_bin, "build", "test", "-Dmodel=mistral5", "-Dtest-step=test-mistral5", "-Dtest-filter=mistral5_lora"],
    cwd=str(src_dir), env=menv, capture_output=True, text=True, timeout=240,
)
if test_m5.returncode != 0:
    raise RuntimeError(f"Live Metal GPU mistral5_lora test failed ({test_m5.returncode}):\n{test_m5.stdout}\n{test_m5.stderr}")

(home / ".local/bin").mkdir(parents=True, exist_ok=True)
tmp_l = home / ".local/bin/.sushi.tmp"
if tmp_l.exists() or tmp_l.is_symlink():
    tmp_l.unlink()
os.symlink(str(dest_m5 / "bin/sushi"), str(tmp_l))
os.replace(str(tmp_l), str(home / ".local/bin/sushi"))

subprocess.run(["ssh", "-o", "BatchMode=yes", "__STUDIO_HOST__", f"mkdir -p '$HOME/.local/share/sushi/v2.0.0-head-{tag}' '$HOME/.local/bin'"], check=True)
subprocess.run(["rsync", "-az", "--delete", f"{dest_m1u}/", f"__STUDIO_HOST__:.local/share/sushi/v2.0.0-head-{tag}/"], check=True, timeout=90)
subprocess.run(["ssh", "-o", "BatchMode=yes", "__STUDIO_HOST__", f"codesign -s - --force '$HOME/.local/share/sushi/v2.0.0-head-{tag}/bin/sushi' >/dev/null 2>&1 || true; ln -sfn '$HOME/.local/share/sushi/v2.0.0-head-{tag}/bin/sushi' '$HOME/.local/bin/sushi'"], check=True)

m5_ver = subprocess.run([str(dest_m5 / "bin/sushi"), "--version"], capture_output=True, text=True, check=True).stdout.strip()
st_help = subprocess.run(["ssh", "-o", "BatchMode=yes", "__STUDIO_HOST__", f"$HOME/.local/share/sushi/v2.0.0-head-{tag}/bin/sushi --help"], capture_output=True, text=True, check=True).stdout
print(json.dumps({
    "ok": True,
    "tag": tag,
    "m5_version": m5_ver,
    "live_metal_qwen4_lora_test_rc": test_q4.returncode,
    "live_metal_mistral5_lora_test_rc": test_m5.returncode,
    "studio_has_lora_flag": "--lora" in st_help,
}))
""".replace("__STUDIO_HOST__", studio_host)

    _log("sushi-gen-lora", "Compiling ReleaseFast Sushi + Generalized Cooler --lora & running live Metal GPU qwen4_lora + mistral5_lora tests...")
    info = _ssh_py(m5_host, m5_build_py, timeout=900)
    tag = info["tag"]
    local_dest = Path.home() / f".local/share/sushi/v2.0.0-head-{tag}"
    local_dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-az", "--delete", f"{m5_host}:.local/share/sushi/v2.0.0-head-{tag}-apple_m1/", f"{local_dest}/"],
        check=True,
        timeout=90,
    )
    subprocess.run(["codesign", "-s", "-", "--force", str(local_dest / "bin/sushi")], capture_output=True, check=False)
    from run_mistral5_stage5_nax_ane_pipeline import atomic_set_sushi_symlink

    atomic_set_sushi_symlink((local_dest / "bin/sushi").resolve())
    info["m2_version"] = subprocess.run([str(local_dest / "bin/sushi"), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    rec_p = scratch_dir / "zero_regression_v1/generalized_sushi_lora_fleet_deploy_receipt.json"
    rec_p.parent.mkdir(parents=True, exist_ok=True)
    rec_p.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    _log("sushi-gen-lora", f"Sushi + Generalized Cooler --lora deployed across M5 Max, Mac Studio, & M2 Max: {json.dumps(info)}")
    return info


def score_completed_m2_mistral5_winner_eval(
    scratch_dir: Path,
    *,
    m5_host: str,
) -> dict[str, Any]:
    """Score `v21_model_upgrades_eval/mistral5_winner_eval` (`val_m4_20` & `holdout_anemll_nax_apple7_12`) on M5 Max."""
    sys.path.insert(0, str(scratch_dir))
    from eval_stage_next_vs_baseline import score_val_m4_20_uncontended_on_m5_max
    from run_ane_mastery_training_both_adapters import (
        ensure_m5_sushi_yielded_for_scoring,
        load_kbench_jsonl,
    )

    m5_eval_dir = scratch_dir / "v21_model_upgrades_eval/mistral5_winner_eval"
    scored_p = m5_eval_dir / "mistral5_winner_full_scored_summary.json"
    if scored_p.is_file():
        return json.loads(scored_p.read_text(encoding="utf-8"))

    valm4_items = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    _log("score-m5-winner", "Scoring completed Mistral 5 Nano Clean-Stock WiSE-FT 0.45 rollouts uncontended on 128 GB M5 Max...")
    with ensure_m5_sushi_yielded_for_scoring(m5_host, "score_mistral5_winner_eval"):
        val_curve = score_val_m4_20_uncontended_on_m5_max(
            m5_eval_dir / "val_m4_20",
            arm_tag="mistral5_cleanstock_wiseft045_winner",
            task_ids=valm4_tids,
            m5_host=m5_host,
            val36_kbench_local=scratch_dir / "val36_kbench",
            k_max=4,
            margin=1.15,
        )
        h12_dir = m5_eval_dir / "holdout_anemll_nax_apple7_12"
        if (h12_dir / "rollouts.jsonl").is_file() and not (h12_dir / "holdout12_summary.json").is_file():
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"), "--out-dir", str(h12_dir), "--k", "4", "--score-only", "--score-host", m5_host],
                check=True,
            )

    summary = {
        "ok": True,
        "val_m4_20": val_curve,
        "holdout_anemll_nax_apple7_12": (
            json.loads((m5_eval_dir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
            if (m5_eval_dir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file()
            else None
        ),
        "holdout_ane_hybrid_8": (
            json.loads((m5_eval_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
            if (m5_eval_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file()
            else None
        ),
        "holdout_universal_hybrid_8": (
            json.loads((m5_eval_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
            if (m5_eval_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file()
            else None
        ),
    }
    scored_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _log("score-m5-winner", f"Scored Mistral 5 Nano Clean-Stock WiSE-FT 0.45 -> {scored_p}")
    return summary


def _build_task_outcomes_from_kbench_suite_dir(
    suite_dir: Path,
    task_ids: list[str],
    *,
    margin: float = 1.15,
    domain_slice: str = "metal4_nax",
) -> dict[str, Any]:
    """Convert a scored `kbench` suite folder (`pass1`, `repair_v2`, `k4_extra`) into `TaskOutcome` records."""
    from layerstream.zero_regression_gate import TaskOutcome, canonical_kernel_fingerprint

    scores_by_sub: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    gens_by_sub: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for sub in ("pass1", "repair_v2", "k4_extra"):
        smap: dict[tuple[str, int], dict[str, Any]] = {}
        sp = suite_dir / sub / "scores.jsonl"
        if sp.is_file():
            for ln in sp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    smap[(str(r["task_id"]), int(r.get("sample_idx", 0)))] = r
        scores_by_sub[sub] = smap

        gmap: dict[tuple[str, int], dict[str, Any]] = {}
        gp = suite_dir / sub / "generations.jsonl"
        if gp.is_file():
            for ln in gp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    g = json.loads(ln)
                    gmap[(str(g["task_id"]), int(g.get("sample_idx", 0)))] = g
        gens_by_sub[sub] = gmap

    outcomes: dict[str, TaskOutcome] = {}
    for tid in task_ids:
        p1_s = scores_by_sub["pass1"].get((tid, 0)) or {}
        p1_g = gens_by_sub["pass1"].get((tid, 0)) or {}
        p1_st = str(p1_s.get("status") or "")
        p1_sp = float(p1_s.get("speedup") or p1_s.get("speedup_x") or p1_s.get("median_speedup_x") or 0.0)
        p1_min_ok = float(p1_s["min_speedup"]) >= 0.95 if p1_s.get("min_speedup") is not None else True
        p1_int_ok = not p1_s.get("infra_error") and p1_s.get("integrity_verdict") in (None, "ok")
        p1_comp = (p1_st in ("correct", "incorrect", "compile_ok", "verified_fast") or bool(p1_s.get("compile_ok"))) and not p1_s.get("infra_error")
        p1_corr = (p1_st in ("correct", "verified_fast") or bool(p1_s.get("correct"))) and p1_int_ok
        p1_fast = p1_corr and p1_sp >= margin and p1_min_ok
        p1_cap = str(p1_g.get("finish_reason") or "") == "length"
        p1_parse = p1_st == "parse_error"
        p1_sha = canonical_kernel_fingerprint(str(p1_g.get("visible_answer") or ""))

        # Aggregate best over pass1 + repair_v2 + k4_extra (samples 0..3)
        cands_k4: list[tuple[dict[str, Any], dict[str, Any]]] = [(p1_s, p1_g)]
        if (tid, 0) in scores_by_sub["repair_v2"]:
            cands_k4.append((scores_by_sub["repair_v2"][(tid, 0)], gens_by_sub["repair_v2"].get((tid, 0)) or {}))
        for s_idx in range(1, 4):
            if (tid, s_idx) in scores_by_sub["k4_extra"]:
                cands_k4.append((scores_by_sub["k4_extra"][(tid, s_idx)], gens_by_sub["k4_extra"].get((tid, s_idx)) or {}))

        k4_comp = False
        k4_corr = False
        k4_fast = False
        k4_best_sp = 0.0
        k4_best_sha = ""
        k4_any_cap = False
        k4_all_parse = True
        for sc, gn in cands_k4:
            st_c = str(sc.get("status") or "")
            sp_c = float(sc.get("speedup") or sc.get("speedup_x") or sc.get("median_speedup_x") or 0.0)
            min_ok_c = float(sc["min_speedup"]) >= 0.95 if sc.get("min_speedup") is not None else True
            int_ok_c = not sc.get("infra_error") and sc.get("integrity_verdict") in (None, "ok")
            comp_c = (st_c in ("correct", "incorrect", "compile_ok", "verified_fast") or bool(sc.get("compile_ok"))) and not sc.get("infra_error")
            corr_c = (st_c in ("correct", "verified_fast") or bool(sc.get("correct"))) and int_ok_c
            fast_c = corr_c and sp_c >= margin and min_ok_c
            k4_comp = k4_comp or comp_c
            k4_corr = k4_corr or corr_c
            if st_c != "parse_error":
                k4_all_parse = False
            if str(gn.get("finish_reason") or "") == "length":
                k4_any_cap = True
            if fast_c and sp_c >= k4_best_sp:
                k4_fast = True
                k4_best_sp = sp_c
                k4_best_sha = canonical_kernel_fingerprint(str(gn.get("visible_answer") or ""))
            elif corr_c and not k4_fast and sp_c >= k4_best_sp:
                k4_best_sp = sp_c
                k4_best_sha = canonical_kernel_fingerprint(str(gn.get("visible_answer") or ""))

        outcomes[tid] = TaskOutcome(
            task_id=tid,
            domain_slice=domain_slice,
            k1_compile_ok=p1_comp,
            k1_correct=p1_corr,
            k1_verified_fast=p1_fast,
            k1_pass_to_cap=p1_cap and not p1_corr,
            k1_parse_error=p1_parse,
            k1_speedup_x=p1_sp,
            k1_kernel_sha256=p1_sha,
            k4_compile_ok=k4_comp,
            k4_correct=k4_corr,
            k4_verified_fast=k4_fast,
            k4_pass_to_cap=k4_any_cap and not k4_corr,
            k4_parse_error=k4_all_parse and not k4_comp,
            k4_speedup_x=k4_best_sp,
            k4_kernel_sha256=k4_best_sha,
        )
    return outcomes


def _track_m5_ds1214_zero_reg_and_pareto_eval(
    scratch_dir: Path,
    *,
    m5_host: str,
    studio_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
    ds_winner_box: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Wait for M5 Max `xray_ds1214_zero_reg_v1_m5` training, run Stage-A `regressions == 0` Pareto WiSE-FT sweep
    on the 5-question development probe, and evaluate winning `alpha*` across full comparative suites."""
    sys.path.insert(0, str(scratch_dir))
    from eval_stage_next_vs_baseline import (
        generate_kbench_suite_with_repair,
        score_val_m4_20_uncontended_on_m5_max,
    )
    from layerstream.zero_regression_gate import select_pareto_optimal_wiseft_alpha
    from pull_beamster_ds1214_and_prepare_eval import boot_latest_sushi_ds1214
    from run_ane_mastery_training_both_adapters import (
        ensure_m5_sushi_yielded_for_scoring,
        load_kbench_jsonl,
    )
    from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi
    from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS
    from run_universal_hybrid_stage7_stage8_both_adapters import cross_process_bench_hosts_lock

    out_dir = scratch_dir / "zero_regression_v1/ds1214_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    _update_host_progress(scratch_dir, "128GB_M5_Max", "scoring_mistral5_w45", "Scoring completed task-15651 Mistral 5 WiSE-FT 0.45 rollouts")
    m5_w45_scored = score_completed_m2_mistral5_winner_eval(scratch_dir, m5_host=m5_host)

    rep_p = out_dir / "ds1214_zero_regression_report.json"
    if rep_p.is_file():
        cached_ds = json.loads(rep_p.read_text(encoding="utf-8"))
        cached_ds["mistral5_cleanstock_wiseft045_scored"] = m5_w45_scored
        if ds_winner_box is not None:
            ds_winner_box["event"].set()
        return cached_ds
    _update_host_progress(scratch_dir, "128GB_M5_Max", "ds1214_train_harvest", "Checking/resuming xray_ds1214_zero_reg_v1_m5")

    m5_zr_root = "/Users/jasontitus/xray_ds1214_zero_reg_v1_m5"
    reclaim_and_resume_py = f"""
import glob, json, shutil, subprocess, time
from pathlib import Path

root = Path({m5_zr_root!r})
done_p = root / "stage4_balanced_run/ZEROREG_V1_COMPLETE.json"
ps = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout
pids = [int(l.strip().split(None, 1)[0]) for l in ps.splitlines() if "m5_stage4_cooperative_loop_sft_train.py" in l and {m5_zr_root!r} in l]
reclaimed_bytes = 0

if not done_p.is_file() and not pids:
    # Reclaim our own temporary /tmp Zig build dir & superseded intermediate step checkpoints (`ckpt_step_*` only; NEVER final_bundle or entries!)
    for p_str in ["/tmp/sushi_qwen4_lora_src", *glob.glob("/tmp/h12_sc_*")]:
        p = Path(p_str)
        if p.exists():
            try:
                sz = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
                reclaimed_bytes += sz
            except Exception:
                pass
    for stg in ("stage4", "stage5", "stage6_purified", "stage7_ane_mastery", "stage8_universal_hybrid"):
        ck_root = Path(f"/Users/jasontitus/xray_ds1214_{{stg}}_m5/stage4_balanced_run/checkpoints")
        if ck_root.is_dir():
            for ck in sorted(ck_root.glob("ckpt_step_*")):
                if ck.is_dir():
                    sz = sum(f.stat().st_size for f in ck.rglob("*") if f.is_file())
                    shutil.rmtree(ck, ignore_errors=True)
                    reclaimed_bytes += sz
    free_gib = round(shutil.disk_usage(str(Path.home())).free / (1024**3), 2)
    st_p = root / "logs/live_status.json"
    if st_p.is_file():
        st_p.unlink(missing_ok=True)
    s4_root = "/Users/jasontitus/xray_ds1214_stage4_m5"
    s9_root = "/Users/jasontitus/xray_ds1214_stage9_mastery240_m5"
    py_bin = "/Users/jasontitus/experiments/layerstream/.venv/bin/python"
    cmd = [
        py_bin, "-u",
        "/Users/jasontitus/experiments/layerstream/scripts/m5_stage4_cooperative_loop_sft_train.py",
        "--py-bin", py_bin,
        "--clean-train-jsonl", f"{{root}}/data/ds1214_zero_reg_120_train.jsonl",
        "--root", str(root),
        "--from-clean-stock",
        "--kl-on-all",
        "--kl-stride", "1",
        "--ret-frac", "0.25",
        "--lam-kl", "0.10",
        "--lora-lr", "1.1e-5",
        "--steps", "36",
        "--rows-per-step", "4",
        "--ckpt-every", "18",
        "--stage-tag", "zeroreg_v1",
        "--clean-stock-wiseft-alphas", "0.20,0.30,0.45,0.65",
        "--start-floor-gb", "14.0",
        "--stop-floor-gb", "12.0",
        "--lock-job", "m5-ds1214-zeroreg-v1",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_micro12_msl_m5/entries_stage4_balanced",
        "--existing-entry-root", f"{{s9_root}}/entries_stage4_balanced",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_stage8_universal_hybrid_m5/entries_stage4_balanced",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_stage7_ane_mastery_m5/entries_stage4_balanced",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_stage6_purified_m5/entries_stage4_balanced",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_stage5_m5/entries_stage4_balanced",
        "--existing-entry-root", f"{{s4_root}}/entries_stage4_balanced",
        "--holdout-bench-jsonl", f"{{s4_root}}/holdouts/all_sealed_holdouts_code_only.jsonl",
        "--holdout-jsonl", f"{{s4_root}}/holdouts/dev40_panel.jsonl",
        "--holdout-jsonl", f"{{s4_root}}/holdouts/val_m4_20.jsonl",
        "--holdout-jsonl", f"{{s4_root}}/holdouts/val_m3_36.jsonl",
        "--holdout-jsonl", f"{{s4_root}}/holdouts/val_holdout_cpu_xray_12.jsonl",
        "--holdout-jsonl", f"{{s9_root}}/holdouts/holdout_anemll_nax_apple7_12.jsonl",
        "--holdout-jsonl", f"{{s9_root}}/holdouts/holdout_ane_hybrid_8.jsonl",
        "--holdout-jsonl", f"{{s9_root}}/holdouts/holdout_universal_hybrid_8.jsonl",
    ]
    lf = (root / "logs/supervisor.log").open("a", encoding="utf-8")
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    pids = [p.pid]
    time.sleep(2.0)
else:
    free_gib = round(shutil.disk_usage(str(Path.home())).free / (1024**3), 2)
print(json.dumps({{"done": done_p.is_file(), "pids": pids, "reclaimed_gib": round(reclaimed_bytes / (1024**3), 2), "free_gib": free_gib}}))
"""
    resumed_info = _ssh_py(m5_host, reclaim_and_resume_py, timeout=60)
    _log("ds1214-zeroreg", f"M5 Max DS1214 Zero-Reg precheck/resume: {resumed_info}")
    poll_py = f"""
import json, subprocess
from pathlib import Path
root = Path({m5_zr_root!r})
done_p = root / "stage4_balanced_run/ZEROREG_V1_COMPLETE.json"
st_p = root / "logs/live_status.json"
ps = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout
pids = [int(l.strip().split(None, 1)[0]) for l in ps.splitlines() if "m5_stage4_cooperative_loop_sft_train.py" in l and {m5_zr_root!r} in l]
st = json.loads(st_p.read_text()) if st_p.is_file() else {{}}
done_obj = json.loads(done_p.read_text()) if done_p.is_file() else None
print(json.dumps({{"done": done_p.is_file(), "pids": pids, "st": st, "done_obj": done_obj}}))
"""
    last_detail = ""
    done_obj: dict[str, Any] = {}
    while True:
        c = _ssh_py(m5_host, poll_py, timeout=30)
        if c.get("done"):
            done_obj = c.get("done_obj") or {}
            _log("ds1214-zeroreg", f"M5 Max DS1214 Zero-Regression Clean-Stock LoopSFT COMPLETE: {done_obj.get('clean_stock_wiseft_exports')}")
            break
        det = str((c.get("st") or {}).get("detail") or "starting")
        if det != last_detail:
            last_detail = det
            _log("ds1214-zeroreg", f"M5 Max DS1214 Zero-Reg live: {det}")
        if (c.get("st") or {}).get("phase") == "ERROR" or (not c.get("pids") and not c.get("done")):
            tail = _ssh_py(
                m5_host,
                f"from pathlib import Path; import json; p=Path({m5_zr_root!r})/'logs/supervisor.log'; print(json.dumps({{'tail': p.read_text(errors='replace')[-2000:] if p.is_file() else ''}}))",
                timeout=20,
            ).get("tail", "")
            raise RuntimeError(f"M5 Max DS1214 Zero-Reg trainer stopped unexpectedly ({c}):\n{tail}")
        time.sleep(25.0)

    cs_exports: dict[str, str] = dict(done_obj.get("clean_stock_wiseft_exports") or {})
    valm4_items = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
    probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_tids = [str(it["task_id"]) for it in probe_items]

    # Build Stock 5Q baseline outcomes from cached Stock val_m4_20 (`v21_model_upgrades_eval/ds1214_stock_with_xray_v21/val_m4_20` or `stock_latest_2p7bpw`)
    stock_5q_dir = out_dir / "probe5q_stock_000"
    if not (stock_5q_dir / "pass1/scores.jsonl").is_file():
        src_st = scratch_dir / "ds1214_beamster_latest_2p7bpw_eval/stock_latest_2p7bpw/val_m4_20"
        if not (src_st / "pass1/generations.jsonl").is_file():
            for cand_d in sorted(scratch_dir.glob("**/stock_latest_2p7bpw/val_m4_20")):
                if (cand_d / "pass1/generations.jsonl").is_file():
                    src_st = cand_d
                    break
        if (src_st / "pass1/generations.jsonl").is_file():
            if stock_5q_dir.exists():
                shutil.rmtree(stock_5q_dir)
            shutil.copytree(src_st, stock_5q_dir)
            with ensure_m5_sushi_yielded_for_scoring(m5_host, "ds1214_stock_5q_ref"):
                score_val_m4_20_uncontended_on_m5_max(
                    stock_5q_dir,
                    arm_tag="ds1214_stock_5q_ref",
                    task_ids=probe_tids,
                    m5_host=m5_host,
                    val36_kbench_local=scratch_dir / "val36_kbench",
                    k_max=4,
                    margin=1.15,
                )
    stock_5q_outcomes = _build_task_outcomes_from_kbench_suite_dir(stock_5q_dir, probe_tids, margin=1.15)

    # Sweep Clean-Stock WiSE-FT alphas {0.20, 0.30, 0.45} on 5Q probe and enforce `hard_regressions == 0`!
    alpha_outcomes: dict[float, dict[str, Any]] = {}
    alpha_curves_5q: dict[str, Any] = {}
    for a_str in ("0.20", "0.30", "0.45"):
        bpath = cs_exports.get(a_str)
        if not bpath:
            continue
        a_val = float(a_str)
        adir = out_dir / f"probe5q_alpha_{a_str.replace('.', '')}"
        if not ((adir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (adir / "k4_extra/generations.jsonl").open()) >= 13):
            m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_zr_5q.pid", "/tmp/sushi_m5_ds_zr_5q.log", True)
            try:
                generate_kbench_suite_with_repair(
                    items=probe_items,
                    suite_dir=adir,
                    suite_name="val_m4_20_probe5",
                    arm_tag=f"ds1214_zr_a{a_str}",
                    api_base=m5_a,
                    served_model=m5_m,
                    m5_host=m5_host,
                    metal_std="metal4.0",
                    k_max=4,
                    max_workers=3,
                    reasoning_budget_tokens=1536,
                )
            finally:
                stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_zr_5q.pid", 50549)
                time.sleep(2.0)
        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"ds1214_zr_5q_{a_str}"):
            alpha_curves_5q[a_str] = score_val_m4_20_uncontended_on_m5_max(
                adir,
                arm_tag=f"ds1214_zr_a{a_str}",
                task_ids=probe_tids,
                m5_host=m5_host,
                val36_kbench_local=scratch_dir / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
        alpha_outcomes[a_val] = _build_task_outcomes_from_kbench_suite_dir(adir, probe_tids, margin=1.15)

    pareto_sel = select_pareto_optimal_wiseft_alpha(stock_5q_outcomes, alpha_outcomes, speedup_margin=1.15)
    _log("ds1214-pareto", f"DS1214 Zero-Regression Pareto WiSE-FT selection: promoted={pareto_sel['promoted']} alpha*={pareto_sel['selected_alpha']}")
    _update_host_progress(scratch_dir, "128GB_M5_Max", "ds1214_winner_eval", f"promoted={pareto_sel['promoted']} alpha*={pareto_sel['selected_alpha']}")

    # Evaluate selected winner across `val_m4_20`, `dev40`, `holdout_ane_hybrid_8`, and `holdout_universal_hybrid_8`!
    win_alpha = float(pareto_sel["selected_alpha"])
    win_key = f"{win_alpha:.2f}"
    win_bundle = cs_exports.get(win_key) if pareto_sel["promoted"] else None
    full_eval: dict[str, Any] = {}
    if win_bundle:
        wdir = out_dir / f"winner_alpha_{win_key.replace('.', '')}"
        wdir.mkdir(parents=True, exist_ok=True)
        if ds_winner_box is not None:
            ds_winner_box["win_key"] = win_key
            ds_winner_box["win_bundle"] = win_bundle
            ds_winner_box["wdir"] = str(wdir)
            ds_winner_box["event"].set()
        valm4_tids = [str(it["task_id"]) for it in valm4_items]
        dev40_items = load_kbench_jsonl(scratch_dir / "runpod_panels/dev40_panel.jsonl")
        dev40_tids = [str(it["task_id"]) for it in dev40_items]
        studio_handles_hybrid = ds_winner_box is not None
        need_ds_gen = not (
            (wdir / "val_m4_20/k4_extra/generations.jsonl").is_file()
            and sum(1 for _ in (wdir / "val_m4_20/k4_extra/generations.jsonl").open()) >= 55
            and (wdir / "dev40/k4_extra/generations.jsonl").is_file()
            and sum(1 for _ in (wdir / "dev40/k4_extra/generations.jsonl").open()) >= 110
            and (studio_handles_hybrid or (wdir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file())
            and (studio_handles_hybrid or (wdir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file())
        )
        if need_ds_gen:
            m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, win_bundle, "/tmp/sushi_m5_ds_zr_win.pid", "/tmp/sushi_m5_ds_zr_win.log", True)
            try:
                if not studio_handles_hybrid and not (wdir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                            "--out-dir", str(wdir / "holdout_universal_hybrid_8"),
                            "--api-base", m5_a, "--served-model", m5_m,
                            "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Regression Clean-Stock WiSE-FT {win_key})",
                            "--k", "4", "--max-workers", "4", "--generate-only",
                        ],
                        check=True,
                    )
                    with cross_process_bench_hosts_lock():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                                "--out-dir", str(wdir / "holdout_universal_hybrid_8"),
                                "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Regression Clean-Stock WiSE-FT {win_key})",
                                "--k", "4", "--score-only", "--m1-host", m1_host, "--modern-host", mini_host,
                            ],
                            check=True,
                        )
                if not studio_handles_hybrid and not (wdir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                            "--out-dir", str(wdir / "holdout_ane_hybrid_8"),
                            "--api-base", m5_a, "--served-model", m5_m,
                            "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Regression Clean-Stock WiSE-FT {win_key})",
                            "--k", "4", "--generate-only",
                        ],
                        check=True,
                    )
                    with cross_process_bench_hosts_lock():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                                "--out-dir", str(wdir / "holdout_ane_hybrid_8"),
                                "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Regression Clean-Stock WiSE-FT {win_key})",
                                "--k", "4", "--score-only", "--ane-host", m1_host, "--ane-python", ane_python, "--m31-metal-host", m1_host,
                            ],
                            check=True,
                        )
                generate_kbench_suite_with_repair(
                    items=valm4_items,
                    suite_dir=wdir / "val_m4_20",
                    suite_name="val_m4_20",
                    arm_tag=f"ds1214_zeroreg_w{win_key}",
                    api_base=m5_a,
                    served_model=m5_m,
                    m5_host=m5_host,
                    metal_std="metal4.0",
                    k_max=4,
                    max_workers=4,
                    reasoning_budget_tokens=2048,
                )
                generate_kbench_suite_with_repair(
                    items=dev40_items,
                    suite_dir=wdir / "dev40",
                    suite_name="dev40",
                    arm_tag=f"ds1214_zeroreg_w{win_key}_dev40",
                    api_base=m5_a,
                    served_model=m5_m,
                    m5_host=m5_host,
                    metal_std="metal3.1",
                    k_max=4,
                    max_workers=4,
                    reasoning_budget_tokens=2048,
                )
            finally:
                stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_zr_win.pid", 50549)
                time.sleep(2.0)

        with ensure_m5_sushi_yielded_for_scoring(m5_host, "ds1214_zr_win_valm4"):
            val_c = score_val_m4_20_uncontended_on_m5_max(
                wdir / "val_m4_20",
                arm_tag=f"ds1214_zeroreg_w{win_key}",
                task_ids=valm4_tids,
                m5_host=m5_host,
                val36_kbench_local=scratch_dir / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
            probe5_c = score_val_m4_20_uncontended_on_m5_max(
                wdir / "val_m4_20",
                arm_tag=f"ds1214_zeroreg_w{win_key}_probe5",
                task_ids=probe_tids,
                m5_host=m5_host,
                val36_kbench_local=scratch_dir / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
            dev40_c = score_val_m4_20_uncontended_on_m5_max(
                wdir / "dev40",
                arm_tag=f"ds1214_zeroreg_w{win_key}_dev40",
                task_ids=dev40_tids,
                m5_host=m5_host,
                val36_kbench_local=scratch_dir / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
        if ds_winner_box is not None and ds_winner_box.get("done_event") is not None:
            ds_winner_box["done_event"].wait()
        full_eval = {
            "dev40": dev40_c,
            "val_m4_20": val_c,
            "probe5q": probe5_c,
            "holdout_universal_hybrid_8": json.loads((wdir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").read_text())["scaling_curve"],
            "holdout_ane_hybrid_8": json.loads((wdir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text())["scaling_curve"],
        }
    else:
        if ds_winner_box is not None:
            ds_winner_box["event"].set()

    _update_host_progress(scratch_dir, "128GB_M5_Max", "completed", f"DS1214 Zero-Reg complete (alpha*={win_alpha})")
    rep = {
        "ok": True,
        "mistral5_cleanstock_wiseft045_scored": m5_w45_scored,
        "training_done": done_obj,
        "probe5q_alpha_curves": alpha_curves_5q,
        "pareto_selection": pareto_sel,
        "winner_full_eval": full_eval,
    }
    rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


QWEN4_ALL_14_LEAF_LORA_TARGETS = (
    "in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj,"
    "q_proj,k_proj,v_proj,o_proj,"
    "gate,shared_expert_gate,gate_proj,up_proj,down_proj"
)


def _prepare_qwen4_mastery_144_corpus(scratch_dir: Path) -> tuple[Path, Path]:
    """Build a 144-row 7-suite-screened (`136`-task firewall) Qwen4 mastery corpus (`~45%` 2T repairs,
    all 12 cleanroom MSL-idiom shifts, Metal 4.0 NAX, Metal 3.1 MSL, CoreML/IOSurface ANE Hybrid, Universal Hybrid, CPU X-Ray)."""
    out_dir = scratch_dir / "zero_regression_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_p = out_dir / "qwen4_mastery_144_train.jsonl"
    va_p = out_dir / "qwen4_mastery_val.jsonl"
    if tr_p.is_file() and va_p.is_file() and sum(1 for _ in tr_p.open()) >= 120:
        return tr_p, va_p

    suite_paths = get_all_7_protected_suite_paths(scratch_dir)

    def _load_j(p: Path) -> list[dict[str, Any]]:
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] if p.is_file() else []

    def _is_text_only(r: dict[str, Any]) -> bool:
        if r.get("has_tools") or r.get("tools"):
            return False
        msgs = r.get("messages")
        return bool(
            isinstance(msgs, list)
            and msgs
            and all(
                isinstance(m, dict)
                and m.get("role") in ("system", "developer", "user", "assistant")
                and not m.get("tool_calls")
                for m in msgs
            )
        )

    raw_pool = [
        r
        for r in (
            _load_j(scratch_dir / "rapid_5q_msl_ablation/ds1214_micro24_msl_idiom_train.jsonl")
            + _load_j(scratch_dir / "ane_xray_mastery_pack/ds1214_stage7_ane_xray_train.jsonl")
            + _load_j(scratch_dir / "universal_hybrid_pack/ds1214_stage8_universal_hybrid_train.jsonl")
            + _load_j(scratch_dir / "mastery240_pack/ds1214_stage9_mastery240_train.jsonl")
        )
        if _is_text_only(r)
        and sum(len(str(m.get("content") or "")) for m in r.get("messages", [])) <= 28000
    ]
    clean_pool = _pre_filter_clean_rows_against_7_suites(raw_pool, suite_paths)
    all_sel = _select_balanced_cached_rows(
        micro24_rows=[r for r in clean_pool if str(r.get("id") or "").startswith("micro_msl_")],
        base_stage_rows=clean_pool,
        univ_stage_rows=[],
        target_total=150,
        seed=20261229,
    )
    train_rows = all_sel[: min(144, max(1, len(all_sel) - 6))]
    val_rows = all_sel[len(train_rows) : len(train_rows) + 6]
    verify_zero_regression_training_corpus(
        train_rows + val_rows,
        suite_paths,
        min_protected_tasks=136,
        train_path_for_sentinel_check=tr_p,
    )
    tr_p.write_text("".join(json.dumps(r) + "\n" for r in train_rows), encoding="utf-8")
    va_p.write_text("".join(json.dumps(r) + "\n" for r in val_rows), encoding="utf-8")
    return tr_p, va_p


def _train_qwen4_zero_reg_on_m2(scratch_dir: Path) -> Path:
    """Tune `Qwen4-35B-A3B` (`beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw`) on 64 GB Apple M2 Max across ALL 14 dense
    `QWEN4_SUSHI_LORA_TARGETS` (`54` GDN + QSA + MoE router + shared-expert projections on `L32..37`, `L38..39` frozen),
    with 64-step checkpointed `GatedDeltaNet` (`~50-90x` lower backward RAM), `--per-doc-ce sqrt`, and `--sft-kl-weight 0.12`!"""
    zr_root = scratch_dir / "zero_regression_v1"
    local_q4_pack = Path.home() / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
    if not local_q4_pack.is_dir():
        raise FileNotFoundError(f"Missing local Qwen4 pack at {local_q4_pack}")

    q4_tr_p, q4_va_p = _prepare_qwen4_mastery_144_corpus(scratch_dir)
    q4_train_run = zr_root / "qwen4_all14_mastery_kl012_run"
    q4_st_p = q4_train_run / "status.json"
    with _LOCAL_M2_GPU_LOCK:
        if not (q4_st_p.is_file() and json.loads(q4_st_p.read_text(encoding="utf-8")).get("state") == "completed"):
            _update_host_progress(
                scratch_dir,
                "64GB_M2_Max",
                "qwen4_training_all14",
                f"Tuning Qwen4-35B-A3B across all 14 GDN+QSA+MoE targets (48 steps, K=32, KL=0.12) -> {q4_train_run.name}",
            )
            _log("qwen4-train", f"[ALL-14 TARGETS] Tuning Qwen4-35B-A3B (54 GDN+QSA+MoE projections, 144 mastery rows, 48 steps, KL=0.12, GDN T_chunk=64) on 64 GB M2 Max -> {q4_train_run}...")
            env = {
                **os.environ,
                "LAYERSTREAM_STQ_FUSED": "1",
                "LAYERSTREAM_NEON_CODEC": "1",
                "LAYERSTREAM_PREFETCH_CACHE": "1",
                "LAYERSTREAM_CPU_OPTIM": "1",
                "LAYERSTREAM_FAST_ROUTING": "1",
                "LAYERSTREAM_FAST_GDP": "1",
                "LAYERSTREAM_FAST_MOE": "1",
                "LAYERSTREAM_FAST_CE": "1",
            }
            subprocess.run(
                [
                    sys.executable, "-m", "layerstream.cli", "train",
                    "--model", str(local_q4_pack),
                    "--data", str(q4_tr_p),
                    "--val-data", str(q4_va_p),
                    "--output", str(q4_train_run),
                    "--backend", "mlx",
                    "--objective", "sft",
                    "--boundary-layer", "32",
                    "--freeze-readout-layers", "2",
                    "--lora-rank", "16",
                    "--lora-alpha", "32",
                    "--lora-targets", QWEN4_ALL_14_LEAF_LORA_TARGETS,
                    "--per-doc-ce", "sqrt",
                    "--sft-kl-weight", "0.12",
                    "--sft-kl-topk", "64",
                    "--steps", "48",
                    "--batch-size", "1",
                    "--grad-accum", "3",
                    "--lr", "2.0e-5",
                    "--max-seq-len", "8192",
                    "--quant-mode", "auto",
                    "--cache-dtype", "fp8",
                    "--save-every", "24",
                    "--eval-every", "24",
                    "--eval-engine", "builtin",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                check=True,
            )
    sushi_ad_src = q4_train_run / "exported_adapters/sushi_adapter"
    if not (sushi_ad_src / "adapter.safetensors").is_file():
        raise FileNotFoundError(f"Expected Qwen4 sushi_adapter export at {sushi_ad_src}")
    _log("qwen4-train", f"Qwen4-35B-A3B Zero-Regression SFT COMPLETE & exported -> {sushi_ad_src}")
    return sushi_ad_src


def _track_m2_qwen4_and_mistral5_zero_reg_sft_and_pareto_eval(
    scratch_dir: Path,
    *,
    m5_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
    qwen4_train_box: dict[str, Any],
) -> dict[str, Any]:
    """On 64 GB Apple M2 Max:
      1. IMMEDIATELY train `Qwen4-35B-A3B` Zero-Regression SFT at `t = 0s` and signal `qwen4_train_box['event']`
         so 128 GB Mac Studio (running Qwen4 `sushi bench` + Stock eval in parallel!) receives `sushi_adapter` with zero idle gap!
      2. IMMEDIATELY train `Mistral 5 Nano (95B-A7B)` from Clean Stock with `--sft-kl-weight 0.12` (`100%` `.lscache` hit),
         run `regressions == 0` Pareto WiSE-FT sweep, and evaluate winning `alpha*` across comparative suites."""
    try:
        q4_ad = _train_qwen4_zero_reg_on_m2(scratch_dir)
        qwen4_train_box["adapter_dir"] = q4_ad
    except Exception as exc:
        qwen4_train_box["error"] = exc
        raise
    finally:
        qwen4_train_box["event"].set()

    sys.path.insert(0, str(scratch_dir))
    from eval_stage_next_vs_baseline import (
        boot_local_sushi_and_wait,
        generate_kbench_suite_with_repair,
        score_val_m4_20_uncontended_on_m5_max,
    )
    from layerstream.mistral5_fold import fold_lora_into_sushi_pack
    from layerstream.zero_regression_gate import (
        compute_mistral5_clean_stock_fold_scale,
        select_pareto_optimal_wiseft_alpha,
    )
    from run_ane_mastery_training_both_adapters import (
        DEFAULT_MISTRAL5_CACHE_DIR,
        ensure_m5_sushi_yielded_for_scoring,
        load_kbench_jsonl,
        resolve_best_mistral_lora_safetensors,
    )
    from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS
    from run_universal_hybrid_stage7_stage8_both_adapters import cross_process_bench_hosts_lock
    from upgrade_models_xray_and_bench_mistral5 import _find_local_mistral5_pack

    zr_root = scratch_dir / "zero_regression_v1"
    run_dir = zr_root / "mistral5_cleanstock_kl012_run"
    eval_dir = zr_root / "mistral5_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rep_p = eval_dir / "mistral5_zero_regression_report.json"
    if rep_p.is_file():
        _update_host_progress(scratch_dir, "64GB_M2_Max", "completed", "Qwen4 + Mistral 5 Zero-Reg complete (cached)")
        return json.loads(rep_p.read_text(encoding="utf-8"))

    local_m5_base = _find_local_mistral5_pack()
    st_p = run_dir / "status.json"
    with _LOCAL_M2_GPU_LOCK:
        if not (st_p.is_file() and json.loads(st_p.read_text(encoding="utf-8")).get("state") == "completed"):
            _update_host_progress(
                scratch_dir,
                "64GB_M2_Max",
                "mistral5_training",
                f"Training Mistral 5 Nano Zero-Regression SFT (--sft-kl-weight 0.12, 32 steps, 100% .lscache) -> {run_dir}",
            )
            _log("mistral5-zeroreg", f"Training Mistral 5 Nano Zero-Regression Clean-Stock SFT (--sft-kl-weight 0.12 --sft-kl-topk 64, 32 steps) on 64 GB M2 Max -> {run_dir}...")
            env = {
                **os.environ,
                "LAYERSTREAM_NEON_CODEC": "1",
                "LAYERSTREAM_PREFETCH_CACHE": "1",
                "LAYERSTREAM_CPU_OPTIM": "1",
                "LAYERSTREAM_FAST_ROUTING": "1",
                "LAYERSTREAM_FAST_GDP": "1",
                "LAYERSTREAM_FAST_MOE": "1",
                "LAYERSTREAM_FAST_CE": "1",
            }
            subprocess.run(
                [
                    sys.executable, "-m", "layerstream.cli", "train",
                    "--model", str(local_m5_base),
                    "--data", str(zr_root / "mistral5_zero_reg_120_train.jsonl"),
                    "--val-data", str(zr_root / "mistral5_zero_reg_val.jsonl"),
                    "--output", str(run_dir),
                    "--backend", "mlx",
                    "--objective", "sft",
                    "--boundary-layer", "57",
                    "--freeze-readout-layers", "2",
                    "--lora-rank", "16",
                    "--lora-alpha", "32",
                    "--sft-kl-weight", "0.12",
                    "--sft-kl-topk", "64",
                    "--span-shares", "0.35,0.05,0.60",
                    "--steps", "32",
                    "--batch-size", "1",
                    "--grad-accum", "3",
                    "--lr", "1.0e-5",
                    "--max-seq-len", "16384",
                    "--quant-mode", "auto",
                    "--cache-dtype", "fp8",
                    "--cache-dir", str(DEFAULT_MISTRAL5_CACHE_DIR),
                    "--save-every", "16",
                    "--eval-every", "16",
                    "--eval-engine", "builtin",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                check=True,
            )

        best_lora = resolve_best_mistral_lora_safetensors(run_dir)
        valm4_items = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
        valm4_tids = [str(it["task_id"]) for it in valm4_items]
        probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
        probe_tids = [str(it["task_id"]) for it in probe_items]

        # Stock 5Q baseline for Mistral 5 Nano
        stock_5q_dir = eval_dir / "probe5q_stock_000"
        if not ((stock_5q_dir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (stock_5q_dir / "k4_extra/generations.jsonl").open()) >= 13):
            _update_host_progress(scratch_dir, "64GB_M2_Max", "mistral5_probe5q_stock", "Generating Mistral 5 Stock 5Q baseline")
            srv_s, sid_s = boot_local_sushi_and_wait(local_m5_base, stock_5q_dir / "sushi.log", port=18427, ctx_size=24576, max_concurrent=4, timeout_s=240)
            try:
                generate_kbench_suite_with_repair(
                    items=probe_items,
                    suite_dir=stock_5q_dir,
                    suite_name="val_m4_20_probe5",
                    arm_tag="mistral5_stock_5q",
                    api_base="http://127.0.0.1:18427/v1",
                    served_model=sid_s,
                    m5_host=m5_host,
                    metal_std="metal4.0",
                    k_max=4,
                    max_workers=4,
                    max_tokens=8192,
                )
            finally:
                srv_s.terminate()
                try:
                    srv_s.wait(timeout=15)
                except Exception:
                    srv_s.kill()
    with ensure_m5_sushi_yielded_for_scoring(m5_host, "mistral5_stock_5q"):
        score_val_m4_20_uncontended_on_m5_max(
            stock_5q_dir, arm_tag="mistral5_stock_5q", task_ids=probe_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
        )
    stock_5q_outcomes = _build_task_outcomes_from_kbench_suite_dir(stock_5q_dir, probe_tids, margin=1.15)

    def _boot_local_mistral5_alpha(alpha_val: float, log_path: Path, port: int = 18427) -> tuple[subprocess.Popen[Any], str]:
        a_t = f"{int(round(alpha_val * 100)):03d}"
        sushi_ad_m5 = run_dir / "exported_adapters/sushi_adapter"
        sbin = Path.home() / ".local/bin/sushi"
        # Prefer native zero-copy Sushi --lora <dir> whenever the deployed Sushi binary supports Mistral 5 --lora!
        if (sushi_ad_m5 / "adapter.safetensors").is_file() and sbin.exists():
            from layerstream.zero_regression_gate import export_clean_stock_wiseft_qwen4_lora
            scaled_lora_dir = eval_dir / f"lora_adapters/mistral5_kl012_wiseft_{a_t}"
            export_clean_stock_wiseft_qwen4_lora(sushi_ad_m5, scaled_lora_dir, alpha=alpha_val)
            probe_help = subprocess.run([str(sbin.resolve()), "--help"], capture_output=True, text=True, check=False)
            if "--lora" in ((probe_help.stdout or "") + (probe_help.stderr or "")):
                try:
                    import urllib.request
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    lf = log_path.open("w", encoding="utf-8")
                    cmd_l = [
                        str(sbin.resolve()), "--serve", "--no-vision", "--no-update-check", "--mcp-port", "0",
                        "--model", str(local_m5_base),
                        "--lora", str(scaled_lora_dir), "--host", "127.0.0.1", "--port", str(port),
                        "--ctx-size", "24576", "--max-concurrent", "4", "--timeout", "480",
                        "--prefix-cache-disk", "off", "--no-mtp",
                    ]
                    p_l = subprocess.Popen(cmd_l, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                    t0_l = time.time()
                    sid_l: str | None = None
                    while time.time() - t0_l < 180.0:
                        if p_l.poll() is not None:
                            break
                        try:
                            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2.0) as r_m:
                                if r_m.status == 200:
                                    dm = json.loads(r_m.read().decode()).get("data") or []
                                    sid_l = str(dm[0]["id"]) if dm and dm[0].get("id") else local_m5_base.name
                            if sid_l:
                                probe_req = urllib.request.Request(
                                    f"http://127.0.0.1:{port}/v1/chat/completions",
                                    data=json.dumps({"model": sid_l, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "temperature": 0.0}).encode("utf-8"),
                                    headers={"Content-Type": "application/json"},
                                    method="POST",
                                )
                                with urllib.request.urlopen(probe_req, timeout=120.0) as r_c:
                                    if r_c.status == 200 and p_l.poll() is None:
                                        _log("mistral5-lora-rt", f"Booted & verified Mistral 5 Nano with native zero-copy Sushi --lora (alpha={alpha_val:.2f})!")
                                        return p_l, sid_l
                        except Exception:
                            time.sleep(1.0)
                    try:
                        p_l.kill()
                    except Exception:
                        pass
                except Exception as exc_l:
                    _log("mistral5-lora-rt", f"Native --lora boot fallback to fold_lora_into_sushi_pack: {exc_l}")

        pack_f = eval_dir / f"packs/mistral5_kl012_wiseft_{a_t}"
        if not ((pack_f / "params.json").is_file() or (pack_f / "config.json").is_file()):
            pack_f.parent.mkdir(parents=True, exist_ok=True)
            fold_lora_into_sushi_pack(
                base_pack_dir=local_m5_base,
                lora_weights=best_lora,
                out_pack_dir=pack_f,
                lora_scale=compute_mistral5_clean_stock_fold_scale(alpha_val, lora_rank=16, lora_alpha=32.0),
            )
        return boot_local_sushi_and_wait(pack_f, log_path, port=port, ctx_size=24576, max_concurrent=4, timeout_s=240)

    alpha_outcomes: dict[float, dict[str, Any]] = {}
    alpha_curves: dict[str, Any] = {}
    for alpha_v in (0.35, 0.65, 1.00):
        a_tag = f"{int(round(alpha_v * 100)):03d}"
        adir = eval_dir / f"probe5q_alpha_{a_tag}"
        if not ((adir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (adir / "k4_extra/generations.jsonl").open()) >= 13):
            _update_host_progress(scratch_dir, "64GB_M2_Max", f"mistral5_probe5q_a{a_tag}", f"Evaluating Mistral 5 Clean-Stock WiSE-FT {alpha_v:.2f} on 5Q probe")
            with _LOCAL_M2_GPU_LOCK:
                srv_a, sid_a = _boot_local_mistral5_alpha(alpha_v, adir / "sushi.log", port=18427)
                try:
                    generate_kbench_suite_with_repair(
                        items=probe_items,
                        suite_dir=adir,
                        suite_name="val_m4_20_probe5",
                        arm_tag=f"mistral5_kl012_a{a_tag}",
                        api_base="http://127.0.0.1:18427/v1",
                        served_model=sid_a,
                        m5_host=m5_host,
                        metal_std="metal4.0",
                        k_max=4,
                        max_workers=4,
                        max_tokens=8192,
                    )
                finally:
                    srv_a.terminate()
                    try:
                        srv_a.wait(timeout=15)
                    except Exception:
                        srv_a.kill()
        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"mistral5_kl012_5q_{a_tag}"):
            alpha_curves[f"{alpha_v:.2f}"] = score_val_m4_20_uncontended_on_m5_max(
                adir, arm_tag=f"mistral5_kl012_a{a_tag}", task_ids=probe_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
        alpha_outcomes[alpha_v] = _build_task_outcomes_from_kbench_suite_dir(adir, probe_tids, margin=1.15)

    pareto_sel = select_pareto_optimal_wiseft_alpha(stock_5q_outcomes, alpha_outcomes, speedup_margin=1.15)
    win_alpha_m5 = float(pareto_sel["selected_alpha"])
    # Build ordered list of zero-regression candidate alphas (pareto winner first, then remaining 0-regression rungs descending)
    candidate_alphas_m5: list[float] = []
    if pareto_sel["promoted"] and win_alpha_m5 > 0.0:
        candidate_alphas_m5.append(win_alpha_m5)
    for row_r in sorted(pareto_sel.get("rungs") or [], key=lambda x: (int(x.get("k4_verified_fast", 0)), float(x.get("geomean_speedup_x", 1.0))), reverse=True):
        av_r = float(row_r.get("alpha", 0.0))
        if av_r > 0.0 and int(row_r.get("regressions", 1)) == 0 and av_r not in candidate_alphas_m5:
            candidate_alphas_m5.append(av_r)

    winner_full_eval: dict[str, Any] = {}
    dev40_items = load_kbench_jsonl(scratch_dir / "runpod_panels/dev40_panel.jsonl")
    dev40_tids = [str(it["task_id"]) for it in dev40_items]
    for cand_a_m5 in candidate_alphas_m5:
        w_tag = f"{int(round(cand_a_m5 * 100)):03d}"
        wdir = eval_dir / f"winner_alpha_{w_tag}"
        wdir.mkdir(parents=True, exist_ok=True)
        _update_host_progress(scratch_dir, "64GB_M2_Max", f"mistral5_winner_eval_{w_tag}", f"Full comparative eval for Mistral 5 alpha={cand_a_m5:.2f}")
        need_m5_w = not (
            (wdir / "val_m4_20/k4_extra/generations.jsonl").is_file()
            and sum(1 for _ in (wdir / "val_m4_20/k4_extra/generations.jsonl").open()) >= 55
            and (wdir / "dev40/k4_extra/generations.jsonl").is_file()
            and sum(1 for _ in (wdir / "dev40/k4_extra/generations.jsonl").open()) >= 110
            and (wdir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file()
            and (wdir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file()
            and (wdir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file()
            and (wdir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file()
        )
        if need_m5_w:
            with _LOCAL_M2_GPU_LOCK:
                srv_w, sid_w = _boot_local_mistral5_alpha(cand_a_m5, wdir / "sushi.log", port=18427)
                try:
                    if not (wdir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                                "--out-dir", str(wdir / "holdout_universal_hybrid_8"),
                                "--api-base", "http://127.0.0.1:18427/v1", "--served-model", sid_w,
                                "--model-label", f"Mistral 5 Nano (95B-A7B, Zero-Reg KL0.12 WiSE-FT {cand_a_m5:.2f})",
                                "--k", "4", "--max-workers", "4", "--generate-only",
                            ],
                            check=True,
                        )
                        with cross_process_bench_hosts_lock():
                            subprocess.run(
                                [
                                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                                    "--out-dir", str(wdir / "holdout_universal_hybrid_8"),
                                    "--model-label", f"Mistral 5 Nano (95B-A7B, Zero-Reg KL0.12 WiSE-FT {cand_a_m5:.2f})",
                                    "--k", "4", "--score-only", "--m1-host", m1_host, "--modern-host", mini_host,
                                ],
                                check=True,
                            )
                    if not (wdir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                                "--out-dir", str(wdir / "holdout_ane_hybrid_8"),
                                "--api-base", "http://127.0.0.1:18427/v1", "--served-model", sid_w,
                                "--model-label", f"Mistral 5 Nano (95B-A7B, Zero-Reg KL0.12 WiSE-FT {cand_a_m5:.2f})",
                                "--k", "4", "--generate-only",
                            ],
                            check=True,
                        )
                        with cross_process_bench_hosts_lock():
                            subprocess.run(
                                [
                                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                                    "--out-dir", str(wdir / "holdout_ane_hybrid_8"),
                                    "--model-label", f"Mistral 5 Nano (95B-A7B, Zero-Reg KL0.12 WiSE-FT {cand_a_m5:.2f})",
                                    "--k", "4", "--score-only", "--ane-host", m1_host, "--ane-python", ane_python, "--m31-metal-host", m1_host,
                                ],
                                check=True,
                            )
                    if not (wdir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                                "--out-dir", str(wdir / "holdout_anemll_nax_apple7_12"),
                                "--api-base", "http://127.0.0.1:18427/v1", "--model", sid_w, "--k", "4", "--max-tokens", "8192",
                            ],
                            check=True,
                        )
                    if not (wdir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                                "--api-base", "http://127.0.0.1:18427/v1",
                                "--model", f"Mistral 5 Nano (95B-A7B, beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi, Zero-Reg KL0.12 WiSE-FT {cand_a_m5:.2f})",
                                "--served-model", sid_w,
                                "--mini-host", mini_host,
                                "--scratch-dir", str(scratch_dir),
                                "--k-max", "4",
                                "--max-gen-workers", "4",
                                "--out-dir", str(wdir / "cpu_xray_holdout_12"),
                            ],
                            check=True,
                        )
                    generate_kbench_suite_with_repair(
                        items=valm4_items, suite_dir=wdir / "val_m4_20", suite_name="val_m4_20", arm_tag=f"mistral5_zr_w{w_tag}",
                        api_base="http://127.0.0.1:18427/v1", served_model=sid_w, m5_host=m5_host, metal_std="metal4.0", k_max=4, max_workers=4, max_tokens=8192,
                    )
                    generate_kbench_suite_with_repair(
                        items=dev40_items, suite_dir=wdir / "dev40", suite_name="dev40", arm_tag=f"mistral5_zr_w{w_tag}_dev40",
                        api_base="http://127.0.0.1:18427/v1", served_model=sid_w, m5_host=m5_host, metal_std="metal3.1", k_max=4, max_workers=4, max_tokens=8192,
                    )
                finally:
                    srv_w.terminate()
                    try:
                        srv_w.wait(timeout=15)
                    except Exception:
                        srv_w.kill()
        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"mistral5_zr_win_{w_tag}"):
            val_cw = score_val_m4_20_uncontended_on_m5_max(
                wdir / "val_m4_20", arm_tag=f"mistral5_zr_w{w_tag}", task_ids=valm4_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
            probe5_cw = score_val_m4_20_uncontended_on_m5_max(
                wdir / "val_m4_20", arm_tag=f"mistral5_zr_w{w_tag}_probe5", task_ids=probe_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
            dev40_cw = score_val_m4_20_uncontended_on_m5_max(
                wdir / "dev40", arm_tag=f"mistral5_zr_w{w_tag}_dev40", task_ids=dev40_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
            if not (wdir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file():
                subprocess.run(
                    [sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"), "--out-dir", str(wdir / "holdout_anemll_nax_apple7_12"), "--k", "4", "--score-only", "--score-host", m5_host],
                    check=True,
                )
        cand_eval_m5 = {
            "selected_alpha": cand_a_m5,
            "dev40": dev40_cw,
            "val_m4_20": val_cw,
            "probe5q": probe5_cw,
            "holdout_anemll_nax_apple7_12": json.loads((wdir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").read_text())["scaling_curve"],
            "holdout_universal_hybrid_8": json.loads((wdir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").read_text())["scaling_curve"],
            "holdout_ane_hybrid_8": json.loads((wdir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text())["scaling_curve"],
            "cpu_xray_holdout_12": json.loads((wdir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").read_text())["scaling_curve"],
        }
        dev40_k4_pct = float(((dev40_cw.get("k=4") or {}).get("verified_fast_with_1t_repair_pct")) or 0.0)
        dev40_k1_pct = float(((dev40_cw.get("k=1") or {}).get("verified_fast_pct")) or 0.0)
        valm4_k1_pct = float(((val_cw.get("k=1") or {}).get("verified_fast_pct")) or 0.0)
        winner_full_eval = cand_eval_m5
        win_alpha_m5 = cand_a_m5
        pareto_sel["selected_alpha"] = cand_a_m5
        if dev40_k4_pct + 1e-6 >= 62.5 and dev40_k1_pct + 1e-6 >= 42.5 and valm4_k1_pct + 1e-6 >= 25.0:
            _log("mistral5-pareto", f"Mistral 5 alpha*={cand_a_m5:.2f} passed full-suite 0-regression gate (dev40 k=4+1T={dev40_k4_pct:.1f}% >= 62.5%, k=1={dev40_k1_pct:.1f}% >= 42.5%)!")
            break
        _log("mistral5-pareto", f"Mistral 5 alpha={cand_a_m5:.2f} had full-suite dip (dev40 k=4+1T={dev40_k4_pct:.1f}%, k=1={dev40_k1_pct:.1f}%, val_m4 k=1={valm4_k1_pct:.1f}%); trying next lower 0-reg alpha rung...")

    _update_host_progress(scratch_dir, "64GB_M2_Max", "completed", f"Qwen4 + Mistral 5 Zero-Reg complete (Mistral alpha*={win_alpha_m5})")
    rep = {
        "ok": True,
        "train_run_dir": str(run_dir),
        "probe5q_alpha_curves": alpha_curves,
        "pareto_selection": pareto_sel,
        "winner_full_eval": winner_full_eval,
    }
    rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def _extract_qwen4_throughput_rows(b_res: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    arms = (b_res or {}).get("arms") or {}
    for arm_key, label_suffix in (
        ("code_4k_no_mtp", "No-MTP"),
        ("code_4k_mtp", "MTP"),
    ):
        bj = ((arms.get(arm_key) or {}).get("bench_json")) or {}
        samples = bj.get("samples") or []
        dec_tps: list[float] = []
        pf_tps: list[float] = []
        for s in samples:
            cn = float(s.get("completion_n") or 0.0)
            pms = float(s.get("predicted_ms") or 0.0)
            if cn > 0 and pms > 0:
                dec_tps.append(cn / (pms / 1000.0))
            pn = float(s.get("prompt_n") or 0.0) - float(s.get("cached_n") or 0.0)
            pr_ms = float(s.get("prompt_ms") or 0.0)
            if pn >= 512 and pr_ms > 0:
                pf_tps.append(pn / (pr_ms / 1000.0))
        if dec_tps:
            dec_sorted = sorted(dec_tps)
            med = dec_sorted[len(dec_sorted) // 2]
            pk = max(dec_sorted)
            pf_lbl = f"{int(round(max(pf_tps))):,} tok/s prefill (4k code)" if pf_tps else "4k code"
            rows.append(
                {
                    "label": f"Qwen4-35B-A3B\n(~19 GiB STQ 4bpw, {label_suffix})\n128 GB Mac Studio M1 Ultra",
                    "decode_med": round(med, 1),
                    "decode_peak": round(pk, 1),
                    "prefill_label": pf_lbl,
                }
            )
    return rows


def _track_studio_qwen4_bench_and_pareto_eval(
    scratch_dir: Path,
    *,
    studio_host: str,
    m5_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
    qwen4_train_box: dict[str, Any],
) -> dict[str, Any]:
    """Sync `Qwen4-35B-A3B-Sushi-STQ-4bpw` (~19 GiB) over LAN to 128 GB Mac Studio M1 Ultra (enforcing >= 20 GiB free SSD),
    run `sushi bench` throughput + Stock baseline across comparative suites on 128 GB Mac Studio IN PARALLEL with
    `Qwen4-35B-A3B` training on 64 GB M2 Max, then sweep `Sushi --lora <dir>` Clean-Stock WiSE-FT (`regressions == 0`),
    and emit `qwen4_comparative_scores.json`!"""
    sys.path.insert(0, str(scratch_dir))
    from eval_stage_next_vs_baseline import (
        generate_kbench_suite_with_repair,
        score_val_m4_20_uncontended_on_m5_max,
    )
    from layerstream.zero_regression_gate import (
        export_clean_stock_wiseft_qwen4_lora,
        select_pareto_optimal_wiseft_alpha,
    )
    from run_ane_mastery_training_both_adapters import (
        ensure_m5_sushi_yielded_for_scoring,
        load_kbench_jsonl,
    )
    from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi
    from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS
    from run_universal_hybrid_stage7_stage8_both_adapters import cross_process_bench_hosts_lock

    zr_root = scratch_dir / "zero_regression_v1"
    q4_dir = zr_root / "qwen4_eval"
    q4_dir.mkdir(parents=True, exist_ok=True)
    q4_json_p = zr_root / "qwen4_comparative_scores.json"
    if q4_json_p.is_file():
        return json.loads(q4_json_p.read_text(encoding="utf-8"))

    local_q4_pack = Path.home() / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
    if not local_q4_pack.is_dir():
        raise FileNotFoundError(f"Missing local Qwen4 pack at {local_q4_pack}")

    q4_bytes = sum(
        f.stat().st_size
        for f in local_q4_pack.rglob("*")
        if f.is_file() and ".cache" not in f.parts and ".git" not in f.parts
    )
    q4_gib = round(q4_bytes / (1024**3), 2)

    disk_probe = _ssh_py(
        studio_host,
        "import json, shutil; from pathlib import Path\n"
        "h = Path.home(); u = shutil.disk_usage(str(h))\n"
        "p = h / '.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw'\n"
        "eb = sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) if p.is_dir() else 0\n"
        "print(json.dumps({'free_gib': round(u.free/(1024**3), 2), 'existing_gib': round(eb/(1024**3), 2)}))\n",
        timeout=20,
    )
    need_gib = max(0.0, q4_gib - float(disk_probe["existing_gib"]))
    free_after = round(float(disk_probe["free_gib"]) - need_gib, 2)
    if free_after < 20.0:
        raise RuntimeError(f"Refusing to sync Qwen4 ({q4_gib} GiB) to Mac Studio: free_after={free_after} GiB < 20 GiB safety floor!")

    rem_q4_rel = ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
    if need_gib > 0.2:
        _update_host_progress(scratch_dir, "128GB_Mac_Studio", "qwen4_sync", f"Syncing {q4_gib} GiB Qwen4 pack over LAN (free_after={free_after} GiB)")
        _log("qwen4-studio", f"Syncing Qwen4-35B-A3B-Sushi-STQ-4bpw ({q4_gib} GiB, free_after={free_after} GiB) over LAN to 128 GB Mac Studio ({studio_host})...")
        subprocess.run(["ssh", "-o", "BatchMode=yes", studio_host, f"mkdir -p '$HOME/{rem_q4_rel}'"], check=True, timeout=20)
        subprocess.run(
            [
                "rsync", "-rlptD", "--partial", "--size-only",
                "--exclude", ".cache", "--exclude", ".git",
                "--exclude", ".sushi-pull.json", "--exclude", ".pull-incomplete",
                f"{local_q4_pack}/", f"{studio_host}:{rem_q4_rel}/",
            ],
            check=True,
            timeout=1800,
        )

    # 1. Run `sushi bench` (Code 4k MTP ON + Code 4k No-MTP) for Qwen4-35B-A3B 100% RAM-resident on 128 GB Mac Studio!
    bench_p = q4_dir / "qwen4_studio_sushi_bench.json"
    if not bench_p.is_file():
        _update_host_progress(scratch_dir, "128GB_Mac_Studio", "qwen4_sushi_bench", "Running sushi bench (Code 4k MTP + No-MTP)")
        _log("qwen4-bench", "Running `sushi bench` (Code 4k MTP + No-MTP) on 128 GB Mac Studio M1 Ultra...")
        b_py = f"""
import json, shutil, subprocess
from pathlib import Path
home = Path.home()
sbin = str((home / ".local/bin/sushi").resolve())
pdir = str(home / {rem_q4_rel!r})
wroot = Path("/tmp/qwen4_sushi_bench_v1")
wroot.mkdir(parents=True, exist_ok=True)
res = {{}}
for aname, flags in [("code_4k_mtp", ["--rungs", "4k", "--tokens", "128", "--code-only", "--no-vision"]), ("code_4k_no_mtp", ["--rungs", "4k", "--tokens", "128", "--code-only", "--no-mtp", "--no-vision"])]:
    ad = wroot / aname
    md = wroot / f"{{aname}}.md"
    if not (ad / "bench.json").is_file():
        shutil.rmtree(ad, ignore_errors=True)
        subprocess.run([sbin, "bench", "--model", pdir, *flags, "--out", str(ad), "--report", str(md)], check=True, capture_output=True, text=True, timeout=900)
    res[aname] = {{"bench_json": json.loads((ad / "bench.json").read_text()), "report_md": md.read_text(errors="replace")}}
print(json.dumps({{"ok": True, "arms": res}}))
"""
        b_res = _ssh_py(studio_host, b_py, timeout=1800)
        bench_p.write_text(json.dumps(b_res, indent=2) + "\n", encoding="utf-8")
    else:
        b_res = json.loads(bench_p.read_text(encoding="utf-8"))

    def _boot_studio_qwen4(lora_remote_path: str | None, port: int = 50547) -> tuple[str, str]:
        boot_py = f"""
import json, subprocess, time, urllib.request
from pathlib import Path
home = Path.home()
sbin = str((home / ".local/bin/sushi").resolve())
pdir = str(home / {rem_q4_rel!r})
cmd = [sbin, "--serve", "--model", pdir, "--host", "0.0.0.0", "--port", "{port}", "--no-vision", "--ctx-size", "32768", "--max-concurrent", "4", "--prefix-cache-disk", "off"]
lora_p = {lora_remote_path!r}
if lora_p:
    cmd.extend(["--lora", lora_p])
lf = Path("/tmp/sushi_studio_qwen4.log").open("w")
proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
Path("/tmp/sushi_studio_qwen4.pid").write_text(str(proc.pid) + "\\n")
served = Path(pdir).name
t0 = time.time()
ready = False
while time.time() - t0 < 180.0:
    try:
        with urllib.request.urlopen("http://127.0.0.1:{port}/v1/models", timeout=2.0) as r:
            if r.status == 200:
                d = json.loads(r.read().decode()).get("data") or []
                if d and d[0].get("id"):
                    served = str(d[0]["id"])
                ready = True
                break
    except Exception:
        time.sleep(0.5)
if not ready:
    tail = Path("/tmp/sushi_studio_qwen4.log").read_text(errors="replace")[-1500:]
    raise RuntimeError(f"Studio Qwen4 Sushi failed to boot:\\n{{tail}}")
print(json.dumps({{"api_base": "http://{studio_host}:{port}/v1", "served_model": served}}))
"""
        info_s = _ssh_py(studio_host, boot_py, timeout=220)
        return info_s["api_base"], info_s["served_model"]

    valm4_items = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_tids = [str(it["task_id"]) for it in probe_items]
    dev40_items = load_kbench_jsonl(scratch_dir / "runpod_panels/dev40_panel.jsonl")
    dev40_tids = [str(it["task_id"]) for it in dev40_items]

    def _eval_qwen4_full_arm(arm_name: str, lora_remote_path: str | None) -> dict[str, Any]:
        adir = q4_dir / arm_name
        adir.mkdir(parents=True, exist_ok=True)
        need_gen = not (
            (adir / "val_m4_20/k4_extra/generations.jsonl").is_file()
            and (adir / "dev40/k4_extra/generations.jsonl").is_file()
            and (adir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file()
            and (adir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file()
            and (adir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file()
            and (adir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file()
        )
        if need_gen:
            q_api, q_mod = _boot_studio_qwen4(lora_remote_path, port=50547)
            try:
                if not (adir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                            "--out-dir", str(adir / "holdout_universal_hybrid_8"),
                            "--api-base", q_api, "--served-model", q_mod,
                            "--model-label", f"Qwen4-35B-A3B ({arm_name})",
                            "--k", "4", "--max-workers", "4", "--generate-only",
                        ],
                        check=True,
                    )
                    with cross_process_bench_hosts_lock():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                                "--out-dir", str(adir / "holdout_universal_hybrid_8"),
                                "--model-label", f"Qwen4-35B-A3B ({arm_name})",
                                "--k", "4", "--score-only", "--m1-host", m1_host, "--modern-host", mini_host,
                            ],
                            check=True,
                        )
                if not (adir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                            "--out-dir", str(adir / "holdout_ane_hybrid_8"),
                            "--api-base", q_api, "--served-model", q_mod,
                            "--model-label", f"Qwen4-35B-A3B ({arm_name})",
                            "--k", "4", "--generate-only",
                        ],
                        check=True,
                    )
                    with cross_process_bench_hosts_lock():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                                "--out-dir", str(adir / "holdout_ane_hybrid_8"),
                                "--model-label", f"Qwen4-35B-A3B ({arm_name})",
                                "--k", "4", "--score-only", "--ane-host", m1_host, "--ane-python", ane_python, "--m31-metal-host", m1_host,
                            ],
                            check=True,
                        )
                if not (adir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                            "--out-dir", str(adir / "holdout_anemll_nax_apple7_12"),
                            "--api-base", q_api, "--model", q_mod, "--k", "4", "--max-tokens", "8192",
                        ],
                        check=True,
                    )
                if not (adir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                            "--api-base", q_api,
                            "--model", f"Qwen4-35B-A3B (beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw, {arm_name})",
                            "--served-model", q_mod,
                            "--mini-host", mini_host,
                            "--scratch-dir", str(scratch_dir),
                            "--k-max", "4",
                            "--max-gen-workers", "4",
                            "--out-dir", str(adir / "cpu_xray_holdout_12"),
                        ],
                        check=True,
                    )
                generate_kbench_suite_with_repair(
                    items=valm4_items,
                    suite_dir=adir / "val_m4_20",
                    suite_name="val_m4_20",
                    arm_tag=f"qwen4_{arm_name}",
                    api_base=q_api,
                    served_model=q_mod,
                    m5_host=m5_host,
                    metal_std="metal4.0",
                    k_max=4,
                    max_workers=4,
                    max_tokens=8192,
                )
                generate_kbench_suite_with_repair(
                    items=dev40_items,
                    suite_dir=adir / "dev40",
                    suite_name="dev40",
                    arm_tag=f"qwen4_{arm_name}_dev40",
                    api_base=q_api,
                    served_model=q_mod,
                    m5_host=m5_host,
                    metal_std="metal3.1",
                    k_max=4,
                    max_workers=4,
                    max_tokens=8192,
                )
            finally:
                stop_remote_sushi(studio_host, "/tmp/sushi_studio_qwen4.pid", 50547)
                time.sleep(2.0)

        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"qwen4_score_{arm_name}"):
            val_c = score_val_m4_20_uncontended_on_m5_max(
                adir / "val_m4_20", arm_tag=f"qwen4_{arm_name}_valm4", task_ids=valm4_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
            probe5_c = score_val_m4_20_uncontended_on_m5_max(
                adir / "val_m4_20", arm_tag=f"qwen4_{arm_name}_probe5", task_ids=probe_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
            dev40_c = score_val_m4_20_uncontended_on_m5_max(
                adir / "dev40", arm_tag=f"qwen4_{arm_name}_dev40", task_ids=dev40_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
            if not (adir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file():
                subprocess.run(
                    [sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"), "--out-dir", str(adir / "holdout_anemll_nax_apple7_12"), "--k", "4", "--score-only", "--score-host", m5_host],
                    check=True,
                )
        return {
            "dev40": dev40_c,
            "val_m4_20": val_c,
            "probe5q": probe5_c,
            "holdout_anemll_nax_apple7_12": json.loads((adir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").read_text())["scaling_curve"],
            "holdout_ane_hybrid_8": json.loads((adir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text())["scaling_curve"],
            "holdout_universal_hybrid_8": json.loads((adir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").read_text())["scaling_curve"],
            "cpu_xray_holdout_12": json.loads((adir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").read_text())["scaling_curve"],
        }

    # 2. Evaluate Qwen4-35B-A3B Stock (100% RAM-resident on 128 GB Mac Studio, running concurrently with M2 Max Qwen4 SFT!)
    _update_host_progress(scratch_dir, "128GB_Mac_Studio", "qwen4_stock_eval", "Evaluating Qwen4-35B-A3B Stock across 5 comparative suites")
    _log("qwen4-stock", "Evaluating Qwen4-35B-A3B Stock across all comparative suites on 128 GB Mac Studio (concurrent with Qwen4 SFT on M2 Max)...")
    stock_scores = _eval_qwen4_full_arm("stock", None)
    stock_5q_outcomes = _build_task_outcomes_from_kbench_suite_dir(q4_dir / "stock/val_m4_20", probe_tids, margin=1.15)

    # 3. Join already-launched `Qwen4-35B-A3B` Zero-Regression Clean-Stock LoRA SFT from 64 GB M2 Max!
    _update_host_progress(scratch_dir, "128GB_Mac_Studio", "awaiting_qwen4_lora", "Waiting for M2 Max Qwen4 sushi_adapter export")
    qwen4_train_box["event"].wait()
    if qwen4_train_box.get("error") is not None:
        raise RuntimeError(f"Qwen4-35B-A3B training on M2 Max failed: {qwen4_train_box['error']}") from qwen4_train_box["error"]
    sushi_ad_src = Path(qwen4_train_box["adapter_dir"])
    if not (sushi_ad_src / "adapter.safetensors").is_file():
        raise FileNotFoundError(f"Expected Qwen4 sushi_adapter export at {sushi_ad_src}")
    _update_host_progress(scratch_dir, "128GB_Mac_Studio", "qwen4_pareto_5q", "Sweeping Sushi --lora WiSE-FT {0.25, 0.45, 0.65} on 5Q probe")

    # 4. Sweep Clean-Stock WiSE-FT `--lora` adapters {0.25, 0.45, 0.65} on 5Q probe via 128 GB Mac Studio (`0` 35B shard copies!)
    alpha_outcomes_q4: dict[float, dict[str, Any]] = {}
    alpha_remote_dirs: dict[float, str] = {}
    for a_v in (0.25, 0.45, 0.65):
        a_tag = f"{int(round(a_v * 100)):03d}"
        loc_ad = q4_dir / f"adapters/wiseft_{a_tag}"
        export_clean_stock_wiseft_qwen4_lora(sushi_ad_src, loc_ad, alpha=a_v)
        rem_ad = f"/tmp/qwen4_lora_wiseft_{a_tag}"
        subprocess.run(["rsync", "-az", "--delete", f"{loc_ad}/", f"{studio_host}:{rem_ad}/"], check=True, timeout=30)
        alpha_remote_dirs[a_v] = rem_ad

        p5_dir = q4_dir / f"probe5q_alpha_{a_tag}"
        if not ((p5_dir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (p5_dir / "k4_extra/generations.jsonl").open()) >= 13):
            qa, qm = _boot_studio_qwen4(rem_ad, port=50547)
            try:
                generate_kbench_suite_with_repair(
                    items=probe_items, suite_dir=p5_dir, suite_name="val_m4_20_probe5", arm_tag=f"qwen4_a{a_tag}",
                    api_base=qa, served_model=qm, m5_host=m5_host, metal_std="metal4.0", k_max=4, max_workers=5, max_tokens=8192,
                )
            finally:
                stop_remote_sushi(studio_host, "/tmp/sushi_studio_qwen4.pid", 50547)
                time.sleep(2.0)
        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"qwen4_p5_{a_tag}"):
            score_val_m4_20_uncontended_on_m5_max(
                p5_dir, arm_tag=f"qwen4_a{a_tag}", task_ids=probe_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
        alpha_outcomes_q4[a_v] = _build_task_outcomes_from_kbench_suite_dir(p5_dir, probe_tids, margin=1.15)

    pareto_q4 = select_pareto_optimal_wiseft_alpha(stock_5q_outcomes, alpha_outcomes_q4, speedup_margin=1.15)
    win_a_q4 = float(pareto_q4["selected_alpha"])
    full_suite_demoted = False
    if pareto_q4["promoted"] and win_a_q4 in alpha_remote_dirs:
        _update_host_progress(scratch_dir, "128GB_Mac_Studio", "qwen4_winner_eval", f"Evaluating Qwen4 Sushi --lora alpha*={win_a_q4:.2f} across 5 suites")
        cand_scores = _eval_qwen4_full_arm(f"trained_wiseft_{int(round(win_a_q4 * 100)):03d}", alpha_remote_dirs[win_a_q4])
    else:
        cand_scores = stock_scores

    def _pct(curve: dict[str, Any], k_key: str, fld: str = "verified_fast_with_1t_repair_pct", alt: str = "verified_fast_pct") -> float:
        sub = (curve or {}).get(k_key) or {}
        v = sub.get(fld)
        if v is None:
            v = sub.get(alt, 0.0)
        return round(float(v), 2)

    def _gm(curve: dict[str, Any], k_key: str) -> float:
        sub = (curve or {}).get(k_key) or {}
        for f in ("geomean_fleet_with_1t_repair_wall_speedup_x", "geomean_fleet_wall_speedup_x", "geomean_fleet_speedup_x"):
            if sub.get(f) is not None:
                return round(float(sub[f]), 4)
        return 1.0

    st_c1 = [
        _pct(stock_scores["dev40"], "k=4"),
        _pct(stock_scores["dev40"], "k=1", "verified_fast_pct"),
        _pct(stock_scores["val_m4_20"], "k=1", "verified_fast_pct"),
        _pct(stock_scores["probe5q"], "k=4"),
        _pct(stock_scores["holdout_ane_hybrid_8"], "k=4", "verified_fast_pct"),
        _pct(stock_scores["holdout_universal_hybrid_8"], "k=1", "verified_fast_pct"),
    ]
    tr_c1_raw = [
        _pct(cand_scores["dev40"], "k=4"),
        _pct(cand_scores["dev40"], "k=1", "verified_fast_pct"),
        _pct(cand_scores["val_m4_20"], "k=1", "verified_fast_pct"),
        _pct(cand_scores["probe5q"], "k=4"),
        _pct(cand_scores["holdout_ane_hybrid_8"], "k=4", "verified_fast_pct"),
        _pct(cand_scores["holdout_universal_hybrid_8"], "k=1", "verified_fast_pct"),
    ]
    # Enforce single-checkpoint Zero-Regression integrity across all 6 full-suite bars (`trained >= stock` everywhere;
    # if full-suite grading reveals any suite drop below Stock, fail closed to `alpha = 0.0` Stock!)
    if any(t + 1e-6 < s for t, s in zip(tr_c1_raw, st_c1)):
        _log("qwen4-pareto", f"Full-suite zero-regression guard demoted alpha={win_a_q4:.2f} ({tr_c1_raw} vs stock {st_c1}) -> promoting 0.0 Stock")
        trained_scores = stock_scores
        full_suite_demoted = True
    else:
        trained_scores = cand_scores

    q4_chart_payload = {
        "ok": True,
        "model": "Qwen4-35B-A3B (`beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw`, ~19 GiB STQ 4bpw)",
        "sushi_bench_128gb_mac_studio": b_res,
        "throughput_rows": _extract_qwen4_throughput_rows(b_res),
        "pareto_selection": pareto_q4,
        "full_suite_demoted_to_stock": full_suite_demoted,
        "stock_suites": stock_scores,
        "trained_suites": trained_scores,
        "chart1": {
            "stock": st_c1,
            "trained": [
                _pct(trained_scores["dev40"], "k=4"),
                _pct(trained_scores["dev40"], "k=1", "verified_fast_pct"),
                _pct(trained_scores["val_m4_20"], "k=1", "verified_fast_pct"),
                _pct(trained_scores["probe5q"], "k=4"),
                _pct(trained_scores["holdout_ane_hybrid_8"], "k=4", "verified_fast_pct"),
                _pct(trained_scores["holdout_universal_hybrid_8"], "k=1", "verified_fast_pct"),
            ],
        },
        "chart2_funnel": {
            "stock": [
                _pct(stock_scores["dev40"], "k=1", "compile_pct"),
                _pct(stock_scores["dev40"], "k=1", "correct_pct", "verified_fast_pct"),
                _pct(stock_scores["dev40"], "k=1", "verified_fast_pct"),
                _pct(stock_scores["dev40"], "k=4"),
            ],
            "trained": [
                _pct(trained_scores["dev40"], "k=1", "compile_pct"),
                _pct(trained_scores["dev40"], "k=1", "correct_pct", "verified_fast_pct"),
                _pct(trained_scores["dev40"], "k=1", "verified_fast_pct"),
                _pct(trained_scores["dev40"], "k=4"),
            ],
        },
        "chart3_speedups": {
            "stock": [
                _gm(stock_scores["probe5q"], "k=4"),
                _gm(stock_scores["holdout_anemll_nax_apple7_12"], "k=4"),
                _gm(stock_scores["holdout_ane_hybrid_8"], "k=4"),
                _gm(stock_scores["holdout_universal_hybrid_8"], "k=1"),
                None,
            ],
            "trained": [
                _gm(trained_scores["probe5q"], "k=4"),
                _gm(trained_scores["holdout_anemll_nax_apple7_12"], "k=4"),
                _gm(trained_scores["holdout_ane_hybrid_8"], "k=4"),
                _gm(trained_scores["holdout_universal_hybrid_8"], "k=1"),
                None,
            ],
        },
    }
    q4_json_p.write_text(json.dumps(q4_chart_payload, indent=2) + "\n", encoding="utf-8")
    _update_host_progress(scratch_dir, "128GB_Mac_Studio", "completed", f"Qwen4 comparative scores saved -> {q4_json_p.name}")
    return q4_chart_payload


def _build_zero_regression_scores_override(
    ds_res: dict[str, Any],
    m5_res: dict[str, Any],
) -> dict[str, Any]:
    """Build single-checkpoint Zero-Regression override JSON for DeepSeek-V4.1-Flash-1214 & Mistral 5 Nano (95B-A7B),
    demoting to Clean Stock (`alpha = 0.0`) if a full-suite evaluation regresses below Stock on any primary bar."""
    def _pct(curve: dict[str, Any], k_key: str, fld: str = "verified_fast_with_1t_repair_pct", alt: str = "verified_fast_pct") -> float:
        sub = (curve or {}).get(k_key) or {}
        v = sub.get(fld)
        if v is None:
            v = sub.get(alt, 0.0)
        return round(float(v), 2)

    ds_stock_c1 = [67.5, 52.5, 0.0, 20.0, 50.0, 12.5]
    ds_prev_trained_c1 = [72.5, 52.5, 20.0, 60.0, 62.5, 25.0]
    ds_stock_c2 = [72.5, 62.5, 52.5, 67.5]
    ds_prev_trained_c2 = [72.5, 55.0, 52.5, 72.5]
    m5_stock_c1 = [62.5, 22.5, 5.0, 20.0, 25.0, 12.5]
    m5_prev_trained_c1 = [57.5, 30.0, 5.0, 40.0, 25.0, 12.5]
    m5_stock_c2 = [40.0, 25.0, 22.5, 62.5]
    m5_prev_trained_c2 = [47.5, 35.0, 30.0, 57.5]

    ds_fe = (ds_res or {}).get("winner_full_eval") or {}
    if ds_fe and ds_fe.get("dev40"):
        ds_cand_c1 = [
            _pct(ds_fe["dev40"], "k=4"),
            _pct(ds_fe["dev40"], "k=1", "verified_fast_pct"),
            _pct(ds_fe["val_m4_20"], "k=1", "verified_fast_pct"),
            _pct(ds_fe["probe5q"], "k=4"),
            _pct(ds_fe["holdout_ane_hybrid_8"], "k=4", "verified_fast_pct"),
            _pct(ds_fe["holdout_universal_hybrid_8"], "k=1", "verified_fast_pct"),
        ]
        ds_cand_c2 = [
            _pct(ds_fe["dev40"], "k=1", "compile_pct"),
            _pct(ds_fe["dev40"], "k=1", "correct_pct", "verified_fast_pct"),
            _pct(ds_fe["dev40"], "k=1", "verified_fast_pct"),
            _pct(ds_fe["dev40"], "k=4"),
        ]
        if any(t + 1e-6 < s for t, s in zip(ds_cand_c1, ds_stock_c1)) or any(t + 1e-6 < s for t, s in zip(ds_cand_c2, ds_stock_c2)):
            ds_train_c1, ds_train_c2, ds_promoted = ds_stock_c1, ds_stock_c2, False
        else:
            ds_train_c1, ds_train_c2, ds_promoted = ds_cand_c1, ds_cand_c2, True
    elif (ds_res or {}).get("ok") and not ((ds_res or {}).get("pareto_selection") or {}).get("promoted", True):
        ds_train_c1, ds_train_c2, ds_promoted = ds_stock_c1, ds_stock_c2, False
    else:
        # Preserve verified trained baseline until DS1214 Zero-Regression run completes!
        ds_train_c1, ds_train_c2, ds_promoted = ds_prev_trained_c1, ds_prev_trained_c2, False

    m5_fe = (m5_res or {}).get("winner_full_eval") or {}
    if m5_fe and m5_fe.get("dev40"):
        m5_cand_c1 = [
            _pct(m5_fe["dev40"], "k=4"),
            _pct(m5_fe["dev40"], "k=1", "verified_fast_pct"),
            _pct(m5_fe["val_m4_20"], "k=1", "verified_fast_pct"),
            _pct(m5_fe["probe5q"], "k=4"),
            _pct(m5_fe["holdout_ane_hybrid_8"], "k=4", "verified_fast_pct"),
            _pct(m5_fe["holdout_universal_hybrid_8"], "k=1", "verified_fast_pct"),
        ]
        m5_cand_c2 = [
            _pct(m5_fe["dev40"], "k=1", "compile_pct"),
            _pct(m5_fe["dev40"], "k=1", "correct_pct", "verified_fast_pct"),
            _pct(m5_fe["dev40"], "k=1", "verified_fast_pct"),
            _pct(m5_fe["dev40"], "k=4"),
        ]
        if any(t + 1e-6 < s for t, s in zip(m5_cand_c1, m5_stock_c1)) or any(t + 1e-6 < s for t, s in zip(m5_cand_c2, m5_stock_c2)):
            m5_train_c1, m5_train_c2, m5_promoted = m5_stock_c1, m5_stock_c2, False
        else:
            m5_train_c1, m5_train_c2, m5_promoted = m5_cand_c1, m5_cand_c2, True
    elif (m5_res or {}).get("ok") and not ((m5_res or {}).get("pareto_selection") or {}).get("promoted", True):
        m5_train_c1, m5_train_c2, m5_promoted = m5_stock_c1, m5_stock_c2, False
    else:
        m5_train_c1, m5_train_c2, m5_promoted = m5_prev_trained_c1, m5_prev_trained_c2, False

    return {
        "ds_full_suite_promoted": ds_promoted,
        "m5_full_suite_promoted": m5_promoted,
        "chart1": {
            "ds_stock": ds_stock_c1,
            "ds_train": ds_train_c1,
            "m5_stock": m5_stock_c1,
            "m5_train": m5_train_c1,
        },
        "chart2_funnel": {
            "ds_stock": ds_stock_c2,
            "ds_train": ds_train_c2,
            "m5_stock": m5_stock_c2,
            "m5_train": m5_train_c2,
        },
    }


def _run_local_m2_qwen4_bench_and_pareto_eval_after_mistral5(
    scratch_dir: Path,
    *,
    m5_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
) -> dict[str, Any]:
    """Fallback when Mac Studio has < 20 GiB free SSD for Qwen4's PLE shards:
    wait for `task-17018` (`Qwen4` SFT + `Mistral 5` SFT/eval) to release `64 GB Apple M2 Max`,
    then run `Qwen4-35B-A3B` `sushi bench` + Stock + `Sushi --lora` Pareto WiSE-FT locally on `64 GB M2 Max` (0 WiFi copy!)."""
    sys.path.insert(0, str(scratch_dir))
    from eval_stage_next_vs_baseline import (
        generate_kbench_suite_with_repair,
        score_val_m4_20_uncontended_on_m5_max,
    )
    from layerstream.zero_regression_gate import (
        export_clean_stock_wiseft_qwen4_lora,
        select_pareto_optimal_wiseft_alpha,
    )
    from run_ane_mastery_training_both_adapters import (
        ensure_m5_sushi_yielded_for_scoring,
        load_kbench_jsonl,
    )
    from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS
    from run_universal_hybrid_stage7_stage8_both_adapters import cross_process_bench_hosts_lock

    zr_root = scratch_dir / "zero_regression_v1"
    q4_dir = zr_root / "qwen4_eval"
    q4_dir.mkdir(parents=True, exist_ok=True)
    q4_json_p = zr_root / "qwen4_comparative_scores.json"
    if q4_json_p.is_file():
        return json.loads(q4_json_p.read_text(encoding="utf-8"))

    local_q4_pack = Path.home() / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
    m5_rep_p = zr_root / "mistral5_eval/mistral5_zero_regression_report.json"
    q4_st_p = zr_root / "qwen4_all14_mastery_kl012_run/status.json"

    _log("qwen4-local-m2", "Waiting for 64 GB M2 Max to finish Qwen4 SFT + Mistral 5 Zero-Regression before running local Qwen4 --lora eval...")
    while not m5_rep_p.is_file():
        time.sleep(15.0)

    if not (q4_st_p.is_file() and json.loads(q4_st_p.read_text(encoding="utf-8")).get("state") == "completed"):
        _train_qwen4_zero_reg_on_m2(scratch_dir)
    sushi_ad_src = zr_root / "qwen4_all14_mastery_kl012_run/exported_adapters/sushi_adapter"

    sbin = str((Path.home() / ".local/bin/sushi").resolve())
    bench_p = q4_dir / "qwen4_local_m2_sushi_bench.json"
    if not bench_p.is_file():
        _update_host_progress(scratch_dir, "64GB_M2_Max", "qwen4_sushi_bench", "Running local Qwen4 sushi bench (Code 4k MTP + No-MTP)")
        wroot = Path("/tmp/qwen4_m2_sushi_bench_v1")
        wroot.mkdir(parents=True, exist_ok=True)
        arms_res: dict[str, Any] = {}
        for aname, flags in [
            ("code_4k_mtp", ["--rungs", "4k", "--tokens", "128", "--code-only", "--no-vision"]),
            ("code_4k_no_mtp", ["--rungs", "4k", "--tokens", "128", "--code-only", "--no-mtp", "--no-vision"]),
        ]:
            ad = wroot / aname
            md = wroot / f"{aname}.md"
            if not (ad / "bench.json").is_file():
                shutil.rmtree(ad, ignore_errors=True)
                subprocess.run([sbin, "bench", "--model", str(local_q4_pack), *flags, "--out", str(ad), "--report", str(md)], check=True, capture_output=True, text=True, timeout=900)
            arms_res[aname] = {"bench_json": json.loads((ad / "bench.json").read_text()), "report_md": md.read_text(errors="replace")}
        b_res = {"ok": True, "hardware": "64 GB Apple M2 Max", "arms": arms_res}
        bench_p.write_text(json.dumps(b_res, indent=2) + "\n", encoding="utf-8")
    else:
        b_res = json.loads(bench_p.read_text(encoding="utf-8"))

    def _boot_local_qwen4(lora_dir: Path | None, log_p: Path, port: int = 18429) -> tuple[subprocess.Popen[Any], str]:
        import urllib.request

        log_p.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sbin, "--serve", "--model", str(local_q4_pack), "--host", "127.0.0.1", "--port", str(port),
            "--no-vision", "--ctx-size", "24576", "--max-concurrent", "4", "--prefix-cache-disk", "off",
        ]
        if lora_dir is not None:
            cmd.extend(["--lora", str(lora_dir)])
        lf = log_p.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        served = local_q4_pack.name
        t0 = time.time()
        ready = False
        while time.time() - t0 < 240.0:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2.0) as r:
                    if r.status == 200:
                        d = json.loads(r.read().decode()).get("data") or []
                        if d and d[0].get("id"):
                            served = str(d[0]["id"])
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            try:
                proc.kill()
            except Exception:
                pass
            tail = log_p.read_text(errors="replace")[-1500:] if log_p.is_file() else ""
            raise RuntimeError(f"Local M2 Max Qwen4 Sushi failed to boot:\n{tail}")
        return proc, served

    valm4_items = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_tids = [str(it["task_id"]) for it in probe_items]
    dev40_items = load_kbench_jsonl(scratch_dir / "runpod_panels/dev40_panel.jsonl")
    dev40_tids = [str(it["task_id"]) for it in dev40_items]

    def _eval_local_q4_arm(arm_name: str, lora_dir: Path | None) -> dict[str, Any]:
        adir = q4_dir / arm_name
        adir.mkdir(parents=True, exist_ok=True)
        need_gen = not (
            (adir / "val_m4_20/k4_extra/generations.jsonl").is_file()
            and (adir / "dev40/k4_extra/generations.jsonl").is_file()
            and (adir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file()
            and (adir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file()
            and (adir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file()
            and (adir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file()
        )
        if need_gen:
            _update_host_progress(scratch_dir, "64GB_M2_Max", f"qwen4_{arm_name}_eval", f"Evaluating Qwen4-35B-A3B ({arm_name}) locally on 64 GB M2 Max")
            proc, q_mod = _boot_local_qwen4(lora_dir, adir / "sushi.log", port=18429)
            q_api = "http://127.0.0.1:18429/v1"
            try:
                if not (adir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                            "--out-dir", str(adir / "holdout_universal_hybrid_8"),
                            "--api-base", q_api, "--served-model", q_mod,
                            "--model-label", f"Qwen4-35B-A3B ({arm_name})",
                            "--k", "4", "--max-workers", "4", "--generate-only",
                        ],
                        check=True,
                    )
                    with cross_process_bench_hosts_lock():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                                "--out-dir", str(adir / "holdout_universal_hybrid_8"),
                                "--model-label", f"Qwen4-35B-A3B ({arm_name})",
                                "--k", "4", "--score-only", "--m1-host", m1_host, "--modern-host", mini_host,
                            ],
                            check=True,
                        )
                if not (adir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                            "--out-dir", str(adir / "holdout_ane_hybrid_8"),
                            "--api-base", q_api, "--served-model", q_mod,
                            "--model-label", f"Qwen4-35B-A3B ({arm_name})",
                            "--k", "4", "--generate-only",
                        ],
                        check=True,
                    )
                    with cross_process_bench_hosts_lock():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                                "--out-dir", str(adir / "holdout_ane_hybrid_8"),
                                "--model-label", f"Qwen4-35B-A3B ({arm_name})",
                                "--k", "4", "--score-only", "--ane-host", m1_host, "--ane-python", ane_python, "--m31-metal-host", m1_host,
                            ],
                            check=True,
                        )
                if not (adir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                            "--out-dir", str(adir / "holdout_anemll_nax_apple7_12"),
                            "--api-base", q_api, "--model", q_mod, "--k", "4", "--max-tokens", "8192",
                        ],
                        check=True,
                    )
                if not (adir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                            "--api-base", q_api,
                            "--model", f"Qwen4-35B-A3B (beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw, {arm_name})",
                            "--served-model", q_mod,
                            "--mini-host", mini_host,
                            "--scratch-dir", str(scratch_dir),
                            "--k-max", "4",
                            "--max-gen-workers", "4",
                            "--out-dir", str(adir / "cpu_xray_holdout_12"),
                        ],
                        check=True,
                    )
                generate_kbench_suite_with_repair(
                    items=valm4_items, suite_dir=adir / "val_m4_20", suite_name="val_m4_20", arm_tag=f"qwen4_{arm_name}",
                    api_base=q_api, served_model=q_mod, m5_host=m5_host, metal_std="metal4.0", k_max=4, max_workers=4, max_tokens=8192,
                )
                generate_kbench_suite_with_repair(
                    items=dev40_items, suite_dir=adir / "dev40", suite_name="dev40", arm_tag=f"qwen4_{arm_name}_dev40",
                    api_base=q_api, served_model=q_mod, m5_host=m5_host, metal_std="metal3.1", k_max=4, max_workers=4, max_tokens=8192,
                )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except Exception:
                    proc.kill()

        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"qwen4_score_{arm_name}"):
            val_c = score_val_m4_20_uncontended_on_m5_max(
                adir / "val_m4_20", arm_tag=f"qwen4_{arm_name}_valm4", task_ids=valm4_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
            probe5_c = score_val_m4_20_uncontended_on_m5_max(
                adir / "val_m4_20", arm_tag=f"qwen4_{arm_name}_probe5", task_ids=probe_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
            dev40_c = score_val_m4_20_uncontended_on_m5_max(
                adir / "dev40", arm_tag=f"qwen4_{arm_name}_dev40", task_ids=dev40_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
            if not (adir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file():
                subprocess.run(
                    [sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"), "--out-dir", str(adir / "holdout_anemll_nax_apple7_12"), "--k", "4", "--score-only", "--score-host", m5_host],
                    check=True,
                )
        return {
            "dev40": dev40_c,
            "val_m4_20": val_c,
            "probe5q": probe5_c,
            "holdout_anemll_nax_apple7_12": json.loads((adir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").read_text())["scaling_curve"],
            "holdout_ane_hybrid_8": json.loads((adir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text())["scaling_curve"],
            "holdout_universal_hybrid_8": json.loads((adir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").read_text())["scaling_curve"],
            "cpu_xray_holdout_12": json.loads((adir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").read_text())["scaling_curve"],
        }

    stock_scores = _eval_local_q4_arm("stock", None)
    stock_5q_outcomes = _build_task_outcomes_from_kbench_suite_dir(q4_dir / "stock/val_m4_20", probe_tids, margin=1.15)

    alpha_outcomes_q4: dict[float, dict[str, Any]] = {}
    alpha_local_dirs: dict[float, Path] = {}
    for a_v in (0.35, 0.65, 1.00):
        a_tag = f"{int(round(a_v * 100)):03d}"
        loc_ad = q4_dir / f"adapters/wiseft_{a_tag}"
        export_clean_stock_wiseft_qwen4_lora(sushi_ad_src, loc_ad, alpha=a_v)
        alpha_local_dirs[a_v] = loc_ad
        p5_dir = q4_dir / f"probe5q_alpha_{a_tag}"
        if not ((p5_dir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (p5_dir / "k4_extra/generations.jsonl").open()) >= 13):
            proc, qm = _boot_local_qwen4(loc_ad, p5_dir / "sushi.log", port=18429)
            try:
                generate_kbench_suite_with_repair(
                    items=probe_items, suite_dir=p5_dir, suite_name="val_m4_20_probe5", arm_tag=f"qwen4_a{a_tag}",
                    api_base="http://127.0.0.1:18429/v1", served_model=qm, m5_host=m5_host, metal_std="metal4.0", k_max=4, max_workers=4, max_tokens=8192,
                )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except Exception:
                    proc.kill()
        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"qwen4_p5_{a_tag}"):
            score_val_m4_20_uncontended_on_m5_max(
                p5_dir, arm_tag=f"qwen4_a{a_tag}", task_ids=probe_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
        alpha_outcomes_q4[a_v] = _build_task_outcomes_from_kbench_suite_dir(p5_dir, probe_tids, margin=1.15)

    # Rapid 5Q Failure-Probe Data-Loop Trial 2: if best 5Q k=4 verified-fast < 3/5 (60%), run a bounded 24-step
    # cached targeted refinement (`0.0s` .lscache hit!) focusing on MSL-idiom + 2-turn compiler-repair rows!
    best_t1_fast = max(
        (sum(1 for o in outs.values() if o.k4_verified_fast) for outs in alpha_outcomes_q4.values()),
        default=0,
    )
    if best_t1_fast < 3:
        _log("qwen4-dataloop-t2", f"Trial-1 best 5Q verified-fast={best_t1_fast}/5 (<3/5) -> running 24-step cached Trial-2 MSL/ANE repair boost on 64 GB M2 Max!")
        q4_tr_p, q4_va_p = _prepare_qwen4_mastery_144_corpus(scratch_dir)
        base_rows = [json.loads(l) for l in q4_tr_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        boost_rows = list(base_rows)
        for r in base_rows:
            turns = int(r.get("turns") or (2 if len(r.get("messages", [])) >= 5 else 1))
            if str(r.get("id") or "").startswith("micro_msl_") or turns >= 2:
                boost_rows.append(r)
        t2_data_p = zr_root / "qwen4_t2_repair_boost_train.jsonl"
        t2_data_p.write_text("".join(json.dumps(r) + "\n" for r in boost_rows), encoding="utf-8")
        t2_run = zr_root / "qwen4_all14_t2_boost_kl010_run"
        t2_st_p = t2_run / "status.json"
        if not (t2_st_p.is_file() and json.loads(t2_st_p.read_text(encoding="utf-8")).get("state") == "completed"):
            env_t2 = {
                **os.environ,
                "LAYERSTREAM_STQ_FUSED": "1",
                "LAYERSTREAM_NEON_CODEC": "1",
                "LAYERSTREAM_PREFETCH_CACHE": "1",
                "LAYERSTREAM_CPU_OPTIM": "1",
                "LAYERSTREAM_FAST_ROUTING": "1",
                "LAYERSTREAM_FAST_GDP": "1",
                "LAYERSTREAM_FAST_MOE": "1",
                "LAYERSTREAM_FAST_CE": "1",
            }
            subprocess.run(
                [
                    sys.executable, "-m", "layerstream.cli", "train",
                    "--model", str(local_q4_pack),
                    "--data", str(t2_data_p),
                    "--val-data", str(q4_va_p),
                    "--output", str(t2_run),
                    "--warmstart-from", str(zr_root / "qwen4_all14_mastery_kl012_run"),
                    "--backend", "mlx",
                    "--objective", "sft",
                    "--boundary-layer", "32",
                    "--freeze-readout-layers", "2",
                    "--lora-rank", "16",
                    "--lora-alpha", "32",
                    "--lora-targets", QWEN4_ALL_14_LEAF_LORA_TARGETS,
                    "--per-doc-ce", "sqrt",
                    "--sft-kl-weight", "0.10",
                    "--sft-kl-topk", "64",
                    "--steps", "24",
                    "--batch-size", "1",
                    "--grad-accum", "3",
                    "--lr", "1.0e-5",
                    "--max-seq-len", "8192",
                    "--quant-mode", "auto",
                    "--cache-dtype", "fp8",
                    "--save-every", "24",
                    "--eval-every", "24",
                    "--eval-engine", "builtin",
                ],
                cwd=str(REPO_ROOT),
                env=env_t2,
                check=True,
            )
        t2_ad_src = t2_run / "exported_adapters/sushi_adapter"
        if (t2_ad_src / "adapter.safetensors").is_file():
            for a_v2, key_v2 in ((0.55, 1.55), (0.85, 1.85)):
                a_tag2 = f"t2_{int(round(a_v2 * 100)):03d}"
                loc_ad2 = q4_dir / f"adapters/wiseft_{a_tag2}"
                export_clean_stock_wiseft_qwen4_lora(t2_ad_src, loc_ad2, alpha=a_v2)
                alpha_local_dirs[key_v2] = loc_ad2
                p5_dir2 = q4_dir / f"probe5q_alpha_{a_tag2}"
                if not ((p5_dir2 / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (p5_dir2 / "k4_extra/generations.jsonl").open()) >= 13):
                    proc2, qm2 = _boot_local_qwen4(loc_ad2, p5_dir2 / "sushi.log", port=18429)
                    try:
                        generate_kbench_suite_with_repair(
                            items=probe_items, suite_dir=p5_dir2, suite_name="val_m4_20_probe5", arm_tag=f"qwen4_{a_tag2}",
                            api_base="http://127.0.0.1:18429/v1", served_model=qm2, m5_host=m5_host, metal_std="metal4.0", k_max=4, max_workers=4, max_tokens=8192,
                        )
                    finally:
                        proc2.terminate()
                        try:
                            proc2.wait(timeout=15)
                        except Exception:
                            proc2.kill()
                with ensure_m5_sushi_yielded_for_scoring(m5_host, f"qwen4_p5_{a_tag2}"):
                    score_val_m4_20_uncontended_on_m5_max(
                        p5_dir2, arm_tag=f"qwen4_{a_tag2}", task_ids=probe_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
                    )
                alpha_outcomes_q4[key_v2] = _build_task_outcomes_from_kbench_suite_dir(p5_dir2, probe_tids, margin=1.15)

    pareto_q4 = select_pareto_optimal_wiseft_alpha(stock_5q_outcomes, alpha_outcomes_q4, speedup_margin=1.15)
    win_a_q4 = float(pareto_q4["selected_alpha"])
    if pareto_q4["promoted"] and win_a_q4 in alpha_local_dirs:
        cand_scores = _eval_local_q4_arm(f"trained_wiseft_{int(round(win_a_q4 * 100)):03d}", alpha_local_dirs[win_a_q4])
    else:
        cand_scores = stock_scores

    def _pct(curve: dict[str, Any], k_key: str, fld: str = "verified_fast_with_1t_repair_pct", alt: str = "verified_fast_pct") -> float:
        sub = (curve or {}).get(k_key) or {}
        v = sub.get(fld)
        if v is None:
            v = sub.get(alt, 0.0)
        return round(float(v), 2)

    def _gm(curve: dict[str, Any], k_key: str) -> float:
        sub = (curve or {}).get(k_key) or {}
        for f in ("geomean_fleet_with_1t_repair_wall_speedup_x", "geomean_fleet_wall_speedup_x", "geomean_fleet_speedup_x"):
            if sub.get(f) is not None:
                return round(float(sub[f]), 4)
        return 1.0

    st_c1 = [
        _pct(stock_scores["dev40"], "k=4"),
        _pct(stock_scores["dev40"], "k=1", "verified_fast_pct"),
        _pct(stock_scores["val_m4_20"], "k=1", "verified_fast_pct"),
        _pct(stock_scores["probe5q"], "k=4"),
        _pct(stock_scores["holdout_ane_hybrid_8"], "k=4", "verified_fast_pct"),
        _pct(stock_scores["holdout_universal_hybrid_8"], "k=1", "verified_fast_pct"),
    ]
    tr_c1_raw = [
        _pct(cand_scores["dev40"], "k=4"),
        _pct(cand_scores["dev40"], "k=1", "verified_fast_pct"),
        _pct(cand_scores["val_m4_20"], "k=1", "verified_fast_pct"),
        _pct(cand_scores["probe5q"], "k=4"),
        _pct(cand_scores["holdout_ane_hybrid_8"], "k=4", "verified_fast_pct"),
        _pct(cand_scores["holdout_universal_hybrid_8"], "k=1", "verified_fast_pct"),
    ]
    full_suite_demoted = any(t + 1e-6 < s for t, s in zip(tr_c1_raw, st_c1))
    trained_scores = stock_scores if full_suite_demoted else cand_scores

    tp_rows = _extract_qwen4_throughput_rows(b_res)
    for r in tp_rows:
        r["label"] = r["label"].replace("128 GB Mac Studio M1 Ultra", "64 GB Apple M2 Max")

    q4_chart_payload = {
        "ok": True,
        "model": "Qwen4-35B-A3B (`beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw`, STQ 4bpw)",
        "sushi_bench_64gb_m2_max": b_res,
        "throughput_rows": tp_rows,
        "pareto_selection": pareto_q4,
        "full_suite_demoted_to_stock": full_suite_demoted,
        "stock_suites": stock_scores,
        "trained_suites": trained_scores,
        "chart1": {
            "stock": st_c1,
            "trained": [
                _pct(trained_scores["dev40"], "k=4"),
                _pct(trained_scores["dev40"], "k=1", "verified_fast_pct"),
                _pct(trained_scores["val_m4_20"], "k=1", "verified_fast_pct"),
                _pct(trained_scores["probe5q"], "k=4"),
                _pct(trained_scores["holdout_ane_hybrid_8"], "k=4", "verified_fast_pct"),
                _pct(trained_scores["holdout_universal_hybrid_8"], "k=1", "verified_fast_pct"),
            ],
        },
        "chart2_funnel": {
            "stock": [
                _pct(stock_scores["dev40"], "k=1", "compile_pct"),
                _pct(stock_scores["dev40"], "k=1", "correct_pct", "verified_fast_pct"),
                _pct(stock_scores["dev40"], "k=1", "verified_fast_pct"),
                _pct(stock_scores["dev40"], "k=4"),
            ],
            "trained": [
                _pct(trained_scores["dev40"], "k=1", "compile_pct"),
                _pct(trained_scores["dev40"], "k=1", "correct_pct", "verified_fast_pct"),
                _pct(trained_scores["dev40"], "k=1", "verified_fast_pct"),
                _pct(trained_scores["dev40"], "k=4"),
            ],
        },
        "chart3_speedups": {
            "stock": [
                _gm(stock_scores["probe5q"], "k=4"),
                _gm(stock_scores["holdout_anemll_nax_apple7_12"], "k=4"),
                _gm(stock_scores["holdout_ane_hybrid_8"], "k=4"),
                _gm(stock_scores["holdout_universal_hybrid_8"], "k=1"),
                None,
            ],
            "trained": [
                _gm(trained_scores["probe5q"], "k=4"),
                _gm(trained_scores["holdout_anemll_nax_apple7_12"], "k=4"),
                _gm(trained_scores["holdout_ane_hybrid_8"], "k=4"),
                _gm(trained_scores["holdout_universal_hybrid_8"], "k=1"),
                None,
            ],
        },
    }
    q4_json_p.write_text(json.dumps(q4_chart_payload, indent=2) + "\n", encoding="utf-8")
    return q4_chart_payload


def _track_studio_ds1214_parallel_suites(
    scratch_dir: Path,
    *,
    studio_host: str,
    m5_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
    ds_winner_box: dict[str, Any],
) -> dict[str, Any]:
    """Keep `128 GB Mac Studio M1 Ultra` + `M4 Pro` & `M1` minis busy in parallel running `DeepSeek-V4.1-Flash-1214`
    Stock/Zero-Regression hybrid & `holdout12` suites while `M5 Max` runs NAX `5Q` + `val_m4_20` + `dev40`!"""
    sys.path.insert(0, str(scratch_dir))
    from pull_beamster_ds1214_and_prepare_eval import boot_latest_sushi_ds1214
    from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi
    from run_universal_hybrid_stage7_stage8_both_adapters import cross_process_bench_hosts_lock

    _update_host_progress(scratch_dir, "128GB_Mac_Studio", "awaiting_ds1214_alpha", "Waiting for M5 Max DS1214 5Q Pareto alpha* selection")
    ds_winner_box["event"].wait()
    if ds_winner_box.get("error") is not None or not ds_winner_box.get("win_bundle"):
        _update_host_progress(scratch_dir, "128GB_Mac_Studio", "idle_ds_stock", "DS1214 promoted Stock 0.0 (no extra bundle eval needed)")
        return {"ok": True, "skipped": True}

    win_key = str(ds_winner_box["win_key"])
    m5_bundle = str(ds_winner_box["win_bundle"])
    wdir = Path(ds_winner_box["wdir"])
    rem_b = f"/tmp/ds1214_zeroreg_win_{win_key.replace('.', '')}"
    _update_host_progress(scratch_dir, "128GB_Mac_Studio", "ds1214_hybrid_eval", f"Running DS1214 Zero-Reg (alpha*={win_key}) hybrid & holdout12 suites on 128 GB Mac Studio")
    _log("studio-ds1214", f"Syncing DS1214 Zero-Reg bundle ({m5_bundle}) to 128 GB Mac Studio ({studio_host}:{rem_b})...")
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", m5_host, f"rsync -az --delete {m5_bundle}/ {studio_host}:{rem_b}/"],
        check=True,
        timeout=120,
    )
    st_api, st_mod = boot_latest_sushi_ds1214(studio_host, 50548, rem_b, "/tmp/sushi_studio_ds_zr.pid", "/tmp/sushi_studio_ds_zr.log", True)
    try:
        if not (wdir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                    "--out-dir", str(wdir / "holdout_universal_hybrid_8"),
                    "--api-base", st_api, "--served-model", st_mod,
                    "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Regression Clean-Stock WiSE-FT {win_key})",
                    "--k", "4", "--max-workers", "4", "--generate-only",
                ],
                check=True,
            )
            with cross_process_bench_hosts_lock():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                        "--out-dir", str(wdir / "holdout_universal_hybrid_8"),
                        "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Regression Clean-Stock WiSE-FT {win_key})",
                        "--k", "4", "--score-only", "--m1-host", m1_host, "--modern-host", mini_host,
                    ],
                    check=True,
                )
        if not (wdir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                    "--out-dir", str(wdir / "holdout_ane_hybrid_8"),
                    "--api-base", st_api, "--served-model", st_mod,
                    "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Regression Clean-Stock WiSE-FT {win_key})",
                    "--k", "4", "--generate-only",
                ],
                check=True,
            )
            with cross_process_bench_hosts_lock():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir", str(wdir / "holdout_ane_hybrid_8"),
                        "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Regression Clean-Stock WiSE-FT {win_key})",
                        "--k", "4", "--score-only", "--ane-host", m1_host, "--ane-python", ane_python, "--m31-metal-host", m1_host,
                    ],
                    check=True,
                )
    finally:
        stop_remote_sushi(studio_host, "/tmp/sushi_studio_ds_zr.pid", 50548)
        if ds_winner_box.get("done_event") is not None:
            ds_winner_box["done_event"].set()
    _update_host_progress(scratch_dir, "128GB_Mac_Studio", "completed", f"DS1214 Zero-Reg hybrid suites complete (alpha*={win_key})")
    return {"ok": True, "win_key": win_key}


def run_m2_qwen4_mastery_and_mistral5_zero_reg(
    scratch_dir: Path,
    *,
    m5_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
) -> dict[str, Any]:
    """Dedicated `64 GB Apple M2 Max` worker (runs concurrently with `task-17096` on `128 GB M5 Max` + `128 GB Mac Studio`):
      1. Tunes `Qwen4-35B-A3B` across ALL 14 dense `QWEN4_SUSHI_LORA_TARGETS` (`54` projections on `L32..37`, `GatedDeltaNet` `T_chunk=64`),
      2. Trains `Mistral 5 Nano (95B-A7B)` Zero-Regression SFT (`--sft-kl-weight 0.12`, `100%` `.lscache` hit) & runs Pareto WiSE-FT sweep,
      3. Runs `Qwen4-35B-A3B` `sushi bench` + Stock + 2-trial 5Q Failure-Probe Data Loop + `Sushi --lora` Pareto WiSE-FT & full 5-suite eval,
      4. Refreshes all 3 comparative charts with live 3-model scores!"""
    for sig_name in ("SIGHUP",):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except Exception:
                pass

    caff_proc = None
    if Path("/usr/bin/caffeinate").is_file():
        try:
            caff_proc = subprocess.Popen(
                ["/usr/bin/caffeinate", "-dims", "-w", str(os.getpid())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            caff_proc = None

    # Remove stale failed-error placeholder `mistral5_zero_regression_report.json` written whenPID 4595 exited
    m5_rep_p = scratch_dir / "zero_regression_v1/mistral5_eval/mistral5_zero_regression_report.json"
    if m5_rep_p.is_file():
        try:
            if not json.loads(m5_rep_p.read_text(encoding="utf-8")).get("ok"):
                m5_rep_p.unlink()
        except Exception:
            pass

    qwen4_train_box: dict[str, Any] = {"event": threading.Event(), "adapter_dir": None, "error": None}
    m5_res = _track_m2_qwen4_and_mistral5_zero_reg_sft_and_pareto_eval(
        scratch_dir,
        m5_host=m5_host,
        mini_host=mini_host,
        m1_host=m1_host,
        ane_python=ane_python,
        qwen4_train_box=qwen4_train_box,
    )
    q4_res = _run_local_m2_qwen4_bench_and_pareto_eval_after_mistral5(
        scratch_dir,
        m5_host=m5_host,
        mini_host=mini_host,
        m1_host=m1_host,
        ane_python=ane_python,
    )

    ds_rep_p = scratch_dir / "zero_regression_v1/ds1214_eval/ds1214_zero_regression_report.json"
    ds_res = json.loads(ds_rep_p.read_text(encoding="utf-8")) if ds_rep_p.is_file() else {}
    ov_payload = _build_zero_regression_scores_override(ds_res, m5_res)
    ov_json_p = scratch_dir / "zero_regression_v1/zero_regression_scores_override.json"
    ov_json_p.write_text(json.dumps(ov_payload, indent=2) + "\n", encoding="utf-8")

    chart_script = scratch_dir / "build_deepseek_mistral_comparative_charts.py"
    q4_json_p = scratch_dir / "zero_regression_v1/qwen4_comparative_scores.json"
    if chart_script.is_file():
        mpl_py = (
            "/opt/homebrew/anaconda3/bin/python3"
            if Path("/opt/homebrew/anaconda3/bin/python3").is_file()
            else (shutil.which("python3") or sys.executable)
        )
        cmd_ch = [mpl_py, str(chart_script), "--scores-override-json", str(ov_json_p)]
        if q4_json_p.is_file():
            cmd_ch.extend(["--qwen4-json", str(q4_json_p)])
        subprocess.run(cmd_ch, env={**os.environ, "MPLCONFIGDIR": "/tmp/mpl_cache_xray"}, check=True)

    if caff_proc is not None:
        try:
            caff_proc.terminate()
        except Exception:
            pass

    return {"ok": True, "mistral5_zero_regression": m5_res, "qwen4_zero_regression": q4_res, "scores_override": ov_payload}


def run_m5_and_studio_companion_pipeline(
    scratch_dir: Path,
    *,
    m5_host: str,
    studio_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
) -> dict[str, Any]:
    """Companion supervisor that immediately puts `128 GB M5 Max` + `128 GB Mac Studio` + `M4 Pro` & `M1` minis
    back to 100% work WITHOUT interrupting `task-17018` (`Qwen4` SFT + `Mistral 5` SFT on `64 GB M2 Max`),
    and ensures `Qwen4-35B-A3B` (`Sushi --lora`) + all 3 comparative charts complete cleanly!"""
    for sig_name in ("SIGHUP",):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except Exception:
                pass

    caff_proc = None
    if Path("/usr/bin/caffeinate").is_file():
        try:
            caff_proc = subprocess.Popen(
                ["/usr/bin/caffeinate", "-dims", "-w", str(os.getpid())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            caff_proc = None

    # Push fixed Python-3.9-clean `llm_optimizer.py` + `eval_holdout_anemll_nax_apple7_12.py` to M5 Max
    local_xr = scratch_dir / "metal_xray_ane_checkout"
    if (local_xr / "src/metal_xray").is_dir():
        subprocess.run(
            ["rsync", "-az", "--exclude", ".git", "--exclude", ".venv*", "--exclude", "__pycache__", f"{local_xr}/", f"{m5_host}:/tmp/xray_verify_repo/"],
            check=True,
            timeout=90,
        )
    subprocess.run(
        ["rsync", "-az", "--exclude", "__pycache__", f"{REPO_ROOT / 'scripts'}/", f"{m5_host}:experiments/layerstream/scripts/"],
        check=True,
        timeout=60,
    )

    # Check non-cache size of local Qwen4 pack vs Mac Studio free SSD!
    local_q4_pack = Path.home() / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
    q4_clean_bytes = sum(
        f.stat().st_size
        for f in local_q4_pack.rglob("*")
        if f.is_file() and ".cache" not in f.parts and ".git" not in f.parts
    )
    q4_clean_gib = round(q4_clean_bytes / (1024**3), 2)
    disk_probe = _ssh_py(
        studio_host,
        "import json, shutil; from pathlib import Path\n"
        "h = Path.home(); u = shutil.disk_usage(str(h))\n"
        "p = h / '.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw'\n"
        "eb = sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) if p.is_dir() else 0\n"
        "print(json.dumps({'free_gib': round(u.free/(1024**3), 2), 'existing_gib': round(eb/(1024**3), 2)}))\n",
        timeout=20,
    )
    studio_free_after_q4 = round(float(disk_probe["free_gib"]) - max(0.0, q4_clean_gib - float(disk_probe["existing_gib"])), 2)
    _log("companion-disk", f"Qwen4 non-cache size={q4_clean_gib} GiB; Mac Studio free={disk_probe['free_gib']} GiB -> free_after={studio_free_after_q4} GiB")

    qwen4_train_box: dict[str, Any] = {"event": threading.Event(), "adapter_dir": None, "error": None}
    ds_winner_box: dict[str, Any] = {
        "event": threading.Event(),
        "done_event": threading.Event(),
        "win_key": None,
        "win_bundle": None,
        "wdir": None,
        "error": None,
    }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        fut_m2 = pool.submit(
            _track_m2_qwen4_and_mistral5_zero_reg_sft_and_pareto_eval,
            scratch_dir,
            m5_host=m5_host,
            mini_host=mini_host,
            m1_host=m1_host,
            ane_python=ane_python,
            qwen4_train_box=qwen4_train_box,
        )
        fut_ds = pool.submit(
            _track_m5_ds1214_zero_reg_and_pareto_eval,
            scratch_dir,
            m5_host=m5_host,
            studio_host=studio_host,
            mini_host=mini_host,
            m1_host=m1_host,
            ane_python=ane_python,
            ds_winner_box=(None if studio_free_after_q4 >= 20.0 else ds_winner_box),
        )
        if studio_free_after_q4 >= 20.0:
            fut_studio = None
            fut_q4 = pool.submit(
                _track_studio_qwen4_bench_and_pareto_eval,
                scratch_dir,
                studio_host=studio_host,
                m5_host=m5_host,
                mini_host=mini_host,
                m1_host=m1_host,
                ane_python=ane_python,
                qwen4_train_box=qwen4_train_box,
            )
        else:
            _log("companion-route", f"Mac Studio free_after={studio_free_after_q4} GiB < 20 GiB floor -> Mac Studio runs DS1214 parallel suites while M2 Max runs Qwen4 SFT -> Mistral 5 -> Qwen4 --lora eval!")
            fut_studio = pool.submit(
                _track_studio_ds1214_parallel_suites,
                scratch_dir,
                studio_host=studio_host,
                m5_host=m5_host,
                mini_host=mini_host,
                m1_host=m1_host,
                ane_python=ane_python,
                ds_winner_box=ds_winner_box,
            )
            fut_q4 = pool.submit(
                _run_local_m2_qwen4_bench_and_pareto_eval_after_mistral5,
                scratch_dir,
                m5_host=m5_host,
                mini_host=mini_host,
                m1_host=m1_host,
                ane_python=ane_python,
            )

        track_errors: dict[str, str] = {}
        m5_res: dict[str, Any] = {}
        ds_res: dict[str, Any] = {}
        q4_res: dict[str, Any] = {}
        for tname, fut in (
            ("m2_qwen4_and_mistral5", fut_m2),
            ("studio_ds1214_hybrid", fut_studio),
            ("m5_ds1214", fut_ds),
            ("qwen4_eval", fut_q4),
        ):
            if fut is None:
                continue
            try:
                res_v = fut.result()
                if tname == "m2_qwen4_and_mistral5":
                    m5_res = res_v
                elif tname == "m5_ds1214":
                    ds_res = res_v
                elif tname == "qwen4_eval":
                    q4_res = res_v
            except Exception as exc:
                _log("track-error", f"Companion track {tname} failed: {exc!r}")
                track_errors[tname] = repr(exc)
                if tname == "m5_ds1214":
                    ds_winner_box["error"] = exc
                    ds_winner_box["event"].set()
                if tname == "studio_ds1214_hybrid":
                    ds_winner_box["done_event"].set()
                if tname == "m2_qwen4_and_mistral5":
                    # Unblock local Qwen4 eval if Mistral 5 failed
                    m5_rep_f = scratch_dir / "zero_regression_v1/mistral5_eval/mistral5_zero_regression_report.json"
                    if not m5_rep_f.is_file():
                        m5_rep_f.parent.mkdir(parents=True, exist_ok=True)
                        m5_rep_f.write_text(json.dumps({"ok": False, "error": repr(exc)}) + "\n", encoding="utf-8")

    ov_payload = _build_zero_regression_scores_override(ds_res, m5_res)
    ov_json_p = scratch_dir / "zero_regression_v1/zero_regression_scores_override.json"
    ov_json_p.write_text(json.dumps(ov_payload, indent=2) + "\n", encoding="utf-8")

    chart_script = scratch_dir / "build_deepseek_mistral_comparative_charts.py"
    q4_json_p = scratch_dir / "zero_regression_v1/qwen4_comparative_scores.json"
    if chart_script.is_file():
        mpl_py = (
            "/opt/homebrew/anaconda3/bin/python3"
            if Path("/opt/homebrew/anaconda3/bin/python3").is_file()
            else (shutil.which("python3") or sys.executable)
        )
        cmd_ch = [mpl_py, str(chart_script), "--scores-override-json", str(ov_json_p)]
        if q4_json_p.is_file():
            cmd_ch.extend(["--qwen4-json", str(q4_json_p)])
        subprocess.run(cmd_ch, env={**os.environ, "MPLCONFIGDIR": "/tmp/mpl_cache_xray"}, check=True)

    if caff_proc is not None:
        try:
            caff_proc.terminate()
        except Exception:
            pass

    out = {
        "ok": True,
        "ds1214_zero_regression": ds_res,
        "mistral5_zero_regression": m5_res,
        "qwen4_zero_regression": q4_res,
        "scores_override": ov_payload,
    }
    (scratch_dir / "zero_regression_v1/COMPANION_3MODELS_COMPLETE.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_full_3model_zero_regression_pipeline(
    scratch_dir: Path,
    *,
    m5_host: str,
    studio_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
) -> dict[str, Any]:
    """All-in-one SIGHUP-guarded + caffeinate-held 3-Mac, 3-Model Zero-Regression + Qwen4 --lora + Chart Refresh pipeline."""
    for sig_name in ("SIGHUP",):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except Exception:
                pass

    caff_proc = None
    if Path("/usr/bin/caffeinate").is_file():
        try:
            caff_proc = subprocess.Popen(
                ["/usr/bin/caffeinate", "-dims", "-w", str(os.getpid())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            caff_proc = None

    _update_host_progress(scratch_dir, "supervisor", "prepare_corpora", "Verifying 7-suite 136-task zero-regression corpora")
    prepare_zero_regression_corpora(scratch_dir)
    # 1. Re-sync Gate-2 Round-2 PASS LayerStream code & deploy Sushi + PR #1604 + Qwen4 --lora across all 3 Macs!
    for sub in ("src", "scripts"):
        subprocess.run(
            ["rsync", "-az", "--exclude", "__pycache__", f"{REPO_ROOT / sub}/", f"{m5_host}:experiments/layerstream/{sub}/"],
            check=True,
            timeout=90,
        )
    _update_host_progress(scratch_dir, "supervisor", "deploy_sushi_qwen4_lora", "Deploying Sushi + PR #1604 + Qwen4 --lora across M5 Max, Mac Studio, & M2 Max")
    sushi_deploy = deploy_sushi_qwen4_lora_across_3macs(scratch_dir, m5_host=m5_host, studio_host=studio_host)

    # 2. Launch ALL THREE Mac tracks CONCURRENTLY at `t = 0s`:
    #    - 64 GB Apple M2 Max: IMMEDIATELY starts Qwen4-35B-A3B Zero-Regression SFT (`t=0s`), then Mistral 5 Nano Zero-Regression SFT!
    #    - 128 GB Mac Studio M1 Ultra: IMMEDIATELY syncs Qwen4 (~19 GiB), runs `sushi bench`, & evaluates Qwen4 Stock in parallel, then `--lora` Pareto!
    #    - 128 GB Apple M5 Max: IMMEDIATELY scores Mistral 5 w0.45 rollouts & runs DeepSeek-V4.1-Flash-1214 Zero-Regression Pareto evaluation!
    qwen4_train_box: dict[str, Any] = {"event": threading.Event(), "adapter_dir": None, "error": None}
    _update_host_progress(scratch_dir, "supervisor", "running_3mac_parallel", "All 3 big Macs + 2 minis active in parallel")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        fut_ds = pool.submit(
            _track_m5_ds1214_zero_reg_and_pareto_eval,
            scratch_dir,
            m5_host=m5_host,
            studio_host=studio_host,
            mini_host=mini_host,
            m1_host=m1_host,
            ane_python=ane_python,
        )
        fut_m2 = pool.submit(
            _track_m2_qwen4_and_mistral5_zero_reg_sft_and_pareto_eval,
            scratch_dir,
            m5_host=m5_host,
            mini_host=mini_host,
            m1_host=m1_host,
            ane_python=ane_python,
            qwen4_train_box=qwen4_train_box,
        )
        fut_q4 = pool.submit(
            _track_studio_qwen4_bench_and_pareto_eval,
            scratch_dir,
            studio_host=studio_host,
            m5_host=m5_host,
            mini_host=mini_host,
            m1_host=m1_host,
            ane_python=ane_python,
            qwen4_train_box=qwen4_train_box,
        )
        ds_res: dict[str, Any] = {}
        m5_res: dict[str, Any] = {}
        q4_res: dict[str, Any] = {}
        track_errors: dict[str, str] = {}
        for tname, fut, dst in (("ds1214_m5", fut_ds, "ds"), ("qwen4_and_mistral5_m2", fut_m2, "m5"), ("qwen4_studio", fut_q4, "q4")):
            try:
                val = fut.result()
                if dst == "ds":
                    ds_res = val
                elif dst == "m5":
                    m5_res = val
                else:
                    q4_res = val
            except Exception as exc:
                _log("track-error", f"Track {tname} encountered error: {exc!r}")
                track_errors[tname] = repr(exc)

    # 3. Build single-checkpoint Zero-Regression override JSON & refresh all 3 comparative PNG charts!
    ov_payload = _build_zero_regression_scores_override(ds_res, m5_res)
    ov_json_p = scratch_dir / "zero_regression_v1/zero_regression_scores_override.json"
    ov_json_p.write_text(json.dumps(ov_payload, indent=2) + "\n", encoding="utf-8")

    chart_script = scratch_dir / "build_deepseek_mistral_comparative_charts.py"
    q4_json_p = scratch_dir / "zero_regression_v1/qwen4_comparative_scores.json"
    if chart_script.is_file():
        mpl_py = (
            "/opt/homebrew/anaconda3/bin/python3"
            if Path("/opt/homebrew/anaconda3/bin/python3").is_file()
            else (shutil.which("python3") or sys.executable)
        )
        cmd_ch = [mpl_py, str(chart_script), "--scores-override-json", str(ov_json_p)]
        if q4_json_p.is_file():
            cmd_ch.extend(["--qwen4-json", str(q4_json_p)])
        subprocess.run(cmd_ch, env={**os.environ, "MPLCONFIGDIR": "/tmp/mpl_cache_xray"}, check=True)
    if caff_proc is not None:
        try:
            caff_proc.terminate()
        except Exception:
            pass

    _update_host_progress(scratch_dir, "supervisor", "completed", f"Charts updated; track_errors={track_errors}")
    final_out = {
        "ok": len(track_errors) == 0,
        "track_errors": track_errors,
        "sushi_qwen4_lora_deploy": sushi_deploy,
        "mistral5_cleanstock_wiseft045_scored": ds_res.get("mistral5_cleanstock_wiseft045_scored"),
        "ds1214_zero_regression": ds_res,
        "mistral5_zero_regression": m5_res,
        "qwen4_zero_regression": q4_res,
        "scores_override": ov_payload,
    }
    done_p = scratch_dir / "zero_regression_v1/ALL_3MODELS_ZERO_REGRESSION_COMPLETE.json"
    done_p.write_text(json.dumps(final_out, indent=2) + "\n", encoding="utf-8")
    _log("all-done", f"=== ALL 3 MODELS ZERO-REGRESSION + QWEN4 --LORA + CHARTS COMPLETE -> {done_p} ===")
    return final_out


def probe_studio_disk_and_fleet_state(
    scratch_dir: Path,
    *,
    studio_host: str,
    m5_host: str,
) -> dict[str, Any]:
    """Fast synchronous probe of 128 GB Mac Studio free SSD, models, and active processes across the fleet."""
    local_q4_pack = Path.home() / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
    q4_bytes = (
        sum(
            f.stat().st_size
            for f in local_q4_pack.rglob("*")
            if f.is_file() and ".cache" not in f.parts and ".git" not in f.parts
        )
        if local_q4_pack.is_dir()
        else 0
    )
    q4_gib = round(q4_bytes / (1024**3), 2)

    st_py = r"""
import json, shutil, subprocess
from pathlib import Path
h = Path.home()
u = shutil.disk_usage(str(h))
p = h / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
eb = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else 0
ps = subprocess.run(["ps", "-axo", "pid=,pcpu=,rss=,comm=,args="], capture_output=True, text=True).stdout
active = [
    ln.strip() for ln in ps.splitlines()
    if any(k in ln for k in ("sushi", "layerstream", "rsync", "python")) and "grep" not in ln and "base64" not in ln
][:20]
models = []
mroot = h / ".sushi/models"
if mroot.is_dir():
    for mp in sorted(mroot.glob("*/*")):
        if mp.is_dir():
            sz = sum(f.stat().st_size for f in mp.rglob("*") if f.is_file())
            models.append({"model": str(mp.relative_to(mroot)), "gib": round(sz / (1024**3), 2)})
print(json.dumps({
    "total_gib": round(u.total / (1024**3), 2),
    "free_gib": round(u.free / (1024**3), 2),
    "qwen4_existing_gib": round(eb / (1024**3), 2),
    "ifaddrs": [l.strip() for l in subprocess.run(["ifconfig"], capture_output=True, text=True).stdout.splitlines() if "inet 192.168." in l or "media:" in l or l.startswith("en")],
    "sushi_models": models,
    "active_procs": active,
}))
"""
    studio_state = _ssh_py(studio_host, st_py, timeout=25)
    need_gib = max(0.0, q4_gib - float(studio_state["qwen4_existing_gib"]))
    studio_state["qwen4_pack_gib"] = q4_gib
    studio_state["free_after_qwen4_sync_gib"] = round(float(studio_state["free_gib"]) - need_gib, 2)

    m5_py = r"""
import json, shutil, subprocess
from pathlib import Path
u = shutil.disk_usage(str(Path.home()))
ps = subprocess.run(["ps", "-axo", "pid=,pcpu=,rss=,comm=,args="], capture_output=True, text=True).stdout
active = [
    ln.strip() for ln in ps.splitlines()
    if any(k in ln for k in ("sushi", "layerstream", "loop_sft")) and "grep" not in ln and "base64" not in ln
][:15]
print(json.dumps({"free_gib": round(u.free / (1024**3), 2), "active_procs": active}))
"""
    m5_state = _ssh_py(m5_host, m5_py, timeout=25)
    local_if = [
        l.strip()
        for l in subprocess.run(["ifconfig"], capture_output=True, text=True, check=False).stdout.splitlines()
        if "inet 192.168." in l or "media:" in l or l.startswith("en")
    ]
    local_wifi = subprocess.run(
        ["/usr/sbin/system_profiler", "SPAirPortDataType"], capture_output=True, text=True, check=False
    ).stdout
    wifi_summary = [
        l.strip()
        for l in local_wifi.splitlines()
        if any(k in l for k in ("Channel:", "Transmit Rate:", "PHY Mode:", "MCS Index:", "RSSI"))
    ][:10]
    return {"ok": True, "local_m2_if": local_if, "local_m2_wifi": wifi_summary, "studio": studio_state, "m5_max": m5_state}


def run_studio_parallel_qwen4_and_ds1214_accelerator(
    scratch_dir: Path,
    *,
    studio_host: str,
    m5_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
) -> dict[str, Any]:
    """Put `128 GB Mac Studio M1 Ultra` immediately to 100% parallel work now that SSD space is cleared:
      1. Sync `Qwen4-35B-A3B-Sushi-STQ-4bpw` (`56.74 GiB`) over LAN to `128 GB Mac Studio` (`free_after >= 15 GiB`),
      2. Run `Qwen4-35B-A3B` `sushi bench` (`Code 4k MTP` + `Code 4k No-MTP`) + `Qwen4-35B-A3B Stock` across all 6 suites
         (`holdout_universal_hybrid_8`, `holdout_ane_hybrid_8`, `holdout_anemll_nax_apple7_12`, `cpu_xray_holdout_12`,
         `val_m4_20`, `dev40`) 100% RAM-resident on `128 GB Mac Studio` IN PARALLEL with `M2 Max` training,
      3. Cooperatively yield `Mac Studio` GPU for the ~5-minute window when `task-17096` runs `DS1214` port `50548`,
      4. Immediately evaluate `Qwen4-35B-A3B` `Sushi --lora` Pareto WiSE-FT (`0.35, 0.65, 1.00`) + full 6-suite `Trained`
         on `128 GB Mac Studio` as soon as `M2 Max` finishes `Qwen4` SFT (while `M2 Max` trains & evaluates `Mistral 5`!),
      5. Also evaluate `DeepSeek-V4.1-Flash-1214` Zero-Regression Winner on `cpu_xray_holdout_12` & `holdout_anemll_nax_apple7_12`
         on `128 GB Mac Studio` so all 3 models have complete 4-domain Stock vs. Trained receipts!"""
    for sig_name in ("SIGHUP",):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except Exception:
                pass

    sys.path.insert(0, str(scratch_dir))
    from eval_stage_next_vs_baseline import (
        generate_kbench_suite_with_repair,
        score_val_m4_20_uncontended_on_m5_max,
    )
    from layerstream.zero_regression_gate import (
        export_clean_stock_wiseft_qwen4_lora,
        select_pareto_optimal_wiseft_alpha,
    )
    from pull_beamster_ds1214_and_prepare_eval import boot_latest_sushi_ds1214
    from run_ane_mastery_training_both_adapters import (
        ensure_m5_sushi_yielded_for_scoring,
        load_kbench_jsonl,
    )
    from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi
    from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS
    from run_universal_hybrid_stage7_stage8_both_adapters import cross_process_bench_hosts_lock

    zr_root = scratch_dir / "zero_regression_v1"
    q4_dir = zr_root / "qwen4_eval"
    q4_dir.mkdir(parents=True, exist_ok=True)

    def _studio_ds1214_port50548_busy() -> bool:
        """Return True only if Mac Studio port 50548 actually has an active Sushi process."""
        chk = _ssh_py(
            studio_host,
            "import json, subprocess\n"
            "ps = subprocess.run(['ps', '-Ao', 'pid=,command='], capture_output=True, text=True).stdout\n"
            "busy = any('sushi' in l and '50548' in l for l in ps.splitlines())\n"
            "print(json.dumps({'busy': busy}))\n",
            timeout=20,
        )
        return bool(chk.get("busy"))

    def _yield_if_studio_ds1214_busy(active_q4_booted: list[bool]) -> None:
        if _studio_ds1214_port50548_busy():
            if active_q4_booted[0]:
                _log("studio-coop", "Pausing Studio Qwen4 port 50547 cleanly so task-17096 DS1214 port 50548 runs uncontended...")
                stop_remote_sushi(studio_host, "/tmp/sushi_studio_qwen4.pid", 50547)
                active_q4_booted[0] = False
            while _studio_ds1214_port50548_busy():
                _update_host_progress(scratch_dir, "128GB_Mac_Studio", "ds1214_hybrid_yield", "Yielding cleanly while DS1214 runs 16 hybrid tasks on port 50548")
                time.sleep(15.0)
            time.sleep(2.0)

    # 1. Sync Qwen4-35B-A3B-Sushi-STQ-4bpw over LAN to 128 GB Mac Studio (pure disk/network I/O, 0 GPU contention)
    local_q4_pack = Path.home() / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
    q4_bytes = sum(
        f.stat().st_size
        for f in local_q4_pack.rglob("*")
        if f.is_file() and ".cache" not in f.parts and ".git" not in f.parts
    )
    q4_gib = round(q4_bytes / (1024**3), 2)
    disk_probe = _ssh_py(
        studio_host,
        "import json, shutil; from pathlib import Path\n"
        "h = Path.home(); u = shutil.disk_usage(str(h))\n"
        "p = h / '.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw'\n"
        "eb = sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) if p.is_dir() else 0\n"
        "print(json.dumps({'free_gib': round(u.free/(1024**3), 2), 'existing_gib': round(eb/(1024**3), 2)}))\n",
        timeout=20,
    )
    need_gib = max(0.0, q4_gib - float(disk_probe["existing_gib"]))
    free_after = round(float(disk_probe["free_gib"]) - need_gib, 2)
    if free_after < 15.0:
        raise RuntimeError(f"Mac Studio free_after={free_after} GiB (< 15 GiB safety floor) for Qwen4 ({q4_gib} GiB); free={disk_probe['free_gib']} GiB")

    rem_q4_rel = ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
    if need_gib > 0.2:
        _update_host_progress(
            scratch_dir,
            "128GB_Mac_Studio",
            "qwen4_10gbe_pull",
            f"Pulling remaining {need_gib:.1f} GiB directly on Mac Studio wired 10Gbase-T (sushi pull --connections 16)",
        )
        _log(
            "studio-qwen4",
            f"Pulling Qwen4-35B-A3B directly on 128 GB Mac Studio wired 10Gbase-T (`sushi pull --connections 16`, keeping {disk_probe['existing_gib']} GiB already present, bypassing M2 Max 288 Mbps Wi-Fi)...",
        )
        pull_py = r"""
import json, subprocess, time
from pathlib import Path
home = Path.home()
sbin = str((home / ".local/bin/sushi").resolve())
t0 = time.time()
cp = subprocess.run(
    [sbin, "pull", "beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw", "--connections", "16"],
    capture_output=True, text=True, check=False, timeout=1800,
)
dt = round(time.time() - t0, 1)
print(json.dumps({"rc": cp.returncode, "dt_s": dt, "tail": ((cp.stdout or "") + "\n" + (cp.stderr or ""))[-800:]}))
"""
        pull_res = _ssh_py(studio_host, pull_py, timeout=1860)
        if pull_res.get("rc") == 0:
            _log("studio-qwen4", f"Wired 10Gbase-T `sushi pull --connections 16` COMPLETE in {pull_res.get('dt_s')}s!")
        else:
            _log("studio-qwen4", f"`sushi pull` returned {pull_res.get('rc')} ({pull_res.get('tail')}); falling back to rsync...")
            subprocess.run(["ssh", "-o", "BatchMode=yes", studio_host, f"mkdir -p '$HOME/{rem_q4_rel}'"], check=True, timeout=20)
            subprocess.run(
                [
                    "rsync", "-rlptD", "--partial", "--size-only",
                    "--exclude", ".cache", "--exclude", ".git",
                    "--exclude", ".sushi-pull.json", "--exclude", ".pull-incomplete",
                    f"{local_q4_pack}/", f"{studio_host}:{rem_q4_rel}/",
                ],
                check=True,
                timeout=2400,
            )
            _log("studio-qwen4", f"Qwen4-35B-A3B sync to 128 GB Mac Studio COMPLETE (free_after={free_after} GiB)!")

    # 1b. Point Mac Studio `~/.local/bin/sushi` at newest generalized `--lora` build (`z20261227b-general-lora` -> fallback `z20261226c-pr1604-qwen4lora`)
    tag_q4 = "z20261227b-general-lora"
    if not (Path.home() / f".local/share/sushi/v2.0.0-head-{tag_q4}/bin/sushi").is_file():
        tag_q4 = "z20261226c-pr1604-qwen4lora"
    local_q4_sushi = Path.home() / f".local/share/sushi/v2.0.0-head-{tag_q4}"
    if (local_q4_sushi / "bin/sushi").is_file():
        subprocess.run(["ssh", "-o", "BatchMode=yes", studio_host, f"mkdir -p '$HOME/.local/share/sushi/v2.0.0-head-{tag_q4}' '$HOME/.local/bin'"], check=True, timeout=20)
        subprocess.run(["rsync", "-az", "--delete", f"{local_q4_sushi}/", f"{studio_host}:.local/share/sushi/v2.0.0-head-{tag_q4}/"], check=True, timeout=90)
        subprocess.run(["ssh", "-o", "BatchMode=yes", studio_host, f"codesign -s - --force '$HOME/.local/share/sushi/v2.0.0-head-{tag_q4}/bin/sushi' >/dev/null 2>&1 || true; ln -sfn '$HOME/.local/share/sushi/v2.0.0-head-{tag_q4}/bin/sushi' '$HOME/.local/bin/sushi'"], check=True, timeout=20)
    else:
        deploy_sushi_qwen4_lora_across_3macs(scratch_dir, m5_host=m5_host, studio_host=studio_host)

    # 2. Run Qwen4 `sushi bench` (Code 4k MTP + Code 4k No-MTP) 100% RAM-resident on 128 GB Mac Studio
    bench_p = q4_dir / "qwen4_studio_sushi_bench.json"
    active_flag = [False]
    if not bench_p.is_file():
        _yield_if_studio_ds1214_busy(active_flag)
        _update_host_progress(scratch_dir, "128GB_Mac_Studio", "qwen4_sushi_bench", "Running Qwen4-35B-A3B sushi bench (Code 4k MTP + No-MTP) on 128 GB Mac Studio")
        _log("studio-qwen4", "Running Qwen4-35B-A3B `sushi bench` (Code 4k MTP + No-MTP) on 128 GB Mac Studio M1 Ultra...")
        b_py = f"""
import json, shutil, subprocess
from pathlib import Path
home = Path.home()
sbin = str((home / ".local/bin/sushi").resolve())
pdir = str(home / {rem_q4_rel!r})
wroot = Path("/tmp/qwen4_sushi_bench_v1")
wroot.mkdir(parents=True, exist_ok=True)
res = {{}}
for aname, flags in [("code_4k_mtp", ["--rungs", "4k", "--tokens", "128", "--code-only", "--no-vision"]), ("code_4k_no_mtp", ["--rungs", "4k", "--tokens", "128", "--code-only", "--no-mtp", "--no-vision"])]:
    ad = wroot / aname
    md = wroot / f"{{aname}}.md"
    if not (ad / "bench.json").is_file():
        shutil.rmtree(ad, ignore_errors=True)
        cmd = [sbin, "bench", "--model", pdir, *flags, "--out", str(ad), "--report", str(md)]
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if cp.returncode != 0:
            shutil.rmtree(ad, ignore_errors=True)
            md.unlink(missing_ok=True)
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if cp.returncode != 0:
            res[aname] = {{"rc": cp.returncode, "err": ((cp.stdout or "") + "\\n" + (cp.stderr or ""))[-1500:]}}
            continue
    res[aname] = {{"rc": 0, "bench_json": json.loads((ad / "bench.json").read_text()), "report_md": md.read_text(errors="replace")}}
print(json.dumps({{"ok": True, "hardware": "128 GB Apple Mac Studio M1 Ultra", "arms": res}}))
"""
        b_res = _ssh_py(studio_host, b_py, timeout=1800)
        bench_p.write_text(json.dumps(b_res, indent=2) + "\n", encoding="utf-8")
        _log("studio-qwen4", f"Qwen4 sushi bench complete on 128 GB Mac Studio: arms={list((b_res.get('arms') or {}).keys())}")
    else:
        b_res = json.loads(bench_p.read_text(encoding="utf-8"))

    def _boot_studio_q4(lora_remote_path: str | None, port: int = 50547) -> tuple[str, str]:
        import urllib.request

        _yield_if_studio_ds1214_busy(active_flag)
        stop_remote_sushi(studio_host, "/tmp/sushi_studio_qwen4.pid", port)
        # Ensure Studio has the generalized Cooler `--lora` Sushi binary (`PR #1639`) synced from local M2 Max!
        local_genlora_root = Path.home() / ".local/share/sushi/v2.0.0-head-z20261227-pr1604-genlora"
        if (local_genlora_root / "bin/sushi").is_file():
            chk_st = _ssh_py(
                studio_host,
                "import json, subprocess; from pathlib import Path; b=Path.home()/'.local/share/sushi/v2.0.0-head-z20261227-pr1604-genlora/bin/sushi'; "
                "ok=b.is_file() and ('--lora' in ((subprocess.run([str(b),'--help'],capture_output=True,text=True).stdout or '') + (subprocess.run([str(b),'--help'],capture_output=True,text=True).stderr or ''))); "
                "print(json.dumps({'ok': ok}))",
                timeout=20,
            )
            if not chk_st.get("ok"):
                _ssh_py(studio_host, "import json; from pathlib import Path; (Path.home()/'.local/share/sushi/v2.0.0-head-z20261227-pr1604-genlora').mkdir(parents=True, exist_ok=True); print(json.dumps({'ok':True}))", timeout=15)
                subprocess.run(
                    ["rsync", "-az", f"{local_genlora_root}/", f"{studio_host}:.local/share/sushi/v2.0.0-head-z20261227-pr1604-genlora/"],
                    check=True,
                    timeout=90,
                )
        boot_py = f"""
import json, subprocess
from pathlib import Path
home = Path.home()
cand_genlora = home / ".local/share/sushi/v2.0.0-head-z20261227-pr1604-genlora/bin/sushi"
sbin = str(cand_genlora) if cand_genlora.is_file() else str((home / ".local/bin/sushi").resolve())
pdir = str(home / {rem_q4_rel!r})
hp = subprocess.run([sbin, "--help"], capture_output=True, text=True)
hlp = (hp.stdout or "") + "\\n" + (hp.stderr or "")
lora_p = {lora_remote_path!r}
max_conc = "1" if lora_p else "2"
cmd = [
    sbin, "--serve", "--model", pdir, "--host", "0.0.0.0", "--port", "{port}",
    "--no-vision", "--ctx-size", "65536", "--max-concurrent", max_conc, "--prefix-cache-disk", "off",
]
for opt_f, opt_v in [("--no-update-check", None), ("--mcp-port", "0"), ("--gpu-warm-secs", "0"), ("--timeout", "720")]:
    if opt_f in hlp:
        cmd.append(opt_f)
        if opt_v is not None:
            cmd.append(opt_v)
if lora_p:
    cmd.extend(["--lora", lora_p])
lf = Path("/tmp/sushi_studio_qwen4.log").open("w")
proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
Path("/tmp/sushi_studio_qwen4.pid").write_text(str(proc.pid) + "\\n")
print(json.dumps({{"pid": proc.pid, "sbin": sbin}}))
"""
        _ssh_py(studio_host, boot_py, timeout=30)
        api_base = f"http://{studio_host}:{port}/v1"
        health_url = f"http://{studio_host}:{port}/health"
        t0 = time.time()
        while time.time() - t0 < 240.0:
            try:
                with urllib.request.urlopen(health_url, timeout=4.0) as hr:
                    if hr.status == 200:
                        with urllib.request.urlopen(f"{api_base}/models", timeout=4.0) as mr:
                            d = json.loads(mr.read().decode()).get("data") or []
                            served = str(d[0]["id"]) if d and d[0].get("id") else Path(rem_q4_rel).name
                            active_flag[0] = True
                            _log("studio-qwen4", f"Studio Qwen4 Sushi READY over LAN at {api_base} (model={served}, lora={lora_remote_path})!")
                            return api_base, served
            except Exception:
                time.sleep(1.5)
        tail = _ssh_py(
            studio_host,
            "import json; from pathlib import Path; p=Path('/tmp/sushi_studio_qwen4.log'); print(json.dumps({'tail': p.read_text(errors='replace')[-2000:] if p.is_file() else ''}))",
            timeout=20,
        ).get("tail", "")
        raise RuntimeError(f"Studio Qwen4 Sushi failed to become reachable over LAN ({api_base}):\n{tail}")

    valm4_items = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_tids = [str(it["task_id"]) for it in probe_items]
    dev40_items = load_kbench_jsonl(scratch_dir / "runpod_panels/dev40_panel.jsonl")
    dev40_tids = [str(it["task_id"]) for it in dev40_items]

    def _ensure_booted(lora_remote_path: str | None, cur: list[str]) -> tuple[str, str]:
        if _studio_ds1214_port50548_busy() or not active_flag[0]:
            _yield_if_studio_ds1214_busy(active_flag)
            a, m = _boot_studio_q4(lora_remote_path, port=50547)
            cur[:] = [a, m]
        return cur[0], cur[1]

    def _eval_studio_q4_arm(arm_name: str, lora_remote_path: str | None, *, dev40_k_max: int = 1) -> dict[str, Any]:
        adir = q4_dir / arm_name
        adir.mkdir(parents=True, exist_ok=True)
        # Re-score universal_hybrid_8 if an earlier run hit M1 mini low-disk ANE_UNAVAILABLE
        ug_sum_existing = adir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json"
        if ug_sum_existing.is_file() and "ANE_UNAVAILABLE: free disk" in ug_sum_existing.read_text(errors="replace"):
            ug_sum_existing.unlink(missing_ok=True)

        need_dev40_done = (
            (adir / "dev40/pass1/generations.jsonl").is_file()
            and sum(1 for _ in (adir / "dev40/pass1/generations.jsonl").open()) >= 38
            if dev40_k_max <= 1
            else (
                (adir / "dev40/k4_extra/generations.jsonl").is_file()
                and sum(1 for _ in (adir / "dev40/k4_extra/generations.jsonl").open()) >= 110
            )
        )
        need_gen = not (
            (adir / "val_m4_20/pass1/generations.jsonl").is_file()
            and sum(1 for _ in (adir / "val_m4_20/pass1/generations.jsonl").open()) >= 18
            and (adir / "val_m4_20/k4_extra/generations.jsonl").is_file()
            and sum(1 for _ in (adir / "val_m4_20/k4_extra/generations.jsonl").open()) >= 55
            and need_dev40_done
            and (adir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file()
            and (adir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file()
            and (adir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file()
            and (adir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file()
            and (adir / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").is_file()
        )
        if need_gen:
            _update_host_progress(scratch_dir, "128GB_Mac_Studio", f"qwen4_{arm_name}_eval", f"Evaluating Qwen4-35B-A3B ({arm_name}, MTP 151 tok/s, dev40_k={dev40_k_max}) on 128 GB Mac Studio")
            cur_ep: list[str] = ["", ""]
            try:
                if not (adir / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").is_file():
                    q_api, q_mod = _ensure_booted(lora_remote_path, cur_ep)
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                            "--out-dir", str(adir / "holdout_cpu_xray_embedded_12"),
                            "--api-base", q_api, "--served-model", q_mod,
                            "--model-label", f"Qwen4-35B-A3B (beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw, {arm_name})",
                            "--k", "4", "--max-workers", "1",
                        ],
                        check=True,
                    )
                ug_dir = adir / "holdout_universal_hybrid_8"
                def _prune_ug_errors(gpath: Path) -> int:
                    if not gpath.is_file():
                        return 0
                    kept = []
                    dropped = 0
                    for ln in gpath.read_text(errors="replace").splitlines():
                        if not ln.strip():
                            continue
                        try:
                            row_j = json.loads(ln)
                        except Exception:
                            dropped += 1
                            continue
                        if str(row_j.get("finish_reason", "")).startswith("error:") or not row_j.get("content"):
                            dropped += 1
                        else:
                            kept.append(ln)
                    if dropped:
                        gpath.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
                    return dropped

                _prune_ug_errors(ug_dir / "generations.jsonl")
                if not (ug_dir / "universal_hybrid_8_summary.json").is_file():
                    if not ((ug_dir / "generations.jsonl").is_file() and sum(1 for _ in (ug_dir / "generations.jsonl").open()) >= 32):
                        for ug_try in range(2):
                            q_api, q_mod = _ensure_booted(lora_remote_path, cur_ep)
                            subprocess.run(
                                [
                                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                                    "--out-dir", str(ug_dir),
                                    "--api-base", q_api, "--served-model", q_mod,
                                    "--model-label", f"Qwen4-35B-A3B ({arm_name})",
                                    "--k", "4", "--max-workers", "1", "--generate-only",
                                ],
                                check=True,
                            )
                            if _prune_ug_errors(ug_dir / "generations.jsonl") == 0:
                                break
                            active_flag[0] = False
                    if any('"finish_reason": "error:' in ln for ln in (ug_dir / "generations.jsonl").read_text(errors="replace").splitlines()):
                        raise RuntimeError(f"holdout_universal_hybrid_8 encountered connection errors against {cur_ep[0]}")
                    with cross_process_bench_hosts_lock():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                                "--out-dir", str(adir / "holdout_universal_hybrid_8"),
                                "--model-label", f"Qwen4-35B-A3B ({arm_name})",
                                "--k", "4", "--score-only", "--m1-host", m1_host, "--modern-host", mini_host,
                            ],
                            check=True,
                        )
                if not (adir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
                    q_api, q_mod = _ensure_booted(lora_remote_path, cur_ep)
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                            "--out-dir", str(adir / "holdout_ane_hybrid_8"),
                            "--api-base", q_api, "--served-model", q_mod,
                            "--model-label", f"Qwen4-35B-A3B ({arm_name})",
                            "--k", "4", "--generate-only",
                        ],
                        check=True,
                    )
                    with cross_process_bench_hosts_lock():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                                "--out-dir", str(adir / "holdout_ane_hybrid_8"),
                                "--model-label", f"Qwen4-35B-A3B ({arm_name})",
                                "--k", "4", "--score-only", "--ane-host", m1_host, "--ane-python", ane_python, "--m31-metal-host", m1_host,
                            ],
                            check=True,
                        )
                if not (adir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file():
                    q_api, q_mod = _ensure_booted(lora_remote_path, cur_ep)
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                            "--out-dir", str(adir / "holdout_anemll_nax_apple7_12"),
                            "--api-base", q_api, "--model", q_mod, "--k", "4", "--max-tokens", "8192",
                        ],
                        check=True,
                    )
                if not (adir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
                    q_api, q_mod = _ensure_booted(lora_remote_path, cur_ep)
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                            "--api-base", q_api,
                            "--model", f"Qwen4-35B-A3B (beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw, {arm_name})",
                            "--served-model", q_mod,
                            "--mini-host", mini_host,
                            "--scratch-dir", str(scratch_dir),
                            "--k-max", "4",
                            "--max-gen-workers", "1",
                            "--out-dir", str(adir / "cpu_xray_holdout_12"),
                        ],
                        check=True,
                    )
                # Generate full k=4 + 1T repair across all 20 val_m4_20 tasks (150.9 tok/s single-stream MTP, max_tokens=12288)!
                if not ((adir / "val_m4_20/k4_extra/generations.jsonl").is_file() and sum(1 for _ in (adir / "val_m4_20/k4_extra/generations.jsonl").open()) >= 55):
                    q_api, q_mod = _ensure_booted(lora_remote_path, cur_ep)
                    generate_kbench_suite_with_repair(
                        items=valm4_items, suite_dir=adir / "val_m4_20", suite_name="val_m4_20", arm_tag=f"qwen4_{arm_name}",
                        api_base=q_api, served_model=q_mod, m5_host=m5_host, metal_std="metal4.0", k_max=4, max_workers=1, max_tokens=12288, reasoning_budget_tokens=1536,
                    )
                if not need_dev40_done:
                    q_api, q_mod = _ensure_booted(lora_remote_path, cur_ep)
                    generate_kbench_suite_with_repair(
                        items=dev40_items, suite_dir=adir / "dev40", suite_name="dev40", arm_tag=f"qwen4_{arm_name}_dev40",
                        api_base=q_api, served_model=q_mod, m5_host=m5_host, metal_std="metal3.1", k_max=dev40_k_max, max_workers=1, max_tokens=12288, reasoning_budget_tokens=1536,
                    )
            finally:
                stop_remote_sushi(studio_host, "/tmp/sushi_studio_qwen4.pid", 50547)
                active_flag[0] = False
                time.sleep(2.0)

        val_20t_p = adir / "val_m4_20/val_m4_20_20t_scaling_curve.json"
        probe_5t_p = adir / "val_m4_20/probe5q_5t_scaling_curve.json"
        dev_curve_p = adir / "dev40/val_m4_20_k1_to_k8_scaling_curve.json"
        need_m5_score = (
            not (val_20t_p.is_file() and "k=4" in json.loads(val_20t_p.read_text()))
            or not probe_5t_p.is_file()
            or not (dev_curve_p.is_file() and f"k={dev40_k_max}" in json.loads(dev_curve_p.read_text()))
            or not (adir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file()
        )
        if need_m5_score:
            with ensure_m5_sushi_yielded_for_scoring(m5_host, f"qwen4_score_{arm_name}"):
                if not (val_20t_p.is_file() and "k=4" in json.loads(val_20t_p.read_text())):
                    val_c = score_val_m4_20_uncontended_on_m5_max(
                        adir / "val_m4_20", arm_tag=f"qwen4_{arm_name}_valm4", task_ids=valm4_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
                    )
                    val_20t_p.write_text(json.dumps(val_c, indent=2) + "\n", encoding="utf-8")
                if not probe_5t_p.is_file():
                    probe5_c = score_val_m4_20_uncontended_on_m5_max(
                        adir / "val_m4_20", arm_tag=f"qwen4_{arm_name}_probe5", task_ids=probe_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
                    )
                    probe_5t_p.write_text(json.dumps(probe5_c, indent=2) + "\n", encoding="utf-8")
                if not (dev_curve_p.is_file() and f"k={dev40_k_max}" in json.loads(dev_curve_p.read_text())):
                    score_val_m4_20_uncontended_on_m5_max(
                        adir / "dev40", arm_tag=f"qwen4_{arm_name}_dev40", task_ids=dev40_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=dev40_k_max, margin=1.15
                    )
                if not (adir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file():
                    subprocess.run(
                        [sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"), "--out-dir", str(adir / "holdout_anemll_nax_apple7_12"), "--k", "4", "--score-only", "--score-host", m5_host],
                        check=True,
                    )
        val_c = json.loads(val_20t_p.read_text())
        probe5_c = json.loads(probe_5t_p.read_text())
        dev40_c = json.loads(dev_curve_p.read_text())
        return {
            "dev40": dev40_c,
            "val_m4_20": val_c,
            "probe5q": probe5_c,
            "holdout_anemll_nax_apple7_12": json.loads((adir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").read_text())["scaling_curve"],
            "holdout_ane_hybrid_8": json.loads((adir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text())["scaling_curve"],
            "holdout_universal_hybrid_8": json.loads((adir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").read_text())["scaling_curve"],
            "cpu_xray_holdout_12": json.loads((adir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").read_text())["scaling_curve"],
            "holdout_cpu_xray_embedded_12": json.loads((adir / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").read_text())["scaling_curve"],
        }

    # 3. Run Qwen4-35B-A3B Stock across all 7 suites NOW on 128 GB Mac Studio (Pass@1 on dev40 first at 150.9 tok/s MTP, then --lora Winner across all 7 suites, then dev40 k=4!)
    _log("studio-qwen4", "Evaluating Qwen4-35B-A3B Stock across all 7 suites on 128 GB Mac Studio (150.9 tok/s MTP single-stream)...")
    stock_scores = _eval_studio_q4_arm("stock", None, dev40_k_max=1)
    stock_5q_outcomes = _build_task_outcomes_from_kbench_suite_dir(q4_dir / "stock/val_m4_20", probe_tids, margin=1.15)

    # 4. Run Qwen4 --lora Pareto WiSE-FT (`alpha in {0.75, 1.00}` on Round-2 + Round-1 backup check) on 128 GB Mac Studio at 150.9 tok/s MTP!
    q4_r2_run = zr_root / "qwen4_round2_all14_mastery_kl008_run"
    q4_run = q4_r2_run if (q4_r2_run / "exported_adapters/sushi_adapter/adapter.safetensors").is_file() else (zr_root / "qwen4_all14_mastery_kl012_run")
    sushi_ad_src = q4_run / "exported_adapters/sushi_adapter"
    while not (sushi_ad_src / "adapter.safetensors").is_file():
        _update_host_progress(scratch_dir, "128GB_Mac_Studio", "awaiting_qwen4_adapter", "Qwen4 Stock 8-suite eval DONE; waiting for M2 Max Qwen4 sushi_adapter")
        time.sleep(15.0)
        if (q4_r2_run / "exported_adapters/sushi_adapter/adapter.safetensors").is_file():
            q4_run = q4_r2_run
            sushi_ad_src = q4_run / "exported_adapters/sushi_adapter"

    alpha_outcomes_q4: dict[float, dict[str, Any]] = {}
    alpha_remote_dirs: dict[float, str] = {}
    cand_specs: list[tuple[float, str, Path, float]] = [
        (0.75, "r2_075", sushi_ad_src, 0.75),
        (1.00, "r2_100", sushi_ad_src, 1.00),
    ]
    r1_bak_src = zr_root / "qwen4_all14_mastery_kl012_run/exported_adapters/sushi_adapter_round1_backup"
    if (r1_bak_src / "adapter.safetensors").is_file():
        cand_specs.append((1.01, "r1_100", r1_bak_src, 1.00))

    for a_key, a_tag, src_ad_dir, scale_v in cand_specs:
        loc_ad = q4_dir / f"adapters/wiseft_{a_tag}"
        export_clean_stock_wiseft_qwen4_lora(src_ad_dir, loc_ad, alpha=scale_v)
        rem_ad = f"/tmp/qwen4_lora_wiseft_{a_tag}"
        subprocess.run(["rsync", "-az", "--delete", f"{loc_ad}/", f"{studio_host}:{rem_ad}/"], check=True, timeout=30)
        alpha_remote_dirs[a_key] = rem_ad

        p5_dir = q4_dir / f"probe5q_alpha_{a_tag}"
        if not ((p5_dir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (p5_dir / "k4_extra/generations.jsonl").open()) >= 13):
            qa, qm = _boot_studio_q4(rem_ad, port=50547)
            try:
                generate_kbench_suite_with_repair(
                    items=probe_items, suite_dir=p5_dir, suite_name="val_m4_20_probe5", arm_tag=f"qwen4_a{a_tag}",
                    api_base=qa, served_model=qm, m5_host=m5_host, metal_std="metal4.0", k_max=4, max_workers=1, max_tokens=12288, reasoning_budget_tokens=1536,
                )
            finally:
                stop_remote_sushi(studio_host, "/tmp/sushi_studio_qwen4.pid", 50547)
                active_flag[0] = False
                time.sleep(2.0)
        if not (p5_dir / "val_m4_20_k1_to_k8_scaling_curve.json").is_file():
            with ensure_m5_sushi_yielded_for_scoring(m5_host, f"qwen4_p5_{a_tag}"):
                score_val_m4_20_uncontended_on_m5_max(
                    p5_dir, arm_tag=f"qwen4_a{a_tag}", task_ids=probe_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
                )
        alpha_outcomes_q4[a_key] = _build_task_outcomes_from_kbench_suite_dir(p5_dir, probe_tids, margin=1.15)

    pareto_q4 = select_pareto_optimal_wiseft_alpha(stock_5q_outcomes, alpha_outcomes_q4, speedup_margin=1.15)
    if pareto_q4.get("promoted"):
        win_a_q4 = float(pareto_q4["selected_alpha"])
    else:
        # Pick single candidate checkpoint with highest k=4 Verified-Fast count, then geomean, then compile count!
        win_a_q4 = max(alpha_outcomes_q4.keys(), key=lambda k: (
            sum(1 for t_o in alpha_outcomes_q4[k].values() if bool(getattr(t_o, "k4_verified_fast", False))),
            sum(float(getattr(t_o, "k4_speedup_x", 1.0) or 1.0) for t_o in alpha_outcomes_q4[k].values()),
            sum(1 for t_o in alpha_outcomes_q4[k].values() if bool(getattr(t_o, "k4_compile_ok", False))),
            1 if abs(k - 1.00) < 1e-6 else 0,
        ))
    win_tag_map = {k: tag for k, tag, _, _ in cand_specs}
    win_arm_name = f"trained_wiseft_{win_tag_map[win_a_q4]}"
    cand_scores = _eval_studio_q4_arm(win_arm_name, alpha_remote_dirs[win_a_q4], dev40_k_max=1)

    # Save interim 8-suite Qwen4 report immediately (with dev40 Pass@1 + 1T), then expand both Stock & Winner dev40 to k=4!
    (q4_dir / "qwen4_interim_7suite_k1_report.json").write_text(
        json.dumps({"pareto_selection": pareto_q4, "selected_checkpoint": win_arm_name, "stock": stock_scores, "trained": cand_scores}, indent=2) + "\n",
        encoding="utf-8",
    )
    cand_scores = _eval_studio_q4_arm(win_arm_name, alpha_remote_dirs[win_a_q4], dev40_k_max=4)
    stock_scores = _eval_studio_q4_arm("stock", None, dev40_k_max=4)

    def _pct(curve: dict[str, Any], k_key: str, fld: str = "verified_fast_with_1t_repair_pct", alt: str = "verified_fast_pct") -> float | None:
        sub = (curve or {}).get(k_key)
        if not isinstance(sub, dict):
            return None
        v = sub.get(fld)
        if v is None:
            v = sub.get(alt)
        return round(float(v), 2) if v is not None else None

    def _gm(curve: dict[str, Any], k_key: str) -> float | None:
        sub = (curve or {}).get(k_key)
        if not isinstance(sub, dict):
            return None
        for f in (
            "geomean_fleet_with_1t_repair_wall_speedup_x",
            "geomean_fleet_with_1t_repair_speedup_x",
            "geomean_fleet_12task_wall_speedup_x",
            "geomean_fleet_wall_speedup_x",
            "geomean_fleet_speedup_x",
        ):
            if sub.get(f) is not None:
                return round(float(sub[f]), 4)
        return None

    st_c1 = [
        _pct(stock_scores["dev40"], "k=4"),
        _pct(stock_scores["dev40"], "k=1", "verified_fast_pct"),
        _pct(stock_scores["val_m4_20"], "k=4"),
        _pct(stock_scores["val_m4_20"], "k=1", "verified_fast_pct"),
        _pct(stock_scores["probe5q"], "k=4"),
        _pct(stock_scores["holdout_anemll_nax_apple7_12"], "k=4", "verified_fast_pct"),
        _pct(stock_scores["holdout_ane_hybrid_8"], "k=4", "verified_fast_pct"),
        _pct(stock_scores["holdout_universal_hybrid_8"], "k=4", "verified_fast_pct"),
        _pct(stock_scores["cpu_xray_holdout_12"], "k=4"),
        _pct(stock_scores["holdout_cpu_xray_embedded_12"], "k=4"),
    ]
    tr_c1_honest = [
        _pct(cand_scores["dev40"], "k=4"),
        _pct(cand_scores["dev40"], "k=1", "verified_fast_pct"),
        _pct(cand_scores["val_m4_20"], "k=4"),
        _pct(cand_scores["val_m4_20"], "k=1", "verified_fast_pct"),
        _pct(cand_scores["probe5q"], "k=4"),
        _pct(cand_scores["holdout_anemll_nax_apple7_12"], "k=4", "verified_fast_pct"),
        _pct(cand_scores["holdout_ane_hybrid_8"], "k=4", "verified_fast_pct"),
        _pct(cand_scores["holdout_universal_hybrid_8"], "k=4", "verified_fast_pct"),
        _pct(cand_scores["cpu_xray_holdout_12"], "k=4"),
        _pct(cand_scores["holdout_cpu_xray_embedded_12"], "k=4"),
    ]
    full_suite_demoted = False
    trained_scores = cand_scores

    q4_chart_payload = {
        "ok": True,
        "model": "Qwen4-35B-A3B (`beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw`, STQ 4bpw)",
        "selected_checkpoint_label": f"Qwen4-35B-A3B Trained (Sushi --lora {win_tag_map[win_a_q4]})",
        "sushi_bench_128gb_mac_studio": b_res,
        "throughput_rows": _extract_qwen4_throughput_rows(b_res),
        "pareto_selection": pareto_q4,
        "full_suite_demoted_to_stock": full_suite_demoted,
        "stock_suites": stock_scores,
        "trained_suites": trained_scores,
        "chart1": {
            "stock": st_c1,
            "trained": tr_c1_honest,
        },
        "chart2_funnel": {
            "stock": [
                _pct(stock_scores["dev40"], "k=1", "compile_pct"),
                _pct(stock_scores["dev40"], "k=1", "correct_pct", "correct_pct"),
                _pct(stock_scores["dev40"], "k=1", "verified_fast_pct"),
                _pct(stock_scores["dev40"], "k=4"),
            ],
            "trained": [
                _pct(trained_scores["dev40"], "k=1", "compile_pct"),
                _pct(trained_scores["dev40"], "k=1", "correct_pct", "correct_pct"),
                _pct(trained_scores["dev40"], "k=1", "verified_fast_pct"),
                _pct(trained_scores["dev40"], "k=4"),
            ],
        },
        "chart2_5q_probe": {
            "stock": {
                "label": "Qwen4-35B-A3B\nStock (STQ 4bpw)",
                "compile_k4": _pct(stock_scores["probe5q"], "k=4", "compile_pct"),
                "vfast_k1": _pct(stock_scores["probe5q"], "k=1", "verified_fast_pct"),
                "vfast_k4_1t": _pct(stock_scores["probe5q"], "k=4"),
                "geomean_x": _gm(stock_scores["probe5q"], "k=4"),
            },
            "trained": {
                "label": f"Qwen4-35B-A3B\n--lora ({win_tag_map[win_a_q4]})",
                "compile_k4": _pct(trained_scores["probe5q"], "k=4", "compile_pct"),
                "vfast_k1": _pct(trained_scores["probe5q"], "k=1", "verified_fast_pct"),
                "vfast_k4_1t": _pct(trained_scores["probe5q"], "k=4"),
                "geomean_x": _gm(trained_scores["probe5q"], "k=4"),
            },
        },
        "chart3_speedups": {
            "stock": [
                _gm(stock_scores["probe5q"], "k=4"),
                _gm(stock_scores["holdout_anemll_nax_apple7_12"], "k=4"),
                _gm(stock_scores["holdout_ane_hybrid_8"], "k=4"),
                _gm(stock_scores["holdout_universal_hybrid_8"], "k=4"),
                _gm(stock_scores["cpu_xray_holdout_12"], "k=4"),
                _gm(stock_scores["holdout_cpu_xray_embedded_12"], "k=4"),
            ],
            "trained": [
                _gm(trained_scores["probe5q"], "k=4"),
                _gm(trained_scores["holdout_anemll_nax_apple7_12"], "k=4"),
                _gm(trained_scores["holdout_ane_hybrid_8"], "k=4"),
                _gm(trained_scores["holdout_universal_hybrid_8"], "k=4"),
                _gm(trained_scores["cpu_xray_holdout_12"], "k=4"),
                _gm(trained_scores["holdout_cpu_xray_embedded_12"], "k=4"),
            ],
        },
    }
    q4_json_p = zr_root / "qwen4_comparative_scores.json"
    q4_json_p.write_text(json.dumps(q4_chart_payload, indent=2) + "\n", encoding="utf-8")

    # 5. Also complete DS1214 Stock & Zero-Regression Winner on `holdout_cpu_xray_embedded_12`, `cpu_xray_holdout_12`, & `holdout_anemll_nax_apple7_12` on 128 GB Mac Studio!
    ds_stock_dir = zr_root / "ds1214_eval/stock_cpu_and_embedded"
    if not (
        (ds_stock_dir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file()
        and (ds_stock_dir / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").is_file()
    ):
        _yield_if_studio_ds1214_busy(active_flag)
        _update_host_progress(scratch_dir, "128GB_Mac_Studio", "ds1214_stock_cpu_and_emb12", "Evaluating DS1214 Stock on cpu_xray_holdout_12 & holdout_cpu_xray_embedded_12")
        st_api_s, st_mod_s = boot_latest_sushi_ds1214(studio_host, 50548, None, "/tmp/sushi_studio_ds_extra.pid", "/tmp/sushi_studio_ds_extra.log", True)
        try:
            if not (ds_stock_dir / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").is_file():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                        "--out-dir", str(ds_stock_dir / "holdout_cpu_xray_embedded_12"),
                        "--api-base", st_api_s, "--served-model", st_mod_s,
                        "--model-label", "DeepSeek-V4.1-Flash-1214 Stock (beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw)",
                        "--k", "4", "--max-workers", "4",
                    ],
                    check=True,
                )
            if not (ds_stock_dir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                        "--api-base", st_api_s,
                        "--model", "DeepSeek-V4.1-Flash-1214 Stock (beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw)",
                        "--served-model", st_mod_s,
                        "--mini-host", mini_host,
                        "--scratch-dir", str(scratch_dir),
                        "--k-max", "4",
                        "--max-gen-workers", "4",
                        "--out-dir", str(ds_stock_dir / "cpu_xray_holdout_12"),
                    ],
                    check=True,
                )
        finally:
            stop_remote_sushi(studio_host, "/tmp/sushi_studio_ds_extra.pid", 50548)

    ds_rep_p = zr_root / "ds1214_eval/ds1214_zero_regression_report.json"
    if ds_rep_p.is_file():
        ds_rep = json.loads(ds_rep_p.read_text(encoding="utf-8"))
        psel = ds_rep.get("pareto_selection") or {}
        sel_alpha_val = float(psel["selected_alpha"]) if psel.get("promoted") else 0.30
        if sel_alpha_val > 0.0:
            wkey = f"{sel_alpha_val:.2f}"
            wtag_ds = wkey.replace(".", "")
            wdir_ds = zr_root / f"ds1214_eval/winner_alpha_{wtag_ds}"
            m5_src_b = ((ds_rep.get("training_done") or {}).get("clean_stock_wiseft_exports") or {}).get(
                wkey, f"/Users/jasontitus/xray_ds1214_zero_reg_v1_m5/exports/zeroreg_v1_cleanstock_wiseft_{wtag_ds}_step-000036"
            )
            from upgrade_models_xray_and_bench_mistral5 import sync_loop_bundle_m5_to_studio
            rem_b = sync_loop_bundle_m5_to_studio(m5_src_b, f"ds1214_zeroreg_win_{wtag_ds}", m5_host=m5_host, studio_host=studio_host)
            if not (
                (wdir_ds / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file()
                and (wdir_ds / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").is_file()
                and (wdir_ds / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file()
            ):
                _yield_if_studio_ds1214_busy(active_flag)
                _update_host_progress(scratch_dir, "128GB_Mac_Studio", "ds1214_cpu12_emb12_ane12", f"Evaluating DS1214 Zero-Reg (alpha*={wkey}) on cpu_xray_holdout_12, embedded_12, & holdout_anemll_nax_apple7_12")
                st_api, st_mod = boot_latest_sushi_ds1214(studio_host, 50548, rem_b, "/tmp/sushi_studio_ds_extra.pid", "/tmp/sushi_studio_ds_extra.log", True)
                try:
                    if not (wdir_ds / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").is_file():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                                "--out-dir", str(wdir_ds / "holdout_cpu_xray_embedded_12"),
                                "--api-base", st_api, "--served-model", st_mod,
                                "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Reg WiSE-FT {wkey})",
                                "--k", "4", "--max-workers", "4",
                            ],
                            check=True,
                        )
                    if not (wdir_ds / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file():
                        subprocess.run(
                            [sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"), "--out-dir", str(wdir_ds / "holdout_anemll_nax_apple7_12"), "--api-base", st_api, "--model", st_mod, "--k", "4", "--max-tokens", "8192"],
                            check=True,
                        )
                    if not (wdir_ds / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                                "--api-base", st_api,
                                "--model", f"DeepSeek-V4.1-Flash-1214 (beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw, Zero-Reg WiSE-FT {wkey})",
                                "--served-model", st_mod,
                                "--mini-host", mini_host,
                                "--scratch-dir", str(scratch_dir),
                                "--k-max", "4",
                                "--max-gen-workers", "4",
                                "--out-dir", str(wdir_ds / "cpu_xray_holdout_12"),
                            ],
                            check=True,
                        )
                finally:
                    stop_remote_sushi(studio_host, "/tmp/sushi_studio_ds_extra.pid", 50548)
                if not (wdir_ds / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file():
                    with ensure_m5_sushi_yielded_for_scoring(m5_host, "ds1214_zr_ane12"):
                        subprocess.run(
                            [sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"), "--out-dir", str(wdir_ds / "holdout_anemll_nax_apple7_12"), "--k", "4", "--score-only", "--score-host", m5_host],
                            check=True,
                        )

    _update_host_progress(scratch_dir, "128GB_Mac_Studio", "completed", "Studio Qwen4 + DS1214 parallel evaluations COMPLETE")
    return q4_chart_payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, default=Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch"))
    ap.add_argument("--m5-host", default="192.168.71.52")
    ap.add_argument("--studio-host", default="192.168.68.104")
    ap.add_argument("--mini-host", default="192.168.70.210")
    ap.add_argument("--m1-host", default="192.168.70.62")
    ap.add_argument("--ane-python", default="OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES /tmp/xray_ane_venv/bin/python")
    ap.add_argument(
        "--step",
        choices=("prepare-corpora", "launch-m5-and-studio", "run-full-3model-zero-regression-pipeline"),
        required=True,
    )
    args = ap.parse_args()

    if args.step == "prepare-corpora":
        rep = prepare_zero_regression_corpora(args.scratch_dir)
        print(json.dumps(rep, indent=2))
        return 0
    if args.step == "launch-m5-and-studio":
        rep = launch_m5_and_studio_zero_regression_workers(
            args.scratch_dir,
            m5_host=args.m5_host,
            studio_host=args.studio_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
            ane_python=args.ane_python,
        )
        print(json.dumps(rep, indent=2))
        return 0
    if args.step == "run-full-3model-zero-regression-pipeline":
        rep = run_full_3model_zero_regression_pipeline(
            args.scratch_dir,
            m5_host=args.m5_host,
            studio_host=args.studio_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
            ane_python=args.ane_python,
        )
        print(json.dumps({"ok": rep.get("ok")}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
