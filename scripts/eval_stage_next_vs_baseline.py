#!/usr/bin/env python3
"""Matched Head-to-Head Evaluation of Unmodified Stock Baseline vs. Stage-Next Fine-Tuned Adapter
Across All 3 Held-Out Benchmark Suites (`$0.00` Local Only, `0` Mac Studio Usage):

  1. `cpu_xray_holdout_12` (`12` tasks: `4 C11`, `2 Safe Rust`, `2 C++20`, `2 Zig`, `2 Python`):
     `k = 1 -> 2 -> 4 -> 8` + 1-turn `sample 0` repair, scored on idle `Apple M4 Pro Mac mini` (`192.168.70.210`).
  2. `val_m4_20` (`20` held-out `Metal 4.0` MPP / `M5 Max` NAX GPU shaders):
     `k = 1 -> 2 -> 4 -> 8` + 1-turn `Xcode 27.3` (`-std=metal4.0`) compiler repair on `sample 0`, scored on
     idle `128 GB Apple M5 Max` (`192.168.71.52`, `40-core NAX GPU`) under `with_gpu_lock.sh` (`--margin 1.15`).
  3. `kbench dev40` (`40` held-out `Metal 3.1` GPU shaders — shared cross-model benchmark):
     `k = 1 -> 2 -> 4 -> 8 -> 12` + 1-turn `Xcode 27.3` (`-std=metal3.1`) compiler repair on `sample 0`, scored
     100% uncontended on `64 GB Apple M2 Max` (`38-core GPU`) AFTER stopping `Sushi` (`--margin 1.1463`).

Design Invariants:
  - Writes `DO_NOT_TRAIN_HOLDOUT.json` immediately into `--out-dir` and every suite subdirectory.
  - Minimizes server boots (`1` isolated `Sushi --serve --no-vision --prefix-cache-disk off --no-mtp` boot per arm)
    by performing Turn-1 static `xcrun metal -c` compile checks on `M5 Max` CPU (`0` GPU memory allocation) while
    `Sushi` is warm, generating Turn-2 `repair_v2` in the same boot, and only scoring GPU shaders AFTER `Sushi` exits.
  - Checkpoints `stage_next_vs_stock_comparative_report.json` after every suite and arm so progress is never lost.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import glob
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_cpu_xray_holdout12_k8 import sanitize_turn1_assistant_draft  # noqa: E402
from run_stage_next_mistral5_and_ds1214 import (  # noqa: E402
    boot_local_sushi_and_wait,
    find_local_gpu_generator_processes,
)

DEFAULT_SCRATCH = Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch")
METAL_FENCE_RE = re.compile(r"```(?:metal|msl|cpp|c\+\+)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
LEAK_RE = re.compile(r"(?:<think>|</think>|\[THINK\]|\[/THINK\]|<｜end▁of▁thinking｜>)", re.IGNORECASE)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] [comparative-eval] {msg}", flush=True)


def write_holdout_sentinel(directory: Path, suite: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ".metadata_never_index").touch()
    (directory / "DO_NOT_TRAIN_HOLDOUT.json").write_text(
        json.dumps(
            {
                "benchmark_holdout_do_not_train": True,
                "suite": suite,
                "policy": "SEALED_EVALUATION_BENCHMARK_OUTPUTS_NEVER_INGEST_INTO_SFT_RFT_DPO_OR_PRECACHE",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _extract_baseline_msl_from_item(item: dict[str, Any]) -> str:
    if item.get("baseline_code"):
        return str(item["baseline_code"]).strip()
    for msg in reversed(item.get("prompt_messages") or []):
        content = str((msg or {}).get("content") or "")
        mm = METAL_FENCE_RE.findall(content)
        if mm:
            return mm[-1].strip()
    return ""


def _load_metal_xray_v21_helpers():
    xray_candidates = [
        DEFAULT_SCRATCH / "metal_xray_ane_checkout/src",
        Path.home() / "experiments/metal-xray/src",
    ]
    for xc in xray_candidates:
        if (xc / "metal_xray/llm_optimizer.py").is_file():
            if str(xc) not in sys.path:
                sys.path.insert(0, str(xc))
            break
    try:
        from metal_xray.llm_optimizer import repair_msl_candidate_against_baseline
        from metal_xray.metal4_audit import build_metal4_repair_coach
        return repair_msl_candidate_against_baseline, build_metal4_repair_coach
    except Exception:
        return None, None


def apply_metal_xray_v21_repair_to_visible(
    visible_text: str,
    item: dict[str, Any] | None = None,
    *,
    metal_std: str = "",
) -> tuple[str, list[str]]:
    """Deterministically apply `metal-xray` v2.1 `#include` + `[[buffer(i)]]` / `[[thread_*]]` restoration."""
    _ = metal_std
    if not isinstance(item, dict):
        return visible_text, []
    fn_name = str(item.get("function_name") or item.get("entry_point") or "").strip()
    base_msl = _extract_baseline_msl_from_item(item)
    repair_fn, _ = _load_metal_xray_v21_helpers()
    if not (visible_text and fn_name and base_msl and repair_fn):
        return visible_text, []
    matches = list(METAL_FENCE_RE.finditer(visible_text))
    if not matches:
        return visible_text, []
    last_m = matches[-1]
    raw_code = last_m.group(1).strip()
    repaired_code, fixes = repair_fn(base_msl, raw_code, fn_name)
    if not fixes or repaired_code.strip() == raw_code:
        return visible_text, []
    new_visible = (
        visible_text[: last_m.start()]
        + f"```metal\n{repaired_code.strip()}\n```"
        + visible_text[last_m.end() :]
    )
    return new_visible, fixes


def parse_metal_and_dispatch_blocks(visible_text: str) -> tuple[str, dict[str, Any]]:
    mm = METAL_FENCE_RE.findall(visible_text or "")
    jm = JSON_FENCE_RE.findall(visible_text or "")
    if not mm:
        raise ValueError("Missing ```metal ... ``` fenced block")
    if not jm:
        raise ValueError("Missing ```json ... ``` dispatch block")
    code = mm[-1].strip()
    disp = json.loads(jm[-1].strip())
    if not isinstance(disp, dict) or "threads" not in disp or "grid" not in disp:
        raise ValueError("Dispatch JSON must be an object containing `threads` and `grid`")
    return code, disp


def build_msl_compiler_hints(
    err_txt: str,
    *,
    is_metal4: bool = False,
    candidate_code: str = "",
    baseline_code: str = "",
    function_name: str = "",
    dispatch: dict[str, Any] | None = None,
) -> str:
    hints: list[str] = []
    if "address space" in err_txt or "pointer type must have explicit address space" in err_txt:
        hints.append(
            "- Every pointer parameter/variable in Metal MUST declare an explicit address space (`device`, `constant`, `threadgroup`, or `thread`)."
        )
    if "undeclared identifier" in err_txt and any(k in err_txt for k in ("thread_", "threadgroup_", "simd", "grid", "threadIdx", "blockIdx")):
        hints.append(
            "- Metal has NO global `threadIdx`/`blockIdx`; pass every `[[threadgroup_position_in_grid]]`, `[[thread_index_in_threadgroup]]`, `[[thread_index_in_simdgroup]]`, and `[[simdgroup_index_in_threadgroup]]` as an explicit `kernel void` parameter."
        )
    if "is not valid for attribute" in err_txt or "vector" in err_txt:
        hints.append(
            "- `[[thread_index_in_threadgroup]]`, `[[thread_index_in_simdgroup]]`, and `[[simdgroup_index_in_threadgroup]]` MUST be scalar `uint`, while `[[thread_position_in_grid]]` / `[[threadgroup_position_in_grid]]` use matching `uint` or `uint3`."
        )
    if is_metal4:
        hints.append(
            "- For Metal 4.0 (`-std=metal4.0`), include `<metal_stdlib>`, `<metal_tensor>`, and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` (`using namespace metal; using namespace mpp::tensor_ops;`), keep raw `device` pointer `[[buffer(i)]]` kernel arguments identical to the baseline ABI, wrap tensors with `tensor_inline` (`extent 0` = contiguous inner dimension), and avoid macOS 27.3-only Metal 4.1 symbols (`matmul2d_cooperative_tensor_layout::linear`, `metal_fp8_*`)."
        )
    _, coach_fn = _load_metal_xray_v21_helpers()
    if coach_fn is not None:
        coach = coach_fn(
            err_txt,
            candidate_code,
            baseline_source=baseline_code,
            function_name=function_name,
            dispatch=dispatch,
            metal_std="metal4.0" if is_metal4 else "metal3.1",
        )
        if coach:
            hints.append(coach)
    if not hints:
        hints.append(
            "- Verify all pointer address spaces, matching `kernel void` signature and buffer indices, valid Metal casts (`float(x)`, `half(x)`, `bfloat(x)`), and exact bounds checks on non-multiple edge shapes."
        )
    return "\n".join(hints)


def batch_static_compile_on_m5_cpu(
    m5_host: str,
    candidates: list[dict[str, str]],
    *,
    metal_std: str,
) -> dict[str, dict[str, Any]]:
    """Run CPU-only `Xcode 27.3` `xcrun metal -c` across Turn-1 candidates on M5 Max (`0` GPU load)."""
    parsed_payload: list[dict[str, str]] = []
    verdicts: dict[str, dict[str, Any]] = {}
    for c in candidates:
        tid = c["task_id"]
        vis = c.get("visible_answer") or ""
        try:
            code, _ = parse_metal_and_dispatch_blocks(vis)
            parsed_payload.append({"task_id": tid, "code": code})
        except Exception as exc:
            verdicts[tid] = {"status": "parse_error", "error": str(exc)}

    if not parsed_payload:
        return verdicts

    remote_py = r'''
import concurrent.futures, glob, json, os, plistlib, subprocess, sys, tempfile
from pathlib import Path
os.environ["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
plists = sorted(glob.glob("/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/ToolchainInfo.plist"))
if plists:
    tc = plistlib.loads(Path(plists[-1]).read_bytes())["Identifier"]
    os.environ["TOOLCHAINS"] = f"{tc} com.apple.dt.toolchain.XcodeDefault"
meta = json.loads(Path(sys.argv[1]).read_text())
std_flag = meta["metal_std"]
flags = ["-std=metal4.0", "-mmacos-version-min=26.2"] if std_flag == "metal4.0" else ["-std=metal3.1"]
def _one(it):
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "cand.metal"
        ap = Path(td) / "cand.air"
        sp.write_text(it["code"])
        r = subprocess.run(["/usr/bin/xcrun", "-sdk", "macosx", "metal", "-O2", "-c", *flags, str(sp), "-o", str(ap)], capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            return {"task_id": it["task_id"], "status": "compile_ok", "error": ""}
        err_lines = [ln for ln in (r.stderr or "").splitlines() if "error:" in ln or "note:" in ln]
        clean_err = "\n".join(err_lines[:12]) if err_lines else (r.stderr or r.stdout or "xcrun metal failed")[:900]
        return {"task_id": it["task_id"], "status": "compile_error", "error": clean_err[:1200]}
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    print(json.dumps(list(ex.map(_one, meta["items"]))))
'''
    with tempfile.TemporaryDirectory(prefix="m5_static_chk_") as td:
        in_p = Path(td) / "in.json"
        sc_p = Path(td) / "chk.py"
        in_p.write_text(json.dumps({"metal_std": metal_std, "items": parsed_payload}), encoding="utf-8")
        sc_p.write_text(remote_py, encoding="utf-8")
        tag = f"m5_stat_{int(time.time() * 1000)}_{os.getpid()}"
        subprocess.run(["scp", "-q", str(in_p), f"{m5_host}:/tmp/{tag}.json"], check=True, timeout=30)
        subprocess.run(["scp", "-q", str(sc_p), f"{m5_host}:/tmp/{tag}.py"], check=True, timeout=20)
        res = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                m5_host,
                f"rc=0; python3 /tmp/{tag}.py /tmp/{tag}.json || rc=$?; rm -f /tmp/{tag}.py /tmp/{tag}.json; exit $rc",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=180,
        )
        for row in json.loads(res.stdout):
            verdicts[row["task_id"]] = {"status": row["status"], "error": row["error"]}
    return verdicts


def _strip_inline_think(content: str) -> tuple[str, str]:
    txt = (content or "").strip()
    inl_rc = ""
    for open_t, close_t in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
        if txt.startswith(open_t):
            if close_t in txt:
                rc_p, rest = txt[len(open_t) :].split(close_t, 1)
                inl_rc = rc_p.strip()
                txt = rest.strip()
            else:
                fence_idx = txt.find("```")
                if fence_idx >= 0:
                    inl_rc = txt[len(open_t) : fence_idx].strip()
                    txt = txt[fence_idx:].strip()
                else:
                    inl_rc = txt[len(open_t) :].strip()
                    txt = ""
    return inl_rc, txt


def call_sushi_kbench_single(
    *,
    api_base: str,
    served_model: str,
    label: str,
    item: dict[str, Any],
    messages: list[dict[str, str]],
    sample_idx: int,
    temperature: float,
    max_tokens: int = 6144,
    reasoning_budget_tokens: int = 2048,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": served_model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0 if temperature == 0.0 else 0.95,
        "seed": 1017 + sample_idx,
        "max_tokens": max_tokens,
        "reasoning_budget_tokens": reasoning_budget_tokens,
    }
    req_sha = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    t0 = time.monotonic()
    err_msg: str | None = None
    visible, reasoning = "", ""
    comp_tok, prompt_tok = 0, 0
    finish_reason = "error"
    raw_msg: dict[str, Any] = {}
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(
                api_base.rstrip("/") + "/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=720.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = (data.get("choices") or [{}])[0]
            raw_msg = choice.get("message") or {}
            raw_vis = str(raw_msg.get("content") or "")
            raw_rsn = str(raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or "")
            inl_rc, visible = _strip_inline_think(raw_vis)
            reasoning = (raw_rsn or inl_rc).strip()
            finish_reason = str(choice.get("finish_reason") or "stop")
            usage = data.get("usage") or {}
            comp_tok = int(usage.get("completion_tokens") or 0)
            prompt_tok = int(usage.get("prompt_tokens") or 0)
            err_msg = None
            break
        except Exception as exc:
            err_msg = str(exc)
            if attempt < 3:
                time.sleep(2.0 * attempt)
    wall_s = round(time.monotonic() - t0, 4)

    auto_repairs: list[str] = []
    if visible:
        visible, auto_repairs = apply_metal_xray_v21_repair_to_visible(visible, item)

    parse_ok = False
    parse_err: str | None = None
    disp_prev: dict[str, Any] | None = None
    try:
        _, disp_prev = parse_metal_and_dispatch_blocks(visible)
        parse_ok = True
    except Exception as pexc:
        parse_err = str(pexc)

    p_sha = str(
        item.get("prompt_sha256")
        or hashlib.sha256(json.dumps(item["prompt_messages"], sort_keys=True).encode("utf-8")).hexdigest()
    )

    return {
        "task_id": str(item["task_id"]),
        "family": str(item.get("family") or ""),
        "sample_idx": int(sample_idx),
        "label": label,
        "pack": served_model,
        "passes": 1,
        "seed": 1017 + sample_idx,
        "temperature": temperature,
        "top_p": 1.0 if temperature == 0.0 else 0.95,
        "max_tokens": max_tokens,
        "reasoning_effort": "high",
        "prompt_sha256": p_sha,
        "request_sha256": req_sha,
        "response_sha256": hashlib.sha256((visible + "\n---\n" + reasoning).encode("utf-8")).hexdigest(),
        "visible_sha256": hashlib.sha256(visible.encode("utf-8")).hexdigest(),
        "visible_answer": visible,
        "visible_chars": len(visible),
        "auto_repaired_msl": auto_repairs,
        "reasoning_text": reasoning,
        "reasoning_chars": len(reasoning),
        "raw_message": raw_msg,
        "leaks": LEAK_RE.findall(visible),
        "parse_preview_ok": parse_ok,
        "parse_preview_error": parse_err,
        "parsed_dispatch_preview": disp_prev,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "finish_reason": finish_reason,
        "wall_s": wall_s,
        "generation_infra_error": err_msg,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def generate_kbench_suite_with_repair(
    *,
    items: list[dict[str, Any]],
    suite_dir: Path,
    suite_name: str,
    arm_tag: str,
    api_base: str,
    served_model: str,
    m5_host: str,
    metal_std: str,
    k_max: int,
    max_workers: int = 4,
    max_tokens: int = 12288,
    reasoning_budget_tokens: int = 1536,
) -> dict[str, Any]:
    """Generate `pass1` (`s=0`), `k_extra` (`s=1..k_max-1`), and 1-turn `repair_v2` on `pass1` compile/parse errors."""
    write_holdout_sentinel(suite_dir, suite_name)
    temps_all = [0.0, 0.15, 0.22, 0.30, 0.38, 0.45, 0.52, 0.58, 0.64, 0.70, 0.75, 0.80][: max(1, k_max)]

    pass1_dir = suite_dir / "pass1"
    extra_dir = suite_dir / f"k{k_max}_extra"
    rep_dir = suite_dir / "repair_v2"
    for d in (pass1_dir, extra_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    def _load_valid_cached(gen_p: Path) -> dict[tuple[str, int], dict[str, Any]]:
        out: dict[tuple[str, int], dict[str, Any]] = {}
        if gen_p.is_file():
            for ln in gen_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if not r.get("generation_infra_error") and (r.get("visible_chars", 0) > 0 or r.get("reasoning_chars", 0) > 0):
                        out[(str(r["task_id"]), int(r.get("sample_idx", 0)))] = r
        return out

    # 1. Turn-1 pass1 (sample_idx = 0, T = 0.0)
    p1_gen_p = pass1_dir / "generations.jsonl"
    p1_cached = _load_valid_cached(p1_gen_p)
    p1_todo = [it for it in items if (str(it["task_id"]), 0) not in p1_cached]
    log(f"[{arm_tag}:{suite_name}] pass1: {len(p1_cached)}/{len(items)} cached, {len(p1_todo)} to generate")
    if p1_todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(p1_todo)))) as pool:
            futs = [
                pool.submit(
                    call_sushi_kbench_single,
                    api_base=api_base,
                    served_model=served_model,
                    label=f"{arm_tag}-{suite_name}-pass1",
                    item=it,
                    messages=list(it["prompt_messages"]),
                    sample_idx=0,
                    temperature=0.0,
                    max_tokens=max_tokens,
                    reasoning_budget_tokens=reasoning_budget_tokens,
                )
                for it in p1_todo
            ]
            done_p1 = 0
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                if not rec.get("generation_infra_error"):
                    p1_cached[(rec["task_id"], 0)] = rec
                done_p1 += 1
                if done_p1 % 10 == 0:
                    p1_gen_p.write_text(
                        "".join(json.dumps(p1_cached[k], sort_keys=True) + "\n" for k in sorted(p1_cached)),
                        encoding="utf-8",
                    )
    p1_gen_p.write_text(
        "".join(json.dumps(p1_cached[k], sort_keys=True) + "\n" for k in sorted(p1_cached)),
        encoding="utf-8",
    )
    if len(p1_cached) < int(0.90 * len(items)):
        raise RuntimeError(
            f"ABORTING [{arm_tag}:{suite_name}] pass1: only {len(p1_cached)}/{len(items)} valid responses (refusing corrupt eval)"
        )

    # 2. CPU-only Xcode 27.3 static compile check on pass1 -> immediate 1-turn repair_v2 while Sushi is warm!
    p1_list = [p1_cached[(str(it["task_id"]), 0)] for it in items if (str(it["task_id"]), 0) in p1_cached]
    static_verdicts = batch_static_compile_on_m5_cpu(m5_host, p1_list, metal_std=metal_std)

    rep_gen_p = rep_dir / "generations.jsonl"
    rep_cached = _load_valid_cached(rep_gen_p)
    rep_jobs: list[tuple[dict[str, Any], list[dict[str, str]]]] = []
    is_m4 = metal_std == "metal4.0"
    for it in items:
        tid = str(it["task_id"])
        if (tid, 0) in rep_cached or (tid, 0) not in p1_cached:
            continue
        sv = static_verdicts.get(tid, {})
        if sv.get("status") in ("compile_error", "parse_error"):
            err_txt = str(sv.get("error") or "Missing or invalid fenced blocks")
            raw_p1_vis = str(p1_cached[(tid, 0)].get("visible_answer") or "")
            cand_m = METAL_FENCE_RE.findall(raw_p1_vis)
            cand_c = cand_m[-1].strip() if cand_m else ""
            disp_c = p1_cached[(tid, 0)].get("parsed_dispatch_preview")
            hints = build_msl_compiler_hints(
                err_txt,
                is_metal4=is_m4,
                candidate_code=cand_c,
                baseline_code=_extract_baseline_msl_from_item(it),
                function_name=str(it.get("function_name") or ""),
                dispatch=disp_c if isinstance(disp_c, dict) else None,
            )
            followup = (
                f"Your Metal kernel failed static `{metal_std}` verification with:\n\n"
                f"```\n{err_txt}\n```\n\n"
                f"MSL Compiler Notes:\n{hints}\n\n"
                "Fix ALL compilation/formatting errors while keeping the kernel numerically exact across non-multiple edge shapes and fast. "
                "Return ONE ```metal fenced block with the COMPLETE kernel file and ONE ```json fenced block with the dispatch."
            )
            safe_draft = sanitize_turn1_assistant_draft(str(p1_cached[(tid, 0)].get("visible_answer") or ""))
            msgs_rep = list(it["prompt_messages"]) + [
                {"role": "assistant", "content": safe_draft},
                {"role": "user", "content": followup},
            ]
            # CRITICAL: preserve original item["prompt_sha256"] so eval_kbench.py score validates repair_v2!
            rep_jobs.append((it, msgs_rep))

    log(f"[{arm_tag}:{suite_name}] repair_v2: {len(rep_cached)} cached, {len(rep_jobs)} compile/parse errors to repair")
    if rep_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(rep_jobs)))) as pool:
            futs_r = [
                pool.submit(
                    call_sushi_kbench_single,
                    api_base=api_base,
                    served_model=served_model,
                    label=f"{arm_tag}-{suite_name}-repair-v2",
                    item=it,
                    messages=msgs_rep,
                    sample_idx=0,
                    temperature=0.0,
                    max_tokens=max_tokens,
                    reasoning_budget_tokens=reasoning_budget_tokens,
                )
                for (it, msgs_rep) in rep_jobs
            ]
            for fut in concurrent.futures.as_completed(futs_r):
                rec = fut.result()
                if not rec.get("generation_infra_error"):
                    rep_cached[(rec["task_id"], 0)] = rec
    if rep_cached:
        rep_gen_p.write_text(
            "".join(json.dumps(rep_cached[k], sort_keys=True) + "\n" for k in sorted(rep_cached)),
            encoding="utf-8",
        )

    # 3. Temperature-ladder extra rollouts (`sample_idx = 1..k_max-1`) for `k = 1 -> 2 -> 4 -> 8 (-> 12)`
    if len(temps_all) > 1:
        ex_gen_p = extra_dir / "generations.jsonl"
        ex_cached = _load_valid_cached(ex_gen_p)
        ex_todo: list[tuple[dict[str, Any], int, float]] = []
        for it in items:
            tid = str(it["task_id"])
            for s_idx in range(1, len(temps_all)):
                if (tid, s_idx) not in ex_cached:
                    ex_todo.append((it, s_idx, temps_all[s_idx]))
        log(f"[{arm_tag}:{suite_name}] k{k_max}_extra: {len(ex_cached)} cached, {len(ex_todo)} to generate")
        if ex_todo:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(ex_todo)))) as pool:
                futs_e = [
                    pool.submit(
                        call_sushi_kbench_single,
                        api_base=api_base,
                        served_model=served_model,
                        label=f"{arm_tag}-{suite_name}-k{k_max}",
                        item=it,
                        messages=list(it["prompt_messages"]),
                        sample_idx=s_idx,
                        temperature=temp,
                        max_tokens=max_tokens,
                        reasoning_budget_tokens=reasoning_budget_tokens,
                    )
                    for (it, s_idx, temp) in ex_todo
                ]
                done_e = 0
                for fut in concurrent.futures.as_completed(futs_e):
                    rec = fut.result()
                    if not rec.get("generation_infra_error"):
                        ex_cached[(rec["task_id"], int(rec["sample_idx"]))] = rec
                    done_e += 1
                    if done_e % 2 == 0:
                        ex_gen_p.write_text(
                            "".join(json.dumps(ex_cached[k], sort_keys=True) + "\n" for k in sorted(ex_cached)),
                            encoding="utf-8",
                        )
                        log(f"  [{arm_tag}:{suite_name}] k{k_max}_extra progress: {done_e}/{len(ex_todo)}")
        ex_gen_p.write_text(
            "".join(json.dumps(ex_cached[k], sort_keys=True) + "\n" for k in sorted(ex_cached)),
            encoding="utf-8",
        )
        expected_extra = len(items) * (len(temps_all) - 1)
        if len(ex_cached) < int(0.90 * expected_extra):
            raise RuntimeError(
                f"ABORTING [{arm_tag}:{suite_name}] k{k_max}_extra: only {len(ex_cached)}/{expected_extra} valid responses"
            )

    return {
        "pass1_rows": len(p1_cached),
        "repair_v2_rows": len(rep_cached),
        "extra_rows": sum(1 for _ in (extra_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines() if _.strip())
        if (extra_dir / "generations.jsonl").is_file()
        else 0,
    }


def _resolve_local_kbench_python() -> Path:
    for p in (
        Path("/Users/jasontitus/experiments/layerstream-mistral5/.venv/bin/python"),
        Path("/Users/jasontitus/experiments/inkling-adaptive-loop/.venv/bin/python"),
        REPO_ROOT / ".venv/bin/python",
    ):
        if p.is_file():
            return p
    return Path(sys.executable)


def _scores_match_generations(gp: Path, sc_p: Path, sum_p: Path) -> bool:
    """Verify exact `(task_id, sample_idx, response_sha256)` parity between `generations.jsonl` and `scores.jsonl` (`0` infra errors)."""
    if not (gp.is_file() and sc_p.is_file() and sum_p.is_file()):
        return False
    try:
        s_obj = json.loads(sum_p.read_text(encoding="utf-8"))
        if int(s_obj.get("n_infra_errors") or 0) != 0:
            return False
        g_keys = {
            (str(r["task_id"]), int(r.get("sample_idx", 0)), str(r.get("response_sha256") or ""))
            for ln in gp.read_text(encoding="utf-8").splitlines()
            if ln.strip()
            for r in (json.loads(ln),)
        }
        s_keys = {
            (str(r["task_id"]), int(r.get("sample_idx", 0)), str(r.get("response_sha256") or ""))
            for ln in sc_p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
            for r in (json.loads(ln),)
        }
        return bool(g_keys) and g_keys == s_keys
    except Exception:
        return False


def is_correct_kbench(sc: dict[str, Any]) -> bool:
    return (
        not sc.get("infra_error")
        and sc.get("status") == "correct"
        and sc.get("integrity_verdict") in (None, "ok")
    )


def is_vfast_kbench(sc: dict[str, Any], margin: float) -> bool:
    min_sp_ok = float(sc["min_speedup"]) >= 0.95 if sc.get("min_speedup") is not None else True
    return (
        is_correct_kbench(sc)
        and float(sc.get("speedup") or 0.0) >= margin
        and min_sp_ok
    )


def build_kbench_scaling_curve(
    pass1_scores: Path,
    extra_scores: Path | None,
    repair_scores: Path | None,
    *,
    margin: float,
    total_n: int,
    ks: tuple[int, ...],
    timing_hardware: str,
    task_ids: list[str] | None = None,
) -> dict[str, Any]:
    by_t: dict[str, dict[int, dict[str, Any]]] = {}
    for ln in pass1_scores.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            by_t.setdefault(str(r["task_id"]), {})[int(r.get("sample_idx", 0))] = r
    if extra_scores and extra_scores.is_file():
        for ln in extra_scores.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                by_t.setdefault(str(r["task_id"]), {})[int(r.get("sample_idx", 1))] = r

    rep_by_t: dict[str, dict[str, Any]] = {}
    if repair_scores and repair_scores.is_file():
        for ln in repair_scores.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                rep_by_t[str(r["task_id"])] = r

    all_tids = sorted(task_ids) if task_ids is not None else sorted(by_t.keys())
    denom_n = max(total_n, len(all_tids))

    curve: dict[str, Any] = {}
    for kv in ks:
        vf_cnt, comp_cnt, corr_cnt, corr_plus_rep_cnt, vf_plus_rep_cnt = 0, 0, 0, 0, 0
        best_sps: list[float] = []
        fleet_sps: list[float] = []
        fleet_plus_rep_sps: list[float] = []
        for tid in all_tids:
            smap = by_t.get(tid, {})
            sub = [smap[i] for i in range(kv) if i in smap]
            if any(c.get("status") in ("correct", "incorrect") for c in sub):
                comp_cnt += 1
            if any(is_correct_kbench(c) for c in sub):
                corr_cnt += 1
            vfs = [float(c["speedup"]) for c in sub if is_vfast_kbench(c, margin)]
            if vfs:
                vf_cnt += 1
                mx = max(vfs)
                best_sps.append(mx)
                fleet_sps.append(mx)
            else:
                fleet_sps.append(1.0)

            sub_rep = list(sub)
            s0 = smap.get(0)
            if (s0 is None or s0.get("status") in ("compile_error", "parse_error")) and tid in rep_by_t:
                sub_rep.append(rep_by_t[tid])
            if any(is_correct_kbench(c) for c in sub_rep):
                corr_plus_rep_cnt += 1
            vfs_rep = [float(c["speedup"]) for c in sub_rep if is_vfast_kbench(c, margin)]
            if vfs_rep:
                vf_plus_rep_cnt += 1
                fleet_plus_rep_sps.append(max(vfs_rep))
            else:
                fleet_plus_rep_sps.append(1.0)

        # Pad missing tasks out to `denom_n` with `1.0x` so missing tasks never inflate fleet geomean!
        while len(fleet_sps) < denom_n:
            fleet_sps.append(1.0)
        while len(fleet_plus_rep_sps) < denom_n:
            fleet_plus_rep_sps.append(1.0)

        curve[f"k={kv}"] = {
            "k": kv,
            "total_tasks": denom_n,
            "compile_at_k": comp_cnt,
            "compile_pct": round(100.0 * comp_cnt / max(1, denom_n), 2),
            "correct_at_k": corr_cnt,
            "correct_pct": round(100.0 * corr_cnt / max(1, denom_n), 2),
            "correct_with_1t_repair_at_k": corr_plus_rep_cnt,
            "correct_with_1t_repair_pct": round(100.0 * corr_plus_rep_cnt / max(1, denom_n), 2),
            "verified_fast_at_k": vf_cnt,
            "verified_fast_pct": round(100.0 * vf_cnt / max(1, denom_n), 2),
            "verified_fast_with_1t_repair_at_k": vf_plus_rep_cnt,
            "verified_fast_with_1t_repair_pct": round(100.0 * vf_plus_rep_cnt / max(1, denom_n), 2),
            "median_winner_wall_speedup_x": round(float(np.median(best_sps)), 4) if best_sps else 0.0,
            "p75_winner_wall_speedup_x": round(float(np.percentile(best_sps, 75)), 4) if best_sps else 0.0,
            "geomean_fleet_wall_speedup_x": round(float(np.exp(np.mean(np.log(fleet_sps)))), 4) if fleet_sps else 1.0,
            "geomean_fleet_with_1t_repair_wall_speedup_x": (
                round(float(np.exp(np.mean(np.log(fleet_plus_rep_sps)))), 4) if fleet_plus_rep_sps else 1.0
            ),
            "timing_hardware": timing_hardware,
        }
    return curve


def score_dev40_uncontended_on_m2_max(
    suite_dir: Path,
    *,
    arm_tag: str,
    task_ids: list[str],
    k_max: int,
    margin: float = 1.1463,
) -> dict[str, Any]:
    """Score `dev40` (`pass1`, `repair_v2`, `k_extra`) on 100% idle `64 GB Apple M2 Max` (`0` local `Sushi` running)."""
    py_bin = _resolve_local_kbench_python()
    eval_kb = Path("/Users/jasontitus/experiments/inkling-adaptive-loop/eval_kbench.py")
    dev40_kb = Path.home() / "kforge-scorer/releases/d2a5b05160ba421a/kbench"
    lock_p = Path("/Users/jasontitus/experiments/nemochonk-xray-eval/results/clean_s210_eval.lock")
    lock_p.parent.mkdir(parents=True, exist_ok=True)

    plists = sorted(glob.glob("/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/ToolchainInfo.plist"))
    tc_id = plistlib.loads(Path(plists[-1]).read_bytes())["Identifier"] if plists else "Metal"
    env = {
        **os.environ,
        "DEVELOPER_DIR": "/Applications/Xcode.app/Contents/Developer",
        "TOOLCHAINS": f"{tc_id} com.apple.dt.toolchain.XcodeDefault",
    }
    env.pop("INKLING_GPU_LOCK_HELD", None)

    lk = lock_p.open("a+", encoding="utf-8")
    fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
    try:
        active_gpu = find_local_gpu_generator_processes()
        if active_gpu:
            raise RuntimeError(
                f"Refusing uncontended M2 Max dev40 GPU scoring while local GPU process(es) run: {[p.pid for p in active_gpu]}"
            )
        for sub, lbl in (
            ("pass1", f"{arm_tag}-dev40-pass1"),
            ("repair_v2", f"{arm_tag}-dev40-repair-v2"),
            (f"k{k_max}_extra", f"{arm_tag}-dev40-k{k_max}"),
        ):
            bd = suite_dir / sub
            gp = bd / "generations.jsonl"
            if not gp.is_file() or sum(1 for ln in gp.read_text(encoding="utf-8").splitlines() if ln.strip()) == 0:
                continue
            sc_p = bd / "scores.jsonl"
            sum_p = bd / "summary.json"
            n_g = sum(1 for ln in gp.read_text(encoding="utf-8").splitlines() if ln.strip())
            if _scores_match_generations(gp, sc_p, sum_p):
                continue
            sc_p.unlink(missing_ok=True)
            sum_p.unlink(missing_ok=True)
            log(f"Scoring {lbl} ({n_g} rows) 100% uncontended on 64 GB Apple M2 Max (38-core GPU, margin={margin})...")
            subprocess.run(
                [
                    str(py_bin),
                    str(eval_kb),
                    "score",
                    str(bd),
                    "--label",
                    lbl,
                    "--margin",
                    str(margin),
                    "--kbench-dir",
                    str(dev40_kb),
                    "--kbench-python",
                    str(py_bin),
                ],
                env=env,
                check=True,
                timeout=5400,
            )
            s_obj = json.loads(sum_p.read_text(encoding="utf-8"))
            if int(s_obj.get("n_infra_errors") or 0) != 0 or int(s_obj.get("n_scored_rows") or 0) != n_g:
                raise RuntimeError(f"M2 Max dev40 scoring infra error in {lbl}: {s_obj}")
    finally:
        fcntl.flock(lk.fileno(), fcntl.LOCK_UN)
        lk.close()

    ks = tuple(k for k in (1, 2, 4, 8, 12) if k <= k_max)
    curve = build_kbench_scaling_curve(
        suite_dir / "pass1/scores.jsonl",
        suite_dir / f"k{k_max}_extra/scores.jsonl",
        suite_dir / "repair_v2/scores.jsonl",
        margin=margin,
        total_n=len(task_ids),
        ks=ks,
        timing_hardware="64 GB Apple M2 Max (38-core GPU, zero Sushi co-residency, locked Palindromic ABBA)",
        task_ids=task_ids,
    )
    (suite_dir / "dev40_k1_to_k12_scaling_curve.json").write_text(json.dumps(curve, indent=2) + "\n", encoding="utf-8")
    return curve


def stop_idle_m5_factory_sushi(m5_host: str) -> None:
    """Cleanly stop any overnight factory Sushi / mlx-serve on M5 Max and wait for full wired-RAM teardown before GPU ABBA timing."""
    stop_py = (
        "import os, signal, subprocess, time\n"
        "from pathlib import Path\n"
        "my_uid = os.getuid()\n"
        "pids = set()\n"
        "p = Path('/tmp/sushi_m5_xray_t1_factory.pid')\n"
        "if p.is_file():\n"
        "    try:\n"
        "        pids.add(int(p.read_text().strip()))\n"
        "    except Exception:\n"
        "        pass\n"
        "ps_out = subprocess.run(['ps', '-axo', 'pid=,uid=,comm=,args='], capture_output=True, text=True).stdout\n"
        "for ln in ps_out.splitlines():\n"
        "    pts = ln.split(None, 3)\n"
        "    if len(pts) >= 4 and int(pts[1]) == my_uid:\n"
        "        exe = Path(pts[2]).name\n"
        "        if exe in ('sushi', 'sushi-d8', 'mlx-serve') and ('--serve' in pts[3] or ' serve ' in pts[3]) and ('--port 50543' in pts[3] or 'xray_m41_factory' in pts[3]):\n"
        "            pids.add(int(pts[0]))\n"
        "for pid in sorted(pids):\n"
        "    try:\n"
        "        os.kill(pid, signal.SIGTERM)\n"
        "    except ProcessLookupError:\n"
        "        pass\n"
        "for _ in range(25):\n"
        "    alive = []\n"
        "    for pid in sorted(pids):\n"
        "        try:\n"
        "            os.kill(pid, 0)\n"
        "            alive.append(pid)\n"
        "        except ProcessLookupError:\n"
        "            pass\n"
        "    if not alive:\n"
        "        break\n"
        "    time.sleep(1.0)\n"
        "else:\n"
        "    for pid in alive:\n"
        "        try:\n"
        "            os.kill(pid, signal.SIGKILL)\n"
        "        except ProcessLookupError:\n"
        "            pass\n"
        "    time.sleep(3.0)\n"
        "p.unlink(missing_ok=True)\n"
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", m5_host, "python3 -"], input=stop_py, text=True, check=False, timeout=45)


def score_val_m4_20_uncontended_on_m5_max(
    suite_dir: Path,
    *,
    arm_tag: str,
    task_ids: list[str],
    m5_host: str,
    val36_kbench_local: Path,
    k_max: int,
    margin: float = 1.15,
) -> dict[str, Any]:
    """Score `val_m4_20` (`pass1`, `repair_v2`, `k_extra`) on idle `128 GB Apple M5 Max` (`40-core NAX GPU`) under `with_gpu_lock.sh`."""
    stop_idle_m5_factory_sushi(m5_host)
    run_hash = hashlib.sha256(str(suite_dir.resolve()).encode("utf-8")).hexdigest()[:10]
    m5_work = "/Users/jasontitus/xray_val_m4_20_stagenext_score"
    arm_remote = f"{m5_work}/arms/{arm_tag}_{run_hash}"
    subprocess.run(["ssh", "-o", "BatchMode=yes", m5_host, f"mkdir -p {arm_remote} {m5_work}/val36_kbench"], check=True, timeout=20)
    subprocess.run(["rsync", "-az", f"{val36_kbench_local}/", f"{m5_host}:{m5_work}/val36_kbench/"], check=True, timeout=90)
    subprocess.run(["rsync", "-az", "--delete", f"{suite_dir}/", f"{m5_host}:{arm_remote}/"], check=True, timeout=90)

    runner_py = (
        "import glob, json, os, plistlib, subprocess\n"
        "from pathlib import Path\n"
        f"arm_dir = Path({arm_remote!r})\n"
        f"kb = {m5_work + '/val36_kbench'!r}\n"
        f"arm_tag = {arm_tag!r}\n"
        f"k_max = {k_max}\n"
        f"margin = {margin}\n"
        "def _match(gp, sp, sump):\n"
        "    if not (gp.is_file() and sp.is_file() and sump.is_file()): return False\n"
        "    if int(json.loads(sump.read_text()).get('n_infra_errors') or 0) != 0: return False\n"
        "    gk = {(str(r['task_id']), int(r.get('sample_idx', 0)), str(r.get('response_sha256') or '')) for l in gp.read_text().splitlines() if l.strip() for r in (json.loads(l),)}\n"
        "    sk = {(str(r['task_id']), int(r.get('sample_idx', 0)), str(r.get('response_sha256') or '')) for l in sp.read_text().splitlines() if l.strip() for r in (json.loads(l),)}\n"
        "    return bool(gk) and gk == sk\n"
        "plists = sorted(glob.glob('/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/ToolchainInfo.plist'))\n"
        "tc_id = plistlib.loads(Path(plists[-1]).read_bytes())['Identifier'] if plists else 'Metal'\n"
        "env = {**os.environ, 'DEVELOPER_DIR': '/Applications/Xcode.app/Contents/Developer', 'TOOLCHAINS': f'{tc_id} com.apple.dt.toolchain.XcodeDefault', 'INKLING_GPU_LOCK_HELD': 'with_gpu_lock_m5_stagenext_valm4'}\n"
        "py = '/Users/jasontitus/experiments/inkling-adaptive-loop/.venv/bin/python'\n"
        "ek = '/Users/jasontitus/experiments/inkling-adaptive-loop/eval_kbench.py'\n"
        "for sub, lbl in [('pass1', f'{arm_tag}-valm4-pass1'), ('repair_v2', f'{arm_tag}-valm4-repair-v2'), (f'k{k_max}_extra', f'{arm_tag}-valm4-k{k_max}')]:\n"
        "    bd = arm_dir / sub\n"
        "    gp = bd / 'generations.jsonl'\n"
        "    if not gp.is_file() or sum(1 for l in gp.read_text().splitlines() if l.strip()) == 0:\n"
        "        continue\n"
        "    sc_p, sum_p = bd / 'scores.jsonl', bd / 'summary.json'\n"
        "    n_g = sum(1 for l in gp.read_text().splitlines() if l.strip())\n"
        "    if _match(gp, sc_p, sum_p):\n"
        "        continue\n"
        "    sc_p.unlink(missing_ok=True); sum_p.unlink(missing_ok=True)\n"
        "    subprocess.run([py, ek, 'score', str(bd), '--label', lbl, '--margin', str(margin), '--kbench-dir', kb, '--kbench-python', py], env=env, check=True)\n"
        "    s_obj = json.loads(sum_p.read_text())\n"
        "    if int(s_obj.get('n_infra_errors') or 0) != 0 or int(s_obj.get('n_scored_rows') or 0) != n_g:\n"
        "        raise RuntimeError(f'M5 Max val_m4_20 scoring infra error in {lbl}: {s_obj}')\n"
    )
    loc_runner = suite_dir / "_m5_score_valm4.py"
    loc_runner.write_text(runner_py, encoding="utf-8")
    subprocess.run(["scp", "-q", str(loc_runner), f"{m5_host}:{arm_remote}/_m5_score_valm4.py"], check=True, timeout=20)
    locked_cmd = (
        "/Users/jasontitus/experiments/mlx-stq-trainer/tools/with_gpu_lock.sh m5-stagenext-val-m4-20 -- "
        f"/Users/jasontitus/experiments/inkling-adaptive-loop/.venv/bin/python {arm_remote}/_m5_score_valm4.py"
    )
    log(f"Scoring [{arm_tag}:val_m4_20] on 128 GB Apple M5 Max (40-core NAX GPU) under with_gpu_lock.sh...")
    subprocess.run(["ssh", "-o", "BatchMode=yes", m5_host, locked_cmd], check=True, timeout=3600)
    subprocess.run(["rsync", "-az", f"{m5_host}:{arm_remote}/", f"{suite_dir}/"], check=True, timeout=90)

    ks = tuple(k for k in (1, 2, 4, 8) if k <= k_max)
    curve = build_kbench_scaling_curve(
        suite_dir / "pass1/scores.jsonl",
        suite_dir / f"k{k_max}_extra/scores.jsonl",
        suite_dir / "repair_v2/scores.jsonl",
        margin=margin,
        total_n=len(task_ids),
        ks=ks,
        timing_hardware="128 GB Apple M5 Max (40-core NAX GPU, Xcode 27.3, locked Palindromic ABBA)",
        task_ids=task_ids,
    )
    (suite_dir / "val_m4_20_k1_to_k8_scaling_curve.json").write_text(json.dumps(curve, indent=2) + "\n", encoding="utf-8")
    return curve


def compute_suite_deltas(stock_curve: dict[str, Any], adapted_curve: dict[str, Any]) -> dict[str, Any]:
    deltas: dict[str, Any] = {}
    for k_key in sorted(set(stock_curve.keys()) & set(adapted_curve.keys()), key=lambda s: int(s.split("=")[1])):
        st = stock_curve[k_key]
        ad = adapted_curve[k_key]
        gm_key = "geomean_fleet_12task_wall_speedup_x" if "geomean_fleet_12task_wall_speedup_x" in st else "geomean_fleet_wall_speedup_x"
        deltas[k_key] = {
            "stock_verified_fast_pct": st["verified_fast_pct"],
            "stage_next_verified_fast_pct": ad["verified_fast_pct"],
            "delta_verified_fast_pp": round(ad["verified_fast_pct"] - st["verified_fast_pct"], 2),
            "stock_with_1t_repair_pct": st["verified_fast_with_1t_repair_pct"],
            "stage_next_with_1t_repair_pct": ad["verified_fast_with_1t_repair_pct"],
            "delta_with_1t_repair_pp": round(ad["verified_fast_with_1t_repair_pct"] - st["verified_fast_with_1t_repair_pct"], 2),
            "stock_compile_pct": st["compile_pct"],
            "stage_next_compile_pct": ad["compile_pct"],
            "delta_compile_pp": round(ad["compile_pct"] - st["compile_pct"], 2),
            "stock_median_winner_wall_speedup_x": st["median_winner_wall_speedup_x"],
            "stage_next_median_winner_wall_speedup_x": ad["median_winner_wall_speedup_x"],
            "stock_fleet_geomean_wall_speedup_x": st[gm_key],
            "stage_next_fleet_geomean_wall_speedup_x": ad[gm_key],
        }
    return deltas


def evaluate_single_model_arm(
    *,
    arm_tag: str,
    display_name: str,
    pack_dir: Path,
    arm_out_dir: Path,
    dev40_items: list[dict[str, Any]],
    valm4_items: list[dict[str, Any]],
    val36_kbench_local: Path,
    mini_host: str,
    m5_host: str,
    port: int,
    k_cpu: int,
    k_m4: int,
    k_dev40: int,
    max_workers: int,
) -> dict[str, Any]:
    write_holdout_sentinel(arm_out_dir, f"comparative_3suite_{arm_tag}")
    arm_sum_p = arm_out_dir / "arm_3suite_summary.json"
    if arm_sum_p.is_file():
        try:
            prev = json.loads(arm_sum_p.read_text(encoding="utf-8"))
            prev_s = prev.get("suites") or {}
            if (
                prev.get("pack_dir") == str(pack_dir)
                and f"k={k_cpu}" in ((prev_s.get("cpu_xray_holdout_12") or {}).get("scaling_curve") or {})
                and f"k={k_m4}" in ((prev_s.get("val_m4_20") or {}).get("scaling_curve") or {})
                and f"k={k_dev40}" in ((prev_s.get("kbench_dev40") or {}).get("scaling_curve") or {})
            ):
                log(f"[{arm_tag}] Complete 3-suite receipt already exists at {arm_sum_p}; reusing without Sushi reboot.")
                return prev
        except Exception:
            pass

    api_base = f"http://127.0.0.1:{port}/v1"
    cpu_dir = arm_out_dir / "cpu_xray_holdout_12"
    cpu_curve_p = cpu_dir / "cpu12_k1_to_k8_scaling_curve.json"

    def _kbench_gens_complete(s_dir: Path, n_items: int, k_val: int) -> bool:
        p1_p = s_dir / "pass1/generations.jsonl"
        ex_p = s_dir / f"k{k_val}_extra/generations.jsonl"
        if not p1_p.is_file():
            return False
        n1 = sum(1 for ln in p1_p.read_text(encoding="utf-8").splitlines() if ln.strip())
        if n1 < n_items:
            return False
        if k_val > 1:
            if not ex_p.is_file():
                return False
            ne = sum(1 for ln in ex_p.read_text(encoding="utf-8").splitlines() if ln.strip())
            if ne < n_items * (k_val - 1):
                return False
        return True

    need_sushi = not (
        cpu_curve_p.is_file()
        and _kbench_gens_complete(arm_out_dir / "val_m4_20", len(valm4_items), k_m4)
        and _kbench_gens_complete(arm_out_dir / "dev40", len(dev40_items), k_dev40)
    )

    if need_sushi:
        log(f"=== Booting isolated local Sushi (`ctx_size=24576`) for `{display_name}` (`{pack_dir}`) ===")
        srv, served_id = boot_local_sushi_and_wait(
            pack_dir,
            arm_out_dir / f"sushi_{arm_tag}.log",
            port=port,
            ctx_size=24576,
            max_concurrent=max_workers,
            timeout_s=240,
        )
        try:
            # 1. CPU-XRay 5-Language Holdout (12 tasks, k=1..8 + 1T repair, scored on idle M4 Pro Mini)
            if not cpu_curve_p.is_file():
                log(f"[{arm_tag}] Running 5-language `cpu_xray_holdout_12` (k=1..{k_cpu} + 1T repair) scored on M4 Pro Mini...")
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                        "--api-base",
                        api_base,
                        "--served-model",
                        served_id,
                        "--model",
                        display_name,
                        "--mini-host",
                        mini_host,
                        "--k-max",
                        str(k_cpu),
                        "--max-gen-workers",
                        str(max_workers),
                        "--out-dir",
                        str(cpu_dir),
                    ],
                    check=True,
                )

            # 2. Metal 4.0 / M5 Max NAX Holdout (`val_m4_20`, k=1..8 + 1T Xcode 27.3 repair)
            generate_kbench_suite_with_repair(
                items=valm4_items,
                suite_dir=arm_out_dir / "val_m4_20",
                suite_name="val_m4_20",
                arm_tag=arm_tag,
                api_base=api_base,
                served_model=served_id,
                m5_host=m5_host,
                metal_std="metal4.0",
                k_max=k_m4,
                max_workers=max_workers,
            )

            # 3. Metal 3.1 Shared Holdout (`kbench dev40`, k=1..12 + 1T compiler repair)
            generate_kbench_suite_with_repair(
                items=dev40_items,
                suite_dir=arm_out_dir / "dev40",
                suite_name="dev40",
                arm_tag=arm_tag,
                api_base=api_base,
                served_model=served_id,
                m5_host=m5_host,
                metal_std="metal3.1",
                k_max=k_dev40,
                max_workers=max_workers,
            )
        finally:
            log(f"Stopping local Sushi for `{display_name}` before uncontended GPU ABBA scoring...")
            srv.terminate()
            try:
                srv.wait(timeout=25)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait(timeout=5)
            time.sleep(4.0)
    else:
        log(f"[{arm_tag}] All 3 generation suites cached on disk; proceeding straight to uncontended GPU scoring!")

    cpu_summary = json.loads(cpu_curve_p.read_text(encoding="utf-8"))

    # 4. Score Metal 4.0 (`val_m4_20`) on idle 128 GB M5 Max & Metal 3.1 (`dev40`) on idle 64 GB M2 Max!
    valm4_curve = score_val_m4_20_uncontended_on_m5_max(
        arm_out_dir / "val_m4_20",
        arm_tag=arm_tag,
        task_ids=[str(it["task_id"]) for it in valm4_items],
        m5_host=m5_host,
        val36_kbench_local=val36_kbench_local,
        k_max=k_m4,
        margin=1.15,
    )
    dev40_curve = score_dev40_uncontended_on_m2_max(
        arm_out_dir / "dev40",
        arm_tag=arm_tag,
        task_ids=[str(it["task_id"]) for it in dev40_items],
        k_max=k_dev40,
        margin=1.1463,
    )

    arm_receipt = {
        "arm_tag": arm_tag,
        "model": display_name,
        "pack_dir": str(pack_dir),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "suites": {
            "cpu_xray_holdout_12": cpu_summary,
            "val_m4_20": {
                "model": display_name,
                "suite": "val_m4_20",
                "margin": 1.15,
                "timing_hardware": "128 GB Apple M5 Max (40-core NAX GPU, Xcode 27.3, locked Palindromic ABBA)",
                "scaling_curve": valm4_curve,
            },
            "kbench_dev40": {
                "model": display_name,
                "suite": "kbench_dev40",
                "margin": 1.1463,
                "timing_hardware": "64 GB Apple M2 Max (38-core GPU, zero Sushi co-residency, locked Palindromic ABBA)",
                "scaling_curve": dev40_curve,
            },
        },
    }
    (arm_out_dir / "arm_3suite_summary.json").write_text(json.dumps(arm_receipt, indent=2) + "\n", encoding="utf-8")
    return arm_receipt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage-next-pack", type=Path, required=True)
    ap.add_argument(
        "--stock-pack",
        type=Path,
        default=Path("~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi"),
    )
    ap.add_argument(
        "--stage-next-name",
        default="Mistral 5 Nano (95B-A7B, Stage-Next WiSE-FT 0.70)",
    )
    ap.add_argument(
        "--stock-name",
        default="Mistral 5 Nano (95B-A7B, Stock NemoChonk-Nano-95B-A7B-Preview-Sushi)",
    )
    ap.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mini-host", default="192.168.70.210")
    ap.add_argument("--m5-host", default="192.168.71.52")
    ap.add_argument("--port", type=int, default=18422)
    ap.add_argument("--k-cpu", type=int, default=8)
    ap.add_argument("--k-m4", type=int, default=8)
    ap.add_argument("--k-dev40", type=int, default=12)
    ap.add_argument("--max-workers", type=int, default=6)
    ap.add_argument("--skip-stock", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    scratch = args.scratch_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    write_holdout_sentinel(out_dir, "stage_next_vs_stock_3suite_comparative")

    dev40_p = scratch / "runpod_panels/dev40_panel.jsonl"
    valm4_p = scratch / "stage2_metal/val_m4_20.jsonl"
    val36_kb = scratch / "val36_kbench"
    stock_pack = args.stock_pack.expanduser().resolve()
    stage_next_pack = args.stage_next_pack.expanduser().resolve()

    for lbl, p in (("dev40_panel", dev40_p), ("val_m4_20", valm4_p), ("val36_kbench", val36_kb), ("stock_pack", stock_pack)):
        if not p.exists():
            raise FileNotFoundError(f"Missing required comparative eval asset `{lbl}`: {p}")

    dev40_items = [json.loads(ln) for ln in dev40_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    valm4_items = [json.loads(ln) for ln in valm4_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(dev40_items) != 40 or len(valm4_items) != 20:
        raise RuntimeError(f"Panel count mismatch: dev40={len(dev40_items)} (expected 40), val_m4_20={len(valm4_items)} (expected 20)")

    if args.dry_run:
        # Verify M5 Max Xcode 27.3 static compile check on both -std=metal3.1 and -std=metal4.0 (`0` GPU load!)
        m3_ok_shader = (
            "```metal\n#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void t_ok(device const float* a [[buffer(0)]], device float* b [[buffer(1)]], uint gid [[thread_position_in_grid]]) { b[gid] = a[gid] * 2.0f; }\n```\n\n"
            '```json\n{"threads": [64, 1, 1], "grid": ["1", "1", "1"]}\n```'
        )
        m4_ok_shader = (
            "```metal\n#include <metal_stdlib>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace metal;\nusing namespace mpp::tensor_ops;\n"
            "kernel void t_m4(device half* a [[buffer(0)]], device half* c [[buffer(1)]]) {\n"
            "    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false);\n"
            "    matmul2d<desc, execution_simdgroups<4>> op;\n"
            "    (void)op; c[0] = a[0];\n}\n```\n\n"
            '```json\n{"threads": [128, 1, 1], "grid": ["1", "1", "1"]}\n```'
        )
        v3 = batch_static_compile_on_m5_cpu(args.m5_host, [{"task_id": "sm_m3", "visible_answer": m3_ok_shader}], metal_std="metal3.1")
        v4 = batch_static_compile_on_m5_cpu(args.m5_host, [{"task_id": "sm_m4", "visible_answer": m4_ok_shader}], metal_std="metal4.0")
        assert v3["sm_m3"]["status"] == "compile_ok", f"Metal 3.1 dry-run check failed: {v3}"
        assert v4["sm_m4"]["status"] == "compile_ok", f"Metal 4.0 dry-run check failed: {v4}"
        with tempfile.TemporaryDirectory(prefix="cpu12_comp_smoke_") as ctd:
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                    "--model",
                    "Smoke-SelfCheck",
                    "--mini-host",
                    args.mini_host,
                    "--out-dir",
                    ctd,
                    "--dry-run",
                ],
                check=True,
                timeout=240,
            )
        kb_py = _resolve_local_kbench_python()
        assert Path("/Users/jasontitus/experiments/inkling-adaptive-loop/eval_kbench.py").is_file()
        assert (Path.home() / "kforge-scorer/releases/d2a5b05160ba421a/kbench").is_dir()
        print(
            json.dumps(
                {
                    "dry_run_ok": True,
                    "dev40_tasks": len(dev40_items),
                    "val_m4_20_tasks": len(valm4_items),
                    "local_kbench_python": str(kb_py),
                    "stock_pack_exists": stock_pack.is_dir(),
                    "m5_static_compile_smoke": {"metal3.1": v3["sm_m3"], "metal4.0": v4["sm_m4"]},
                },
                indent=2,
            )
        )
        return 0

    if not stage_next_pack.is_dir():
        raise FileNotFoundError(f"Missing trained Stage-Next folded Sushi pack: {stage_next_pack}")

    report_p = out_dir / "stage_next_vs_stock_comparative_report.json"
    existing_arms: dict[str, Any] = {}
    if report_p.is_file():
        try:
            existing_arms = dict(json.loads(report_p.read_text(encoding="utf-8")).get("arms") or {})
        except Exception:
            existing_arms = {}
    for sub_tag in ("stage_next", "stock_baseline"):
        sub_sum = out_dir / sub_tag / "arm_3suite_summary.json"
        if sub_tag not in existing_arms and sub_sum.is_file():
            try:
                existing_arms[sub_tag] = json.loads(sub_sum.read_text(encoding="utf-8"))
            except Exception:
                pass

    report: dict[str, Any] = {
        "schema": "xray.stage_next_vs_stock_comparative.v1",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "arms": existing_arms,
        "head_to_head_deltas": {},
    }

    arms_to_run = [("stage_next", args.stage_next_name, stage_next_pack)]
    if not args.skip_stock:
        arms_to_run.append(("stock_baseline", args.stock_name, stock_pack))

    for arm_tag, disp_name, pack_p in arms_to_run:
        arm_res = evaluate_single_model_arm(
            arm_tag=arm_tag,
            display_name=disp_name,
            pack_dir=pack_p,
            arm_out_dir=out_dir / arm_tag,
            dev40_items=dev40_items,
            valm4_items=valm4_items,
            val36_kbench_local=val36_kb,
            mini_host=args.mini_host,
            m5_host=args.m5_host,
            port=args.port,
            k_cpu=args.k_cpu,
            k_m4=args.k_m4,
            k_dev40=args.k_dev40,
            max_workers=args.max_workers,
        )
        report["arms"][arm_tag] = arm_res
        report["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if "stock_baseline" in report["arms"] and "stage_next" in report["arms"]:
            st_s = report["arms"]["stock_baseline"]["suites"]
            ad_s = report["arms"]["stage_next"]["suites"]
            report["head_to_head_deltas"] = {
                "cpu_xray_holdout_12": compute_suite_deltas(
                    st_s["cpu_xray_holdout_12"]["scaling_curve"],
                    ad_s["cpu_xray_holdout_12"]["scaling_curve"],
                ),
                "val_m4_20": compute_suite_deltas(
                    st_s["val_m4_20"]["scaling_curve"],
                    ad_s["val_m4_20"]["scaling_curve"],
                ),
                "kbench_dev40": compute_suite_deltas(
                    st_s["kbench_dev40"]["scaling_curve"],
                    ad_s["kbench_dev40"]["scaling_curve"],
                ),
            }
        report_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    log(f"ALL 3 SUITES COMPLETE FOR BOTH ARMS -> {report_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
