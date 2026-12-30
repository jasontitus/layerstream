#!/usr/bin/env python3
"""Forensic data-audit & canonical execution-trace vault builder (`canonical_verified_traces_v2/`).

Model-agnostic verification and non-destructive repair for `DeepSeek-V4.1-Flash-1214`,
`Qwen4-35B-A3B`, and `Mistral 5 Nano (95B-A7B)` future training runs.

Usage:
  # Audit one or more JSONL files (optional live remote Xcode 27.3 Metal compile check)
  python3 scripts/audit_and_purify_traces.py --audit file1.jsonl file2.jsonl --metal-host 192.168.71.52

  # Build canonical_verified_traces_v2/ non-destructively + run live compiler verification
  python3 scripts/audit_and_purify_traces.py --build-canonical-vault --metal-host 192.168.71.52
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(
    os.environ.get(
        "LAYERSTREAM_SCRATCH_DIR",
        "/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch",
    )
)
CANONICAL_DIR = SCRATCH / "canonical_verified_traces_v2"

SEALED_FILES = [
    SCRATCH / "stage2_metal/val_m4_20.jsonl",
    SCRATCH / "stage2_metal/val_m3_36.jsonl",
    SCRATCH / "runpod_panels/dev40_panel.jsonl",
    SCRATCH / "stage2_metal/val_holdout_cpu_xray_12.jsonl",
    REPO_ROOT / "benchmarks/holdout_ane_hybrid_8/holdout_ane_hybrid_8.jsonl",
    REPO_ROOT / "benchmarks/holdout_universal_hybrid_8/holdout_universal_hybrid_8.jsonl",
    REPO_ROOT / "benchmarks/holdout_cpu_xray_embedded_12/holdout_cpu_xray_embedded_12.jsonl",
    REPO_ROOT / "benchmarks/holdout_anemll_nax_apple7_12/holdout_anemll_nax_apple7_12.jsonl",
]

PROMPT_LOOKUP_FILES = [
    SCRATCH / "stage2_metal/train_m4_69.jsonl",
    SCRATCH / "stage2_metal/train_m3_398.jsonl",
]

IR_SOURCES = [
    ("hf_xray_ir_v1_vault", SCRATCH / "hf_xray_traces_dataset/data/xray_ir_v1_vault.jsonl"),
    ("m2_metal4_41_ir", SCRATCH / "m2_mistral5_xray_metal4_41_factory/metal4_41_verified_ir.jsonl"),
    ("m5_t1_metal4_41_ir", SCRATCH / "m5_local_xray_t1_metal4_41_factory/metal4_41_verified_ir.jsonl"),
    ("m5_metal4_41_ir", SCRATCH / "m5_metal4_41_trace_factory/metal4_41_verified_ir.jsonl"),
]

DPO_M4_41_SRC = SCRATCH / "m2_mistral5_xray_metal4_41_factory/metal4_41_dpo_pairs.jsonl"

CPU_SFT_SOURCES = [
    ("stage_next_cpu", SCRATCH / "stage_next_prep/prepared_datasets/ds1214_stage_next_train.jsonl", {"cpu-xray"}),
    ("m5_round4_emb", SCRATCH / "zero_regression_v1/mistral5_round4_explicit_rc_train.jsonl", {"cpu_xray_embedded_additive"}),
    ("q4_round3_emb", SCRATCH / "zero_regression_v1/qwen4_round3_explicit_rc_train.jsonl", {"cpu_xray_embedded_additive"}),
]

FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
FENCE_SUB_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
CPP_ONLY_MARKERS = ("#include <cstdint>", "#include <cstddef>", "#include <algorithm>", "#include <vector>", "#include <array>", "static_cast<", "reinterpret_cast<", "constexpr ", "std::", "namespace ")
STDINT_TYPES = ("uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "uintptr_t", "intptr_t")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_8suite_firewall(*, require_all_sealed: bool = True) -> tuple[set[str], set[str]]:
    ids: set[str] = set()
    pfxs: set[str] = set()
    for fp in SEALED_FILES:
        if not fp.is_file():
            is_in_repo = REPO_ROOT in fp.resolve().parents
            if require_all_sealed or is_in_repo:
                raise FileNotFoundError(f"Missing sealed holdout file: {fp}")
            continue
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
    return ids, pfxs


def load_prompt_lookup() -> dict[str, list[dict[str, str]]]:
    lookup: dict[str, list[dict[str, str]]] = {}
    for fp in PROMPT_LOOKUP_FILES:
        if not fp.is_file():
            continue
        for r in _read_jsonl(fp):
            tid = str(r.get("task_id") or "")
            pms = r.get("prompt_messages") or []
            if tid and len(pms) >= 2 and all(isinstance(m, dict) and "role" in m for m in pms):
                lookup.setdefault(
                    tid,
                    [{"role": str(m["role"]), "content": str(m.get("content") or "")} for m in pms],
                )
    return lookup


def _unwrap_stringified_prefix(text: str) -> tuple[list[dict[str, str]] | None, str]:
    """Parse a leading Python-repr list `[{'role': ...}]` and return (messages, trailing_prose)."""
    s = text.lstrip()
    if not s.startswith("[{'role':") and not s.startswith('[{"role":'):
        return None, ""
    depth = 0
    in_str: str | None = None
    esc = False
    end_idx = -1
    for i, ch in enumerate(s):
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
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end_idx = i + 1
                    break
    if end_idx <= 0:
        return None, ""
    prefix = s[:end_idx]
    suffix = s[end_idx:].strip()
    try:
        parsed = ast.literal_eval(prefix)
    except Exception:
        return None, ""
    if not isinstance(parsed, list) or not parsed:
        return None, ""
    out: list[dict[str, str]] = []
    for item in parsed:
        if not isinstance(item, dict) or "role" not in item or "content" not in item:
            return None, ""
        out.append({"role": str(item["role"]), "content": str(item["content"])})
    return out, suffix


def repair_prompt_to_messages(
    task_id: str,
    raw_prompt: str,
    lookup: dict[str, list[dict[str, str]]],
) -> tuple[list[dict[str, str]], str, str]:
    """Return (clean_prompt_messages, clean_user_prompt_spec, repair_method)."""
    is_corrupt = "[{'role':" in raw_prompt or '[{"role":' in raw_prompt
    if not is_corrupt:
        return [{"role": "user", "content": raw_prompt}], raw_prompt, "already_clean"

    parsed, suffix = _unwrap_stringified_prefix(raw_prompt)
    if parsed is not None:
        msgs = list(parsed)
        if suffix:
            # Append trailing instruction cleanly to last user message
            if msgs[-1]["role"] == "user":
                msgs[-1] = {"role": "user", "content": msgs[-1]["content"].rstrip() + "\n\n" + suffix}
            else:
                msgs.append({"role": "user", "content": suffix})
        user_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "user")
        if "[{'role':" not in user_txt and '[{"role":' not in user_txt:
            return msgs, user_txt, "ast_prefix_unwrap"

    if task_id in lookup:
        msgs = list(lookup[task_id])
        user_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "user")
        return msgs, user_txt, "task_id_lookup"

    raise ValueError(f"Unable to cleanly unwrap corrupt prompt for task_id={task_id!r}")


def remote_metal_syntax_check(
    metal_host: str,
    items: list[dict[str, str]],
) -> dict[str, tuple[bool, str, str]]:
    """Run live Xcode 27.3 `xcrun metal -fsyntax-only` on `metal_host` for all items.

    Each item: {"key": unique_id, "domain": str, "code": str}.
    Returns: key -> (ok, std_flag, err_msg).
    """
    if not items:
        return {}
    tag = f"_audit_mtl_{os_tag()}"
    local_tmp = Path(f"/tmp/{tag}.json")
    rem_tmp = f"/tmp/{tag}.json"
    local_tmp.write_text(json.dumps(items), encoding="utf-8")
    try:
        subprocess.run(["scp", "-q", str(local_tmp), f"{metal_host}:{rem_tmp}"], check=True, timeout=60)
        rem_py = f"""
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
python3 - <<'REM'
import json, pathlib, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor

ver = subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '--version'], capture_output=True, text=True)
print('METAL_VERSION:' + (ver.stdout or ver.stderr).strip().splitlines()[0])

items = json.loads(pathlib.Path({rem_tmp!r}).read_text())

def chk(it):
    dom, code = it['domain'], it['code']
    if 'metal4_1' in dom or 'nax' in dom:
        std = '-std=metal4.1'
    elif 'metal4' in dom or 'MetalPerformancePrimitives' in code or 'metal_tensor' in code:
        std = '-std=metal4.0'
    else:
        std = '-std=metal3.1'
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / 'k.metal'
        p.write_text(code, encoding='utf-8')
        try:
            cp = subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', std, '-fsyntax-only', str(p)], capture_output=True, text=True, timeout=20)
            return {{'key': it['key'], 'ok': cp.returncode == 0, 'std': std, 'err': (cp.stderr or '').strip()[:260].replace('\\n', ' ')}}
        except subprocess.TimeoutExpired:
            return {{'key': it['key'], 'ok': False, 'std': std, 'err': 'TIMEOUT_20S'}}

with ThreadPoolExecutor(max_workers=10) as ex:
    res = list(ex.map(chk, items))
print('RESULTS_JSON:' + json.dumps(res))
REM
rm -f {rem_tmp}
"""
        cp = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", metal_host, rem_py],
            capture_output=True, text=True, check=True, timeout=300,
        )
    finally:
        local_tmp.unlink(missing_ok=True)

    metal_ver = "unknown"
    out: dict[str, tuple[bool, str, str]] = {}
    for ln in cp.stdout.splitlines():
        if ln.startswith("METAL_VERSION:"):
            metal_ver = ln.split(":", 1)[1].strip()
        elif ln.startswith("RESULTS_JSON:"):
            for r in json.loads(ln.split(":", 1)[1]):
                out[r["key"]] = (bool(r["ok"]), str(r["std"]), str(r["err"]))
    print(f"[metal-audit] {metal_host} ({metal_ver}): {sum(1 for v in out.values() if v[0])}/{len(out)} COMPILED", flush=True)
    return out


def os_tag() -> str:
    return f"{int(time.time() * 1000)}_{hashlib.md5(str(time.monotonic_ns()).encode()).hexdigest()[:6]}"


def _check_single_c_or_cpp(item: tuple[str, str, str]) -> tuple[str, bool, str]:
    key, lang, code = item
    suffix = ".cpp" if lang == "cpp" else ".c"
    cmd_base = ["clang++", "-std=c++20", "-O2", "-fsyntax-only"] if lang == "cpp" else ["clang", "-O2", "-fsyntax-only"]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"k{suffix}"
        p.write_text(code, encoding="utf-8")
        try:
            cp = subprocess.run(cmd_base + ["-Wno-unused-function", str(p)], capture_output=True, text=True, timeout=15)
            return key, cp.returncode == 0, (cp.stderr or "").strip()[:220].replace("\n", " ")
        except subprocess.TimeoutExpired:
            return key, False, "TIMEOUT_15S"


def _check_single_objc(item: tuple[str, str]) -> tuple[str, bool, str]:
    key, code = item
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "k.m"
        p.write_text(code, encoding="utf-8")
        try:
            cp = subprocess.run(
                ["clang", "-fobjc-arc", "-fsyntax-only", "-Wno-deprecated-declarations", str(p)],
                capture_output=True, text=True, timeout=15,
            )
            return key, cp.returncode == 0, (cp.stderr or "").strip()[:220].replace("\n", " ")
        except subprocess.TimeoutExpired:
            return key, False, "TIMEOUT_15S"


def _normalize_cpu_fences_and_headers(asst: str, tid: str, dom: str) -> tuple[str, list[str]]:
    fixes: list[str] = []
    is_esp = "esp32" in (tid + dom).lower() or "rv32" in (tid + dom).lower()

    def _repl(m: re.Match[str]) -> str:
        lg = m.group(1)
        lg_l = lg.lower()
        body = m.group(2)
        new_lg = lg
        new_body = body
        if lg_l == "c" and any(tok in body for tok in CPP_ONLY_MARKERS):
            new_lg = "cpp"
            fixes.append("refence_c_to_cpp")
        elif lg_l == "c" and not is_esp:
            needs_stdint = any(t in body for t in STDINT_TYPES) and "<stdint.h>" not in body
            needs_stddef = ("size_t" in body or "ptrdiff_t" in body or "NULL" in body) and "<stddef.h>" not in body
            if needs_stdint or needs_stddef:
                hdrs = []
                if needs_stdint:
                    hdrs.append("#include <stdint.h>")
                if needs_stddef:
                    hdrs.append("#include <stddef.h>")
                new_body = "\n".join(hdrs) + "\n" + body
                fixes.append("prepend_stdint_stddef")
        return f"```{new_lg}\n{new_body}```"

    return FENCE_SUB_RE.sub(_repl, asst), fixes


def _extract_metal_code(text: str) -> str:
    for lg, body in FENCE_RE.findall(text):
        if lg.lower() in ("metal", "msl"):
            return body
    return ""


def audit_file(path: Path, sealed_ids: set[str], sealed_pfxs: set[str], metal_host: str | None) -> dict[str, Any]:
    rows = _read_jsonl(path)
    issues: Counter[str] = Counter()
    metal_items: list[dict[str, str]] = []
    objc_items: list[tuple[str, str]] = []
    c_cpp_items: list[tuple[str, str, str]] = []
    py_total = 0

    for idx, r in enumerate(rows):
        gid = str(r.get("task_id") or r.get("group_id") or r.get("id") or "")
        dom = str(r.get("pillar") or r.get("domain") or "")
        if gid and gid in sealed_ids:
            issues["sealed_id_leak"] += 1

        # Determine record schema
        if "champion_code" in r:
            ps = str(r.get("prompt_spec") or "")
            if "[{'role':" in ps or '[{"role":' in ps:
                issues["corrupt_stringified_prompt"] += 1
            code = str(r.get("champion_code") or "")
            if not code.strip():
                issues["empty_champion_code"] += 1
            if "metal" in dom.lower() and code.strip():
                metal_items.append({"key": f"{idx}:{gid}", "domain": dom, "code": code})
        elif "chosen" in r and "rejected" in r:
            pr = str(r.get("prompt") or "")
            if "[{'role':" in pr or '[{"role":' in pr:
                issues["corrupt_stringified_prompt"] += 1
            ch = str(r.get("chosen") or "")
            if ch.strip() == str(r.get("rejected") or "").strip():
                issues["dpo_chosen_eq_rejected"] += 1
            if "metal" in dom.lower():
                mc = _extract_metal_code(ch)
                if mc:
                    metal_items.append({"key": f"{idx}:{gid}", "domain": dom, "code": mc})
                else:
                    issues["metal_missing_code_block"] += 1
        elif "messages" in r:
            msgs = r.get("messages") or []
            if len(msgs) < 2:
                issues["short_msgs"] += 1
                continue
            for m in msgs:
                c = str(m.get("content") or "")
                if "[{'role':" in c or '[{"role":' in c:
                    issues["corrupt_stringified_prompt"] += 1
                if m.get("role") == "user" and c.strip()[:200] in sealed_pfxs:
                    issues["sealed_pfx_leak"] += 1
            asst = str(msgs[-1].get("content") or "")
            if asst.count("```") % 2 == 1:
                issues["unclosed_code_fence"] += 1
            if "</think><think>" in asst:
                issues["double_think"] += 1
            is_esp = "esp32" in (gid + dom).lower() or "rv32" in (gid + dom).lower()
            for bi, (lg, body) in enumerate(FENCE_RE.findall(asst)):
                lg_l = lg.lower()
                if lg_l in ("metal", "msl"):
                    metal_items.append({"key": f"{idx}:{bi}:{gid}", "domain": dom, "code": body})
                elif lg_l in ("objc", "objective-c", "m", "mm") and ("#import" in body or "@import" in body):
                    objc_items.append((f"{idx}:{bi}:{gid}", body))
                elif lg_l in ("c", "cpp", "c++") and not is_esp:
                    c_cpp_items.append((f"{idx}:{bi}:{gid}", "cpp" if lg_l in ("cpp", "c++") else "c", body))
                elif lg_l in ("python", "py"):
                    py_total += 1
                    try:
                        ast.parse(body)
                    except SyntaxError:
                        issues["python_syntax_error"] += 1
                    code_nc = "\n".join(ln.split("#")[0] for ln in body.splitlines())
                    if "coremltools" in body or "mb." in body:
                        if "mb.linear" in code_nc:
                            issues["mil_mb_linear"] += 1
                        if re.search(r"mb\.conv\([^)]*\bstride\s*=", code_nc):
                            issues["mil_conv_stride_bug"] += 1
                        if re.search(r"mb\.transpose\([^)]*\baxes\s*=", code_nc):
                            issues["mil_transpose_axes_bug"] += 1

    metal_res = remote_metal_syntax_check(metal_host, metal_items) if (metal_host and metal_items) else {}
    metal_fails = [(k, v[1], v[2]) for k, v in metal_res.items() if not v[0]]
    if metal_fails:
        issues["metal_compile_fail"] += len(metal_fails)

    objc_fails = []
    if objc_items:
        with ThreadPoolExecutor(max_workers=6) as ex:
            for k, ok, err in ex.map(_check_single_objc, objc_items):
                if not ok:
                    objc_fails.append((k, err))
        if objc_fails:
            issues["objc_compile_fail"] += len(objc_fails)

    ccpp_fails = []
    if c_cpp_items:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for k, ok, err in ex.map(_check_single_c_or_cpp, c_cpp_items):
                if not ok:
                    ccpp_fails.append((k, err))
        if ccpp_fails:
            issues["c_cpp_compile_fail"] += len(ccpp_fails)

    report = {
        "file": str(path),
        "rows": len(rows),
        "metal_checked": len(metal_res),
        "metal_failed": len(metal_fails),
        "objc_checked": len(objc_items),
        "objc_failed": len(objc_fails),
        "c_cpp_checked": len(c_cpp_items),
        "c_cpp_failed": len(ccpp_fails),
        "py_ast_checked": py_total,
        "issues": dict(issues),
        "sample_metal_fails": metal_fails[:5],
        "sample_ccpp_fails": ccpp_fails[:5],
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


def build_canonical_vault(metal_host: str) -> dict[str, Any]:
    CANONICAL_DIR.mkdir(parents=True, exist_ok=True)
    sealed_ids, sealed_pfxs = load_8suite_firewall()
    lookup = load_prompt_lookup()
    quarantined: list[dict[str, Any]] = []

    # 1. canonical_metal_ir_v2.jsonl
    ir_candidates: list[dict[str, Any]] = []
    ir_repair_stats: Counter[str] = Counter()
    for src_tag, fp in IR_SOURCES:
        if not fp.is_file():
            raise FileNotFoundError(f"Missing IR source: {fp}")
        for r in _read_jsonl(fp):
            tid = str(r.get("task_id") or "")
            dom = str(r.get("domain") or "")
            if tid in sealed_ids:
                quarantined.append({"source": src_tag, "task_id": tid, "domain": dom, "reason": "sealed_id_leak"})
                continue
            code = str(r.get("champion_code") or "")
            if not code.strip():
                quarantined.append({"source": src_tag, "task_id": tid, "domain": dom, "reason": "empty_champion_code"})
                continue
            raw_ps = str(r.get("prompt_spec") or "")
            pmsgs, clean_ps, method = repair_prompt_to_messages(tid, raw_ps, lookup)
            ir_repair_stats[method] += 1
            if any(m["role"] == "user" and m["content"].strip()[:200] in sealed_pfxs for m in pmsgs):
                quarantined.append({"source": src_tag, "task_id": tid, "domain": dom, "reason": "sealed_pfx_leak"})
                continue
            rec = dict(r)
            rec["prompt_spec"] = clean_ps
            rec["prompt_messages"] = pmsgs
            rec["canonical_source"] = src_tag
            rec["prompt_repair_method"] = method
            ir_candidates.append(rec)

    print(f"[vault] Checking {len(ir_candidates)} merged IR Metal kernels on {metal_host} (Xcode 27.3)...", flush=True)
    mtl_payload = [
        {"key": str(i), "domain": str(r.get("domain") or ""), "code": str(r.get("champion_code") or "")}
        for i, r in enumerate(ir_candidates)
    ]
    mtl_res = remote_metal_syntax_check(metal_host, mtl_payload)
    ir_compiled: list[dict[str, Any]] = []
    for i, r in enumerate(ir_candidates):
        ok, std, err = mtl_res[str(i)]
        if ok:
            r["xcode_verify_std"] = std
            r["xcode_verify_ok"] = True
            ir_compiled.append(r)
        else:
            quarantined.append({
                "source": r["canonical_source"],
                "task_id": r.get("task_id"),
                "domain": r.get("domain"),
                "reason": f"metal_compile_fail:{std}",
                "error": err,
            })

    # Dedup by (task_id, domain), keeping highest speedup_median_x
    best_ir: dict[tuple[str, str], dict[str, Any]] = {}
    for r in ir_compiled:
        key = (str(r.get("task_id") or ""), str(r.get("domain") or ""))
        sp = float(r.get("speedup_median_x") or 0.0)
        prev = best_ir.get(key)
        if prev is None or sp > float(prev.get("speedup_median_x") or 0.0):
            best_ir[key] = r
    canonical_ir = sorted(best_ir.values(), key=lambda x: (str(x.get("domain") or ""), str(x.get("task_id") or "")))
    ir_out = CANONICAL_DIR / "canonical_metal_ir_v2.jsonl"
    _write_jsonl(ir_out, canonical_ir)
    print(f"[vault] Wrote {len(canonical_ir)} verified unique Metal IR rows -> {ir_out.name} (repair={dict(ir_repair_stats)})", flush=True)

    # 2. canonical_metal4_dpo_pairs_v2.jsonl
    dpo_candidates: list[dict[str, Any]] = []
    dpo_repair_stats: Counter[str] = Counter()
    for r in _read_jsonl(DPO_M4_41_SRC):
        tid = str(r.get("task_id") or "")
        dom = str(r.get("domain") or "")
        if tid in sealed_ids:
            quarantined.append({"source": "m2_metal4_41_dpo", "task_id": tid, "domain": dom, "reason": "sealed_id_leak"})
            continue
        raw_p = str(r.get("prompt") or "")
        pmsgs, clean_p, method = repair_prompt_to_messages(tid, raw_p, lookup)
        dpo_repair_stats[method] += 1
        if any(m["role"] == "user" and m["content"].strip()[:200] in sealed_pfxs for m in pmsgs):
            quarantined.append({"source": "m2_metal4_41_dpo", "task_id": tid, "domain": dom, "reason": "sealed_pfx_leak"})
            continue
        ch = str(r.get("chosen") or "")
        mc = _extract_metal_code(ch)
        if not mc:
            quarantined.append({"source": "m2_metal4_41_dpo", "task_id": tid, "domain": dom, "reason": "dpo_chosen_missing_metal_fence"})
            continue
        rec = dict(r)
        rec["prompt"] = clean_p
        rec["prompt_messages"] = pmsgs
        rec["prompt_repair_method"] = method
        rec["_metal_code"] = mc
        dpo_candidates.append(rec)

    dpo_res = remote_metal_syntax_check(
        metal_host,
        [{"key": str(i), "domain": str(r.get("domain") or ""), "code": r["_metal_code"]} for i, r in enumerate(dpo_candidates)],
    )
    canonical_dpo: list[dict[str, Any]] = []
    for i, r in enumerate(dpo_candidates):
        r.pop("_metal_code", None)
        ok, std, err = dpo_res[str(i)]
        if ok:
            r["xcode_verify_std"] = std
            r["xcode_verify_ok"] = True
            canonical_dpo.append(r)
        else:
            quarantined.append({
                "source": "m2_metal4_41_dpo",
                "task_id": r.get("task_id"),
                "domain": r.get("domain"),
                "reason": f"dpo_chosen_compile_fail:{std}",
                "error": err,
            })
    dpo_out = CANONICAL_DIR / "canonical_metal4_dpo_pairs_v2.jsonl"
    _write_jsonl(dpo_out, canonical_dpo)
    print(f"[vault] Wrote {len(canonical_dpo)} verified Metal 4 DPO pairs -> {dpo_out.name} (repair={dict(dpo_repair_stats)})", flush=True)

    # 3. canonical_cpu_and_embedded_sft_v2.jsonl
    cpu_candidates: list[dict[str, Any]] = []
    seen_cpu_hashes: set[str] = set()
    cpu_fix_stats: Counter[str] = Counter()
    for src_tag, fp, allowed in CPU_SFT_SOURCES:
        if not fp.is_file():
            raise FileNotFoundError(f"Missing CPU source: {fp}")
        for r in _read_jsonl(fp):
            dom = str(r.get("pillar") or r.get("domain") or "")
            if dom not in allowed:
                continue
            tid = str(r.get("task_id") or r.get("group_id") or r.get("id") or "")
            if tid in sealed_ids:
                quarantined.append({"source": src_tag, "task_id": tid, "domain": dom, "reason": "sealed_id_leak"})
                continue
            msgs = r.get("messages") or []
            if len(msgs) < 2:
                continue
            if any(isinstance(m, dict) and m.get("role") == "user" and str(m.get("content") or "").strip()[:200] in sealed_pfxs for m in msgs):
                quarantined.append({"source": src_tag, "task_id": tid, "domain": dom, "reason": "sealed_pfx_leak"})
                continue
            h = hashlib.sha256()
            for m in msgs[:-1]:
                h.update(f"\n<{m.get('role')}>:{str(m.get('content') or '').strip()}\n".encode("utf-8"))
            th = h.hexdigest()
            if th in seen_cpu_hashes:
                continue
            seen_cpu_hashes.add(th)
            new_msgs = [dict(m) for m in msgs]
            new_asst, fixes = _normalize_cpu_fences_and_headers(str(new_msgs[-1].get("content") or ""), tid, dom)
            new_msgs[-1]["content"] = new_asst
            for fx in fixes:
                cpu_fix_stats[fx] += 1
            rec = dict(r)
            rec["messages"] = new_msgs
            rec["canonical_source"] = src_tag
            if fixes:
                rec["canonical_fixes"] = fixes
            cpu_candidates.append(rec)

    # Verify standalone C / C++ compile on non-ESP32 blocks
    ccpp_check: list[tuple[str, str, str]] = []
    for i, r in enumerate(cpu_candidates):
        tid = str(r.get("task_id") or r.get("group_id") or "")
        dom = str(r.get("pillar") or r.get("domain") or "")
        if "esp32" in (tid + dom).lower() or "rv32" in (tid + dom).lower():
            continue
        asst = str(r["messages"][-1].get("content") or "")
        for bi, (lg, body) in enumerate(FENCE_RE.findall(asst)):
            if lg.lower() in ("c", "cpp", "c++"):
                ccpp_check.append((f"{i}:{bi}", "cpp" if lg.lower() in ("cpp", "c++") else "c", body))

    failed_idx: dict[int, list[str]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, ok, err in ex.map(_check_single_c_or_cpp, ccpp_check):
            if not ok:
                ri = int(k.split(":", 1)[0])
                failed_idx.setdefault(ri, []).append(err)

    canonical_cpu: list[dict[str, Any]] = []
    for i, r in enumerate(cpu_candidates):
        if i in failed_idx:
            quarantined.append({
                "source": r["canonical_source"],
                "task_id": r.get("task_id") or r.get("group_id"),
                "domain": r.get("pillar") or r.get("domain"),
                "reason": "c_cpp_compile_fail",
                "error": failed_idx[i][0],
            })
        else:
            canonical_cpu.append(r)

    cpu_out = CANONICAL_DIR / "canonical_cpu_and_embedded_sft_v2.jsonl"
    _write_jsonl(cpu_out, canonical_cpu)
    print(f"[vault] Wrote {len(canonical_cpu)} verified CPU/Embedded SFT rows -> {cpu_out.name} (fixes={dict(cpu_fix_stats)})", flush=True)

    # 4. Quarantined + Manifest
    q_out = CANONICAL_DIR / "quarantined_broken_traces.jsonl"
    _write_jsonl(q_out, quarantined)

    # Final hard invariants on string prompt/message content (prompt_messages itself is a valid JSON list!)
    for p, rows_list in ((ir_out, canonical_ir), (dpo_out, canonical_dpo), (cpu_out, canonical_cpu)):
        for r in rows_list:
            for field in ("prompt_spec", "prompt"):
                val = str(r.get(field) or "")
                assert "[{'role':" not in val and '[{"role":' not in val, f"Corrupt stringified {field} leaked into {p.name}!"
            for list_field in ("messages", "prompt_messages"):
                for m in r.get(list_field) or []:
                    if isinstance(m, dict):
                        val = str(m.get("content") or "")
                        assert "[{'role':" not in val and '[{"role":' not in val, f"Corrupt stringified {list_field} content leaked into {p.name}!"

    manifest = {
        "schema_version": "canonical_verified_traces_v2",
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "metal_verify_host": metal_host,
        "sealed_firewall": {"files": len(SEALED_FILES), "ids": len(sealed_ids), "prefixes": len(sealed_pfxs)},
        "files": {
            "canonical_metal_ir_v2.jsonl": {
                "rows": len(canonical_ir),
                "sha256": _sha256_file(ir_out),
                "domains": dict(Counter(str(r.get("domain") or "") for r in canonical_ir)),
                "prompt_repairs": dict(ir_repair_stats),
            },
            "canonical_metal4_dpo_pairs_v2.jsonl": {
                "rows": len(canonical_dpo),
                "sha256": _sha256_file(dpo_out),
                "domains": dict(Counter(str(r.get("domain") or "") for r in canonical_dpo)),
                "prompt_repairs": dict(dpo_repair_stats),
            },
            "canonical_cpu_and_embedded_sft_v2.jsonl": {
                "rows": len(canonical_cpu),
                "sha256": _sha256_file(cpu_out),
                "domains": dict(Counter(str(r.get("pillar") or r.get("domain") or "") for r in canonical_cpu)),
                "normalizations": dict(cpu_fix_stats),
            },
            "quarantined_broken_traces.jsonl": {
                "rows": len(quarantined),
                "sha256": _sha256_file(q_out),
                "by_reason": dict(Counter(str(q.get("reason") or "") for q in quarantined)),
            },
        },
    }
    m_out = CANONICAL_DIR / "MANIFEST_v2.json"
    m_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[vault] Wrote manifest -> {m_out}", flush=True)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", nargs="*", type=Path, default=[])
    ap.add_argument("--build-canonical-vault", action="store_true")
    ap.add_argument("--metal-host", default="192.168.71.52")
    ap.add_argument(
        "--allow-missing-scratch-holdouts",
        action="store_true",
        help="Allow external scratch holdout files to be absent during --audit while enforcing all in-repo holdouts",
    )
    args = ap.parse_args()

    sealed_ids, sealed_pfxs = load_8suite_firewall(
        require_all_sealed=args.build_canonical_vault or not args.allow_missing_scratch_holdouts
    )
    if args.build_canonical_vault:
        build_canonical_vault(args.metal_host)

    any_fail = False
    for fp in args.audit:
        rep = audit_file(fp, sealed_ids, sealed_pfxs, args.metal_host)
        if rep["issues"]:
            any_fail = True
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
