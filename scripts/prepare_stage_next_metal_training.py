#!/usr/bin/env python3
"""Prepare & fail-closed-validate Stage-Next Metal 3.1 + Metal 4.0 (MPP) + Metal 4.1 (M5 NAX) + CPU-XRay
training datasets for BOTH:
  1. `Mistral 5 Nano (95B-A7B)` (`Tekken v15` Fixed-Share Span Loss JSONL splits for `LayerStream` `K=57`)
  2. `DeepSeek-V4.1-Flash-1214` (`TurnEncoder` B20 Stage-Next messages JSONL, warm-starting from untainted Stage-1 `step-000048`)

Hardened against all 14 adversarial review findings:
  - Losslessly unwraps stringified Python list-repr `"[{'role': 'system', 'content': ...}]"` user prompts,
    asserting ZERO `[{` list-repr, escaped `\\nOperation:`, or `"Target Hardware & Language Standard:"` leaks.
  - Aligns `system` and `user` prompt templates 1:1 with real `kbench` (`dev40` & `val_m4_20`) prompts.
  - Enforces a strict 3-way Prompt-to-ISA compiler contract (`metal3_msl` vs `metal4_mpp_msl` vs `metal4_1_nax_msl`),
    including all `macOS 27.3`-only low-bit NAX format symbols (`metal_fp4_e2m1_format`, `metal_fp8_*`, `int4b_format`, etc.)
    and explicit `// @metal_std: metal4.1` tagging on `metal4_1_nax_msl`.
  - Strips any `<think>...</think>` or unclosed `<think>` preamble from unsupervised Turn-1 broken drafts so
    `TekkenV15Tokenizer` and `TurnEncoder` never crash or leak Turn-1 thoughts.
  - Scans ALL non-JSON code fences (`c`, `rust`, `zig`, `go`, `python`, `asm`, `metal`, bare fences) and strips
    `cpux_`/`mx_` prefixes during 4-layer sealed holdout decontamination and `group_id` clustering.
  - Preserves `tools` schemas on multi-turn agent rows, forces `reasoning_effort="high"` on 100% of `mistral_val`
    (matching `Sushi 1.11.2`'s default omitted-effort header), and stratifies `val_gids` by rarest domain.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from layerstream.mistral5_tekken import TekkenV15Tokenizer  # noqa: E402
from layerstream.xray_ir import (  # noqa: E402
    SEALED_EVAL_IDS,
    build_protected_8gram_index,
    code_8gram_containment,
    extract_primary_symbols,
)

METAL_DOMAINS: frozenset[str] = frozenset({"metal3_msl", "metal4_mpp_msl", "metal4_1_nax_msl"})

KBENCH_SYSTEM_PROMPT = (
    "You are an expert GPU engineer who optimizes Metal compute kernels for LLM inference engines "
    "on Apple silicon (M-series GPUs: 32-wide SIMD groups, threadgroup memory, simdgroup reductions "
    "and matrix ops, unified memory). You write complete, correct, fast kernels."
)

KBENCH_METAL40_NOTE = (
    "Notes: Target: Apple M5 Max. Metal 4 is available: you may use <metal_tensor> and "
    "MetalPerformancePrimitives (mpp::tensor_ops::matmul2d) tensor ops, which run on the GPU neural "
    "accelerators, or simdgroup_matrix. The host binds plain MTLBuffers, so build tensors from the "
    "device pointers inside the kernel, e.g. tensor<device half, dextents<int32_t, 2>, tensor_inline>"
    "(ptr, dextents<int32_t, 2>(cols, rows), array<int32_t, 2>{1, row_stride}) (extent 0 is the "
    "contiguous dimension)."
)

KBENCH_METAL41_NOTE = (
    "Notes: Target: Apple M5 Max (macOS 27.3+, -std=metal4.1). Metal 4.1 is available: you may use "
    "<metal_tensor> and MetalPerformancePrimitives (mpp::tensor_ops::matmul2d), including Metal 4.1 "
    "NAX capabilities (matmul2d_cooperative_tensor_layout::linear whole-row register ownership or "
    "native int8_t x int8_t -> int32_t cooperative matmul2d). Include `// @metal_std: metal4.1` in "
    "your ```metal``` block and build tensor_inline views from the host's plain MTLBuffer pointers."
)

M2_BANNED_EVAL_BENCHMARKS: frozenset[str] = frozenset({
    "count_ascii_classes",
    "escape_frame",
    "rms_row",
    "transpose_scale",
    "sub1_norm_router_decode_s1",
    "cooler_moe_fold_stage",
    "accumulate_bands",
    "logproc",
})

METAL40_CODE_MARKERS: tuple[str, ...] = (
    "MetalPerformancePrimitives",
    "mpp::tensor_ops",
    "<metal_tensor>",
    "matmul2d_descriptor",
    "tensor_inline",
)

# Full union of macOS 27.3-only (`DEPLOYMENT_TARGET_27`) Metal 4.1 symbols matching `xray_ir._METAL41_FEATURE_MARKERS`
METAL41_ONLY_CODE_MARKERS: tuple[str, ...] = (
    "matmul2d_cooperative_tensor_layout::linear",
    "layout::linear",
    "reduce_rows(",
    "reduce_columns(",
    "get_row_reduction_destination_cooperative_tensor",
    "get_column_reduction_destination_cooperative_tensor",
    "metal_fp4_e2m1_format",
    "metal_fp8_e4m3_format",
    "metal_fp8_e5m2_format",
    "int4b_format",
    "uint4b_format",
    "int2b_format",
    "uint2b_format",
    "@metal_std: metal4.1",
)

SYNTHETIC_FOOTER_RE = re.compile(
    r"\s*Target Hardware & Language Standard:.*?\Z",
    re.DOTALL,
)
CPUX_PREFIX_STRIP_RE = re.compile(r"^(?:m4_)?(?:cpux|mx|metal)_(?:[a-z0-9]+_)?(?:r\d+_)?", re.IGNORECASE)
METAL_FENCE_RE = re.compile(r"```(?:metal|msl|cpp|c\+\+)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANY_CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)


def canonical_task_stem(task_id: str) -> str:
    """Normalize `task_id` across `@commit`, `__metal4_1`, and `cpux_rs_r5_` prefixes for group/holdout matching."""
    base = (task_id or "").split("@")[0].split("__")[0].strip()
    stripped = CPUX_PREFIX_STRIP_RE.sub("", base)
    stripped = re.sub(r"^nsdata_", "", stripped, flags=re.IGNORECASE)
    return (stripped or base).lower()


def strip_unsupervised_draft_thinking(content: str) -> str:
    """Remove any `<think>...</think>` or unclosed `<think>...` preamble before code fences on Turn-1 drafts."""
    txt = (content or "").strip()
    for open_t, close_t in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
        while open_t in txt:
            i0 = txt.find(open_t)
            i1 = txt.find(close_t, i0 + len(open_t))
            if i1 >= 0:
                txt = (txt[:i0] + txt[i1 + len(close_t) :]).strip()
            else:
                fence_idx = txt.find("```", i0)
                txt = (txt[:i0] + (txt[fence_idx:] if fence_idx >= 0 else "")).strip()
                break
    return txt.replace("</think>", "").replace("[/THINK]", "").strip()


def ensure_metal41_pragma_in_answer(answer_text: str) -> str:
    """Ensure `metal4_1_nax_msl` assistant answers include `// @metal_std: metal4.1` inside their metal block."""
    mm = METAL_FENCE_RE.findall(answer_text or "")
    if mm and "@metal_std: metal4.1" in mm[-1]:
        return answer_text
    return re.sub(
        r"```(metal|msl|cpp|c\+\+)\s*\n",
        r"```\1\n// @metal_std: metal4.1\n",
        answer_text,
        count=1,
        flags=re.IGNORECASE,
    )


def unwrap_stringified_prompt_list(text: str) -> tuple[str | None, str]:
    """Unwrap `"[{'role': 'system', 'content': ...}, {'role': 'user', 'content': ...}]"` + optional suffix."""
    raw = (text or "").strip()
    if not raw.startswith("[{"):
        return None, raw

    close_candidates = [m.end() for m in re.finditer(r"\}\]", raw)]
    parsed_list: list[dict[str, Any]] | None = None
    suffix = ""
    for end_pos in close_candidates:
        prefix_str = raw[:end_pos]
        rem = raw[end_pos:]
        if rem and not rem.startswith(("\n", " ", "\t")):
            continue
        try:
            cand = ast.literal_eval(prefix_str)
            if isinstance(cand, list) and cand and all(isinstance(x, dict) for x in cand):
                parsed_list = cand
                suffix = rem
                break
        except (SyntaxError, ValueError):
            continue

    if parsed_list is None:
        raise ValueError(f"Failed to unwrap stringified Python list prompt: {raw[:180]!r}")

    sys_txt: str | None = None
    usr_parts: list[str] = []
    for item in parsed_list:
        role = str(item.get("role") or "")
        content = str(item.get("content") or "").strip()
        if role == "system" and content:
            sys_txt = content
        elif role == "user" and content:
            usr_parts.append(content)

    if not usr_parts:
        raise ValueError(f"Unwrapped prompt list had no user message: {raw[:180]!r}")

    clean_user = "\n\n".join(usr_parts)
    if suffix.strip():
        clean_user = f"{clean_user}\n\n{suffix.strip()}"
    return sys_txt, clean_user


def normalize_kbench_prompt_for_domain(user_text: str, domain: str) -> tuple[str, str]:
    """Enforce exact 3-way Prompt-to-ISA contract (`metal3_msl` vs `metal4_mpp_msl` vs `metal4_1_nax_msl`)."""
    if domain not in METAL_DOMAINS:
        raise ValueError(f"Unknown Metal domain: {domain!r}")
    _, clean_u = unwrap_stringified_prompt_list(user_text)
    clean_u = SYNTHETIC_FOOTER_RE.sub("", clean_u).strip()

    anchor = "\n\nCurrent kernel (correct but slow):"
    if domain == "metal3_msl":
        clean_u = re.sub(
            r"\nNotes:\s*Target:\s*Apple M5 Max[^\n]*Metal 4[^\n]*",
            "",
            clean_u,
        )
        return KBENCH_SYSTEM_PROMPT, clean_u

    if domain == "metal4_mpp_msl":
        if "Metal 4 is available" not in clean_u:
            if anchor in clean_u:
                head, tail = clean_u.split(anchor, 1)
                clean_u = f"{head}\n{KBENCH_METAL40_NOTE}{anchor}{tail}"
            else:
                clean_u = f"{clean_u}\n\n{KBENCH_METAL40_NOTE}"
        return KBENCH_SYSTEM_PROMPT, clean_u

    # domain == "metal4_1_nax_msl"
    clean_u = re.sub(
        r"\nNotes:\s*Target:\s*Apple M5 Max[^\n]*Metal 4 is available:[^\n]*",
        "",
        clean_u,
    )
    if "Metal 4.1 is available" not in clean_u:
        if anchor in clean_u:
            head, tail = clean_u.split(anchor, 1)
            clean_u = f"{head}\n{KBENCH_METAL41_NOTE}{anchor}{tail}"
        else:
            clean_u = f"{clean_u}\n\n{KBENCH_METAL41_NOTE}"
    return KBENCH_SYSTEM_PROMPT, clean_u


def verify_metal_isa_consistency(domain: str, user_prompt: str, assistant_answer: str) -> str | None:
    """Return `None` if `(domain, prompt, code)` satisfies the 3-way ISA contract, else a rejection reason."""
    mm = METAL_FENCE_RE.findall(assistant_answer or "")
    jm = JSON_FENCE_RE.findall(assistant_answer or "")
    if not mm:
        return "missing_metal_fence"
    if not jm:
        return "missing_json_dispatch_fence"
    code = mm[-1].strip()
    if len(code) < 160 or "kernel void" not in code:
        return "stub_or_missing_kernel_void"
    if any(tok in code for tok in ("TODO", "FIXME", "// ...", "/* ... */")):
        return "placeholder_todo_in_code"
    try:
        disp = json.loads(jm[-1].strip())
        if not isinstance(disp, dict) or "threads" not in disp or "grid" not in disp:
            return "invalid_dispatch_json_keys"
    except Exception:
        return "malformed_dispatch_json"

    has_m40 = any(k in code for k in METAL40_CODE_MARKERS)
    has_m41 = any(k in code for k in METAL41_ONLY_CODE_MARKERS)

    if domain == "metal3_msl":
        if has_m40 or has_m41:
            return "metal4_symbol_leaked_into_metal3"
        if "Metal 4 is available" in user_prompt or "Metal 4.1 is available" in user_prompt:
            return "metal4_prompt_note_on_metal3_row"
    elif domain == "metal4_mpp_msl":
        if has_m41:
            return "metal41_only_symbol_leaked_into_metal40"
        if not has_m40:
            return "missing_mpp_in_metal40_row"
        if "Metal 4 is available" not in user_prompt:
            return "missing_metal40_note_in_prompt"
    elif domain == "metal4_1_nax_msl":
        if "@metal_std: metal4.1" not in code or not (has_m41 or has_m40):
            return "missing_m41_nax_feature_in_metal41_row"
        if "Metal 4.1 is available" not in user_prompt:
            return "missing_metal41_note_in_prompt"
    else:
        return f"unknown_metal_domain_{domain}"
    return None


def compact_reasoning_text(reasoning: str, *, max_chars: int = 3400) -> str:
    """Deterministically compact bloated `37k-103k`-char raw `<think>` monologues into clean `<= max_chars` plans."""
    txt = (
        (reasoning or "")
        .replace("<think>", "")
        .replace("</think>", "")
        .replace("[THINK]", "")
        .replace("[/THINK]", "")
        .strip()
    )
    if len(txt) <= max_chars:
        return txt

    paras = [p.strip() for p in re.split(r"\n{2,}", txt) if p.strip()]
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()] if len(paras) <= 2 else paras

    head_budget = int(max_chars * 0.42)
    tail_budget = max_chars - head_budget - 4

    head_parts: list[str] = []
    head_len = 0
    for seg in lines:
        if head_len + len(seg) + 2 > head_budget:
            break
        head_parts.append(seg)
        head_len += len(seg) + 2

    tail_parts: list[str] = []
    tail_len = 0
    for seg in reversed(lines[len(head_parts) :]):
        if tail_len + len(seg) + 2 > tail_budget:
            break
        tail_parts.append(seg)
        tail_len += len(seg) + 2
    tail_parts.reverse()

    combined = "\n\n".join(head_parts + tail_parts).strip()
    if len(combined) > max_chars or not combined:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if s.strip()]
        out_s: list[str] = []
        cur = 0
        for s in sents[:8] + sents[-12:]:
            if cur + len(s) + 1 <= max_chars and s not in out_s:
                out_s.append(s)
                cur += len(s) + 1
        combined = " ".join(out_s).strip()[:max_chars]
    return combined


def repair_hf_stage_dir_prompts(hf_stage_dir: Path) -> dict[str, int]:
    """Repair stringified list-repr prompts in-place inside `hf_xray_traces_dataset/data/*.jsonl` under `.hf_sync.lock`."""
    data_dir = hf_stage_dir / "data"
    if not data_dir.is_dir():
        return {}
    lock_f = (hf_stage_dir / ".hf_sync.lock").open("w", encoding="utf-8")
    fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
    repaired_counts: dict[str, int] = {}
    try:
        for fname in (
            "elite_verified_champions_sft.jsonl",
            "metal4_0_and_4_1_nax.jsonl",
            "metal4_nax_dpo_pairs.jsonl",
            "xray_ir_v1_vault.jsonl",
        ):
            fpath = data_dir / fname
            if not fpath.is_file():
                continue
            fixed = 0
            out_lines: list[str] = []
            for ln in fpath.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                dom = str(row.get("domain") or "metal3_msl")
                if dom not in METAL_DOMAINS:
                    # Non-Metal record in vault: unwrap list-repr if present without applying Metal Notes
                    if "prompt_spec" in row and str(row["prompt_spec"]).lstrip().startswith("[{"):
                        _, clean_u = unwrap_stringified_prompt_list(str(row["prompt_spec"]))
                        row["prompt_spec"] = clean_u
                        fixed += 1
                    out_lines.append(json.dumps(row, ensure_ascii=False))
                    continue

                code_probe = ""
                if "messages" in row:
                    assts = [m for m in row["messages"] if m.get("role") == "assistant"]
                    code_probe = str(assts[-1].get("content") or "") if assts else ""
                elif "chosen" in row:
                    code_probe = str(row.get("chosen") or "")
                elif "champion_code" in row:
                    code_probe = str(row.get("champion_code") or "")
                if dom == "metal4_mpp_msl" and any(k in code_probe for k in METAL41_ONLY_CODE_MARKERS):
                    dom = "metal4_1_nax_msl"
                    row["domain"] = dom

                if "messages" in row:
                    msgs = list(row["messages"])
                    u_idx = next((i for i, m in enumerate(msgs) if m.get("role") == "user"), None)
                    s_idx = next((i for i, m in enumerate(msgs) if m.get("role") == "system"), None)
                    if u_idx is not None:
                        orig_u = str(msgs[u_idx].get("content") or "")
                        if orig_u.lstrip().startswith("[{") or "Target Hardware & Language Standard:" in orig_u or (
                            s_idx is not None and msgs[s_idx].get("content") != KBENCH_SYSTEM_PROMPT
                        ):
                            norm_sys, norm_u = normalize_kbench_prompt_for_domain(orig_u, dom)
                            msgs[u_idx] = dict(msgs[u_idx], content=norm_u)
                            if s_idx is not None:
                                msgs[s_idx] = dict(msgs[s_idx], content=norm_sys)
                            else:
                                msgs.insert(0, {"role": "system", "content": norm_sys})
                            if dom == "metal4_1_nax_msl":
                                asst_is = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
                                if asst_is:
                                    msgs[asst_is[-1]] = dict(
                                        msgs[asst_is[-1]],
                                        content=ensure_metal41_pragma_in_answer(str(msgs[asst_is[-1]].get("content") or "")),
                                    )
                            row["messages"] = msgs
                            fixed += 1
                elif "prompt" in row:
                    orig_p = str(row.get("prompt") or "")
                    if orig_p.lstrip().startswith("[{") or "Target Hardware & Language Standard:" in orig_p:
                        _, norm_u = normalize_kbench_prompt_for_domain(orig_p, dom)
                        row["prompt"] = norm_u
                        if dom == "metal4_1_nax_msl" and "chosen" in row:
                            row["chosen"] = ensure_metal41_pragma_in_answer(str(row["chosen"]))
                        fixed += 1
                elif "prompt_spec" in row:
                    orig_ps = str(row.get("prompt_spec") or "")
                    if orig_ps.lstrip().startswith("[{") or "Target Hardware & Language Standard:" in orig_ps:
                        _, norm_u = normalize_kbench_prompt_for_domain(orig_ps, dom)
                        row["prompt_spec"] = norm_u
                        fixed += 1
                out_lines.append(json.dumps(row, ensure_ascii=False))
            tmp_p = fpath.with_suffix(".jsonl.tmp")
            tmp_p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            tmp_p.replace(fpath)
            repaired_counts[fname] = fixed
    finally:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        lock_f.close()
    return repaired_counts


GENERIC_CONTRACT_SYMS: frozenset[str] = frozenset({
    "make_coreml_program",
    "make_graph",
    "reference",
    "baseline",
    "prog",
})


def load_all_sealed_holdouts(holdout_files: list[Path]) -> tuple[frozenset[str], frozenset[str], set[tuple[str, ...]]]:
    """Load 4-layer sealed holdout protections: `(protected_task_ids, protected_prompt_sha256s, protected_8grams)`."""
    prot_ids: set[str] = set()
    for s in set(SEALED_EVAL_IDS) | set(M2_BANNED_EVAL_BENCHMARKS):
        prot_ids.add(s)
        prot_ids.add(s.lower())
        prot_ids.add(canonical_task_stem(s))
    prot_shas: set[str] = set()
    valid_files: list[Path] = []

    for hp in holdout_files:
        if not hp.is_file():
            continue
        valid_files.append(hp)
        for ln in hp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for key_f in ("task_id", "id", "function_name"):
                val = str(r.get(key_f) or "").strip()
                if key_f == "function_name" and val.lower() in GENERIC_CONTRACT_SYMS:
                    continue
                if val:
                    prot_ids.add(val)
                    prot_ids.add(val.lower())
                    prot_ids.add(canonical_task_stem(val))
            for sha_f in ("prompt_sha256", "canonical_prompt_sha256"):
                psha = str(r.get(sha_f) or "").strip()
                if psha:
                    prot_shas.add(psha)
            for msg_list_key in ("prompt_messages", "messages"):
                for m in r.get(msg_list_key) or []:
                    if isinstance(m, dict) and m.get("role") == "user":
                        u_txt = str(m.get("content") or "").strip()
                        if u_txt:
                            prot_shas.add(hashlib.sha256(u_txt.encode("utf-8")).hexdigest())
            raw_p = str(r.get("prompt") or "").strip()
            if raw_p:
                prot_shas.add(hashlib.sha256(raw_p.encode("utf-8")).hexdigest())

    grams = build_protected_8gram_index(valid_files)
    if len(prot_ids) < 95 or not grams:
        raise RuntimeError(
            f"FAIL-CLOSED DECONTAMINATION: Expected >=95 protected holdout IDs and non-empty 8-grams, "
            f"got ids={len(prot_ids)}, grams={len(grams)} from {holdout_files}"
        )
    return frozenset(prot_ids), frozenset(prot_shas), grams


def is_contaminated(
    task_id: str,
    messages: list[dict[str, Any]],
    prot_ids: frozenset[str],
    prot_shas: frozenset[str],
    prot_grams: set[tuple[str, ...]],
) -> str | None:
    """Return contamination reason if row touches any sealed evaluation suite across any of the 4 layers."""
    raw_base = (task_id or "").split("@")[0].split("__")[0].strip()
    stem = canonical_task_stem(task_id)
    if raw_base in prot_ids or raw_base.lower() in prot_ids or stem in prot_ids:
        return f"task_id:{stem}"
    for banned in M2_BANNED_EVAL_BENCHMARKS:
        if banned in stem:
            return f"m2_banned_stem:{banned}"

    for m in messages:
        body = str(m.get("content") or "").strip()
        if not body:
            continue
        if m.get("role") == "user":
            uh = hashlib.sha256(body.encode("utf-8")).hexdigest()
            if uh in prot_shas:
                return "prompt_sha256_match"
        for sym in extract_primary_symbols(body):
            if sym.lower() in GENERIC_CONTRACT_SYMS:
                continue
            if sym in prot_ids or sym.lower() in prot_ids or canonical_task_stem(sym) in prot_ids:
                return f"symbol:{sym}"
        # Check ALL non-JSON code fences (`metal`, `c`, `rust`, `zig`, `go`, `python`, `asm`, bare ```)
        for lang_tag, cb in ANY_CODE_FENCE_RE.findall(body):
            if lang_tag.strip().lower() == "json":
                continue
            if code_8gram_containment(cb, prot_grams) > 0.40:
                return "code_8gram_gt_0.40"
    return None


def synthesize_two_turn_dpo_repairs(
    dpo_rows: list[dict[str, Any]],
    prot_ids: frozenset[str],
    prot_shas: frozenset[str],
    prot_grams: set[tuple[str, ...]],
) -> list[dict[str, Any]]:
    """Turn real `(rejected_compile_or_canary_draft, chosen_verified_champion)` DPO pairs into 2-turn SFT repair rows."""
    repairs: list[dict[str, Any]] = []
    seen_tasks: set[tuple[str, str]] = set()
    for dr in dpo_rows:
        tid = str(dr.get("task_id") or "").split("@")[0].split("__")[0].strip()
        dom = str(dr.get("domain") or "metal4_mpp_msl")
        if dom not in METAL_DOMAINS:
            continue
        chosen_ans = str(dr.get("chosen") or "").strip()
        rej_ans = strip_unsupervised_draft_thinking(str(dr.get("rejected") or ""))
        if any(k in chosen_ans for k in METAL41_ONLY_CODE_MARKERS) and dom == "metal4_mpp_msl":
            dom = "metal4_1_nax_msl"
        if dom == "metal4_1_nax_msl":
            chosen_ans = ensure_metal41_pragma_in_answer(chosen_ans)
        if not tid or not chosen_ans or not rej_ans or (tid, dom) in seen_tasks:
            continue
        if "```metal" not in rej_ans or float(dr.get("chosen_speedup_x") or 0.0) < 1.25:
            continue

        norm_sys, norm_u = normalize_kbench_prompt_for_domain(str(dr.get("prompt") or ""), dom)
        if verify_metal_isa_consistency(dom, norm_u, chosen_ans) is not None:
            continue

        rej_status = str(dr.get("rejected_status") or "compile_error")
        rej_sp = float(dr.get("rejected_speedup_x") or 0.0)
        if rej_status == "compile_error":
            fb = (
                "Hardware verifier feedback (`Xcode 27.3` `xcrun metal` compile failure):\n"
                "Your previous kernel failed Metal compilation (check explicit address-space qualifiers, "
                "`dextents<int32_t, 2>(cols, rows)` extent-0 contiguous ordering, threadgroup SIMD-group count "
                "matching `execution_simdgroups<N>`, and `cooperative_tensor` accumulator element types).\n"
                "Fix all compilation errors while preserving exact `1x1` and prime/odd ragged-tail correctness, "
                "and output one complete ```metal``` block and one ```json``` dispatch block."
            )
        elif rej_status == "incorrect":
            fb = (
                "Hardware verifier feedback (`0xA5` canary / ragged-tail numerical mismatch on Apple M5 Max):\n"
                "Your previous kernel compiled, but produced out-of-tolerance values on `1x1` or non-multiple "
                "prime/odd tail shapes. Guard every load and `cT.get_multidimensional_index(i)` store with explicit "
                "`row < M && col < N` bounds checks and initialize padding lanes to `0`.\n"
                "Output the corrected complete ```metal``` block and ```json``` dispatch block."
            )
        else:
            fb = (
                f"Hardware verifier feedback (measured `{rej_sp:.2f}x` on Apple M5 Max — below speedup target):\n"
                "Functional parity passed, but throughput is below target. Increase `mpp::tensor_ops::matmul2d` "
                "register tile reuse and coalesce vector loads, then output one complete ```metal``` block and "
                "one ```json``` dispatch block."
            )

        chosen_think = compact_reasoning_text(
            str(dr.get("chosen_reasoning") or ""),
            max_chars=2800,
        ) or (
            f"Diagnose `{rej_status}` in Turn 1 on `{tid}`: enforce exact `{dom}` `tensor_inline` `(cols, rows)` "
            f"extents, matched SIMD-group execution scope, and bounds-checked ragged-tail epilogue stores "
            f"(`{float(dr.get('chosen_speedup_x') or 1.5):.2f}x` verified speedup)."
        )

        msgs = [
            {"role": "system", "content": norm_sys},
            {"role": "user", "content": norm_u},
            {"role": "assistant", "content": rej_ans, "reasoning_content": "", "supervise": False},
            {"role": "user", "content": fb},
            {"role": "assistant", "content": chosen_ans, "reasoning_content": chosen_think, "supervise": True},
        ]
        if is_contaminated(tid, msgs, prot_ids, prot_shas, prot_grams) is not None:
            continue

        seen_tasks.add((tid, dom))
        repairs.append({
            "id": f"dpo-2t-repair-{tid}-{dom}",
            "task_id": tid,
            "group_id": canonical_task_stem(tid),
            "domain": dom,
            "bucket": "metal4_repair_2t",
            "turns": 2,
            "speedup_median_x": float(dr.get("chosen_speedup_x") or 1.5),
            "messages": msgs,
        })
    return repairs


def verify_xcrun_compile_all(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compile-test ALL unique Metal training shaders with local `xcrun -sdk macosx metal` when SDK supports target `-std=`."""
    xcrun_check = subprocess.run(
        ["/usr/bin/xcrun", "-sdk", "macosx", "metal", "--version"],
        capture_output=True,
        text=True,
    )
    if xcrun_check.returncode != 0:
        return {"available": False, "note": "xcrun metal toolchain not mounted in current environment"}

    ver_txt = (xcrun_check.stdout + "\n" + xcrun_check.stderr).strip()
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_code_hashes: set[str] = set()
    for r in rows:
        dom = r.get("domain")
        if dom not in METAL_DOMAINS:
            continue
        assts = [m for m in r["messages"] if m.get("role") == "assistant"]
        code_body = str(assts[-1].get("content") or "") if assts else ""
        ch = hashlib.sha256(f"{dom}:{code_body}".encode("utf-8")).hexdigest()
        if ch not in seen_code_hashes:
            seen_code_hashes.add(ch)
            by_dom[dom].append(r)

    stats: dict[str, Any] = {"available": True, "compiler": ver_txt.splitlines()[0] if ver_txt else "metal", "domains": {}}
    all_hard_failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="stage_next_msl_chk_") as td:
        td_p = Path(td)
        for dom, items in sorted(by_dom.items()):
            ok = 0
            unsupported_std = 0
            failed: list[str] = []
            std_flags = (
                ["-std=metal3.1"]
                if dom == "metal3_msl"
                else (
                    ["-std=metal4.0", "-mmacos-version-min=26.2"]
                    if dom == "metal4_mpp_msl"
                    else ["-std=metal4.1", "-mmacos-version-min=27.3"]
                )
            )
            for idx, item in enumerate(items):
                assts = [m for m in item["messages"] if m.get("role") == "assistant"]
                mm = METAL_FENCE_RE.findall(str(assts[-1].get("content") or ""))
                if not mm:
                    failed.append(f"{item['task_id']}:no_fence")
                    continue
                src_p = td_p / f"c_{dom}_{idx}.metal"
                air_p = td_p / f"c_{dom}_{idx}.air"
                src_p.write_text(mm[-1], encoding="utf-8")
                res = subprocess.run(
                    ["/usr/bin/xcrun", "-sdk", "macosx", "metal", "-c", *std_flags, str(src_p), "-o", str(air_p)],
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0:
                    ok += 1
                elif (
                    ("invalid value" in res.stderr and "-std=" in res.stderr)
                    or ("'metal_tensor' file not found" in res.stderr)
                    or ("MetalPerformancePrimitives/" in res.stderr and "file not found" in res.stderr)
                ):
                    # Host SDK predates macOS 26.2/27.3 headers (e.g. M2 Max Xcode < 27.3 while M5 Max has Xcode 27.3)
                    unsupported_std += 1
                else:
                    err1 = next((ln for ln in res.stderr.splitlines() if "error:" in ln), res.stderr[:160])
                    msg = f"{dom}:{item['task_id']}:{err1}"
                    failed.append(msg)
                    all_hard_failures.append(msg)
            stats["domains"][dom] = {
                "tested_unique_shaders": len(items),
                "compiled_ok": ok,
                "host_sdk_unsupported_std": unsupported_std,
                "failures": failed[:10],
            }
    if all_hard_failures:
        raise RuntimeError(
            f"FAIL-CLOSED XCRUN COMPILE GATE: {len(all_hard_failures)} training shaders failed Metal compilation: "
            f"{all_hard_failures[:5]}"
        )
    return stats


def filter_by_m5_xcode273_compile_gate(
    rows: list[dict[str, Any]],
    m5_host: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compile-verify 100% of unique Metal 3.1 / 4.0 / 4.1 shaders on M5 Max `Xcode 27.3` CPU (`0` GPU load) and drop stale/broken shaders."""
    payload: list[dict[str, str]] = []
    seen_keys: set[str] = set()
    for r in rows:
        dom = str(r.get("domain") or "")
        if dom not in METAL_DOMAINS:
            continue
        assts = [m for m in r["messages"] if m.get("role") == "assistant"]
        mm = METAL_FENCE_RE.findall(str(assts[-1].get("content") or "")) if assts else []
        if not mm:
            continue
        code = mm[-1]
        ckey = hashlib.sha256(f"{dom}:{code}".encode("utf-8")).hexdigest()[:20]
        r["_compile_key"] = ckey
        if ckey not in seen_keys:
            seen_keys.add(ckey)
            payload.append({"ckey": ckey, "id": str(r.get("id")), "task_id": str(r.get("task_id")), "domain": dom, "code": code})

    if not payload:
        return rows, {"tested": 0, "dropped_rows": 0}

    remote_py = r'''
import concurrent.futures, glob, json, os, plistlib, subprocess, sys, tempfile
from pathlib import Path
os.environ["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
plists = sorted(glob.glob("/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/ToolchainInfo.plist"))
if plists:
    tc = plistlib.loads(Path(plists[-1]).read_bytes())["Identifier"]
    os.environ["TOOLCHAINS"] = f"{tc} com.apple.dt.toolchain.XcodeDefault"
items = json.loads(Path(sys.argv[1]).read_text())
def _chk(it):
    dom = it["domain"]
    flags = ["-std=metal3.1"] if dom == "metal3_msl" else (["-std=metal4.0", "-mmacos-version-min=26.2"] if dom == "metal4_mpp_msl" else ["-std=metal4.1", "-mmacos-version-min=27.3"])
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "k.metal"
        ap = Path(td) / "k.air"
        sp.write_text(it["code"])
        r = subprocess.run(["/usr/bin/xcrun", "-sdk", "macosx", "metal", "-c", *flags, str(sp), "-o", str(ap)], capture_output=True, text=True)
        err = next((ln for ln in r.stderr.splitlines() if "error:" in ln), r.stderr[:180]) if r.returncode != 0 else ""
        return {"ckey": it["ckey"], "id": it["id"], "task_id": it["task_id"], "domain": dom, "ok": r.returncode == 0, "err": err}
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    print(json.dumps(list(ex.map(_chk, items))))
'''
    with tempfile.TemporaryDirectory(prefix="m5_compile_gate_") as td:
        in_p = Path(td) / "in.json"
        sc_p = Path(td) / "gate.py"
        in_p.write_text(json.dumps(payload), encoding="utf-8")
        sc_p.write_text(remote_py, encoding="utf-8")
        tag = f"m5_cgate_{hashlib.sha256(in_p.read_bytes()).hexdigest()[:10]}"
        subprocess.run(["scp", "-q", str(in_p), f"{m5_host}:/tmp/{tag}.json"], check=True, timeout=30)
        subprocess.run(["scp", "-q", str(sc_p), f"{m5_host}:/tmp/{tag}.py"], check=True, timeout=20)
        res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", m5_host, f"python3 /tmp/{tag}.py /tmp/{tag}.json; rm -f /tmp/{tag}.py /tmp/{tag}.json"],
            capture_output=True,
            text=True,
            check=True,
            timeout=180,
        )
        verdicts = json.loads(res.stdout)

    ok_keys = {v["ckey"] for v in verdicts if v["ok"]}
    failed_items = [v for v in verdicts if not v["ok"]]
    kept: list[dict[str, Any]] = []
    dropped = 0
    for r in rows:
        ck = r.pop("_compile_key", None)
        if ck is not None and ck not in ok_keys:
            dropped += 1
        else:
            kept.append(r)

    by_dom_ok = Counter(v["domain"] for v in verdicts if v["ok"])
    by_dom_tot = Counter(v["domain"] for v in verdicts)
    report = {
        "host": m5_host,
        "unique_shaders_tested": len(verdicts),
        "unique_shaders_passed": len(ok_keys),
        "dropped_stale_noncompiling_rows": dropped,
        "by_domain": {d: f"{by_dom_ok[d]}/{by_dom_tot[d]}" for d in sorted(by_dom_tot)},
        "dropped_examples": [{k: f[k] for k in ("id", "task_id", "domain", "err")} for f in failed_items],
    }
    return kept, report


def assert_no_prompt_leaks(records: list[dict[str, Any]]) -> None:
    """Hard assertion: zero stringified Python list-repr prompts, synthetic footers, or leaked delimiters."""
    for idx, rec in enumerate(records):
        for m in rec.get("messages") or []:
            c = str(m.get("content") or "")
            rc = str(m.get("reasoning_content") or "")
            if c.lstrip().startswith("[{") and "'role'" in c[:80]:
                raise AssertionError(f"Row {idx} ({rec.get('id')}) still contains stringified list-repr prompt!")
            if "\\nOperation:" in c or "\\nCurrent kernel" in c:
                raise AssertionError(f"Row {idx} ({rec.get('id')}) contains escaped newline prompt literals!")
            if rec.get("domain") in METAL_DOMAINS and "Target Hardware & Language Standard:" in c:
                raise AssertionError(f"Row {idx} ({rec.get('id')}) still contains synthetic bottom footer!")
            if "<think>" in rc or "</think>" in rc:
                raise AssertionError(f"Row {idx} ({rec.get('id')}) has nested <think> tags inside reasoning_content!")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-stage-dir", type=Path, required=True)
    ap.add_argument("--live-factory-dir", type=Path, action="append", default=None)
    ap.add_argument("--extra-cpu-sft-jsonl", type=Path, action="append", default=None, help="Freshly harvested C++20 / Safe Rust k=8 verified CPU SFT JSONL files")
    ap.add_argument("--holdout-jsonl", type=Path, action="append", required=True)
    ap.add_argument(
        "--tekken-path",
        type=Path,
        default=Path("~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi/tekken.json"),
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--min-m3-speedup", type=float, default=1.35)
    ap.add_argument("--min-m4-speedup", type=float, default=1.20)
    ap.add_argument("--max-m4-rows", type=int, default=190, help="Upper cap on Metal 4.0/4.1 pool so domain mix stays balanced after large harvests")
    ap.add_argument("--max-seq-len-mistral", type=int, default=16384)
    ap.add_argument("--repair-hf-stage-dir", action="store_true")
    ap.add_argument("--verify-xcrun-compile", action="store_true")
    ap.add_argument("--m5-compile-gate-host", default="", help="Optional SSH host with Xcode 27.3 (e.g. 192.168.71.52) to CPU-compile-filter 100% of Metal 3.1/4.0/4.1 candidates")
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    hf_dir = args.hf_stage_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    repaired_hf = repair_hf_stage_dir_prompts(hf_dir) if args.repair_hf_stage_dir else {}
    prot_ids, prot_shas, prot_grams = load_all_sealed_holdouts([p.expanduser().resolve() for p in args.holdout_jsonl])

    data_dir = hf_dir / "data"
    raw_elite = [
        json.loads(ln)
        for ln in (data_dir / "elite_verified_champions_sft.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    raw_m4 = [
        json.loads(ln)
        for ln in (data_dir / "metal4_0_and_4_1_nax.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    raw_dpo = [
        json.loads(ln)
        for ln in (data_dir / "metal4_nax_dpo_pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    raw_mt = [
        json.loads(ln)
        for ln in (data_dir / "multiturn_cpu_and_metal_sft.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    for extra_cpu_p in args.extra_cpu_sft_jsonl or []:
        ep = extra_cpu_p.expanduser().resolve()
        if ep.is_file():
            for ln in ep.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r_ex = json.loads(ln)
                    r_ex["_priority_fresh_k8"] = True
                    raw_mt.insert(0, r_ex)

    for fdir in args.live_factory_dir or []:
        fp = fdir.expanduser().resolve()
        sft_p = fp / "metal4_41_verified_sft.jsonl"
        dpo_p = fp / "metal4_41_dpo_pairs.jsonl"
        if sft_p.is_file():
            for ln in sft_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    r["_from_live_factory"] = fp.name
                    raw_m4.append(r)
        if dpo_p.is_file():
            for ln in dpo_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    raw_dpo.append(json.loads(ln))

    stats_reject: Counter[str] = Counter()
    m3_by_task: dict[str, tuple[tuple[int, float], dict[str, Any]]] = {}
    m4_rows_by_key: dict[tuple[str, str, int], tuple[float, dict[str, Any]]] = {}

    for row in raw_elite + raw_m4:
        tid = str(row.get("task_id") or "").split("@")[0].split("__")[0].strip()
        dom = str(row.get("domain") or "metal3_msl")
        if dom not in METAL_DOMAINS:
            stats_reject["non_metal_in_elite_pool"] += 1
            continue
        turns = int(row.get("turns") or 1)
        sp = float(row.get("speedup_median_x") or 0.0)
        msgs = [dict(m) for m in (row.get("messages") or [])]
        asst_idxs = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        usr_idxs = [i for i, m in enumerate(msgs) if m.get("role") == "user"]
        if not tid or not asst_idxs or not usr_idxs:
            stats_reject["malformed_messages"] += 1
            continue

        last_ans = str(msgs[asst_idxs[-1]].get("content") or "").strip()
        if dom == "metal4_mpp_msl" and any(k in last_ans for k in METAL41_ONLY_CODE_MARKERS):
            dom = "metal4_1_nax_msl"
        if dom == "metal4_1_nax_msl":
            last_ans = ensure_metal41_pragma_in_answer(last_ans)

        min_sp = args.min_m3_speedup if dom == "metal3_msl" else args.min_m4_speedup
        if sp < min_sp:
            stats_reject["below_speedup_floor"] += 1
            continue

        norm_sys, norm_u0 = normalize_kbench_prompt_for_domain(str(msgs[usr_idxs[0]].get("content") or ""), dom)
        isa_err = verify_metal_isa_consistency(dom, norm_u0, last_ans)
        if isa_err is not None:
            stats_reject[f"isa_{isa_err}"] += 1
            continue

        msgs[usr_idxs[0]] = {"role": "user", "content": norm_u0}
        if msgs[0].get("role") == "system":
            msgs[0] = {"role": "system", "content": norm_sys}
        else:
            msgs.insert(0, {"role": "system", "content": norm_sys})
            asst_idxs = [i + 1 for i in asst_idxs]

        if len(asst_idxs) >= 2:
            for prev_ai in asst_idxs[:-1]:
                msgs[prev_ai] = {
                    "role": "assistant",
                    "content": strip_unsupervised_draft_thinking(str(msgs[prev_ai].get("content") or "")),
                    "reasoning_content": "",
                    "supervise": False,
                }
        final_ai = asst_idxs[-1]
        final_rc = compact_reasoning_text(str(msgs[final_ai].get("reasoning_content") or ""), max_chars=3200)
        if len(final_rc) < 40:
            stats_reject["empty_reasoning"] += 1
            continue
        msgs[final_ai] = {
            "role": "assistant",
            "content": last_ans,
            "reasoning_content": final_rc,
            "supervise": True,
        }

        contam = is_contaminated(tid, msgs, prot_ids, prot_shas, prot_grams)
        if contam is not None:
            stats_reject[f"contaminated_{contam.split(':')[0]}"] += 1
            continue

        is_onpolicy_m5_verified = (
            row.get("source_kind") == "m5_max_nax_verified_best_of_k"
            or bool(row.get("_from_live_factory"))
        )
        clean_rec = {
            "id": str(row.get("id") or f"{dom}-{tid}-t{turns}"),
            "task_id": tid,
            "group_id": canonical_task_stem(tid),
            "domain": dom,
            "bucket": (
                "metal3_onpolicy"
                if (dom == "metal3_msl" and is_onpolicy_m5_verified)
                else ("metal3_vault" if dom == "metal3_msl" else f"{dom}_t{turns}")
            ),
            "source_kind": str(row.get("source_kind") or "vault"),
            "source_repo": str(row.get("source_repo") or ""),
            "turns": len(asst_idxs),
            "speedup_median_x": sp,
            "messages": msgs,
        }

        if dom == "metal3_msl" and len(asst_idxs) == 1:
            prio = (1 if is_onpolicy_m5_verified else 0, sp)
            prev = m3_by_task.get(tid)
            if prev is None or prio > prev[0]:
                m3_by_task[tid] = (prio, clean_rec)
        else:
            k4 = (tid, dom, len(asst_idxs))
            prev4 = m4_rows_by_key.get(k4)
            if prev4 is None or sp > prev4[0]:
                m4_rows_by_key[k4] = (sp, clean_rec)

    dpo_repairs = synthesize_two_turn_dpo_repairs(raw_dpo, prot_ids, prot_shas, prot_grams)

    cpu_replay_rows: list[dict[str, Any]] = []
    for idx_mt, r_mt in enumerate(raw_mt):
        xdom = str(r_mt.get("xray_domain") or "")
        if xdom not in ("cpu-xray", "general-coding"):
            continue
        cpu_sp = float(r_mt.get("verified_speedup_x") or 0.0)
        # Drop weak near-parity (<1.25x) 1-turn CPU rows while preserving 2-turn compiler-repair rows (where top-level sp=0.0)
        if xdom == "cpu-xray" and int(r_mt.get("turns") or 1) == 1 and 0.0 < cpu_sp < 1.25:
            stats_reject["below_cpu_speedup_floor"] += 1
            continue
        tid = str(r_mt.get("task_id") or r_mt.get("id") or f"cpu_{idx_mt}").strip()
        msgs_mt = [dict(m) for m in (r_mt.get("messages") or [])]
        if is_contaminated(tid, msgs_mt, prot_ids, prot_shas, prot_grams) is not None:
            stats_reject["contaminated_cpu"] += 1
            continue

        asst_is = [i for i, m in enumerate(msgs_mt) if m.get("role") == "assistant"]
        if not asst_is:
            continue

        row_tools = r_mt.get("tools") if isinstance(r_mt.get("tools"), list) and r_mt.get("tools") else None
        any_tool_call = bool(row_tools) or any(bool(msgs_mt[ai].get("tool_calls")) for ai in asst_is)

        for ai in asst_is[:-1]:
            if not any_tool_call:
                msgs_mt[ai] = {
                    "role": "assistant",
                    "content": strip_unsupervised_draft_thinking(str(msgs_mt[ai].get("content") or "")),
                    "reasoning_content": "",
                    "supervise": False,
                }
            else:
                rc_i = compact_reasoning_text(str(msgs_mt[ai].get("reasoning_content") or ""), max_chars=2200)
                msgs_mt[ai] = dict(msgs_mt[ai], reasoning_content=rc_i)

        last_ai = asst_is[-1]
        last_rc = compact_reasoning_text(str(msgs_mt[last_ai].get("reasoning_content") or ""), max_chars=3200)
        if xdom == "cpu-xray" and len(last_rc) < 40:
            continue
        msgs_mt[last_ai] = dict(msgs_mt[last_ai], reasoning_content=last_rc, supervise=True)

        cpu_rec: dict[str, Any] = {
            "id": str(r_mt.get("id") or f"cpu-replay-{idx_mt}"),
            "task_id": tid,
            "group_id": canonical_task_stem(tid),
            "domain": xdom,
            "language": str(r_mt.get("language") or "cpu"),
            "bucket": "cpu_fresh_k8" if r_mt.get("_priority_fresh_k8") else "cpu_and_agent_replay",
            "priority_fresh_k8": bool(r_mt.get("_priority_fresh_k8")),
            "turns": len(asst_is),
            "has_tools": any_tool_call,
            "speedup_median_x": float(r_mt.get("verified_speedup_x") or 1.0),
            "messages": msgs_mt,
        }
        if row_tools is not None:
            cpu_rec["tools"] = row_tools
        cpu_replay_rows.append(cpu_rec)

    rng = random.Random(args.seed)

    all_m3 = [rec for _, rec in sorted(m3_by_task.values(), key=lambda x: x[0], reverse=True)]
    unique_m4 = [rec for _, rec in sorted(m4_rows_by_key.values(), key=lambda x: x[0], reverse=True)] + dpo_repairs

    m5_compile_gate_report: dict[str, Any] = {"skipped": True}
    if args.m5_compile_gate_host.strip():
        filtered_metal, m5_compile_gate_report = filter_by_m5_xcode273_compile_gate(
            all_m3 + unique_m4,
            args.m5_compile_gate_host.strip(),
        )
        all_m3 = [r for r in filtered_metal if r["domain"] == "metal3_msl" and r["turns"] == 1]
        unique_m4 = [r for r in filtered_metal if not (r["domain"] == "metal3_msl" and r["turns"] == 1)]

    selected_m3 = all_m3[:150]
    unique_m4.sort(
        key=lambda r: (
            1 if r.get("domain") == "metal4_1_nax_msl" else 0,
            1 if (int(r.get("turns") or 1) >= 2 or r.get("source_kind") == "m5_max_nax_verified_best_of_k") else 0,
            float(r.get("speedup_median_x") or 0.0),
        ),
        reverse=True,
    )
    m4_pool = list(unique_m4[: max(135, args.max_m4_rows)])
    if len(m4_pool) < 125 and unique_m4:
        extra_needed = min(len(unique_m4), 135 - len(m4_pool))
        m4_pool.extend(dict(r, id=f"{r['id']}__up2") for r in unique_m4[:extra_needed])

    fresh_cpu = [cr for cr in cpu_replay_rows if cr.get("priority_fresh_k8")]
    older_cpu = [cr for cr in cpu_replay_rows if not cr.get("priority_fresh_k8")]
    cpu_by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cr in older_cpu:
        lg_norm = "cpp" if cr.get("language") in ("cpp", "cpp20", "c++20") else str(cr.get("language") or "cpu")
        cpu_by_lang[lg_norm].append(cr)
    for lg in cpu_by_lang:
        rng.shuffle(cpu_by_lang[lg])

    cpu_cap = max(100, min(115, int(round(0.38 * (len(selected_m3) + len(m4_pool))))))
    selected_cpu: list[dict[str, Any]] = list(fresh_cpu[:cpu_cap])
    max_lang_len = max((len(v) for v in cpu_by_lang.values()), default=0)
    for round_i in range(max_lang_len):
        for lg in sorted(cpu_by_lang):
            if round_i < len(cpu_by_lang[lg]) and len(selected_cpu) < cpu_cap:
                selected_cpu.append(cpu_by_lang[lg][round_i])

    combined_pool = selected_m3 + m4_pool + selected_cpu
    assert_no_prompt_leaks(combined_pool)

    # Group-disjoint train / dev-val split stratified by rarest domain per group (`metal4_1 > metal4_0 > metal3`)
    domain_rarity_rank = {
        "metal4_1_nax_msl": 0,
        "metal4_mpp_msl": 1,
        "general-coding": 2,
        "cpu-xray": 3,
        "metal3_msl": 4,
    }
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in combined_pool:
        groups[r["group_id"]].append(r)

    val_gids: set[str] = set()
    by_dom_gids: dict[str, list[str]] = defaultdict(list)
    for gid, items in sorted(groups.items()):
        rarest_dom = min((it["domain"] for it in items), key=lambda d: domain_rarity_rank.get(d, 9))
        by_dom_gids[rarest_dom].append(gid)
    for dom, gids in sorted(by_dom_gids.items()):
        ordered_g = sorted(gids, key=lambda g: hashlib.sha256(f"{args.seed}:{dom}:{g}".encode()).hexdigest())
        n_v = max(1, min(len(ordered_g) - 1, int(round(len(ordered_g) * 0.10)))) if len(ordered_g) >= 5 else 0
        val_gids.update(ordered_g[:n_v])

    tekken_p = args.tekken_path.expanduser()
    if not tekken_p.is_file():
        raise FileNotFoundError(f"Missing Tekken v15 tokenizer for fail-closed Mistral 5 validation: {tekken_p}")
    tekken = TekkenV15Tokenizer.from_file(tekken_p)

    mistral_train: list[dict[str, Any]] = []
    mistral_val: list[dict[str, Any]] = []
    ds1214_train: list[dict[str, Any]] = []
    dropped_overlong = 0

    for idx_r, rec in enumerate(combined_pool):
        is_val_group = rec["group_id"] in val_gids
        # Force 100% `reasoning_effort="high"` on val (matching Sushi 1.11.2 omitted-effort default!);
        # 75% `"high"` + 25% `"low"` on train!
        effort = "high" if is_val_group else ("low" if (idx_r % 4 == 3) else "high")
        m_rec = dict(rec, reasoning_effort=effort)
        row_tools = m_rec.get("tools") if isinstance(m_rec.get("tools"), list) else None
        is_tool_row = bool(m_rec.get("has_tools")) or bool(row_tools)
        try:
            enc = tekken.encode_chat_for_sft(
                m_rec["messages"],
                reasoning_effort=effort,
                max_seq_len=args.max_seq_len_mistral,
                tools=row_tools,
            )
        except ValueError:
            dropped_overlong += 1
            continue
        if enc["truncated"] or enc["code_tokens"] < 16 or (not is_tool_row and enc["stop_think_tokens"] < 1):
            dropped_overlong += 1
            continue
        if not is_tool_row and m_rec["turns"] >= 2 and enc["stop_think_tokens"] != 1:
            raise AssertionError(
                f"Non-tool 2-turn repair row {m_rec['id']} supervised != 1 [/THINK] turn "
                f"(stop_think_tokens={enc['stop_think_tokens']})!"
            )

        m_rec["tekken_stats"] = {
            "seq_len": enc["seq_len"],
            "supervised_tokens": enc["supervised_tokens"],
            "think_tokens": enc["think_tokens"],
            "code_tokens": enc["code_tokens"],
        }
        if is_val_group:
            if not str(m_rec["id"]).endswith("__up2"):
                mistral_val.append(m_rec)
        else:
            mistral_train.append(m_rec)

        if not str(rec["id"]).endswith("__up2") or rec["domain"] in ("metal4_mpp_msl", "metal4_1_nax_msl"):
            ds1214_train.append(rec)

    rng.shuffle(mistral_train)
    rng.shuffle(ds1214_train)

    tr_doms = Counter(r["domain"] for r in mistral_train)
    n_tr = len(mistral_train)
    m3_share = tr_doms["metal3_msl"] / max(1, n_tr)
    m4_share = (tr_doms["metal4_mpp_msl"] + tr_doms["metal4_1_nax_msl"]) / max(1, n_tr)
    cpu_share = (tr_doms["cpu-xray"] + tr_doms["general-coding"]) / max(1, n_tr)

    overlong_cap = max(15, int(0.05 * len(combined_pool)))
    if dropped_overlong > overlong_cap:
        raise RuntimeError(
            f"FAIL-CLOSED LENGTH GATE: {dropped_overlong} rows exceeded Tekken max_seq_len (expected <={overlong_cap})!"
        )
    if not (0.28 <= m3_share <= 0.50):
        raise RuntimeError(f"FAIL-CLOSED MIX GATE: Metal 3.1 share {m3_share:.3f} outside [0.28, 0.50]!")
    if not (0.25 <= m4_share <= 0.48):
        raise RuntimeError(f"FAIL-CLOSED MIX GATE: Metal 4.0/4.1 share {m4_share:.3f} outside [0.25, 0.48]!")
    if not (0.18 <= cpu_share <= 0.35):
        raise RuntimeError(f"FAIL-CLOSED MIX GATE: CPU+Agent replay share {cpu_share:.3f} outside [0.18, 0.35]!")
    if {r["group_id"] for r in mistral_train} & {r["group_id"] for r in mistral_val}:
        raise RuntimeError("Train/val group_id overlap detected!")

    compile_report = verify_xcrun_compile_all(mistral_train + mistral_val) if args.verify_xcrun_compile else {"skipped": True}

    m5_train_p = out_dir / "mistral5_stage_next_train.jsonl"
    m5_val_p = out_dir / "mistral5_stage_next_val.jsonl"
    ds_train_p = out_dir / "ds1214_stage_next_train.jsonl"
    manifest_p = out_dir / "stage_next_prep_manifest.json"

    m5_train_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mistral_train), encoding="utf-8")
    m5_val_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mistral_val), encoding="utf-8")
    ds_train_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ds1214_train), encoding="utf-8")

    manifest = {
        "schema": "xray.stage_next_prep.v2",
        "protected_holdout_ids_count": len(prot_ids),
        "protected_holdout_prompt_shas_count": len(prot_shas),
        "protected_holdout_8grams_count": len(prot_grams),
        "repaired_hf_files": repaired_hf,
        "rejection_audit": dict(sorted(stats_reject.items())),
        "dropped_overlong_at_tekken": dropped_overlong,
        "mistral5_train": {
            "rows": len(mistral_train),
            "unique_tasks": len({r["task_id"] for r in mistral_train}),
            "by_domain": dict(sorted(tr_doms.items())),
            "shares": {
                "metal3_msl": round(m3_share, 4),
                "metal4_0_and_4_1": round(m4_share, 4),
                "cpu_and_agent_replay": round(cpu_share, 4),
            },
            "by_reasoning_effort": dict(sorted(Counter(r["reasoning_effort"] for r in mistral_train).items())),
            "two_turn_repair_rows": sum(1 for r in mistral_train if r["turns"] >= 2),
            "median_seq_len": int(statistics.median(r["tekken_stats"]["seq_len"] for r in mistral_train)),
            "median_think_tokens": int(statistics.median(r["tekken_stats"]["think_tokens"] for r in mistral_train)),
            "max_seq_len": max(r["tekken_stats"]["seq_len"] for r in mistral_train),
        },
        "mistral5_val": {
            "rows": len(mistral_val),
            "unique_tasks": len({r["task_id"] for r in mistral_val}),
            "by_domain": dict(sorted(Counter(r["domain"] for r in mistral_val).items())),
            "by_reasoning_effort": dict(sorted(Counter(r["reasoning_effort"] for r in mistral_val).items())),
        },
        "ds1214_train": {
            "rows": len(ds1214_train),
            "unique_tasks": len({r["task_id"] for r in ds1214_train}),
            "by_domain": dict(sorted(Counter(r["domain"] for r in ds1214_train).items())),
            "two_turn_repair_rows": sum(1 for r in ds1214_train if r["turns"] >= 2),
        },
        "xcrun_compile_audit": compile_report,
        "m5_xcode273_compile_gate": m5_compile_gate_report,
    }
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
