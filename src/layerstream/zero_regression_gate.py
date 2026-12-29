"""Zero-Regression Pareto WiSE-FT Promotion Gate, Clean-Stock WiSE-FT Exporters,
and 7-Suite (`>= 136`-Task) Fail-Closed Decontamination Firewall.

Guarantees across `DeepSeek-V4.1-Flash-1214`, `Mistral 5 Nano (95B-A7B)`, and `Qwen4-35B-A3B`:
1. **Exact Clean-Stock (`0.0`) WiSE-FT Exports (`0.0` SVD Truncation Error)**:
   - `Qwen4-35B-A3B` (`sushi_adapter` `--lora`): scales `.lora_a`/`.lora_b` by `sqrt(alpha)` and
     refreshes `adapter_sha256` (`< 50 ms` on CPU, zero 35B shard duplication).
   - `DeepSeek-V4.1-Flash-1214` (`sushi-dsv41-loop-v1` `--loop`): scales `{core,coda}` `.lora_a`/`.lora_b`
     by `sqrt(alpha)`, keeps `entry` `.a`/`.b` untouched (`1.0x`, avoiding the `alpha^2` mixer bug!),
     maps `gs -> arctanh(alpha * tanh(gs))`, maps `gm -> alpha * gm` (or `arctanh(alpha * tanh(gm))`
     when `delta_rms_match=True`), and refreshes all SHA-256 digests.
   - `Mistral 5 Nano (95B-A7B)`: computes exact `lora_scale = (lora_alpha / lora_rank) * alpha` for
     `fold_lora_into_sushi_pack`.
2. **Hard `regressions == 0` Pareto WiSE-FT Gate (`Stage A` Unsealed Dev -> `Stage B` Sealed Holdout)**:
   - Canonical kernel + dispatch SHA-256 deduplication (`0` phantom timing regressions when Stock
     and Candidate emit functionally identical whitespace/comment-stripped kernels).
   - Joint Palindromic-ABBA 95% CI tie-breaker support near speedup margins (`1.15x`).
   - Explicit `pass_to_cap` (`finish_reason == "length"`) truncation guard (`cand <= stock`).
   - Strict `hard_regressions == 0` across BOTH `k=1` greedy AND `k=4 + 1T repair` on every domain
     slice, failing closed back to `alpha = 0.0` (`Stock`) if no `alpha > 0` achieves `wins >= 1`
     with `0` hard regressions.
3. **7-Suite (`>= 136`-Task) Multi-Language Decontamination Firewall**:
   - Blocks `DO_NOT_TRAIN_HOLDOUT.json` / `comparative_eval_*` / `comparative_scored` ancestor paths,
     enforces `>= 136` protected tasks when verifying against the 7-suite registry, screens clean
     problem statements through `eval_guard.Guard`, bans C/Metal/Rust/Zig/MIL primary symbols and
     8-gram containment (`> 0.25` synthetic / `> 0.35` repo), and blocks C++20 capture-lambda or
     unguarded Metal-4 header bleed inside Metal 3.1 `.metal` shaders.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
from typing import Any

import numpy as np

from .eval_guard import Guard
from .xray_ir import (
    SEALED_EVAL_IDS,
    _code_tokens_for_ngram,
    code_8gram_containment,
    extract_primary_symbols,
)


def canonical_task_stem(task_id: str) -> str:
    """Normalize task IDs (stripping turn/sample/arm suffixes) for stem-collision detection."""
    s = str(task_id or "").strip().lower()
    s = re.sub(r"^(?:kbench|lcb|task|bench|eval|val|train)[_:-]+", "", s)
    s = re.sub(r"(?:_turn\d+|_t\d+|_s\d+|_k\d+|_repair|_v\d+)$", "", s)
    return s


def build_protected_8gram_set(code_texts: list[str]) -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    for cb in code_texts:
        toks = _code_tokens_for_ngram(cb)
        if len(toks) >= 8:
            for i in range(len(toks) - 7):
                grams.add(tuple(toks[i : i + 8]))
    return grams

_C_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_C_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_PY_LINE_COMMENT_RE = re.compile(r"#[^\n]*")
_WS_RE = re.compile(r"\s+")
_FENCED_CODE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)
_C_METAL_FUNC_SYM_RE = re.compile(
    r"\b(?:kernel|vertex|fragment|inline|static)?\s*"
    r"(?:void|float\d*|half\d*|bfloat\d*|int\d*|uint\d*|size_t|bool)\s+"
    r"([A-Za-z_][A-Za-z0-9_]{4,})\s*\("
)
_CPP_CAPTURE_LAMBDA_RE = re.compile(r"\[(?:=|&|[A-Za-z_][A-Za-z0-9_,\s&=]*)\]\s*\(")
_METAL4_ONLY_TOKEN_RE = re.compile(r"(?:#include\s*<metal_tensor>|MetalPerformancePrimitives\.h|\bmpp::tensor_ops\b|\bmatmul2d\s*<)")

_GENERIC_ALLOWED_SYMBOLS = frozenset({
    "main",
    "kernel_main",
    "reference_kernel",
    "build_mil_program",
    "build_ane_model",
    "run_ane_step",
    "run_hybrid_step",
    "run_benchmark",
    "solve",
    "forward",
    "compute",
    "benchmark",
    "helper",
})

_KBENCH_BOILERPLATE_PREFIXES = (
    "You are an Apple Silicon Metal GPU compiler",
    "Emit one self-contained ```metal fenced block",
    "Optimize the following Apple Silicon",
)


# ---------------------------------------------------------------------------
# Safetensors F32 / F16 / BF16 Reader & Writer for Exact Clean-Stock WiSE-FT
# ---------------------------------------------------------------------------


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def _f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    rounding_bias = ((u32 >> 16) & 1) + 0x7FFF
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def read_safetensors_as_f32(path: Path) -> tuple[dict[str, tuple[np.ndarray, str]], dict[str, Any] | None]:
    """Read safetensors returning `({name: (array_f32, orig_dtype)}, metadata)`."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Truncated safetensors file: {path}")
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    base = 8 + hlen
    tensors: dict[str, tuple[np.ndarray, str]] = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        s, e = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        dt = str(meta["dtype"])
        shape = tuple(int(d) for d in meta["shape"])
        buf = raw[base + s : base + e]
        if dt == "F32":
            arr = np.frombuffer(buf, dtype="<f4").reshape(shape).astype(np.float32).copy()
        elif dt == "F16":
            arr = np.frombuffer(buf, dtype="<f2").reshape(shape).astype(np.float32).copy()
        elif dt == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2").reshape(shape)
            arr = _bf16_u16_to_f32(u16).copy()
        else:
            raise ValueError(f"Unsupported adapter tensor dtype {dt!r} for {k!r} in {path}")
        tensors[k] = (arr, dt)
    return tensors, hdr.get("__metadata__")


def write_safetensors_preserving_dtype(
    path: Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    metadata: dict[str, Any] | None = None,
    *,
    force_f32: bool = False,
) -> str:
    """Write safetensors deterministically (8-byte padded header) and return hex SHA-256."""
    hdr: dict[str, Any] = {}
    if metadata is not None:
        hdr["__metadata__"] = metadata
    chunks: list[bytes] = []
    off = 0
    for k in sorted(tensors.keys()):
        arr_f32, orig_dt = tensors[k]
        dt_out = "F32" if force_f32 else orig_dt
        if dt_out == "F32":
            b = np.ascontiguousarray(arr_f32, dtype="<f4").tobytes()
        elif dt_out == "F16":
            b = np.ascontiguousarray(arr_f32, dtype="<f2").tobytes()
        elif dt_out == "BF16":
            b = np.ascontiguousarray(_f32_to_bf16_u16(arr_f32), dtype="<u2").tobytes()
        else:
            raise ValueError(f"Unsupported output dtype {dt_out!r}")
        hdr[k] = {"dtype": dt_out, "shape": list(arr_f32.shape), "data_offsets": [off, off + len(b)]}
        chunks.append(b)
        off += len(b)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as wf:
        wf.write(struct.pack("<Q", len(hb)))
        wf.write(hb)
        for c in chunks:
            wf.write(c)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_mistral5_clean_stock_fold_scale(
    alpha: float,
    *,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
) -> float:
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"WiSE-FT alpha must be in [0.0, 1.0], got {alpha}")
    if int(lora_rank) <= 0:
        raise ValueError(f"lora_rank must be >= 1, got {lora_rank}")
    return (float(lora_alpha) / float(lora_rank)) * float(alpha)


def export_clean_stock_wiseft_qwen4_lora(
    src_sushi_adapter_dir: Path,
    out_dir: Path,
    alpha: float,
) -> dict[str, Any]:
    """Export Clean-Stock (`0.0`) WiSE-FT `Qwen4-35B-A3B` `sushi_adapter` (`--lora <dir>`) in `< 50 ms`."""
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"WiSE-FT alpha must satisfy 0.0 <= alpha <= 1.0, got {a}")
    src = Path(src_sushi_adapter_dir).resolve()
    dst = Path(out_dir).resolve()
    if src == dst or dst in src.parents:
        raise ValueError("out_dir must differ from and not be an ancestor of src_sushi_adapter_dir")
    st_src = src / "adapter.safetensors"
    cfg_src = src / "adapter_config.json"
    if not st_src.is_file() or not cfg_src.is_file():
        raise FileNotFoundError(f"Missing adapter.safetensors or adapter_config.json in {src}")

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    sqrt_a = math.sqrt(a)
    tensors, meta = read_safetensors_as_f32(dst / "adapter.safetensors")
    scaled: dict[str, tuple[np.ndarray, str]] = {}
    for k, (arr, dt) in tensors.items():
        if k.endswith((".lora_a", ".lora_b", ".lora_a.weight", ".lora_b.weight")):
            scaled[k] = (np.ascontiguousarray(arr * np.float32(sqrt_a), dtype=np.float32), dt)
        else:
            scaled[k] = (np.ascontiguousarray(arr * np.float32(a), dtype=np.float32), dt)

    new_sha = write_safetensors_preserving_dtype(dst / "adapter.safetensors", scaled, meta)
    acfg = json.loads((dst / "adapter_config.json").read_text(encoding="utf-8"))
    if acfg.get("arch") == "mistral5" or "nemochonk" in str(acfg.get("base_model") or acfg.get("base_model_name_or_path") or "").lower():
        acfg.setdefault("lora_round", "trainer")
    acfg["adapter_sha256"] = new_sha
    acfg["wiseft_clean_stock_alpha"] = round(a, 6)
    (dst / "adapter_config.json").write_text(json.dumps(acfg, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "alpha": a, "adapter_dir": str(dst), "adapter_sha256": new_sha, "tensors": len(scaled)}


def export_clean_stock_wiseft_ds1214_loop(
    src_loop_bundle_dir: Path,
    out_dir: Path,
    alpha: float,
    *,
    delta_rms_match: bool | None = None,
) -> dict[str, Any]:
    """Export Clean-Stock (`0.0`) WiSE-FT `sushi-dsv41-loop-v1` bundle without the `alpha^2` `entry.b` bug."""
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"WiSE-FT alpha must satisfy 0.0 <= alpha <= 1.0, got {a}")
    src = Path(src_loop_bundle_dir).resolve()
    dst = Path(out_dir).resolve()
    if src == dst or dst in src.parents:
        raise ValueError("out_dir must differ from and not be an ancestor of src_loop_bundle_dir")
    if not (src / "loop.json").is_file() or not (src / "entry.safetensors").is_file():
        raise FileNotFoundError(f"Missing loop.json or entry.safetensors in {src}")

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    lj = json.loads((dst / "loop.json").read_text(encoding="utf-8"))
    lj["lora_round"] = "sushi"
    lj["wiseft_clean_stock_alpha"] = round(a, 6)
    use_drm = bool(lj.get("delta_rms_match", False)) if delta_rms_match is None else bool(delta_rms_match)
    if a == 0.0:
        if isinstance(lj.get("zero_gates"), dict):
            lj["zero_gates"] = {k: True for k in lj["zero_gates"]}
        elif "zero_gates" in lj:
            lj["zero_gates"] = True
        lj.pop("horizon_cond", None)

    # 1. Exact WorkspaceEntry interpolation against zero-gate Stock (`--zero`):
    #    Keep `.a` and `.b` UNCHANGED (`1.0x`) so `gm * ((concat @ a) @ b)` scales linearly by `alpha`, NEVER `alpha^2`!
    et, emeta = read_safetensors_as_f32(dst / "entry.safetensors")
    et_out: dict[str, tuple[np.ndarray, str]] = {}
    for k, (arr, dt) in et.items():
        if k.endswith(".gs"):
            eff = np.clip(a * np.tanh(arr.astype(np.float64)), -0.999999, 0.999999)
            et_out[k] = (np.arctanh(eff).astype(np.float32), dt)
        elif k.endswith(".gm"):
            if use_drm:
                eff_gm = np.clip(a * np.tanh(arr.astype(np.float64)), -0.999999, 0.999999)
                et_out[k] = (np.arctanh(eff_gm).astype(np.float32), dt)
            else:
                et_out[k] = (np.ascontiguousarray(arr * np.float32(a), dtype=np.float32), dt)
        else:
            # Preserve `.a`, `.b`, norms, etc. intact!
            et_out[k] = (arr, dt)
    entry_sha = write_safetensors_preserving_dtype(dst / "entry.safetensors", et_out, emeta, force_f32=True)
    lj["entry_sha256"] = entry_sha

    # 2. Scale `{core, coda}` `.lora_a` & `.lora_b` by `sqrt(alpha)` (`0.0` SVD truncation error!)
    sqrt_a = math.sqrt(a)
    part_shas: dict[str, str] = {}
    for part in ("core", "coda"):
        ap = dst / part / "adapter.safetensors"
        if not ap.is_file():
            continue
        wt, wmeta = read_safetensors_as_f32(ap)
        wt_out: dict[str, tuple[np.ndarray, str]] = {}
        for k, (arr, dt) in wt.items():
            if k.endswith((".lora_a", ".lora_b")):
                wt_out[k] = (np.ascontiguousarray(arr * np.float32(sqrt_a), dtype=np.float32), dt)
            else:
                wt_out[k] = (np.ascontiguousarray(arr * np.float32(a), dtype=np.float32), dt)
        asha = write_safetensors_preserving_dtype(ap, wt_out, wmeta, force_f32=True)
        part_shas[part] = asha
        ac_p = dst / part / "adapter_config.json"
        if ac_p.is_file():
            ac = json.loads(ac_p.read_text(encoding="utf-8"))
            ac["adapter_sha256"] = asha
            ac_p.write_text(json.dumps(ac, indent=2) + "\n", encoding="utf-8")
        if isinstance(lj.get("adapters"), dict) and isinstance(lj["adapters"].get(part), dict):
            lj["adapters"][part]["adapter_sha256"] = asha

    (dst / "loop.json").write_text(json.dumps(lj, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "alpha": a, "bundle": str(dst), "entry_sha256": entry_sha, "adapter_sha256": part_shas}


# ---------------------------------------------------------------------------
# 7-Suite (`>= 136`-Task) Fail-Closed Decontamination Firewall
# ---------------------------------------------------------------------------


def check_no_holdout_sentinel_in_ancestors(data_path: Path) -> None:
    """Fail closed if `data_path` sits inside any `DO_NOT_TRAIN_HOLDOUT.json` or eval output tree (`Trap 4`)."""
    resolved = Path(data_path).expanduser().resolve()
    bad_dir_prefixes = ("comparative_eval_", "comparative_scored", "v21_model_upgrades_eval")
    for anc in (resolved.parent, *resolved.parents):
        if (anc / "DO_NOT_TRAIN_HOLDOUT.json").is_file():
            raise ValueError(f"BLOCKED training data inside sealed holdout directory: {anc}")
        if any(anc.name.startswith(pref) for pref in bad_dir_prefixes):
            raise ValueError(f"BLOCKED training data inside evaluation output directory: {anc}")


def _extract_clean_text_and_code_blocks(
    record: dict[str, Any],
) -> tuple[str, list[tuple[bool, str, str]]]:
    """Extract boilerplate-stripped problem prose + `(is_supervised_assistant, lang, code)` blocks.

    Decontamination checks (`eval_guard`, `protected_symbols`, `8-gram`) run on 100% of blocks
    (including `role == "assistant", supervise=False` Turn-1 repair drafts!), while Metal output-hygiene
    (`cpp20_capture_lambda`, `unguarded_metal4_header`) runs strictly on `is_supervised_assistant == True` (`[P1-3]`).
    """
    prose_parts: list[str] = []
    code_blocks: list[tuple[bool, str, str]] = []

    msgs = record.get("messages") or record.get("prompt_messages") or []
    if isinstance(msgs, list) and msgs:
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "")
            content = str(m.get("content") or "")
            reasoning = str(m.get("reasoning_content") or m.get("reasoning") or "")
            if role == "system" and any(content.strip().startswith(bp) for bp in _KBENCH_BOILERPLATE_PREFIXES):
                continue
            is_sup_asst = role == "assistant" and (m.get("supervise") is not False)
            for lang, blk in _FENCED_CODE_RE.findall(content):
                code_blocks.append((is_sup_asst, lang.strip().lower(), blk))
            cleaned = _FENCED_CODE_RE.sub(" ", content).strip()
            if cleaned:
                prose_parts.append(cleaned)
            if reasoning.strip():
                for lang, blk in _FENCED_CODE_RE.findall(reasoning):
                    code_blocks.append((False, lang.strip().lower(), blk))
                rclean = _FENCED_CODE_RE.sub(" ", reasoning).strip()
                if rclean:
                    prose_parts.append(rclean)
    else:
        for fld in ("prompt", "user_prompt", "summary", "question", "instruction", "input"):
            val = record.get(fld)
            if isinstance(val, str) and val.strip():
                for lang, blk in _FENCED_CODE_RE.findall(val):
                    code_blocks.append((False, lang.strip().lower(), blk))
                prose_parts.append(_FENCED_CODE_RE.sub(" ", val).strip())
        for fld in ("reference", "completion", "response", "code"):
            val = record.get(fld)
            if isinstance(val, str) and val.strip():
                fenced = _FENCED_CODE_RE.findall(val)
                if fenced:
                    for lang, blk in fenced:
                        code_blocks.append((True, lang.strip().lower(), blk))
                elif fld == "code" or any(
                    tok in val
                    for tok in ("kernel void", "#include", "#import", "def ", "fn ", "struct ")
                ):
                    code_blocks.append((True, "", val))
                prose_parts.append(_FENCED_CODE_RE.sub(" ", val).strip())

    for code_fld in ("reference_champion_code", "reference_code", "baseline_code", "starter_code", "metal_source", "c_source"):
        cval = record.get(code_fld)
        if isinstance(cval, str) and cval.strip():
            code_blocks.append((False, "", cval))

    return "\n".join(prose_parts), code_blocks


def _extract_all_code_symbols(code_text: str) -> set[str]:
    syms = set(extract_primary_symbols(code_text))
    for m in _C_METAL_FUNC_SYM_RE.finditer(code_text):
        syms.add(m.group(1))
    return {s for s in syms if len(s) >= 5 and s.lower() not in _GENERIC_ALLOWED_SYMBOLS}


def _strip_shared_multitask_14gram_boilerplate(
    records_with_prose: list[tuple[str, str, str]],
) -> list[tuple[str, str]]:
    """Strip 14-word harness/SDK instruction spans shared verbatim across >=2 distinct task families.

    Question-unique spans (occurring in only 1 task/family) are 100% preserved for `eval_guard.Guard`,
    while multi-task SDK cheat-sheets (e.g. Metal 4 `tensor_inline` axis-order note or `kbench` output
    format instructions repeated verbatim across unrelated tasks) do not trigger false positives.
    """
    from .eval_guard import words

    span_families: dict[tuple[str, ...], set[str]] = {}
    tokenized: list[tuple[str, str, list[str]]] = []
    for tid, fam, prose in records_with_prose:
        toks = list(words(prose))
        tokenized.append((tid, fam, toks))
        if len(toks) >= 14:
            seen_local = {tuple(toks[i : i + 14]) for i in range(len(toks) - 13)}
            for sp14 in seen_local:
                span_families.setdefault(sp14, set()).add(fam)

    shared_14 = {sp14 for sp14, fams in span_families.items() if len(fams) >= 2}
    if not shared_14:
        return [(tid, " ".join(toks)) for tid, _fam, toks in tokenized]

    out: list[tuple[str, str]] = []
    for tid, _fam, toks in tokenized:
        if len(toks) < 14:
            out.append((tid, " ".join(toks)))
            continue
        drop_mask = [False] * len(toks)
        for i in range(len(toks) - 13):
            if tuple(toks[i : i + 14]) in shared_14:
                for j in range(i, i + 14):
                    drop_mask[j] = True
        kept = [tok for tok, drop in zip(toks, drop_mask) if not drop]
        out.append((tid, " ".join(kept)))
    return out


def verify_zero_regression_training_corpus(
    train_rows: list[dict[str, Any]],
    protected_suite_paths: list[Path],
    *,
    min_protected_tasks: int = 136,
    max_synthetic_8gram: float = 0.25,
    max_repo_8gram: float = 0.35,
    train_path_for_sentinel_check: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed 4-layer decontamination & Metal-ISA hygiene check across all 7 protected suites."""
    if train_path_for_sentinel_check is not None:
        check_no_holdout_sentinel_in_ancestors(train_path_for_sentinel_check)

    protected_records: list[dict[str, Any]] = []
    protected_stems: set[str] = {canonical_task_stem(tid) for tid in SEALED_EVAL_IDS}
    protected_symbols: set[str] = set()
    protected_code_blocks: list[str] = []
    raw_guard_prose: list[tuple[str, str, str]] = []

    for sp in protected_suite_paths:
        p = Path(sp).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Missing required protected holdout suite file: {p}")
        for idx_ln, ln in enumerate(p.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            rec = json.loads(ln)
            protected_records.append(rec)
            tid = str(rec.get("task_id") or rec.get("id") or f"{p.stem}_{idx_ln}")
            fam = canonical_task_stem(str(rec.get("family") or tid))
            protected_stems.add(canonical_task_stem(tid))
            fn_explicit = str(rec.get("function_name") or "").strip()
            if len(fn_explicit) >= 5 and fn_explicit.lower() not in _GENERIC_ALLOWED_SYMBOLS:
                protected_symbols.add(fn_explicit)
            prose, cblocks = _extract_clean_text_and_code_blocks(rec)
            for _is_sup, _lang, cb in cblocks:
                protected_symbols.update(_extract_all_code_symbols(cb))
                protected_code_blocks.append(cb)
            raw_guard_prose.append((tid, fam, prose))

    if len(protected_records) < int(min_protected_tasks):
        raise ValueError(
            f"Protected holdout registry loaded only {len(protected_records)} tasks "
            f"(< required min_protected_tasks={min_protected_tasks}); refusing partial screen!"
        )

    stripped_guard_prose = _strip_shared_multitask_14gram_boilerplate(raw_guard_prose)
    guard_rows = [
        {"question_id": tid, "question_content": q_txt}
        for tid, q_txt in stripped_guard_prose
        if len(q_txt.split()) >= 5
    ]
    guard = Guard(guard_rows)
    gram_set = build_protected_8gram_set(protected_code_blocks)

    max_8g_seen = 0.0
    violations: list[dict[str, Any]] = []

    for r_i, row in enumerate(train_rows):
        rid = str(row.get("task_id") or row.get("id") or f"row_{r_i}")
        rstem = canonical_task_stem(rid)
        if rstem in protected_stems:
            violations.append({"row_id": rid, "reason": f"task_id stem collision ({rstem})"})
            continue

        prose, cblocks = _extract_clean_text_and_code_blocks(row)
        # 1. Question-unique lexical / paraphrase / identifier Guard check across all 136+ tasks
        try:
            guard.check({"id": rid, "prompt": prose}, f"row[{r_i}]({rid})")
        except Exception as exc:
            violations.append({"row_id": rid, "reason": "eval_guard_hit", "detail": str(exc)})
            continue

        # 2. Primary C/Metal/Rust/Zig/MIL symbol check + 8-gram code containment
        is_repo = str(row.get("trace_kind") or "").startswith("repo_")
        cap_8g = max_repo_8gram if is_repo else max_synthetic_8gram
        domain = str(row.get("domain") or row.get("xray_domain") or "").strip().lower()

        row_bad = False
        for is_sup_asst, lang, cb in cblocks:
            if lang == "json":
                continue
            sym_overlap = _extract_all_code_symbols(cb) & protected_symbols
            if sym_overlap:
                violations.append({"row_id": rid, "reason": f"protected_symbol_overlap:{sorted(sym_overlap)[:3]}"})
                row_bad = True
                break
            ov_8g = float(code_8gram_containment(cb, gram_set))
            max_8g_seen = max(max_8g_seen, ov_8g)
            if ov_8g > cap_8g:
                violations.append({"row_id": rid, "reason": f"8gram={ov_8g:.4f}>{cap_8g}"})
                row_bad = True
                break

            # 3. Trap 3: Cross-language C++20 capture-lambda & unguarded Metal-4 header bleed on SUPERVISED assistant outputs
            is_metal_block = lang in ("metal", "msl") or (not lang and domain.startswith("metal"))
            if is_sup_asst and is_metal_block:
                no_comments = _C_LINE_COMMENT_RE.sub("", _C_BLOCK_COMMENT_RE.sub("", cb))
                if _CPP_CAPTURE_LAMBDA_RE.search(no_comments):
                    violations.append({"row_id": rid, "reason": "cpp20_capture_lambda_in_metal_shader"})
                    row_bad = True
                    break
                if domain == "metal3_msl" and _METAL4_ONLY_TOKEN_RE.search(no_comments):
                    violations.append({"row_id": rid, "reason": "unguarded_metal4_header_in_metal3_msl"})
                    row_bad = True
                    break
        if row_bad:
            continue

    if violations:
        raise ValueError(
            f"Zero-Regression Decontamination Firewall blocked {len(violations)}/{len(train_rows)} rows: "
            f"{json.dumps(violations[:5])}"
        )

    return {
        "ok": True,
        "train_rows_verified": len(train_rows),
        "protected_tasks_screened": len(protected_records),
        "protected_suites_screened": len(protected_suite_paths),
        "max_code_8gram_containment": round(max_8g_seen, 4),
        "violations": 0,
    }


# ---------------------------------------------------------------------------
# Hard `regressions == 0` Pareto WiSE-FT Promotion Gate
# ---------------------------------------------------------------------------


_LEX_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|'
    r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?[A-Za-z0-9_]*|"
    r"==|!=|<=|>=|<<|>>|&&|\|\||\+\+|--|->|::|\[\[|\]\]|[^\s]"
)


def canonical_kernel_fingerprint(code_text: str, dispatch_json: Any = None) -> str:
    """Whitespace- & comment-invariant lexical SHA-256 over `(kernel_code, dispatch_json)` (`Edge Case A.1`)."""
    txt = str(code_text or "")
    txt = _C_BLOCK_COMMENT_RE.sub(" ", txt)
    txt = _C_LINE_COMMENT_RE.sub(" ", txt)
    # Only strip Python-style `#` line comments; preserve C/Metal/ObjC preprocessor lines,
    # macro continuations (`\`), stringification (`#x`), and token-pasting (`a##b`).
    is_c_family = bool(
        re.search(
            r"(?:#\s*(?:include|import|define|undef|ifdef|ifndef|if|elif|else|endif|pragma|error)\b|\bkernel\s+void\b)",
            txt,
        )
    )
    cleaned_lines: list[str] = []
    in_macro_cont = False
    for ln in txt.splitlines():
        s = ln.lstrip()
        is_pp = in_macro_cont or (
            s.startswith("#")
            and bool(
                re.match(
                    r"^#\s*(?:include|import|define|undef|ifdef|ifndef|if|elif|else|endif|pragma|error)\b",
                    s,
                )
            )
        )
        if is_pp:
            cleaned_lines.append(s)
            in_macro_cont = ln.rstrip().endswith("\\")
        elif is_c_family:
            cleaned_lines.append(ln)
            in_macro_cont = False
        else:
            cleaned_lines.append(_PY_LINE_COMMENT_RE.sub(" ", ln))
            in_macro_cont = False
    tokens = _LEX_TOKEN_RE.findall("\n".join(cleaned_lines))
    if not tokens:
        return ""
    norm_code = " ".join(tokens)
    disp_str = (
        json.dumps(dispatch_json, sort_keys=True, separators=(",", ":"))
        if dispatch_json is not None
        else ""
    )
    return hashlib.sha256(f"{norm_code}\n---\n{disp_str}".encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TaskOutcome:
    """Standardized per-task evaluation record for Stock vs Candidate comparison."""

    task_id: str
    domain_slice: str = "default"
    k1_compile_ok: bool = False
    k1_correct: bool = False
    k1_verified_fast: bool = False
    k1_pass_to_cap: bool = False
    k1_parse_error: bool = False
    k1_speedup_x: float = 0.0
    k1_kernel_sha256: str = ""
    k4_compile_ok: bool = False
    k4_correct: bool = False
    k4_verified_fast: bool = False
    k4_pass_to_cap: bool = False
    k4_parse_error: bool = False
    k4_speedup_x: float = 0.0
    k4_kernel_sha256: str = ""
    # Separate per-tier Joint-ABBA 95% CI bounds for `cand_speedup / stock_speedup`.
    # Non-inferiority requires the LOWER bound (`>= 0.97`), never the upper bound.
    k1_joint_abba_lower_95_ratio: float | None = None
    k4_joint_abba_lower_95_ratio: float | None = None
    k1_joint_abba_upper_95_ratio: float | None = None  # Deprecated; ignored by non-inferiority gate
    k4_joint_abba_upper_95_ratio: float | None = None  # Deprecated; ignored by non-inferiority gate


def _resolve_paired_verified_fast_and_speedup(
    stock_fast: bool,
    stock_correct: bool,
    stock_sp: float,
    stock_sha: str,
    cand_fast: bool,
    cand_correct: bool,
    cand_sp: float,
    cand_sha: str,
    *,
    margin: float,
    joint_lower_95_ratio: float | None = None,
    joint_upper_95_ratio: float | None = None,  # Deprecated; never used to waive regressions
) -> tuple[bool, float, bool]:
    """Return `(effective_cand_fast, effective_cand_sp, is_speed_regression)` with phantom-jitter protection."""
    del joint_upper_95_ratio
    # 1. Identical normalized kernel + dispatch -> bind exact Stock speedup (`0` phantom timing regression!)
    if stock_sha and cand_sha and stock_sha == cand_sha and stock_correct and cand_correct:
        return stock_fast, stock_sp, False

    if not stock_fast:
        return cand_fast, cand_sp, False

    # Stock was `verified_fast`; if Candidate is not even `0`-ULP correct, caller counts a correctness regression.
    if not cand_correct:
        return False, cand_sp, False

    if cand_fast and cand_sp >= margin:
        if float(cand_sp) < 0.85 * float(stock_sp):
            return True, float(cand_sp), True
        return True, cand_sp, False

    # Candidate is `0`-ULP `correct` while Stock was `verified_fast` (`>= margin`):
    # Enforce `Edge Case A.2` noise-band floor (`cand_sp >= 0.90 * min(stock_sp, margin)` and `>= 0.90 * stock_sp`)
    # and require the LOWER 95% CI bound `>= 0.97` (never the upper bound!).
    noise_floor = max(0.90 * min(float(stock_sp), float(margin)), 0.90 * float(stock_sp))
    if joint_lower_95_ratio is not None and float(cand_sp) >= noise_floor:
        if float(joint_lower_95_ratio) >= 0.97:
            return True, float(cand_sp), False
        return False, float(cand_sp), True

    return False, float(cand_sp), True


def evaluate_zero_regression_pareto_gate(
    stock_outcomes: dict[str, TaskOutcome],
    cand_outcomes: dict[str, TaskOutcome],
    *,
    speedup_margin: float = 1.15,
    require_strict_win: bool = True,
) -> dict[str, Any]:
    """Compare Candidate against Stock with fail-closed `hard_regressions == 0` accounting."""
    missing = sorted(set(stock_outcomes.keys()) - set(cand_outcomes.keys()))
    if missing:
        raise ValueError(f"Candidate missing {len(missing)} tasks present in Stock: {missing[:5]}")

    k1_regressions: list[dict[str, Any]] = []
    k4_regressions: list[dict[str, Any]] = []
    k1_wins: list[str] = []
    k4_wins: list[str] = []
    slice_regressions: dict[str, int] = {}

    stock_k1_fast = 0
    cand_k1_fast = 0
    stock_k4_fast = 0
    cand_k4_fast = 0
    stock_caps = 0
    cand_caps = 0
    stock_parse_errs = 0
    cand_parse_errs = 0

    stock_fleet_logs: list[float] = []
    cand_fleet_logs: list[float] = []

    for tid in sorted(stock_outcomes.keys()):
        st = stock_outcomes[tid]
        ca = cand_outcomes[tid]
        sl = st.domain_slice or "default"
        slice_regressions.setdefault(sl, 0)

        stock_caps += int(bool(st.k1_pass_to_cap)) + int(bool(st.k4_pass_to_cap))
        cand_caps += int(bool(ca.k1_pass_to_cap)) + int(bool(ca.k4_pass_to_cap))
        stock_parse_errs += int(bool(st.k1_parse_error)) + int(bool(st.k4_parse_error))
        cand_parse_errs += int(bool(ca.k1_parse_error)) + int(bool(ca.k4_parse_error))

        # --- Tier 1: Pass@1 (`k=1` greedy) ---
        eff_k1_fast, eff_k1_sp, k1_sp_reg = _resolve_paired_verified_fast_and_speedup(
            st.k1_verified_fast,
            st.k1_correct,
            st.k1_speedup_x,
            st.k1_kernel_sha256,
            ca.k1_verified_fast,
            ca.k1_correct,
            ca.k1_speedup_x,
            ca.k1_kernel_sha256,
            margin=speedup_margin,
            joint_lower_95_ratio=ca.k1_joint_abba_lower_95_ratio,
        )
        stock_k1_fast += int(bool(st.k1_verified_fast))
        cand_k1_fast += int(bool(eff_k1_fast))

        k1_reg_reason: str | None = None
        if st.k1_verified_fast and not ca.k1_correct:
            k1_reg_reason = "k1_verified_fast_to_incorrect_or_compile_fail"
        elif k1_sp_reg:
            k1_reg_reason = f"k1_verified_fast_speed_drop({st.k1_speedup_x:.3f}x->{eff_k1_sp:.3f}x)"
        elif st.k1_correct and not ca.k1_correct:
            k1_reg_reason = "k1_correct_to_non_correct"
        elif st.k1_compile_ok and not ca.k1_compile_ok:
            k1_reg_reason = "k1_compile_ok_to_compile_or_parse_fail"

        if k1_reg_reason is not None:
            k1_regressions.append({"task_id": tid, "slice": sl, "reason": k1_reg_reason})
            slice_regressions[sl] += 1
        elif eff_k1_fast and not st.k1_verified_fast:
            k1_wins.append(tid)

        # --- Tier 2: `k=4 + 1T repair` ---
        eff_k4_fast, eff_k4_sp, k4_sp_reg = _resolve_paired_verified_fast_and_speedup(
            st.k4_verified_fast,
            st.k4_correct,
            st.k4_speedup_x,
            st.k4_kernel_sha256,
            ca.k4_verified_fast,
            ca.k4_correct,
            ca.k4_speedup_x,
            ca.k4_kernel_sha256,
            margin=speedup_margin,
            joint_lower_95_ratio=ca.k4_joint_abba_lower_95_ratio,
        )
        stock_k4_fast += int(bool(st.k4_verified_fast))
        cand_k4_fast += int(bool(eff_k4_fast))

        k4_reg_reason: str | None = None
        if st.k4_verified_fast and not ca.k4_correct:
            k4_reg_reason = "k4_verified_fast_to_incorrect_or_compile_fail"
        elif k4_sp_reg:
            k4_reg_reason = f"k4_verified_fast_speed_drop({st.k4_speedup_x:.3f}x->{eff_k4_sp:.3f}x)"
        elif st.k4_correct and not ca.k4_correct:
            k4_reg_reason = "k4_correct_to_non_correct"
        elif st.k4_compile_ok and not ca.k4_compile_ok:
            k4_reg_reason = "k4_compile_ok_to_compile_or_parse_fail"

        if k4_reg_reason is not None:
            k4_regressions.append({"task_id": tid, "slice": sl, "reason": k4_reg_reason})
            slice_regressions[sl] += 1
        elif eff_k4_fast and not st.k4_verified_fast:
            k4_wins.append(tid)

        st_eff = st.k4_speedup_x if (st.k4_verified_fast and st.k4_speedup_x > 1.0) else 1.0
        ca_eff = eff_k4_sp if (eff_k4_fast and eff_k4_sp > 1.0) else 1.0
        stock_fleet_logs.append(math.log(max(1.0, st_eff)))
        cand_fleet_logs.append(math.log(max(1.0, ca_eff)))

    stock_geomean = math.exp(sum(stock_fleet_logs) / max(1, len(stock_fleet_logs)))
    cand_geomean = math.exp(sum(cand_fleet_logs) / max(1, len(cand_fleet_logs)))

    hard_reg_total = len(k1_regressions) + len(k4_regressions)
    cap_ok = cand_caps <= stock_caps
    parse_ok = cand_parse_errs <= stock_parse_errs
    total_wins = len(set(k1_wins) | set(k4_wins))
    strictly_better = (
        (total_wins >= 1 and cand_geomean >= stock_geomean)
        or (cand_k4_fast >= stock_k4_fast and cand_k1_fast >= stock_k1_fast and cand_geomean > stock_geomean * 1.02)
    )
    passed_gate = (
        hard_reg_total == 0
        and cap_ok
        and parse_ok
        and (strictly_better if require_strict_win else True)
    )

    return {
        "passed_gate": bool(passed_gate),
        "total_tasks": len(stock_outcomes),
        "hard_regressions_total": hard_reg_total,
        "k1_regressions": k1_regressions,
        "k4_regressions": k4_regressions,
        "slice_regressions": slice_regressions,
        "k1_wins": k1_wins,
        "k4_wins": k4_wins,
        "unique_task_wins": total_wins,
        "stock_k1_verified_fast": stock_k1_fast,
        "cand_k1_verified_fast": cand_k1_fast,
        "stock_k4_verified_fast": stock_k4_fast,
        "cand_k4_verified_fast": cand_k4_fast,
        "stock_pass_to_cap": stock_caps,
        "cand_pass_to_cap": cand_caps,
        "cap_guard_ok": cap_ok,
        "stock_parse_errors": stock_parse_errs,
        "cand_parse_errors": cand_parse_errs,
        "parse_guard_ok": parse_ok,
        "stock_fleet_geomean_speedup_x": round(stock_geomean, 4),
        "cand_fleet_geomean_speedup_x": round(cand_geomean, 4),
    }


def select_pareto_optimal_wiseft_alpha(
    stock_outcomes: dict[str, TaskOutcome],
    alpha_to_outcomes: dict[float, dict[str, TaskOutcome]],
    *,
    speedup_margin: float = 1.15,
) -> dict[str, Any]:
    """Select the Pareto-optimal `alpha* > 0` with `0` hard regressions, or fail closed to `0.0` (Stock)."""
    evals: dict[str, dict[str, Any]] = {}
    feasible: list[tuple[tuple[int, int, float, int, float], float]] = []

    for alpha in sorted(alpha_to_outcomes.keys()):
        a_f = float(alpha)
        if a_f <= 0.0:
            continue
        rep = evaluate_zero_regression_pareto_gate(
            stock_outcomes,
            alpha_to_outcomes[alpha],
            speedup_margin=speedup_margin,
            require_strict_win=True,
        )
        evals[f"{a_f:.4f}"] = rep
        if rep["passed_gate"]:
            rank_key = (
                int(rep["cand_k4_verified_fast"]),
                int(rep["cand_k1_verified_fast"]),
                round(float(rep["cand_fleet_geomean_speedup_x"]), 6),
                int(rep["unique_task_wins"]),
                -abs(a_f - 0.35),  # Tie-break toward conservative Stock-preserving interpolation
            )
            feasible.append((rank_key, a_f))

    if not feasible:
        return {
            "promoted": False,
            "selected_alpha": 0.0,
            "fallback_to_stock": True,
            "reason": "No WiSE-FT alpha > 0 achieved 0 hard regressions with a strict win over Stock",
            "alpha_reports": evals,
        }

    feasible.sort(key=lambda item: item[0], reverse=True)
    best_alpha = feasible[0][1]
    return {
        "promoted": True,
        "selected_alpha": best_alpha,
        "fallback_to_stock": False,
        "winner_report": evals[f"{best_alpha:.4f}"],
        "alpha_reports": evals,
    }
