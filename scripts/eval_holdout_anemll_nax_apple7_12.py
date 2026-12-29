#!/usr/bin/env python3
"""Executable `$0.00` Local-Only Evaluator & Silicon Scorer for `benchmarks/holdout_anemll_nax_apple7_12/holdout_anemll_nax_apple7_12.jsonl`.

Supports:
  - `--api-base http://127.0.0.1:18422/v1 --model <served_model>`: Evaluates a locally served `Sushi` / `mlx-serve`
    adapter (`Mistral 5 Nano (95B-A7B)` or `DeepSeek-V4.1-Flash-1214`) with `k = 1..8` rollouts (`max_tokens = 8192`),
    task-level resume caching on `rollouts.jsonl`, and `DO_NOT_TRAIN_HOLDOUT.json` sentinel protection.
  - `--score-host <apple9_or_apple10_host>`: Scores all 12 tasks (`4` Metal 4.0 MPP/NAX, `5` Metal 3.1 cross-gen,
    `3` ARM64 CPU in `C11`, `Safe Rust`, `C++20`) across `canary_1x1x1`, `ragged_prime`, and 5-round Palindromic ABBA,
    writing `holdout12_summary.json` with `scaling_curve`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from prepare_stage5_anemll_nax_both_adapters import assert_local_endpoint_only  # noqa: E402

CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)
JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def write_holdout_sentinel(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".metadata_never_index").touch()
    (out_dir / "DO_NOT_TRAIN_HOLDOUT.json").write_text(
        json.dumps(
            {
                "benchmark_holdout_do_not_train": True,
                "suite": "holdout_anemll_nax_apple7_12",
                "policy": "SEALED_EVALUATION_OUTPUTS_NEVER_INGEST_INTO_TRAINING",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def strip_inline_think(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    for o_tag, c_tag in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
        while o_tag in txt:
            i0 = txt.find(o_tag)
            i1 = txt.find(c_tag, i0 + len(o_tag))
            if i1 >= 0:
                txt = (txt[:i0] + "\n" + txt[i1 + len(c_tag) :]).strip()
            else:
                idx = txt.find("```", i0)
                txt = (txt[:i0] + "\n" + (txt[idx:] if idx >= 0 else "")).strip()
                break
    return txt


def extract_candidate_code_and_dispatch(answer_text: str, is_metal: bool) -> tuple[str, dict[str, Any]]:
    vis = strip_inline_think(answer_text)
    fences = [(tag.strip().lower(), body.strip()) for tag, body in CODE_FENCE_RE.findall(vis)]
    code_blocks = [b for tag, b in fences if tag not in ("json", "jsonl", "tuning", "text", "txt", "stderr") and b]
    if not code_blocks:
        raise ValueError("Missing code fence in assistant response")
    disp: dict[str, Any] = {}
    if is_metal:
        jm = JSON_FENCE_RE.findall(vis)
        if not jm:
            raise ValueError("Missing ```json``` dispatch block for Metal kernel")
        disp = json.loads(jm[-1].strip())
    return code_blocks[-1], disp


def generate_k_candidates(
    *,
    api_base: str,
    model: str,
    prompt_messages: list[dict[str, str]],
    k: int,
    max_tokens: int = 10240,
) -> list[dict[str, Any]]:
    temps = [0.0] + [round(0.15 + 0.10 * i, 2) for i in range(max(0, k - 1))]
    outputs: list[dict[str, Any]] = []
    for idx, temp in enumerate(temps[:k]):
        body = {
            "model": model,
            "messages": prompt_messages,
            "temperature": temp,
            "top_p": 1.0 if temp == 0.0 else 0.95,
            "seed": 1214 + idx,
            "max_tokens": max_tokens,
            "reasoning_budget_tokens": 1536,
        }
        t0 = time.monotonic()
        last_exc: Exception | None = None
        data: dict[str, Any] = {}
        for attempt in range(4):
            req = urllib.request.Request(
                api_base.rstrip("/") + "/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=900.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                last_exc = None
                break
            except (TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(2.0 * (attempt + 1))
        if last_exc is not None:
            raise last_exc
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        outputs.append({
            "sample_idx": idx,
            "temperature": temp,
            "wall_s": round(time.monotonic() - t0, 3),
            "finish_reason": str(choice.get("finish_reason") or "stop"),
            "content": str(msg.get("content") or ""),
            "reasoning_content": str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
        })
    return outputs


REMOTE_HOLDOUT12_SCORER_PY = r'''#!/usr/bin/env python3
from __future__ import annotations
import glob, json, os, plistlib, re, statistics, subprocess, sys, tempfile
from pathlib import Path

os.environ["PATH"] = (
    f"/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:/usr/local/bin:"
    f"{Path.home() / '.cargo/bin'}:{Path.home() / '.local/bin'}:{os.environ.get('PATH', '')}"
)
if Path("/Applications/Xcode.app/Contents/Developer").is_dir():
    os.environ["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
    _xcode_sdk = Path("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk")
    if _xcode_sdk.is_dir():
        os.environ["SDKROOT"] = str(_xcode_sdk)
    else:
        os.environ.pop("SDKROOT", None)
plists = sorted(glob.glob("/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/ToolchainInfo.plist"))
if plists:
    tc = plistlib.loads(Path(plists[-1]).read_bytes())["Identifier"]
    os.environ["TOOLCHAINS"] = f"{tc} com.apple.dt.toolchain.XcodeDefault"

XRAY_REPO = Path(sys.argv[1]).resolve()
if not (XRAY_REPO / "src" / "metal_xray").is_dir():
    for cand in (
        Path("/tmp/xray_verify_repo"),
        Path("/tmp/metal_xray_ane_eval"),
        Path.home() / "experiments" / "metal-xray-ane",
        Path.home() / "experiments" / "metal-xray",
        Path("/Users/jasontitus/experiments/metal-xray"),
    ):
        if (cand / "src" / "metal_xray").is_dir():
            XRAY_REPO = cand.resolve()
            break
PAYLOAD_P = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(XRAY_REPO / "src"))
from metal_xray.autotuner import build_local_runner_binary, run_probe_local

def ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // max(int(b), 1)

def eval_grid_expr(expr, env_d: dict, fallback: int = 1) -> int:
    if isinstance(expr, (int, float)):
        return max(1, int(expr))
    s = str(expr).strip()
    if not s:
        return max(1, fallback)
    if s.isdigit():
        return max(1, int(s))
    s_clean = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s_clean = re.sub(r"(?<![/])/(?![/])", "//", s_clean)
    ns = {"__builtins__": {}, "ceil_div": ceil_div, "min": min, "max": max, **env_d}
    try:
        return max(1, int(eval(s_clean, ns, {})))
    except Exception:
        return max(1, fallback)

def shape_aliases(kind: str, sh: dict) -> dict:
    d = dict(sh)
    if kind == "hld_i8_lowrank_down":
        d.update({"T": sh["M"], "D": sh["N"], "R": sh["K"]})
    elif kind == "hld_i8_qkt":
        d.update({"Tq": sh["M"], "Tk": sh["N"], "Dh": sh["K"]})
    elif kind == "hld_f16_dual_geglu":
        d.update({"H": sh["N"]})
    elif kind == "hld_vq2d_gemv" and "K2" in sh:
        d.update({"K_pairs": sh["K2"], "K": sh["K2"]})
    elif kind == "hld_spec_verify_indirect":
        d.update({"kv_tiles": sh["KV"]})
    elif kind == "hld_kv8_gqa_decode":
        d.update({"gqa": sh["GQA"]})
    return d

def compute_base_grid_threads(fn_tag: str, sh: dict):
    M, N, H, D, V, Hq = int(sh.get("M", 1)), int(sh.get("N", 1)), int(sh.get("H", 1)), int(sh.get("D", 1)), int(sh.get("V", 1)), int(sh.get("Hq", 1))
    if fn_tag == "2d_16x16": return [ceil_div(N, 16), ceil_div(M, 16), 1], [16, 16, 1]
    if fn_tag == "1d_n64": return [ceil_div(N, 64), 1, 1], [64, 1, 1]
    if fn_tag == "single_tg_32": return [1, 1, 1], [32, 1, 1]
    if fn_tag == "1d_m64": return [ceil_div(M, 64), 1, 1], [64, 1, 1]
    if fn_tag == "1d_hq32": return [ceil_div(Hq, 32), 1, 1], [32, 1, 1]
    raise ValueError(f"Unknown base grid tag: {fn_tag}")

def small_scales(n: int, base: float = 0.0075):
    return [round(base * (0.6 + 0.8 * (((i * 17 + 5) % 31) / 30.0)), 6) for i in range(max(1, n))]

def build_buffers_and_checks(kind: str, sh: dict):
    if kind == "hld_i8_qkt":
        M, N, K = sh["M"], sh["N"], sh["K"]; ng = ceil_div(K, 128)
        return [
            {"binding_index": 0, "size_bytes": M * K, "init": "i8_rand", "seed": 11, "writable": False},
            {"binding_index": 1, "size_bytes": N * K, "init": "i8_rand", "seed": 23, "writable": False},
            {"binding_index": 2, "size_bytes": M * ng * 4, "init": "f32_array", "values": small_scales(M * ng), "writable": False},
            {"binding_index": 3, "size_bytes": N * ng * 4, "init": "f32_array", "values": small_scales(N * ng, 0.0082), "writable": False},
            {"binding_index": 4, "size_bytes": M * N * 2, "init": "zeros", "writable": True},
            {"binding_index": 5, "size_bytes": 12, "init": "u32_array", "values": [M, N, K], "writable": False},
        ], {"check_buffer_index": 4, "check_elements": M * N, "check_dtype": "f16"}
    if kind == "hld_i8_lowrank_down":
        T, D, R = sh["M"], sh["N"], sh["K"]; ng = ceil_div(R, 128)
        return [
            {"binding_index": 0, "size_bytes": T * R, "init": "i8_rand", "seed": 17, "writable": False},
            {"binding_index": 1, "size_bytes": D * R, "init": "i8_rand", "seed": 31, "writable": False},
            {"binding_index": 2, "size_bytes": T * ng * 4, "init": "f32_array", "values": small_scales(T * ng), "writable": False},
            {"binding_index": 3, "size_bytes": D * ng * 4, "init": "f32_array", "values": small_scales(D * ng), "writable": False},
            {"binding_index": 4, "size_bytes": D * 2, "init": "f16_rand", "seed": 43, "writable": False},
            {"binding_index": 5, "size_bytes": T * D * 2, "init": "f16_rand", "seed": 59, "writable": False},
            {"binding_index": 6, "size_bytes": T * D * 2, "init": "zeros", "writable": True},
            {"binding_index": 7, "size_bytes": 12, "init": "u32_array", "values": [T, D, R], "writable": False},
        ], {"check_buffer_index": 6, "check_elements": T * D, "check_dtype": "f16"}
    if kind == "hld_f16_dual_geglu":
        M, H, K = sh["M"], sh["N"], sh["K"]
        return [
            {"binding_index": 0, "size_bytes": M * K * 2, "init": "f16_rand", "seed": 19, "scale": 0.15, "writable": False},
            {"binding_index": 1, "size_bytes": H * K * 2, "init": "f16_rand", "seed": 37, "scale": 0.15, "writable": False},
            {"binding_index": 2, "size_bytes": H * K * 2, "init": "f16_rand", "seed": 53, "scale": 0.15, "writable": False},
            {"binding_index": 3, "size_bytes": M * H * 2, "init": "zeros", "writable": True},
            {"binding_index": 4, "size_bytes": 12, "init": "u32_array", "values": [M, H, K], "writable": False},
        ], {"check_buffer_index": 3, "check_elements": M * H, "check_dtype": "f16"}
    if kind == "hld_i8_expert_down":
        M, N, K = sh["M"], sh["N"], sh["K"]; ng = ceil_div(K, 128)
        return [
            {"binding_index": 0, "size_bytes": M * K, "init": "i8_rand", "seed": 21, "writable": False},
            {"binding_index": 1, "size_bytes": N * K, "init": "i8_rand", "seed": 33, "writable": False},
            {"binding_index": 2, "size_bytes": M * ng * 4, "init": "f32_array", "values": small_scales(M * ng), "writable": False},
            {"binding_index": 3, "size_bytes": N * ng * 4, "init": "f32_array", "values": small_scales(N * ng), "writable": False},
            {"binding_index": 4, "size_bytes": M * 4, "init": "f32_array", "values": small_scales(M, 0.25), "writable": False},
            {"binding_index": 5, "size_bytes": M * N * 2, "init": "f16_rand", "seed": 61, "writable": False},
            {"binding_index": 6, "size_bytes": M * N * 2, "init": "zeros", "writable": True},
            {"binding_index": 7, "size_bytes": 12, "init": "u32_array", "values": [M, N, K], "writable": False},
        ], {"check_buffer_index": 6, "check_elements": M * N, "check_dtype": "f16"}
    if kind == "hld_q6_gemv":
        N, K = sh["N"], sh["K"]; ng = ceil_div(K, 32); lo_b = ceil_div(K, 2); hi_b = ceil_div(K, 4)
        return [
            {"binding_index": 0, "size_bytes": N * lo_b, "init": "u8_quant", "seed": 17, "writable": False},
            {"binding_index": 1, "size_bytes": N * hi_b, "init": "u8_quant", "seed": 27, "writable": False},
            {"binding_index": 2, "size_bytes": N * ng * 2, "init": "f16_rand", "seed": 37, "scale": 0.03, "writable": False},
            {"binding_index": 3, "size_bytes": K * 2, "init": "f16_rand", "seed": 47, "scale": 0.5, "writable": False},
            {"binding_index": 4, "size_bytes": N * 4, "init": "zeros", "writable": True},
            {"binding_index": 5, "size_bytes": 8, "init": "u32_array", "values": [N, K], "writable": False},
        ], {"check_buffer_index": 4, "check_elements": N, "check_dtype": "f32"}
    if kind == "hld_vq2d_gemv":
        N, K2 = sh["N"], sh["K2"]; ng = ceil_div(K2, 16)
        return [
            {"binding_index": 0, "size_bytes": N * K2, "init": "u8_quant", "seed": 12, "writable": False},
            {"binding_index": 1, "size_bytes": N * K2, "init": "u8_quant", "seed": 22, "writable": False},
            {"binding_index": 2, "size_bytes": N * ng * 2, "init": "f16_rand", "seed": 32, "scale": 0.1, "writable": False},
            {"binding_index": 3, "size_bytes": 2 * K2 * 2, "init": "f16_rand", "seed": 42, "scale": 0.5, "writable": False},
            {"binding_index": 4, "size_bytes": N * 4, "init": "zeros", "writable": True},
            {"binding_index": 5, "size_bytes": 8, "init": "u32_array", "values": [N, K2], "writable": False},
        ], {"check_buffer_index": 4, "check_elements": N, "check_dtype": "f32"}
    if kind == "hld_spec_verify_indirect":
        L, V, KV = sh["L"], sh["V"], sh["KV"]
        return [
            {"binding_index": 0, "size_bytes": L * V * 2, "init": "f16_rand", "seed": 20, "scale": 4.0, "writable": False},
            {"binding_index": 1, "size_bytes": L * 4, "init": "u32_array", "values": [0 for _ in range(L)], "writable": False},
            {"binding_index": 2, "size_bytes": 12, "init": "u32_array", "values": [L, V, KV], "writable": False},
            {"binding_index": 3, "size_bytes": L * 4, "init": "zeros", "writable": True},
            {"binding_index": 4, "size_bytes": 4, "init": "zeros", "writable": True},
            {"binding_index": 5, "size_bytes": 12, "init": "zeros", "writable": True},
        ], {"checks": [{"buffer_index": 3, "elements": L, "dtype": "u32"}, {"buffer_index": 4, "elements": 1, "dtype": "u32"}, {"buffer_index": 5, "elements": 3, "dtype": "u32"}]}
    if kind == "hld_hc3_rmsnorm":
        M, D = sh["M"], sh["D"]
        return [
            {"binding_index": 0, "size_bytes": M * D * 2, "init": "f16_rand", "seed": 41, "writable": False},
            {"binding_index": 1, "size_bytes": M * D * 2, "init": "f16_rand", "seed": 42, "writable": False},
            {"binding_index": 2, "size_bytes": M * D * 2, "init": "f16_rand", "seed": 43, "writable": False},
            {"binding_index": 3, "size_bytes": M * 3 * 4, "init": "f32_rand", "seed": 44, "writable": False},
            {"binding_index": 4, "size_bytes": D * 2, "init": "f16_rand", "seed": 45, "writable": False},
            {"binding_index": 5, "size_bytes": M * D * 2, "init": "zeros", "writable": True},
            {"binding_index": 6, "size_bytes": 8, "init": "u32_array", "values": [M, D], "writable": False},
        ], {"check_buffer_index": 5, "check_elements": M * D, "check_dtype": "f16"}
    if kind == "hld_kv8_gqa_decode":
        Hq, S, D, GQA = sh["Hq"], sh["S"], sh["D"], sh["GQA"]; Hkv = Hq // max(1, GQA); ng = ceil_div(D, 16)
        return [
            {"binding_index": 0, "size_bytes": Hq * D * 2, "init": "f16_rand", "seed": 51, "scale": 0.5, "writable": False},
            {"binding_index": 1, "size_bytes": S * Hkv * D, "init": "i8_rand", "seed": 52, "writable": False},
            {"binding_index": 2, "size_bytes": S * Hkv * ng * 2, "init": "f16_rand", "seed": 53, "scale": 0.01, "writable": False},
            {"binding_index": 3, "size_bytes": S * Hkv * D, "init": "i8_rand", "seed": 54, "writable": False},
            {"binding_index": 4, "size_bytes": S * Hkv * ng * 2, "init": "f16_rand", "seed": 55, "scale": 0.01, "writable": False},
            {"binding_index": 5, "size_bytes": Hq * D * 4, "init": "zeros", "writable": True},
            {"binding_index": 6, "size_bytes": 16, "init": "u32_array", "values": [Hq, S, D, GQA], "writable": False},
        ], {"check_buffer_index": 5, "check_elements": Hq * D, "check_dtype": "f32"}
    raise ValueError(f"Unhandled metal kind: {kind}")

def combine_kernels(blocks, fn_name: str) -> str:
    inc_lines, body_parts = [], []
    for prefix, block in blocks:
        renamed = block
        if prefix:
            renamed = re.sub(rf"\bkernel\s+(?:\[\[[^\]]+\]\]\s*)*void\s+{re.escape(fn_name)}\b", f"kernel void {prefix}{fn_name}", renamed, count=1)
            for st_name in re.findall(r"\bstruct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", renamed):
                renamed = re.sub(rf"\b{re.escape(st_name)}\b", f"{prefix}{st_name}", renamed)
        cur = []
        for ln in renamed.splitlines():
            s = ln.strip()
            if s.startswith("#include") or s.startswith("using namespace"):
                if s not in inc_lines: inc_lines.append(s)
            else:
                cur.append(ln)
        body_parts.append("\n".join(cur))
    return "\n".join(inc_lines) + "\n\n" + "\n\n".join(body_parts) + "\n"

def _norm_3tuple(val, default):
    if val is None:
        return list(default)
    if isinstance(val, (int, float, str)):
        return [val, 1, 1]
    if isinstance(val, dict):
        return [val.get("x", val.get("width", default[0])), val.get("y", val.get("height", 1)), val.get("z", val.get("depth", 1))]
    if isinstance(val, (list, tuple)):
        out = list(val[:3])
        while len(out) < 3:
            out.append(1)
        return out
    return list(default)

def score_one(item: dict) -> dict:
    try:
        if "metal_verify" in item:
            mv = item["metal_verify"]
            fn = item["function_name"]
            comb = combine_kernels([("ref_", item["baseline_code"]), ("", item["candidate_code"])], fn)
            disp = item.get("candidate_dispatch") or {}
            if not isinstance(disp, dict):
                disp = {}
            ct = [int(eval_grid_expr(x, {}, 1)) for x in _norm_3tuple(disp.get("threads"), [128, 1, 1])]
            raw_g = _norm_3tuple(disp.get("grid"), [1, 1, 1])
            sps = []
            for idx_s, sh in enumerate(mv["shapes"]):
                is_b = idx_s >= 2
                bg, bt = compute_base_grid_threads(mv["base_grid_fn"], sh)
                env_d = shape_aliases(mv["kind"], sh)
                cg = [eval_grid_expr(raw_g[i], env_d, 1) for i in range(3)]
                bufs, chk = build_buffers_and_checks(mv["kind"], sh)
                atol_f, rtol_f = float(mv["atol"]), float(mv["rtol"])
                spec = {
                    "mode": "sweep" if is_b else "parity_only",
                    "metal_std": mv["metal_std"],
                    "source": comb,
                    "buffers": bufs,
                    "candidates": [
                        {"label": "baseline", "function_name": f"ref_{fn}", "grid": bg, "threads": bt},
                        {"label": "candidate", "function_name": fn, "grid": cg, "threads": ct[:3]},
                    ],
                    "atol": atol_f, "rtol": rtol_f,
                    "bit_exact": (atol_f == 0.0 and rtol_f == 0.0),
                    "idempotent": True,
                    "repeats_per_cb": 16 if is_b else 1,
                    "warmup": 3 if is_b else 1,
                    **({"abba_rounds": 5} if is_b else {"iters": 1}),
                    **chk,
                }
                res = run_probe_local(spec, require_free_lock=False)
                if not res.get("ok"):
                    return {"status": "compile_error", "error": str(res.get("error") or res)[:600]}
                cmap = {c["label"]: c for c in res.get("results", [])}
                bc, wc = cmap.get("baseline", {}), cmap.get("candidate", {})
                if not wc.get("ok"):
                    return {"status": "compile_error", "error": str(wc.get("error") or wc)[:600]}
                if not (wc.get("parity_ok") and (wc.get("oob_write_count") or 0) == 0 and (wc.get("input_mutated_bytes") or 0) == 0 and (wc.get("unwritten_poison_count") or 0) == 0):
                    return {"status": "incorrect", "error": f"shape={sh['label']} max_diff={wc.get('max_abs_diff')}"}
                if is_b:
                    sps.append(float(bc["median_gpu_us"]) / max(float(wc["median_gpu_us"]), 1e-6))
            return {"status": "correct", "speedup": round(statistics.median(sps), 4)}

        # CPU verification (hld_planar_unpack, hld_rust_kv_gs16, hld_cpp_top2_gate)
        cv = item["cpu_verify"]
        fn, lang, kind = item["function_name"], cv["lang"], cv["kind"]
        base_code, champ_code = item["baseline_code"], item["candidate_code"]
        with tempfile.TemporaryDirectory(prefix="h12_cpu_") as td_s:
            td = Path(td_s)
            bin_p = td / "bench_bin"
            if lang in ("c11", "cpp20"):
                ref_code = re.sub(rf"\b{re.escape(fn)}\s*\(", f"ref_{fn}(", base_code, count=1)
                ext = ".cpp" if lang == "cpp20" else ".c"
                comp = ["clang++", "-std=c++20", "-O3"] if lang == "cpp20" else ["clang", "-std=c11", "-O3"]
                ext_c = 'extern "C" ' if lang == "cpp20" else ""
                # Compile baseline (`ref`) and candidate (`cand`) as SEPARATE translation units so static helper functions never collide!
                ref_tu = td / f"ref{ext}"
                cand_tu = td / f"cand{ext}"
                main_tu = td / f"main{ext}"
                ref_o = td / "ref.o"
                cand_o = td / "cand.o"
                if lang == "cpp20":
                    ref_tu.write_text(f"#include <cmath>\n#include <cstdint>\n#include <cstddef>\n#include <cstring>\n{ref_code}\n")
                    cand_tu.write_text(f"#include <cmath>\n#include <cstdint>\n#include <cstddef>\n#include <cstring>\n{champ_code}\n")
                else:
                    ref_tu.write_text(f"#include <math.h>\n#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n{ref_code}\n")
                    cand_tu.write_text(f"#include <math.h>\n#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n{champ_code}\n")
                rc_r = subprocess.run([*comp, "-c", str(ref_tu), "-o", str(ref_o)], capture_output=True, text=True, timeout=60)
                if rc_r.returncode != 0: return {"status": "compile_error", "error": rc_r.stderr[:600]}
                rc_c = subprocess.run([*comp, "-c", str(cand_tu), "-o", str(cand_o)], capture_output=True, text=True, timeout=60)
                if rc_c.returncode != 0: return {"status": "compile_error", "error": rc_c.stderr[:600]}
                if kind == "hld_planar_unpack":
                    proto = f"void ref_{fn}(const uint16_t*, const float*, size_t, size_t, size_t, float*);\nvoid {fn}(const uint16_t*, const float*, size_t, size_t, size_t, float*);"
                    src = f"""#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <stdint.h>\n#include <string.h>\n#include <time.h>\n{proto}\nstatic double now_ms(void){{struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}}\nint main(int argc,char**argv){{int mode=(argc>1&&strcmp(argv[1],"cand")==0)?1:((argc>1&&strcmp(argv[1],"base")==0)?0:-1);if(mode<0){{const size_t cs[4][3]={{{{0,0,32}},{{1,1,32}},{{9,23,32}},{{67,131,96}}}};for(int c=0;c<4;++c){{size_t T=cs[c][0],C=cs[c][1],S=cs[c][2],pn=C*S+16,dn=T*C+16;uint16_t*pl=(uint16_t*)malloc(pn*2);float*res=(float*)malloc(dn*4),*db=(float*)malloc(dn*4),*dw=(float*)malloc(dn*4);for(size_t i=0;i<pn;++i){{_Float16 h=(_Float16)(((int)(i%61)-30)*0.125f);memcpy(&pl[i],&h,2);}}for(size_t i=0;i<dn;++i)res[i]=((int)(i%43)-21)*0.25f;memset(db,0xA5,dn*4);memset(dw,0xA5,dn*4);ref_{fn}(pl+3,res+1,T,C,S,db+2);{fn}(pl+3,res+1,T,C,S,dw+2);if(memcmp(db,dw,dn*4)!=0)return 2;free(pl);free(res);free(db);free(dw);}}return 0;}}size_t T=256,C=1024,S=256;uint16_t*pl=(uint16_t*)malloc(C*S*2);float*res=(float*)malloc(T*C*4),*dst=(float*)malloc(T*C*4);for(size_t i=0;i<C*S;++i){{_Float16 h=(_Float16)(((int)(i%53)-26)*0.125f);memcpy(&pl[i],&h,2);}}for(size_t i=0;i<T*C;++i)res[i]=0.5f;for(int w=0;w<4;++w){{if(mode==0)ref_{fn}(pl,res,T,C,S,dst);else {fn}(pl,res,T,C,S,dst);}}double t0=now_ms(),sink=0;for(int it=0;it<60;++it){{res[it&255]+=1e-5f;if(mode==0)ref_{fn}(pl,res,T,C,S,dst);else {fn}(pl,res,T,C,S,dst);sink+=dst[(it*29)%(T*C)];}}printf("%.6f %.3f\\n",now_ms()-t0,sink);return 0;}}"""
                else:
                    proto = f"void ref_{fn}(const float*, size_t, size_t, float, uint32_t*, uint8_t*);\nvoid {fn}(const float*, size_t, size_t, float, uint32_t*, uint8_t*);"
                    if f'extern "C"' in base_code and f'extern "C"' not in champ_code:
                        proto = f'extern "C" void ref_{fn}(const float*, size_t, size_t, float, uint32_t*, uint8_t*);\nvoid {fn}(const float*, size_t, size_t, float, uint32_t*, uint8_t*);'
                    elif f'extern "C"' in champ_code and f'extern "C"' not in base_code:
                        proto = f'void ref_{fn}(const float*, size_t, size_t, float, uint32_t*, uint8_t*);\nextern "C" void {fn}(const float*, size_t, size_t, float, uint32_t*, uint8_t*);'
                    elif f'extern "C"' in base_code and f'extern "C"' in champ_code:
                        proto = f'extern "C" void ref_{fn}(const float*, size_t, size_t, float, uint32_t*, uint8_t*);\nextern "C" void {fn}(const float*, size_t, size_t, float, uint32_t*, uint8_t*);'
                    src = f"""#include <cmath>\n#include <cstdio>\n#include <cstdlib>\n#include <cstdint>\n#include <cstring>\n#include <ctime>\n{proto}\nstatic double now_ms(){{struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}}\nint main(int argc,char**argv){{int mode=(argc>1&&std::strcmp(argv[1],"cand")==0)?1:((argc>1&&std::strcmp(argv[1],"base")==0)?0:-1);if(mode<0){{const size_t cs[5][2]={{{{0,16}},{{2,0}},{{1,1}},{{5,19}},{{7,1031}}}};for(int c=0;c<5;++c){{size_t B=cs[c][0],V=cs[c][1],ln=B*V+16,bn=B+16;float*lg=(float*)std::malloc(ln*4);uint32_t*ib=(uint32_t*)std::malloc(bn*4),*iw=(uint32_t*)std::malloc(bn*4);uint8_t*mb=(uint8_t*)std::malloc(bn),*mw=(uint8_t*)std::malloc(bn);for(size_t i=0;i<ln;++i)lg[i]=((int)((i*37)%64)-32)*0.25f;std::memset(ib,0xA5,bn*4);std::memset(iw,0xA5,bn*4);std::memset(mb,0xA5,bn);std::memset(mw,0xA5,bn);ref_{fn}(lg+1,B,V,0.25f,ib+2,mb+2);{fn}(lg+1,B,V,0.25f,iw+2,mw+2);if(std::memcmp(ib,iw,bn*4)!=0||std::memcmp(mb,mw,bn)!=0)return 2;}}return 0;}}size_t B=8,V=73728;float*lg=(float*)std::malloc(B*V*4);uint32_t*ids=(uint32_t*)std::malloc(B*4);uint8_t*msk=(uint8_t*)std::malloc(B);for(size_t i=0;i<B*V;++i)lg[i]=-5.0f+(i%997)*0.005f;for(size_t b=0;b<B;++b){{lg[b*V+17]=12.5f;lg[b*V+503]=11.2f;}}for(int w=0;w<4;++w){{if(mode==0)ref_{fn}(lg,B,V,0.6f,ids,msk);else {fn}(lg,B,V,0.6f,ids,msk);}}double t0=now_ms();uint64_t sink=0;for(int it=0;it<50;++it){{lg[(it*131)%(B*V)]+=1e-4f;if(mode==0)ref_{fn}(lg,B,V,0.6f,ids,msk);else {fn}(lg,B,V,0.6f,ids,msk);sink+=ids[it%B]+msk[it%B];}}std::printf("%.6f %llu\\n",now_ms()-t0,(unsigned long long)sink);return 0;}}"""
                _ = ext_c
                main_tu.write_text(src)
                rc = subprocess.run([*comp, str(main_tu), str(ref_o), str(cand_o), "-o", str(bin_p)], capture_output=True, text=True, timeout=60)
                if rc.returncode != 0: return {"status": "compile_error", "error": rc.stderr[:600]}
            else:
                rs_src = f"""#![forbid(unsafe_code)]\nuse std::time::Instant;\nmod ref_mod {{\n{base_code}\n}}\nmod cand_mod {{\n{champ_code}\n}}\nfn main(){{let mode=std::env::args().nth(1).unwrap_or_default();if mode.is_empty(){{for &ng in &[0usize,1,7,67]{{let x:Vec<f32>=(0..(ng*16+5)).map(|i|((i%197) as f32-98.0)*0.03125).collect();let mut qb=vec![-91i8;ng*16+4];let mut qw=vec![-91i8;ng*16+4];let mut sb=vec![-9.0f32;ng+3];let mut sw=vec![-9.0f32;ng+3];assert_eq!(ref_mod::{fn}(&x,&mut qb,&mut sb),cand_mod::{fn}(&x,&mut qw,&mut sw));assert_eq!(qb,qw);for i in 0..sb.len(){{assert_eq!(sb[i].to_bits(),sw[i].to_bits());}}}}return;}}let ng=16384usize;let mut x:Vec<f32>=(0..(ng*16)).map(|i|((i%211) as f32-105.0)*0.019).collect();let mut q=vec![0i8;ng*16];let mut s=vec![0.0f32;ng];for _ in 0..3{{if mode=="base"{{ref_mod::{fn}(&x,&mut q,&mut s);}}else{{cand_mod::{fn}(&x,&mut q,&mut s);}}}}let t0=Instant::now();let mut sink:i64=0;for it in 0..35usize{{x[it*17]*=0.9999;if mode=="base"{{ref_mod::{fn}(&x,&mut q,&mut s);}}else{{cand_mod::{fn}(&x,&mut q,&mut s);}}sink+=q[(it*31)%q.len()] as i64;}}println!("{{:.6}} {{}}",t0.elapsed().as_secs_f64()*1000.0,sink);}}"""
                sp_f = td / "b.rs"
                sp_f.write_text(rs_src)
                rc = subprocess.run(["rustc", "-C", "opt-level=3", str(sp_f), "-o", str(bin_p)], capture_output=True, text=True, timeout=60)
                if rc.returncode != 0: return {"status": "compile_error", "error": rc.stderr[:600]}
            chk = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=20)
            if chk.returncode != 0:
                return {"status": "incorrect", "error": f"Canary failed rc={chk.returncode}: {chk.stderr[:400]}"}
            b_ms, c_ms = [], []
            for rnd in range(5):
                order = ("base", "cand", "cand", "base") if (rnd % 2 == 0) else ("cand", "base", "base", "cand")
                for arm in order:
                    out = subprocess.run([str(bin_p), arm], check=True, capture_output=True, text=True, timeout=30).stdout.strip()
                    (b_ms if arm == "base" else c_ms).append(float(out.split()[0]))
            return {"status": "correct", "speedup": round(statistics.median(b_ms) / max(statistics.median(c_ms), 1e-6), 4)}
    except subprocess.TimeoutExpired as exc:
        return {"status": "incorrect", "error": f"TimeoutExpired: {exc}"}
    except Exception as exc:
        return {"status": "compile_error", "error": f"{type(exc).__name__}: {exc}"}

build_local_runner_binary()
payload = json.loads(PAYLOAD_P.read_text(encoding="utf-8"))
out = []
for it in payload["items"]:
    r = score_one(it)
    r["task_id"] = it["task_id"]
    r["sample_idx"] = it["sample_idx"]
    out.append(r)
print(json.dumps(out))
'''


def score_rollouts_on_silicon(
    *,
    rows: list[dict[str, Any]],
    roll_map: dict[str, list[dict[str, Any]]],
    score_host: str,
    remote_xray_repo: str,
    k_max: int,
    margin: float = 1.15,
) -> dict[str, Any]:
    items = []
    scores_by_task: dict[str, list[dict[str, Any]]] = {r["task_id"]: [] for r in rows}
    try:
        from eval_stage_next_vs_baseline import apply_metal_xray_v21_repair_to_visible
    except Exception:
        apply_metal_xray_v21_repair_to_visible = None  # type: ignore[assignment]
    for r in rows:
        tid = r["task_id"]
        is_m = "metal" in str(r["domain"])
        for s in roll_map.get(tid, []):
            s_idx = int(s["sample_idx"])
            raw_content = str(s.get("content") or "")
            if is_m and apply_metal_xray_v21_repair_to_visible is not None:
                m_std = str((r.get("metal_verify") or {}).get("metal_std") or "metal3.1")
                raw_content, _ = apply_metal_xray_v21_repair_to_visible(raw_content, r, metal_std=m_std)
            try:
                code, disp = extract_candidate_code_and_dispatch(raw_content, is_metal=is_m)
            except Exception as exc:
                scores_by_task[tid].append({"task_id": tid, "sample_idx": s_idx, "status": "parse_error", "error": str(exc)})
                continue
            item = {
                "task_id": tid,
                "sample_idx": s_idx,
                "function_name": r["function_name"],
                "baseline_code": r["baseline_code"],
                "candidate_code": code,
                "candidate_dispatch": disp,
            }
            if "metal_verify" in r:
                item["metal_verify"] = r["metal_verify"]
            if "cpu_verify" in r:
                item["cpu_verify"] = r["cpu_verify"]
            items.append(item)

    if items:
        with tempfile.TemporaryDirectory(prefix="h12_sc_") as td:
            in_p = Path(td) / "in.json"
            py_p = Path(td) / "scorer.py"
            in_p.write_text(json.dumps({"items": items}), encoding="utf-8")
            py_p.write_text(REMOTE_HOLDOUT12_SCORER_PY, encoding="utf-8")
            if score_host in ("local", "127.0.0.1", "localhost"):
                res = subprocess.run([sys.executable, str(py_p), remote_xray_repo, str(in_p)], capture_output=True, text=True, check=True, timeout=2400)
                scored_list = json.loads(res.stdout.strip().splitlines()[-1])
            else:
                tag = f"h12_sc_{int(time.time()*1000)}_{os.getpid()}"
                chk_xr = subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", score_host, f"grep -q '_ws_re' {remote_xray_repo}/src/metal_xray/llm_optimizer.py 2>/dev/null"],
                    capture_output=True, text=True, timeout=20,
                )
                if chk_xr.returncode != 0:
                    local_xr = next(
                        (p for p in (
                            Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch/metal_xray_ane_checkout"),
                            Path.home() / "experiments" / "metal-xray",
                        ) if (p / "src" / "metal_xray").is_dir()),
                        None,
                    )
                    if local_xr is not None:
                        subprocess.run(
                            ["rsync", "-az", "--exclude", ".git", "--exclude", ".venv*", "--exclude", "__pycache__", f"{local_xr}/", f"{score_host}:{remote_xray_repo}/"],
                            check=True, timeout=120,
                        )
                subprocess.run(["scp", "-q", str(in_p), f"{score_host}:/tmp/{tag}.json"], check=True, timeout=30)
                subprocess.run(["scp", "-q", str(py_p), f"{score_host}:/tmp/{tag}.py"], check=True, timeout=30)
                # Note: do NOT wrap in outer `with_gpu_lock.sh` because `metal_xray.autotuner.run_probe_local` already
                # invokes `gpu-lock.sh run metal-xray-probe-...` on every GPU probe (nesting `with_gpu_lock.sh` self-deadlocks!).
                cmd = (
                    f'PY=python3; if [ -x "$HOME/experiments/layerstream/.venv/bin/python" ]; then PY="$HOME/experiments/layerstream/.venv/bin/python"; fi; '
                    f'mkdir -p /tmp/{tag}_tmp; rc=0; TMPDIR=/tmp/{tag}_tmp "$PY" /tmp/{tag}.py {remote_xray_repo} /tmp/{tag}.json || rc=$?; '
                    f'rm -rf /tmp/{tag}_tmp /tmp/{tag}.py /tmp/{tag}.json; exit $rc'
                )
                res = subprocess.run(["ssh", "-o", "BatchMode=yes", score_host, cmd], capture_output=True, text=True, timeout=2400)
                if res.returncode != 0:
                    raise RuntimeError(f"Remote holdout12 scorer failed on {score_host} (rc={res.returncode}):\nSTDERR: {res.stderr[-1200:]}\nSTDOUT: {res.stdout[-600:]}")
                scored_list = json.loads(res.stdout.strip().splitlines()[-1])
            for r_obj in scored_list:
                scores_by_task[r_obj["task_id"]].append(r_obj)

    curve: dict[str, Any] = {}
    for k in [x for x in (1, 2, 4, 8) if x <= k_max]:
        comp_n, corr_n, fast_n = 0, 0, 0
        fleet_sps, win_sps = [], []
        for r in rows:
            tid = r["task_id"]
            sub = [x for x in scores_by_task[tid] if int(x["sample_idx"]) < k]
            if any(x.get("status") in ("correct", "incorrect") for x in sub):
                comp_n += 1
            corr_sps = [float(x.get("speedup") or 0.0) for x in sub if x.get("status") == "correct"]
            if corr_sps:
                corr_n += 1
                best = max(corr_sps)
                if best >= margin:
                    fast_n += 1
                    win_sps.append(best)
                    fleet_sps.append(best)
                else:
                    fleet_sps.append(max(1.0, best))
            else:
                fleet_sps.append(1.0)
        geomean = math.exp(sum(math.log(max(x, 1e-6)) for x in fleet_sps) / len(fleet_sps))
        win_sorted = sorted(win_sps)
        curve[f"k={k}"] = {
            "k": k,
            "total_tasks": len(rows),
            "compile_at_k": comp_n,
            "compile_pct": round(100.0 * comp_n / len(rows), 1),
            "correct_at_k": corr_n,
            "correct_pct": round(100.0 * corr_n / len(rows), 1),
            "verified_fast_at_k": fast_n,
            "verified_fast_pct": round(100.0 * fast_n / len(rows), 1),
            "median_winner_speedup_x": round(win_sorted[len(win_sorted) // 2], 4) if win_sorted else 0.0,
            "geomean_fleet_speedup_x": round(geomean, 4),
        }
    return {"scaling_curve": curve, "per_task_scores": scores_by_task}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate holdout_anemll_nax_apple7_12 ($0.00 local-only).")
    parser.add_argument(
        "--holdout-jsonl",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "holdout_anemll_nax_apple7_12" / "holdout_anemll_nax_apple7_12.jsonl",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--api-base", type=str, default="http://127.0.0.1:18422/v1")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=10240)
    parser.add_argument("--score-host", type=str, default="")
    parser.add_argument("--remote-xray-repo", type=str, default="/tmp/xray_verify_repo")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--allow-paid-cloud", action="store_true")
    parser.add_argument("--validate-schema-only", action="store_true")
    args = parser.parse_args()

    assert_local_endpoint_only(args.api_base, allow_paid_cloud=args.allow_paid_cloud)
    write_holdout_sentinel(args.out_dir)

    rows = [json.loads(ln) for ln in args.holdout_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(rows) != 12:
        raise RuntimeError(f"Expected 12 rows in {args.holdout_jsonl}, got {len(rows)}")
    for r in rows:
        is_m = "metal" in str(r["domain"])
        if is_m and "metal_verify" not in r:
            raise ValueError(f"Missing metal_verify on {r['task_id']}")
        if not is_m and "cpu_verify" not in r:
            raise ValueError(f"Missing cpu_verify on {r['task_id']}")

    if args.validate_schema_only:
        print(json.dumps({"ok": True, "holdout_tasks": len(rows), "sentinel_written": True}, indent=2))
        return

    rollout_out = args.out_dir / "rollouts.jsonl"
    cached_rollouts: dict[str, dict[str, Any]] = {}
    if rollout_out.is_file():
        for ln in rollout_out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                samps = obj.get("samples") or []
                if len(samps) >= args.k and all(str(s.get("content") or "").strip() for s in samps[: args.k]):
                    cached_rollouts[str(obj["task_id"])] = obj

    if not args.score_only:
        if not args.model:
            raise ValueError("Pass --model <served_model_id> (or --validate-schema-only / --score-only)")
        for r in rows:
            tid = str(r["task_id"])
            if tid in cached_rollouts:
                continue
            samples = generate_k_candidates(
                api_base=args.api_base,
                model=args.model,
                prompt_messages=r["prompt_messages"],
                k=args.k,
                max_tokens=args.max_tokens,
            )
            cached_rollouts[tid] = {"task_id": tid, "domain": r["domain"], "samples": samples}
            rollout_out.write_text(
                "".join(json.dumps(cached_rollouts[k_tid]) + "\n" for k_tid in sorted(cached_rollouts)),
                encoding="utf-8",
            )

    out_summary: dict[str, Any] = {"ok": True, "rollouts_path": str(rollout_out), "tasks": len(rows)}
    if args.score_host:
        roll_map = {tid: obj["samples"] for tid, obj in cached_rollouts.items()}
        scored = score_rollouts_on_silicon(
            rows=rows,
            roll_map=roll_map,
            score_host=args.score_host,
            remote_xray_repo=args.remote_xray_repo,
            k_max=args.k,
        )
        scored["score_host"] = args.score_host
        (args.out_dir / "holdout12_summary.json").write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")
        out_summary["scaling_curve"] = scored["scaling_curve"]
    print(json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    main()
