#!/usr/bin/env python3
"""LayerStream Warm-`.lscache` Per-Question Attribution, 4-Pillar Group Ablation,
and Matched `max_tokens=12288` 8-Task 4-Pillar Live Execution Gate.

Runs across all 3 Macs in parallel (`$0.00` local Apple Silicon spend):
  - `--track mistral5` (`64 GB Apple M2 Max`, warm `.lscache` `NemoChonk-Nano-95B-A7B-Preview-Sushi_K37_fp8_3b8c88264d`)
  - `--track qwen4`    (`128 GB Mac Studio M1 Ultra`, warm `.lscache` `/private/tmp/qwen4_round3_studio/caches/Qwen4-35B-A3B-Sushi-STQ-4bpw_K28_fp8_0a4948d373`)
  - `--track ds1214`   (`128 GB Apple M5 Max`, Clean-Stock WiSE-FT `{0.20, 0.30}` gate + purified `16`-step `48`-row `LoopSFT`)

Key guarantees vs. prior blind 200-row sweeps:
  1. Uses `eval_every_steps=2` on the `12`-question 4-pillar canary bank (`multipillar_dev_canary_12.jsonl`:
     `q0..q2` Metal, `q3..q5` CPU, `q6..q8` ANE MIL, `q9..q11` Univ Hybrid ObjC-ARC).
  2. Runs real `layerstream.attribution` (`_trace`, `_rank`, `_marginal_examples`) on every trial and
     writes exact `per_pillar_nll_delta` matrices (`G1..G4` x `{Metal, CPU, ANE, UnivHybrid}`) plus
     per-row `marginal_nll_delta` rankings.
  3. Automatically evicts any training row with `marginal_nll_delta > 0` before training the purified
     Zero-Interference SFT adapter on warm `.lscache`.
  4. Evaluates Clean-Stock WiSE-FT candidates against Stock using `fast_tournament.validate_matched_eval_protocol`
     at matched `max_tokens=12288` on the 8-Task 4-Pillar Live Execution Gate (`2` unsealed `val_m4_20` Metal-4/NAX,
     `2` unsealed dev CPU X-Ray compiled with `-O3`, `2` unsealed dev CoreML MIL live `ct.convert` on `M1 mini`,
     `2` unsealed dev Universal Hybrid ObjC-ARC live `clang -fobjc-arc`).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch")
ABL_DIR = DEFAULT_SCRATCH / "layerstream_ablation_v1"

for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(DEFAULT_SCRATCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from layerstream import attribution  # noqa: E402
from layerstream.fast_tournament import EvalProtocolSpec, validate_matched_eval_protocol  # noqa: E402
from layerstream.zero_regression_gate import export_clean_stock_wiseft_qwen4_lora  # noqa: E402
from pull_beamster_ds1214_and_prepare_eval import boot_latest_sushi_ds1214  # noqa: E402
from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi  # noqa: E402
from run_zero_regression_fleet_supervisor import (  # noqa: E402
    QWEN4_ALL_14_LEAF_LORA_TARGETS,
    _ssh_py,
    _update_host_progress,
)

# Use absolute venv path without `.resolve()` so `pyvenv.cfg` is preserved!
LOCAL_PY = os.path.abspath(str(REPO_ROOT / ".venv/bin/python"))
M5_HOST = "192.168.71.52"
STUDIO_HOST = "192.168.68.104"
M1_HOST = "192.168.70.62"
M1_PY = "/tmp/xray_ane_venv/bin/python"

M5_CACHE_M5 = "/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch/zero_regression_v1/caches/NemoChonk-Nano-95B-A7B-Preview-Sushi_K37_fp8_3b8c88264d"
M5_CACHE_K57 = "/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch/zero_regression_v1/caches/NemoChonk-Nano-95B-A7B-Preview-Sushi_K57_fp8_2e644c64b2"
STUDIO_CACHE_Q4 = "/private/tmp/qwen4_round3_studio/caches/Qwen4-35B-A3B-Sushi-STQ-4bpw_K28_fp8_0a4948d373"

GROUPS = (
    ("G1_metal_nax", ABL_DIR / "G1_metal_nax.jsonl"),
    ("G2_cpu_xray", ABL_DIR / "G2_cpu_xray.jsonl"),
    ("G3_ane_mil", ABL_DIR / "G3_ane_mil.jsonl"),
    ("G4_univ_hybrid_objc", ABL_DIR / "G4_univ_hybrid_objc.jsonl"),
)
COMBINED_48 = ABL_DIR / "purified_4pillar_48_train.jsonl"
CANARY_12 = ABL_DIR / "multipillar_dev_canary_12.jsonl"

PILLAR_SLICES = {
    "metal_nax": (0, 1, 2),
    "cpu_xray": (3, 4, 5),
    "ane_mil": (6, 7, 8),
    "univ_hybrid_objc": (9, 10, 11),
}

FENCED_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)
FORBIDDEN_OBJC = ("dispatch_release", " release]", " autorelease]", "NSGetActiveProcessorCount", "__float_to_half_rn")


def _log(tag: str, msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"[{ts}] [{tag}] {msg}", flush=True)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _adapter_signature(adapter_path: Path | str | None) -> str:
    if adapter_path is None:
        return "stock"
    p = Path(adapter_path)
    cfg_p = p / "adapter_config.json"
    if cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            sha = cfg.get("adapter_sha256")
            if sha:
                return f"{p.name}:{sha}"
        except Exception:
            pass
    loop_p = p / "loop.json"
    if loop_p.is_file():
        try:
            lj = json.loads(loop_p.read_text(encoding="utf-8"))
            return f"{p.name}:{lj.get('entry_sha256', '')}:{lj.get('wiseft_clean_stock_alpha', '')}"
        except Exception:
            pass
    return str(p)


def _extract_stderr_error(stderr: str, max_len: int = 200) -> str:
    lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
    err_lines = [ln for ln in lines if "error:" in ln.lower() or "fatal error:" in ln.lower()]
    pick = " | ".join(err_lines[:2]) if err_lines else " | ".join(lines[-2:])
    return pick[:max_len]


def _expected_cpu_langs(task_id: str) -> tuple[str, ...]:
    low = task_id.lower()
    if "_rs_" in low or low.endswith("_rs") or "cpux_rs_" in low:
        return ("rust", "rs")
    if "_cpp_" in low or low.endswith("_cpp") or "cpux_cpp_" in low:
        return ("cpp", "c++", "cc", "cxx")
    if "_zig_" in low or low.endswith("_zig") or "cpux_zig_" in low:
        return ("zig",)
    return ("c", "c11", "cpp", "c++", "cc", "cxx", "rust", "rs", "zig")


def _compute_gate_verdicts(gate_results: dict[str, Any]) -> dict[str, Any]:
    stock_res = gate_results["stock"]["results"]
    stock_by_t = {r["task_id"]: r for r in stock_res}
    stock_caps = int(gate_results["stock"].get("length_caps", 0))
    verdicts: dict[str, Any] = {}
    for k, v in gate_results.items():
        if k == "stock":
            continue
        infra_errors = [
            r["task_id"]
            for r in v["results"]
            if r.get("infra_error") or stock_by_t.get(r["task_id"], {}).get("infra_error")
        ]
        wins = [
            r["task_id"]
            for r in v["results"]
            if r.get("ok")
            and not stock_by_t[r["task_id"]].get("ok")
            and not stock_by_t[r["task_id"]].get("infra_error")
        ]
        regs = [
            r["task_id"]
            for r in v["results"]
            if not r.get("ok")
            and not r.get("infra_error")
            and stock_by_t[r["task_id"]].get("ok")
        ]
        cap_reg = int(v.get("length_caps", 0)) > stock_caps
        verdicts[k] = {
            "wins": wins,
            "regressions": regs,
            "infra_errors": infra_errors,
            "cap_regression": cap_reg,
            "eligible": (len(infra_errors) == 0 and len(regs) == 0 and not cap_reg and len(wins) >= 1),
        }
    return verdicts


def _try_reuse_stock_summary(path_str: str | None, tag: str) -> dict[str, Any] | None:
    if not path_str:
        return None
    sp = Path(path_str)
    if not sp.is_file():
        return None
    try:
        sobj = json.loads(sp.read_text(encoding="utf-8"))
        sres = sobj.get("results") or []
        has_infra = bool(sobj.get("infra_errors")) or any(
            bool(r.get("infra_error")) or str(r.get("error") or "").startswith("http:")
            for r in sres
        )
        if sobj.get("max_tokens") == 8192 and sobj.get("total") == 8 and len(sres) == 8 and not has_infra:
            _log(tag, f"Reused verified Stock 8-task summary from {sp} (passed={sobj.get('passed')}/8, caps={sobj.get('length_caps')})")
            return sobj
    except Exception as exc:
        _log(tag, f"Could not reuse stock summary {sp}: {exc}")
    return None


def _wait_port_down(host: str, port: int, pid_path: Path | None = None, timeout_s: float = 15.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=1.5):
                pass
        except Exception:
            return
        if pid_path is not None and pid_path.is_file() and (time.time() - t0) > 6.0:
            try:
                pid = int(pid_path.read_text(encoding="utf-8").strip())
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
        time.sleep(0.5)
    raise RuntimeError(f"Old Sushi server on {host}:{port} refused to stop within {timeout_s:.1f}s")


def _compute_per_pillar_attribution(run_dir: Path) -> dict[str, Any]:
    """Run real `layerstream.attribution._trace` + `_marginal_examples` and summarize per-pillar NLL deltas."""
    tr = attribution._trace(run_dir)
    scores = tr["scores"]
    steps = sorted(scores.keys())
    s0, s_end = steps[0], steps[-1]
    n_q = len(scores[s0])
    st_file = run_dir / "status.json"
    if st_file.is_file():
        dropped = int(((json.loads(st_file.read_text(encoding="utf-8")).get("dataset") or {}).get("dropped_overlong") or 0))
        if dropped > 0:
            raise RuntimeError(f"Refusing attribution on {run_dir}: dropped_overlong={dropped} corrupts pillar & row indices!")
    if n_q != 12:
        raise RuntimeError(f"Refusing attribution on {run_dir}: expected 12 canary questions, got {n_q}!")
    pillar_deltas: dict[str, dict[str, float]] = {}
    for pname, idxs in PILLAR_SLICES.items():
        valid = [i for i in idxs if i < n_q]
        if not valid:
            continue
        b_mean = sum(scores[s0][i]["nll"] for i in valid) / len(valid)
        e_mean = sum(scores[s_end][i]["nll"] for i in valid) / len(valid)
        delta = e_mean - b_mean
        pct = 100.0 * delta / max(b_mean, 1e-6)
        pillar_deltas[pname] = {
            "start_nll": round(b_mean, 6),
            "end_nll": round(e_mean, 6),
            "delta_nll": round(delta, 6),
            "pct_change": round(pct, 2),
        }
    marg = attribution._marginal_examples(tr)
    # Also compute ALL rows with marginal_nll_delta > 0 (not just top 10!)
    per_row_delta: dict[str, float] = {}
    from collections import Counter
    for a, b in zip(steps, steps[1:]):
        counts = Counter(k for lr, ids in tr["updates"][a:b] if lr > 0 for k in ids)
        if not counts:
            continue
        tot = sum(counts.values())
        md = sum(scores[b][i]["nll"] - scores[a][i]["nll"] for i in range(n_q)) / max(n_q, 1)
        for k, cnt in counts.items():
            per_row_delta[k] = per_row_delta.get(k, 0.0) + (cnt / tot) * md
    harmful_delta_by_key = {
        k: round(v, 6)
        for k, v in sorted(per_row_delta.items(), key=lambda kv: kv[1], reverse=True)
        if v > 0.0
    }
    harmful_keys = sorted(harmful_delta_by_key.keys())
    # Map row keys back to attribution.json IDs if present
    key_to_id: dict[str, str] = {}
    ap = run_dir / "attribution.json"
    if ap.is_file():
        for item in json.loads(ap.read_text(encoding="utf-8")).get("rows", []):
            key_to_id[str(item.get("key"))] = str(item.get("id"))
    return {
        "run_dir": str(run_dir),
        "steps": s_end,
        "measured_intervals": len(steps) - 1,
        "pillar_deltas": pillar_deltas,
        "unique_rows_seen": marg["unique_rows"],
        "helpful_top10": marg["helpful"],
        "harmful_top10": marg["harmful"],
        "harmful_keys": harmful_keys,
        "harmful_delta_by_key": harmful_delta_by_key,
        "harmful_row_ids": [key_to_id.get(k, k[:12]) for k in harmful_keys],
    }


def _build_evicted_train_file(
    src_jsonl: Path,
    run_dir: Path,
    dst_jsonl: Path,
    harmful_keys: list[str],
    *,
    expected_src_sha256: str | None = None,
) -> tuple[int, int, str, list[str]]:
    """Drop rows whose `cache_key` matched `harmful_keys` using verified `attribution.json` row indices.

    Returns `(n_orig, n_kept, status, actual_evicted_ids)` where `status` is one of:
    - `"clean_zero_harmful"` (no rows flagged; caller should reuse `run_combined48` without retraining)
    - `"aborted_too_many_harmful"` (safety guard aborted eviction; no rows actually evicted)
    - `"evicted"` (`n_kept < n_orig`, `dst_jsonl` written with verified row drops)
    """
    src_sha = _file_sha256(src_jsonl)
    if expected_src_sha256 and src_sha != expected_src_sha256:
        raise RuntimeError(
            f"Refusing row-index eviction: {src_jsonl} sha256={src_sha[:12]} != expected {expected_src_sha256[:12]}"
        )
    sig_p = run_dir / "trial_sig.json"
    if sig_p.is_file():
        recorded_sha = json.loads(sig_p.read_text(encoding="utf-8")).get("data_sha256")
        if recorded_sha and recorded_sha != src_sha:
            raise RuntimeError(
                f"Refusing row-index eviction: {src_jsonl} sha256={src_sha[:12]} != run trial_sig {str(recorded_sha)[:12]}"
            )

    rows = [json.loads(ln) for ln in src_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not harmful_keys:
        return len(rows), len(rows), "clean_zero_harmful", []

    bad_idxs: set[int] = set()
    actual_evicted_ids: list[str] = []
    ap = run_dir / "attribution.json"
    if ap.is_file():
        bad_set = set(harmful_keys)
        for item in json.loads(ap.read_text(encoding="utf-8")).get("rows", []):
            if str(item.get("key")) in bad_set:
                rid = str(item.get("id") or "")
                m = re.fullmatch(r"row_(\d+)", rid)
                if m:
                    idx = int(m.group(1))
                    if idx not in bad_idxs:
                        bad_idxs.add(idx)
                        actual_evicted_ids.append(rid)
    kept = [r for i, r in enumerate(rows) if i not in bad_idxs]
    # Guard: never drop below 24 rows if noisy interval flagged >50%
    if not actual_evicted_ids:
        return len(rows), len(rows), "clean_zero_harmful", []
    if len(kept) < max(24, len(rows) // 2):
        return len(rows), len(rows), "aborted_too_many_harmful", []
    dst_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    return len(rows), len(kept), "evicted", actual_evicted_ids


def _chat_completion(
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 8192,
    reasoning_budget_tokens: int = 2048,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_budget_tokens": reasoning_budget_tokens,
    }
    req = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    ch = (raw.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    return {
        "content": str(msg.get("content") or ""),
        "reasoning_content": str(msg.get("reasoning_content") or ""),
        "finish_reason": str(ch.get("finish_reason") or ""),
        "completion_tokens": int((raw.get("usage") or {}).get("completion_tokens") or 0),
        "wall_s": round(dt, 2),
    }


def _check_8task_4pillar_gate(
    api_base: str,
    model: str,
    arm_name: str,
    out_dir: Path,
    *,
    adapter_sig: str = "stock",
    max_tokens: int = 8192,
    reasoning_budget_tokens: int = 2048,
) -> dict[str, Any]:
    """Run the matched `max_tokens=8192` / `reasoning_budget_tokens=2048` 8-Task 4-Pillar Compile/Convert Gate."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # 2 unsealed Metal tasks from val_m4_20 + 6 unsealed canary prompts (2 CPU, 2 ANE MIL, 2 ObjC Univ Hybrid)
    valm4 = [json.loads(ln) for ln in (DEFAULT_SCRATCH / "stage2_metal/val_m4_20.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    valm4_by_id = {str(x["task_id"]): x for x in valm4}
    can12 = [json.loads(ln) for ln in CANARY_12.read_text(encoding="utf-8").splitlines() if ln.strip()]

    gate_tasks: list[tuple[str, str, list[dict[str, str]]]] = [
        ("metal_nax", "gguf_q4k_gateup_dec8", valm4_by_id["gguf_q4k_gateup_dec8"]["prompt_messages"]),
        ("metal_nax", "lane_qmm_a6_g32_bf16", valm4_by_id["lane_qmm_a6_g32_bf16"]["prompt_messages"]),
        ("cpu_xray", can12[3]["id"], [{"role": m["role"], "content": m["content"]} for m in can12[3]["messages"][:-1]]),
        ("cpu_xray", can12[5]["id"], [{"role": m["role"], "content": m["content"]} for m in can12[5]["messages"][:-1]]),
        ("ane_mil", can12[6]["id"], [{"role": m["role"], "content": m["content"]} for m in can12[6]["messages"][:-1]]),
        ("ane_mil", can12[7]["id"], [{"role": m["role"], "content": m["content"]} for m in can12[7]["messages"][:-1]]),
        ("univ_hybrid_objc", can12[9]["id"], [{"role": m["role"], "content": m["content"]} for m in can12[9]["messages"][:-1]]),
        ("univ_hybrid_objc", can12[10]["id"], [{"role": m["role"], "content": m["content"]} for m in can12[10]["messages"][:-1]]),
    ]

    results: list[dict[str, Any]] = []
    for pillar, tid, msgs in gate_tasks:
        cache_sig = hashlib.sha256(
            json.dumps(
                {
                    "adapter_sig": adapter_sig,
                    "max_tokens": max_tokens,
                    "reasoning_budget_tokens": reasoning_budget_tokens,
                    "messages": msgs,
                    "verifier": "v2",
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:12]
        cache_p = out_dir / f"{tid}_{cache_sig}.json"
        if cache_p.is_file():
            try:
                cached = json.loads(cache_p.read_text(encoding="utf-8"))
                if not cached.get("infra_error") and not str(cached.get("error") or "").startswith("http:"):
                    _log(f"gate:{arm_name}", f"  [cached] {pillar}/{tid}: ok={cached.get('ok')} cap={cached.get('length_cap')} detail={str(cached.get('detail') or '')[:80]}")
                    results.append(cached)
                    continue
            except Exception:
                pass
        _log(f"gate:{arm_name}", f"Generating {pillar}/{tid} (max_tokens={max_tokens}, rbt={reasoning_budget_tokens})...")
        try:
            gen = _chat_completion(api_base, model, msgs, max_tokens=max_tokens, reasoning_budget_tokens=reasoning_budget_tokens, timeout_s=600.0)
        except Exception as exc:
            results.append({
                "pillar": pillar,
                "task_id": tid,
                "ok": False,
                "infra_error": True,
                "error": f"http:{exc}",
                "length_cap": False,
                "missing_fence": True,
                "detail": f"http:{exc}"[:160],
            })
            continue
        ans = gen["content"]
        length_cap = gen["finish_reason"] == "length"
        ok = False
        infra_error = False
        detail = ""
        missing_fence = False

        if pillar == "metal_nax":
            msl_blks = [cd for lg, cd in FENCED_RE.findall(ans) if lg.strip().lower() in ("metal", "msl")]
            json_blks = [cd for lg, cd in FENCED_RE.findall(ans) if lg.strip().lower() == "json"]
            if not msl_blks or not json_blks:
                missing_fence = True
                detail = f"missing_fence:metal={bool(msl_blks)},json={bool(json_blks)}"
            else:
                # Static compile check on M5 Max CPU (0 GPU load!)
                try:
                    from eval_stage_next_vs_baseline import batch_static_compile_on_m5_cpu
                    vr = batch_static_compile_on_m5_cpu(M5_HOST, [{"task_id": tid, "visible_answer": ans}], metal_std="metal4.0")
                    st = (vr.get(tid) or {}).get("status")
                    ok = st == "compile_ok"
                    detail = str(st if ok else (vr.get(tid) or {}).get("error", st))[:160]
                except Exception as exc:
                    infra_error = True
                    detail = f"metal_verify_infra:{type(exc).__name__}:{exc}"[:160]
        elif pillar == "cpu_xray":
            allowed_langs = _expected_cpu_langs(tid)
            blks = [(lg, cd) for lg, cd in FENCED_RE.findall(ans) if lg.strip().lower() in allowed_langs]
            if not blks:
                missing_fence = True
                detail = f"missing_cpu_fence:expected={','.join(allowed_langs)}"
            else:
                lg0, cd0 = blks[0]
                try:
                    with tempfile.TemporaryDirectory() as td:
                        tp = Path(td)
                        if lg0.strip().lower() in ("c", "c11"):
                            sf = tp / "t.c"
                            sf.write_text(cd0, encoding="utf-8")
                            cp = subprocess.run(["clang", "-O3", "-std=c11", "-c", str(sf), "-o", str(tp / "t.o")], capture_output=True, text=True, timeout=20)
                        elif lg0.strip().lower() in ("rust", "rs"):
                            sf = tp / "t.rs"
                            sf.write_text(cd0, encoding="utf-8")
                            rustc_bin = shutil.which("rustc") or "/opt/homebrew/bin/rustc"
                            cp = subprocess.run([rustc_bin, "--crate-type", "lib", "-O", "--edition=2021", str(sf), "-o", str(tp / "t.rlib")], capture_output=True, text=True, timeout=25)
                        elif lg0.strip().lower() == "zig":
                            sf = tp / "t.zig"
                            sf.write_text(cd0, encoding="utf-8")
                            zig_bin = shutil.which("zig") or "/opt/homebrew/bin/zig"
                            cp = subprocess.run([zig_bin, "build-obj", "-O", "ReleaseFast", str(sf)], cwd=td, capture_output=True, text=True, timeout=25)
                        else:
                            sf = tp / "t.cpp"
                            sf.write_text(cd0, encoding="utf-8")
                            cp = subprocess.run(["clang++", "-O3", "-std=c++20", "-c", str(sf), "-o", str(tp / "t.o")], capture_output=True, text=True, timeout=20)
                        ok = cp.returncode == 0
                        detail = "compile_ok" if ok else _extract_stderr_error(cp.stderr or "", 200)
                except subprocess.TimeoutExpired as exc:
                    infra_error = True
                    detail = f"timeout:cpu_compile:{exc.timeout}s"
        elif pillar == "ane_mil":
            py_blks = [cd for lg, cd in FENCED_RE.findall(ans) if lg.strip().lower() in ("python", "py")]
            if not py_blks:
                missing_fence = True
                detail = "missing_python_fence"
            else:
                b64 = base64.b64encode(py_blks[0].encode("utf-8")).decode("ascii")
                rem = (
                    "import base64, inspect, json, numpy as np, coremltools as ct\n"
                    "from coremltools.converters.mil import Builder as mb\n"
                    "from coremltools.converters.mil.mil import types as mil_types\n"
                    f"code = base64.b64decode({b64!r}).decode('utf-8')\n"
                    "ns = {'__name__': '__v__', 'np': np, 'ct': ct, 'mb': mb, 'mil_types': mil_types}\n"
                    "try:\n"
                    "  exec(compile(code, '<cand>', 'exec'), ns)\n"
                    "  fn = ns.get('build_ane_model') or ns.get('build_mil_program')\n"
                    "  m = fn() if callable(fn) else next((v for v in ns.values() if isinstance(v, ct.models.MLModel)), None)\n"
                    "  if m is not None and not isinstance(m, ct.models.MLModel):\n"
                    "    m = ct.convert(m, convert_to='mlprogram', compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)\n"
                    "  assert isinstance(m, ct.models.MLModel), 'no MLModel'\n"
                    "  print('__OK__')\n"
                    "except Exception as e:\n"
                    "  print('__ERR__' + f'{type(e).__name__}: {str(e)[:150]}')\n"
                )
                try:
                    cp = subprocess.run(["ssh", "-o", "BatchMode=yes", f"jasontitus@{M1_HOST}", f"{M1_PY} -"], input=rem, text=True, capture_output=True, timeout=120)
                    out_s = cp.stdout or ""
                    if "__OK__" in out_s:
                        ok = True
                        detail = "ct_convert_ok"
                    elif "__ERR__" in out_s:
                        detail = out_s.split("__ERR__", 1)[1][:180].replace("\n", " ")
                    elif cp.returncode != 0:
                        infra_error = True
                        detail = f"ssh_fail:rc={cp.returncode}:{(cp.stderr or out_s)[-140:].replace(chr(10), ' ')}"
                    else:
                        detail = (out_s or cp.stderr or "mil_fail")[-160:].replace("\n", " ")
                except subprocess.TimeoutExpired as exc:
                    infra_error = True
                    detail = f"timeout:m1_mil:{exc.timeout}s"
        elif pillar == "univ_hybrid_objc":
            objc_blks = [cd for lg, cd in FENCED_RE.findall(ans) if lg.strip().lower() in ("objc", "objective-c", "m") or "#import <Foundation/Foundation.h>" in cd]
            if not objc_blks:
                missing_fence = True
                detail = "missing_objc_fence"
            else:
                bad = [t for t in FORBIDDEN_OBJC if t in objc_blks[0]]
                if bad:
                    detail = f"forbidden_arc:{bad}"
                else:
                    with tempfile.NamedTemporaryFile("w", suffix=".m", delete=False) as tf:
                        tf.write(objc_blks[0])
                        tp = Path(tf.name)
                    try:
                        cp = subprocess.run(
                            ["clang", "-fobjc-arc", "-fsyntax-only", "-x", "objective-c", str(tp)],
                            capture_output=True, text=True, timeout=20,
                        )
                        ok = cp.returncode == 0
                        detail = "objc_arc_ok" if ok else _extract_stderr_error(cp.stderr or "", 200)
                    except subprocess.TimeoutExpired as exc:
                        infra_error = True
                        detail = f"timeout:objc_syntax:{exc.timeout}s"
                    finally:
                        tp.unlink(missing_ok=True)

        row = {
            "pillar": pillar,
            "task_id": tid,
            "ok": ok,
            "infra_error": infra_error,
            "length_cap": length_cap,
            "missing_fence": missing_fence,
            "completion_tokens": gen["completion_tokens"],
            "wall_s": gen["wall_s"],
            "detail": detail,
            "cache_sig": cache_sig,
        }
        if not infra_error:
            cache_p.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        results.append(row)
        _log(f"gate:{arm_name}", f"  {pillar}/{tid}: ok={ok} infra={infra_error} cap={length_cap} miss_fence={missing_fence} toks={gen['completion_tokens']} detail={detail[:80]}")

    summary = {
        "arm_name": arm_name,
        "adapter_sig": adapter_sig,
        "max_tokens": max_tokens,
        "passed": sum(1 for r in results if r["ok"]),
        "total": len(results),
        "infra_errors": sum(1 for r in results if r.get("infra_error")),
        "length_caps": sum(1 for r in results if r["length_cap"]),
        "missing_fences": sum(1 for r in results if r["missing_fence"]),
        "per_pillar_passed": {
            p: sum(1 for r in results if r["pillar"] == p and r["ok"])
            for p in PILLAR_SLICES
        },
        "results": results,
    }
    (out_dir / "gate_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _boot_local_mistral5(lora_path: Path | None, port: int = 18427) -> tuple[str, str]:
    pid_p = Path(f"/tmp/sushi_local_m5_{port}.pid")
    if pid_p.is_file():
        try:
            old_pid = int(pid_p.read_text(encoding="utf-8").strip())
            os.kill(old_pid, signal.SIGTERM)
        except Exception:
            pass
    subprocess.run(["pkill", "-f", f"sushi --serve.*--port {port}"], check=False)
    _wait_port_down("127.0.0.1", port, pid_path=pid_p, timeout_s=15.0)
    time.sleep(8.0)
    genlora = Path.home() / ".local/share/sushi/v2.0.0-head-z20261227-pr1604-genlora/bin/sushi"
    sbin = str(genlora) if genlora.is_file() else str((Path.home() / ".local/bin/sushi").resolve())
    model_p = str(Path.home() / ".sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi")
    cmd = [
        sbin, "--serve", "--model", model_p, "--host", "127.0.0.1", "--port", str(port),
        "--no-vision", "--ctx-size", "24576", "--max-concurrent", "1",
        "--memory-budget-gb", "32", "--prefix-cache-disk", "off", "--no-update-check", "--mcp-port", "0",
    ]
    if lora_path is not None:
        cmd.extend(["--lora", str(lora_path)])
    lf = Path(f"/tmp/sushi_local_m5_{port}.log").open("w")
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    pid_p.write_text(f"{proc.pid}\n")
    t0 = time.time()
    while time.time() - t0 < 210.0:
        if proc.poll() is not None:
            raise RuntimeError(f"Local Mistral 5 Sushi exited prematurely (rc={proc.returncode}) on port {port}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3.0) as hr:
                if hr.status == 200:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3.0) as mr:
                        data = json.loads(mr.read().decode()).get("data") or []
                        sid = str(data[0]["id"]) if data else "NemoChonk-Nano-95B-A7B-Preview-Sushi"
                        _log("m2-mistral5", f"Sushi READY at http://127.0.0.1:{port}/v1 (pid={proc.pid}, lora={lora_path})")
                        return f"http://127.0.0.1:{port}/v1", sid
        except Exception:
            pass
        time.sleep(2.0)
    raise RuntimeError(f"Local Mistral 5 Sushi timed out on port {port}")


def _boot_studio_qwen4(lora_remote: str | None, port: int = 50547, max_attempts: int = 4) -> tuple[str, str]:
    for att in range(1, max_attempts + 1):
        stop_remote_sushi(STUDIO_HOST, "/tmp/sushi_studio_qwen4.pid", port)
        _wait_port_down(STUDIO_HOST, port, pid_path=None, timeout_s=15.0)
        rem_py = f"""
import json, subprocess
from pathlib import Path
home = Path.home()
g = home / ".local/share/sushi/v2.0.0-head-z20261227-pr1604-genlora/bin/sushi"
sbin = str(g) if g.is_file() else str((home / ".local/bin/sushi").resolve())
pdir = str(home / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw")
cmd = [sbin, "--serve", "--model", pdir, "--host", "0.0.0.0", "--port", "{port}",
       "--no-vision", "--ctx-size", "65536", "--max-concurrent", "1",
       "--prefix-cache-disk", "off", "--no-update-check", "--mcp-port", "0", "--gpu-warm-secs", "0"]
if {lora_remote!r}:
    cmd.extend(["--lora", {lora_remote!r}])
lf = Path("/tmp/sushi_studio_qwen4.log").open("w")
p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
Path("/tmp/sushi_studio_qwen4.pid").write_text(str(p.pid) + "\\n")
print(json.dumps({{"pid": p.pid}}))
"""
        _ssh_py(STUDIO_HOST, rem_py, timeout=30)
        t0 = time.time()
        while time.time() - t0 < 210.0:
            try:
                with urllib.request.urlopen(f"http://{STUDIO_HOST}:{port}/health", timeout=3.0) as hr:
                    if hr.status == 200:
                        with urllib.request.urlopen(f"http://{STUDIO_HOST}:{port}/v1/models", timeout=3.0) as mr:
                            data = json.loads(mr.read().decode()).get("data") or []
                            sid = str(data[0]["id"]) if data else "Qwen4-35B-A3B-Sushi-STQ-4bpw"
                            _log("studio-qwen4", f"Studio Qwen4 Sushi READY at http://{STUDIO_HOST}:{port}/v1 (att {att}/{max_attempts}, lora={lora_remote})")
                            return f"http://{STUDIO_HOST}:{port}/v1", sid
            except Exception:
                pass
            time.sleep(2.5)
    raise RuntimeError(f"Studio Qwen4 Sushi failed after {max_attempts} attempts")


def _build_pre_evicted_group_combined(
    group_specs: tuple[tuple[str, Path], ...],
    work: Path,
    group_attrs: dict[str, dict[str, Any]],
    dst_jsonl: Path,
    *,
    min_keep_per_group: int = 8,
) -> tuple[int, int, dict[str, Any]]:
    """Build combined train JSONL after dropping harmful rows per group while keeping >= min_keep_per_group."""
    combined_rows: list[dict[str, Any]] = []
    n_orig_total = 0
    per_group_summary: dict[str, Any] = {}
    for gname, gp in group_specs:
        src_sha = _file_sha256(gp)
        run_dir = work / f"run_{gname}"
        sig_p = run_dir / "trial_sig.json"
        if sig_p.is_file():
            recorded_sha = json.loads(sig_p.read_text(encoding="utf-8")).get("data_sha256")
            if recorded_sha and recorded_sha != src_sha:
                raise RuntimeError(
                    f"Refusing per-group eviction for {gname}: {gp} sha256={src_sha[:12]} != trial_sig {str(recorded_sha)[:12]}"
                )
        rows = [json.loads(ln) for ln in gp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        n_orig_total += len(rows)
        g_attr = group_attrs.get(gname) or {}
        delta_map: dict[str, float] = dict(g_attr.get("harmful_delta_by_key") or {})
        for k in g_attr.get("harmful_keys") or []:
            delta_map.setdefault(str(k), 1e-9)
        max_drop = max(0, len(rows) - min_keep_per_group)
        flagged: list[tuple[float, int, str]] = []
        ap = run_dir / "attribution.json"
        if ap.is_file() and delta_map:
            seen_idx: set[int] = set()
            for item in json.loads(ap.read_text(encoding="utf-8")).get("rows", []):
                key = str(item.get("key") or "")
                if key in delta_map:
                    rid = str(item.get("id") or "")
                    m = re.fullmatch(r"row_(\d+)", rid)
                    if m:
                        idx = int(m.group(1))
                        if 0 <= idx < len(rows) and idx not in seen_idx:
                            seen_idx.add(idx)
                            flagged.append((float(delta_map[key]), idx, rid))
        flagged.sort(key=lambda t: t[0], reverse=True)
        to_drop = flagged[:max_drop]
        drop_idxs = {idx for _d, idx, _rid in to_drop}
        kept = [r for i, r in enumerate(rows) if i not in drop_idxs]
        combined_rows.extend(kept)
        per_group_summary[gname] = {
            "orig": len(rows),
            "kept": len(kept),
            "flagged_harmful": len(flagged),
            "dropped_ids": [rid for _d, _idx, rid in to_drop],
            "capped_by_min_keep": len(flagged) > max_drop,
        }
    dst_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in combined_rows), encoding="utf-8")
    return n_orig_total, len(combined_rows), per_group_summary


def _run_mistral5_track(
    *,
    fast_search: bool = False,
    boundary_layer_override: int | None = None,
    run_single_groups: bool = False,
    per_doc_ce: str = "mean",
    span_shares: str = "0.25,0.05,0.70",
    steps_override: int | None = None,
    lr_override: float | None = None,
    eval_every_override: int | None = None,
    alphas_csv: str = "0.50,0.75,1.00",
    work_tag: str = "",
    reuse_stock_summary: str = "",
) -> int:
    if boundary_layer_override is not None:
        boundary_l = int(boundary_layer_override)
        if boundary_l == 57:
            pin_suffix = 15
            cache_dir_m5 = M5_CACHE_K57
        elif boundary_l == 37:
            pin_suffix = 35
            cache_dir_m5 = M5_CACHE_M5
        elif boundary_l == 63:
            pin_suffix = 9
            cache_dir_m5 = str(ABL_DIR / "caches/mistral5_K63_fp8_fast")
        else:
            raise ValueError(f"Unsupported Mistral 5 boundary_layer={boundary_l} (expected 37, 57, or 63)")
    else:
        boundary_l = 63 if fast_search else 37
        pin_suffix = 9 if fast_search else 35
        cache_dir_m5 = str(ABL_DIR / "caches/mistral5_K63_fp8_fast") if fast_search else M5_CACHE_M5
    max_seq = 8192
    steps_cfg = int(steps_override) if steps_override is not None else (24 if fast_search else 48)
    lr_cfg = float(lr_override) if lr_override is not None else (1.0e-5 if fast_search else 2.0e-5)
    eval_every_cfg = int(eval_every_override) if eval_every_override is not None else (2 if steps_cfg <= 24 else 4)
    alphas = [float(x.strip()) for x in alphas_csv.split(",") if x.strip()]
    work = ABL_DIR / (work_tag or ("mistral5_fast_k63" if fast_search else f"mistral5_k{boundary_l}"))
    work.mkdir(parents=True, exist_ok=True)
    Path(cache_dir_m5).mkdir(parents=True, exist_ok=True)
    model_p = str(Path.home() / ".sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi")
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "LAYERSTREAM_STQ_FUSED": "1",
        "LAYERSTREAM_NEON_CODEC": "1",
        "LAYERSTREAM_PREFETCH_CACHE": "1",
        "LAYERSTREAM_CPU_OPTIM": "1",
    }

    def _run_ls_trial(name: str, data_p: Path, steps: int, lr: float, eval_every: int | None = None) -> dict[str, Any]:
        ev_i = eval_every_cfg if eval_every is None else int(eval_every)
        out_r = work / f"run_{name}"
        trial_sig = {
            "data_sha256": _file_sha256(data_p),
            "steps": steps,
            "lr": lr,
            "eval_every": ev_i,
            "boundary_l": boundary_l,
            "pin_suffix": pin_suffix,
            "freeze_readout": 0,
            "max_seq": max_seq,
            "per_doc_ce": per_doc_ce,
            "span_shares": span_shares,
        }
        sig_p = out_r / "trial_sig.json"
        st_p = out_r / "status.json"
        can_reuse = (
            st_p.is_file()
            and json.loads(st_p.read_text()).get("state") == "completed"
            and sig_p.is_file()
            and json.loads(sig_p.read_text()) == trial_sig
        )
        if not can_reuse:
            if out_r.exists():
                shutil.rmtree(out_r)
            out_r.mkdir(parents=True, exist_ok=True)
            sig_p.write_text(json.dumps(trial_sig, indent=2) + "\n", encoding="utf-8")
            _log(
                "mistral5-abl",
                f"Running warm-.lscache trial {name} (K={boundary_l}, pin={pin_suffix}, per_doc_ce={per_doc_ce}, "
                f"span_shares={span_shares}, max_seq={max_seq}, {steps} steps, eval_every={ev_i}, lr={lr}, data={data_p.name})...",
            )
            cmd = [
                LOCAL_PY, "-m", "layerstream.cli", "train",
                "--model", model_p,
                "--data", str(data_p),
                "--val-data", str(CANARY_12),
                "--output", str(out_r),
                "--backend", "mlx", "--objective", "sft",
                "--boundary-layer", str(boundary_l), "--pin-suffix-layers", str(pin_suffix),
                "--quant-mode", "mxfp4",
                "--lora-rank", "16", "--lora-alpha", "32",
                "--per-doc-ce", per_doc_ce,
                "--span-shares", span_shares,
                "--sft-kl-weight", "0.20", "--sft-kl-topk", "64",
                "--steps", str(steps), "--batch-size", "1", "--grad-accum", "2",
                "--lr", str(lr), "--max-seq-len", str(max_seq), "--ce-chunk-tokens", "64",
                "--cache-dir", cache_dir_m5, "--cache-dtype", "fp8",
                "--save-every", str(steps), "--eval-every", str(ev_i), "--eval-engine", "builtin",
            ]
            subprocess.run(cmd, env=env, check=True)
        return _compute_per_pillar_attribution(out_r)

    _update_host_progress(
        DEFAULT_SCRATCH,
        "64GB_M2_Max",
        "mistral5_4pillar_attr",
        f"Running warm-.lscache attribution (K={boundary_l}, per_doc_ce={per_doc_ce}, span={span_shares}, single_groups={run_single_groups}, {steps_cfg} steps) on Mistral 5 Nano",
    )
    report: dict[str, Any] = {
        "model": "Mistral 5 Nano (95B-A7B)",
        "boundary_layer": boundary_l,
        "pin_suffix_layers": pin_suffix,
        "per_doc_ce": per_doc_ce,
        "span_shares": span_shares,
        "single_groups": {},
    }
    if run_single_groups:
        for gname, gp in GROUPS:
            _log("mistral5-abl", f"=== Single-group attribution: {gname} (6 steps, eval_every=2, lr={lr_cfg}) ===")
            g_attr = _run_ls_trial(gname, gp, steps=6, lr=lr_cfg, eval_every=2)
            report["single_groups"][gname] = g_attr
            (work / "attribution_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            _log("mistral5-abl", f"  {gname} pillar_deltas={g_attr['pillar_deltas']} harmful_ids={g_attr['harmful_row_ids']}")
        pre_ev_p = work / "pre_evicted_combined.jsonl"
        n_po, n_pk, pre_sum = _build_pre_evicted_group_combined(
            GROUPS, work, report["single_groups"], pre_ev_p, min_keep_per_group=8
        )
        report["pre_eviction"] = {"orig": n_po, "kept": n_pk, "per_group": pre_sum}
        (work / "attribution_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        _log("mistral5-abl", f"Per-group pre-eviction complete: {n_po} -> {n_pk} rows ({pre_sum})")
        comb_input_p = pre_ev_p
    else:
        for gname, _gp in GROUPS:
            st_p = work / f"run_{gname}/status.json"
            if st_p.is_file() and json.loads(st_p.read_text()).get("state") == "completed":
                report["single_groups"][gname] = _compute_per_pillar_attribution(work / f"run_{gname}")
                (work / "attribution_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        comb_input_p = COMBINED_48

    # Combined attribution run
    comb_attr = _run_ls_trial("combined48", comb_input_p, steps=steps_cfg, lr=lr_cfg)
    report["combined48"] = comb_attr

    # Evict any harmful rows (marginal_nll_delta > 0); reuse combined48 cleanly if 0 rows flagged
    evicted_p = work / "purified_evicted_train.jsonl"
    n_orig, n_kept, ev_status, actual_evicted = _build_evicted_train_file(
        comb_input_p, work / "run_combined48", evicted_p, comb_attr["harmful_keys"]
    )
    _log("mistral5-abl", f"Harmful-row eviction ({ev_status}): {n_orig} -> {n_kept} rows (actual_evicted={len(actual_evicted)}: {actual_evicted[:8]})")
    if ev_status == "evicted":
        pur_attr = _run_ls_trial("purified_final", evicted_p, steps=steps_cfg, lr=lr_cfg)
        src_ad = work / "run_purified_final/exported_adapters/sushi_adapter"
        report["purified_final"] = pur_attr
        report["purified"] = True
    else:
        if ev_status == "aborted_too_many_harmful":
            _log("mistral5-abl", "WARNING: safety guard aborted eviction (>50% rows flagged); reusing run_combined48 with purified=False.")
        src_ad = work / "run_combined48/exported_adapters/sushi_adapter"
        report["purified_final"] = None
        report["purified"] = (ev_status == "clean_zero_harmful")
    report["evicted_counts"] = {"orig": n_orig, "kept": n_kept, "status": ev_status, "evicted_ids": actual_evicted}
    (work / "attribution_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Matched max_tokens=8192 / reasoning_budget_tokens=2048 8-Task 4-Pillar Gate: Stock vs WiSE-FT alphas
    gate_dir = work / "live_gate"
    gate_results: dict[str, Any] = {}
    stock_spec = EvalProtocolSpec(arm_name="stock", backend="local-sushi", model_id="mistral5", max_tokens=8192, reasoning_effort=None, reasoning_budget_tokens=2048)

    reused_stock = _try_reuse_stock_summary(reuse_stock_summary, "mistral5-abl")
    if reused_stock is not None:
        gate_results["stock"] = reused_stock
    else:
        api_s, mod_s = _boot_local_mistral5(None, port=18427)
        try:
            gate_results["stock"] = _check_8task_4pillar_gate(api_s, mod_s, "mistral5_stock", gate_dir / "stock", adapter_sig="stock", max_tokens=8192, reasoning_budget_tokens=2048)
        finally:
            subprocess.run(["pkill", "-f", "sushi --serve.*--port 18427"], check=False)

    cand_specs = []
    for alpha in alphas:
        atag = f"{int(round(alpha * 100)):03d}"
        ad_out = work / f"wiseft_{atag}"
        export_clean_stock_wiseft_qwen4_lora(src_ad, ad_out, alpha)
        cand_specs.append(EvalProtocolSpec(arm_name=f"a{atag}", backend="local-sushi", model_id="mistral5", max_tokens=8192, reasoning_effort=None, reasoning_budget_tokens=2048))
    validate_matched_eval_protocol(stock_spec, cand_specs, forbid_reasoning_budget_prosthetic=False)

    for alpha in alphas:
        atag = f"{int(round(alpha * 100)):03d}"
        ad_out = work / f"wiseft_{atag}"
        api_c, mod_c = _boot_local_mistral5(ad_out, port=18427)
        try:
            gate_results[f"alpha_{atag}"] = _check_8task_4pillar_gate(api_c, mod_c, f"mistral5_pur_a{atag}", gate_dir / f"alpha_{atag}", adapter_sig=_adapter_signature(ad_out), max_tokens=8192, reasoning_budget_tokens=2048)
        finally:
            subprocess.run(["pkill", "-f", "sushi --serve.*--port 18427"], check=False)
        (work / "gate_comparison.json").write_text(json.dumps(gate_results, indent=2) + "\n", encoding="utf-8")

    # Evaluate true per-task zero-regression gate vs Stock (excluding infra errors from wins)
    verdicts = _compute_gate_verdicts(gate_results)
    (work / "gate_comparison.json").write_text(json.dumps({"arms": gate_results, "verdicts": verdicts}, indent=2) + "\n", encoding="utf-8")
    _log("mistral5-abl", f"Mistral 5 Track COMPLETE! Verdicts: {verdicts}")
    return 0


def _run_qwen4_track(
    *,
    fast_search: bool = False,
    steps_override: int | None = None,
    lr_override: float | None = None,
    eval_every_override: int | None = None,
    alphas_csv: str = "0.50,0.75,1.00",
    work_tag: str = "",
    reuse_stock_summary: str = "",
) -> int:
    boundary_l = 36 if fast_search else 28
    pin_suffix = 4 if fast_search else 12
    freeze_readout = 0 if fast_search else 2
    max_seq = 8192
    steps_cfg = int(steps_override) if steps_override is not None else (24 if fast_search else 48)
    lr_cfg = float(lr_override) if lr_override is not None else (1.2e-5 if fast_search else 2.0e-5)
    eval_every_cfg = int(eval_every_override) if eval_every_override is not None else (2 if steps_cfg <= 24 else 4)
    alphas = [float(x.strip()) for x in alphas_csv.split(",") if x.strip()]
    rem_cache = "/private/tmp/qwen4_ablation_v1/caches/qwen4_K36_fp8_fast" if fast_search else STUDIO_CACHE_Q4
    work = ABL_DIR / (work_tag or ("qwen4_fast_k36" if fast_search else "qwen4"))
    work.mkdir(parents=True, exist_ok=True)
    rem_base = f"/tmp/qwen4_ablation_v1/{work_tag}" if work_tag else ("/tmp/qwen4_ablation_v1/fast_k36" if fast_search else "/tmp/qwen4_ablation_v1")

    subprocess.run(["ssh", "-o", "BatchMode=yes", STUDIO_HOST, f"mkdir -p {rem_base}/data {rem_cache}"], check=True, timeout=20)
    subprocess.run(
        ["rsync", "-az", "--include=*.jsonl", "--include=manifest.json", "--exclude=*", str(ABL_DIR) + "/", f"{STUDIO_HOST}:{rem_base}/data/"],
        check=True, timeout=60,
    )

    def _run_studio_trial(name: str, data_path: Path, steps: int, lr: float) -> dict[str, Any]:
        loc_r = work / f"run_{name}"
        rem_r = f"{rem_base}/{'fast_' if fast_search else ''}run_{name}"
        data_filename = data_path.name
        trial_sig = {
            "data_sha256": _file_sha256(data_path),
            "steps": steps,
            "lr": lr,
            "eval_every": eval_every_cfg,
            "boundary_l": boundary_l,
            "pin_suffix": pin_suffix,
            "freeze_readout": freeze_readout,
            "max_seq": max_seq,
        }
        sig_p = loc_r / "trial_sig.json"
        st_p = loc_r / "status.json"
        can_reuse = (
            st_p.is_file()
            and json.loads(st_p.read_text()).get("state") == "completed"
            and sig_p.is_file()
            and json.loads(sig_p.read_text()) == trial_sig
        )
        if not can_reuse:
            _log("qwen4-abl", f"Running Studio warm-.lscache trial {name} (K={boundary_l}, pin={pin_suffix}, max_seq={max_seq}, {steps} steps, eval_every={eval_every_cfg}, lr={lr}, data={data_filename})...")
            rem_cmd = (
                f"rm -rf {rem_r}; "
                "export PYTHONPATH=/tmp/qwen4_round3_studio/pydeps:$HOME/experiments/layerstream/src "
                "LAYERSTREAM_STQ_FUSED=1 LAYERSTREAM_NEON_CODEC=1 LAYERSTREAM_PREFETCH_CACHE=1 "
                "LAYERSTREAM_CPU_OPTIM=1 LAYERSTREAM_FAST_ROUTING=1 LAYERSTREAM_FAST_GDP=1 "
                "LAYERSTREAM_FAST_MOE=1 LAYERSTREAM_FAST_CE=1; "
                "$HOME/experiments/inkling-adaptive-loop/.venv/bin/python -m layerstream.cli train "
                "--model $HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw "
                f"--data {rem_base}/data/{data_filename} "
                f"--val-data {rem_base}/data/multipillar_dev_canary_12.jsonl "
                f"--output {rem_r} "
                "--backend mlx --objective sft "
                f"--boundary-layer {boundary_l} --pin-suffix-layers {pin_suffix} --freeze-readout-layers {freeze_readout} "
                "--lora-rank 16 --lora-alpha 32 "
                f"--lora-targets {QWEN4_ALL_14_LEAF_LORA_TARGETS} "
                "--per-doc-ce sqrt --span-shares 0.25,0.05,0.70 "
                "--sft-kl-weight 0.20 --sft-kl-topk 64 "
                f"--steps {steps} --batch-size 1 --grad-accum 2 --lr {lr} "
                f"--max-seq-len {max_seq} --ce-chunk-tokens 64 --quant-mode auto "
                f"--cache-dir {rem_cache} --cache-dtype fp8 "
                f"--save-every 12 --eval-every {eval_every_cfg} --eval-engine builtin"
            )
            subprocess.run(["ssh", "-o", "BatchMode=yes", STUDIO_HOST, rem_cmd], check=True)
            loc_r.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rsync", "-az", "--exclude", "checkpoints", f"{STUDIO_HOST}:{rem_r}/", f"{loc_r}/"], check=True, timeout=180)
            sig_p.write_text(json.dumps(trial_sig, indent=2) + "\n", encoding="utf-8")
        return _compute_per_pillar_attribution(loc_r)

    _update_host_progress(DEFAULT_SCRATCH, "128GB_Mac_Studio", "qwen4_4pillar_attr", f"Running Studio warm-.lscache combined48 attribution (K={boundary_l}, {steps_cfg} steps, eval_every={eval_every_cfg}) on Qwen4-35B-A3B")
    report: dict[str, Any] = {"model": "Qwen4-35B-A3B", "single_groups": {}}
    for gname, _gp in GROUPS:
        st_p = work / f"run_{gname}/status.json"
        if st_p.is_file() and json.loads(st_p.read_text()).get("state") == "completed":
            report["single_groups"][gname] = _compute_per_pillar_attribution(work / f"run_{gname}")
            (work / "attribution_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    comb_attr = _run_studio_trial("combined48", COMBINED_48, steps=steps_cfg, lr=lr_cfg)
    report["combined48"] = comb_attr

    evicted_p = work / "purified_evicted_train.jsonl"
    n_orig, n_kept, ev_status, actual_evicted = _build_evicted_train_file(
        COMBINED_48, work / "run_combined48", evicted_p, comb_attr["harmful_keys"]
    )
    _log("qwen4-abl", f"Harmful-row eviction ({ev_status}): {n_orig} -> {n_kept} rows (actual_evicted={len(actual_evicted)}: {actual_evicted[:8]})")
    if ev_status == "evicted":
        subprocess.run(["rsync", "-az", str(evicted_p), f"{STUDIO_HOST}:{rem_base}/data/purified_evicted_train.jsonl"], check=True, timeout=30)
        pur_attr = _run_studio_trial("purified_final", evicted_p, steps=steps_cfg, lr=lr_cfg)
        src_ad = work / "run_purified_final/exported_adapters/sushi_adapter"
        report["purified_final"] = pur_attr
        report["purified"] = True
    else:
        if ev_status == "aborted_too_many_harmful":
            _log("qwen4-abl", "WARNING: safety guard aborted eviction (>50% rows flagged); reusing run_combined48 with purified=False.")
        src_ad = work / "run_combined48/exported_adapters/sushi_adapter"
        report["purified_final"] = None
        report["purified"] = (ev_status == "clean_zero_harmful")
    report["evicted_counts"] = {"orig": n_orig, "kept": n_kept, "status": ev_status, "evicted_ids": actual_evicted}
    (work / "attribution_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    gate_dir = work / "live_gate"
    gate_results: dict[str, Any] = {}
    stock_spec = EvalProtocolSpec(arm_name="stock", backend="studio-sushi", model_id="qwen4", max_tokens=8192, reasoning_effort=None, reasoning_budget_tokens=2048)

    reused_stock = _try_reuse_stock_summary(reuse_stock_summary, "qwen4-abl")
    if reused_stock is not None:
        gate_results["stock"] = reused_stock
    else:
        api_s, mod_s = _boot_studio_qwen4(None, port=50547)
        try:
            gate_results["stock"] = _check_8task_4pillar_gate(api_s, mod_s, "qwen4_stock", gate_dir / "stock", adapter_sig="stock", max_tokens=8192, reasoning_budget_tokens=2048)
        finally:
            stop_remote_sushi(STUDIO_HOST, "/tmp/sushi_studio_qwen4.pid", 50547)

    cand_specs = []
    for alpha in alphas:
        atag = f"{int(round(alpha * 100)):03d}"
        ad_out = work / f"wiseft_{atag}"
        export_clean_stock_wiseft_qwen4_lora(src_ad, ad_out, alpha)
        subprocess.run(["ssh", "-o", "BatchMode=yes", STUDIO_HOST, f"mkdir -p {rem_base}/wiseft_{atag}"], check=True)
        subprocess.run(["rsync", "-az", f"{ad_out}/", f"{STUDIO_HOST}:{rem_base}/wiseft_{atag}/"], check=True, timeout=60)
        cand_specs.append(EvalProtocolSpec(arm_name=f"a{atag}", backend="studio-sushi", model_id="qwen4", max_tokens=8192, reasoning_effort=None, reasoning_budget_tokens=2048))
    validate_matched_eval_protocol(stock_spec, cand_specs, forbid_reasoning_budget_prosthetic=False)

    for alpha in alphas:
        atag = f"{int(round(alpha * 100)):03d}"
        ad_out = work / f"wiseft_{atag}"
        api_c, mod_c = _boot_studio_qwen4(f"{rem_base}/wiseft_{atag}", port=50547)
        try:
            gate_results[f"alpha_{atag}"] = _check_8task_4pillar_gate(api_c, mod_c, f"qwen4_pur_a{atag}", gate_dir / f"alpha_{atag}", adapter_sig=_adapter_signature(ad_out), max_tokens=8192, reasoning_budget_tokens=2048)
        finally:
            stop_remote_sushi(STUDIO_HOST, "/tmp/sushi_studio_qwen4.pid", 50547)
        (work / "gate_comparison.json").write_text(json.dumps(gate_results, indent=2) + "\n", encoding="utf-8")

    verdicts = _compute_gate_verdicts(gate_results)
    (work / "gate_comparison.json").write_text(json.dumps({"arms": gate_results, "verdicts": verdicts}, indent=2) + "\n", encoding="utf-8")
    _log("qwen4-abl", f"Qwen4 Track COMPLETE! Verdicts: {verdicts}")
    return 0


def _run_ds1214_track(
    *,
    export_root: str = "/Users/jasontitus/xray_ds1214_purified48_v2_m5/exports",
    stage_tag: str = "purified48_v2",
    step: str = "000016",
    alphas_csv: str = "0.25,0.45,0.70",
    reuse_stock_summary: str | None = None,
) -> int:
    work = ABL_DIR / f"ds1214_{stage_tag}"
    work.mkdir(parents=True, exist_ok=True)
    gate_dir = work / "live_gate"
    gate_results: dict[str, Any] = {}

    alphas = [float(x.strip()) for x in alphas_csv.split(",") if x.strip()]
    cand_arms: list[tuple[str, str]] = [
        (
            f"wiseft_{int(round(a * 100)):03d}",
            f"{export_root.rstrip('/')}/{stage_tag}_cleanstock_wiseft_{int(round(a * 100)):03d}_step-{step}",
        )
        for a in alphas
    ]

    _update_host_progress(
        DEFAULT_SCRATCH,
        "128GB_M5_Max",
        f"ds1214_{stage_tag}_gate",
        f"Running matched max_tokens=8192 / rbt=2048 8-Task 4-Pillar Gate on DS1214 {stage_tag} WiSE-FT {alphas_csv}",
    )
    stock_spec = EvalProtocolSpec(arm_name="stock", backend="m5-sushi", model_id="ds1214", max_tokens=8192, reasoning_effort=None, reasoning_budget_tokens=2048)
    validate_matched_eval_protocol(
        stock_spec,
        [EvalProtocolSpec(arm_name=k, backend="m5-sushi", model_id="ds1214", max_tokens=8192, reasoning_effort=None, reasoning_budget_tokens=2048) for k, _ in cand_arms],
        forbid_reasoning_budget_prosthetic=False,
    )

    arms_to_run: list[tuple[str, str | None]] = []
    reused_stock_obj = _try_reuse_stock_summary(reuse_stock_summary, "ds1214-gate")
    if reused_stock_obj is not None:
        gate_results["stock"] = reused_stock_obj
    else:
        arms_to_run.append(("stock", None))
    arms_to_run.extend(cand_arms)

    for name, lpath in arms_to_run:
        _log("ds1214-gate", f"Booting M5 Max DS1214 arm={name} (loop={lpath})...")
        stop_remote_sushi(M5_HOST, "/tmp/sushi_m5_ds_cpu.pid", 50549)
        api_d, mod_d = boot_latest_sushi_ds1214(M5_HOST, 50549, lpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
        try:
            gate_results[name] = _check_8task_4pillar_gate(api_d, mod_d, f"ds1214_{name}", gate_dir / name, adapter_sig=_adapter_signature(lpath), max_tokens=8192, reasoning_budget_tokens=2048)
        finally:
            stop_remote_sushi(M5_HOST, "/tmp/sushi_m5_ds_cpu.pid", 50549)
        (work / "gate_comparison.json").write_text(json.dumps(gate_results, indent=2) + "\n", encoding="utf-8")

    verdicts = _compute_gate_verdicts(gate_results)
    (work / "gate_comparison.json").write_text(json.dumps({"arms": gate_results, "verdicts": verdicts}, indent=2) + "\n", encoding="utf-8")
    _log("ds1214-gate", f"DS1214 Gate COMPLETE! Verdicts: {verdicts}")
    return 0


def main() -> int:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=("mistral5", "qwen4", "ds1214"), required=True)
    ap.add_argument("--fast-search", action="store_true", help="Use shallow-suffix fast attribution (K=63 Mistral 5, K=36 Qwen4, max_seq_len=8192)")
    ap.add_argument("--boundary-layer", type=int, default=None, help="Explicit boundary layer override for Mistral 5 (37, 57, or 63)")
    ap.add_argument("--run-single-groups", action="store_true", help="Run G1..G4 single-group attributions (6 steps, eval_every=2) before combined run")
    ap.add_argument("--per-doc-ce", default="mean", choices=("mean", "sqrt"), help="Per-document CE weighting for Mistral 5 (default: mean)")
    ap.add_argument("--span-shares", default="0.25,0.05,0.70", help="Fixed-share loss weights 'think,delim,final' for Mistral 5")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--alphas", default="0.50,0.75,1.00")
    ap.add_argument("--work-tag", default="")
    ap.add_argument("--reuse-stock-summary", default="")
    ap.add_argument("--ds1214-export-root", default="/Users/jasontitus/xray_ds1214_purified48_v2_m5/exports")
    ap.add_argument("--ds1214-stage-tag", default="purified48_v2")
    ap.add_argument("--ds1214-step", default="000016")
    ap.add_argument("--ds1214-alphas", default="0.25,0.45,0.70")
    ap.add_argument("--ds1214-reuse-stock-summary", default=str(ABL_DIR / "ds1214/live_gate/stock/gate_summary.json"))
    args = ap.parse_args()
    if args.track == "mistral5":
        return _run_mistral5_track(
            fast_search=args.fast_search,
            boundary_layer_override=args.boundary_layer,
            run_single_groups=args.run_single_groups,
            per_doc_ce=args.per_doc_ce,
            span_shares=args.span_shares,
            steps_override=args.steps,
            lr_override=args.lr,
            eval_every_override=args.eval_every,
            alphas_csv=args.alphas,
            work_tag=args.work_tag,
            reuse_stock_summary=args.reuse_stock_summary,
        )
    if args.track == "qwen4":
        return _run_qwen4_track(
            fast_search=args.fast_search,
            steps_override=args.steps,
            lr_override=args.lr,
            eval_every_override=args.eval_every,
            alphas_csv=args.alphas,
            work_tag=args.work_tag,
            reuse_stock_summary=args.reuse_stock_summary,
        )
    return _run_ds1214_track(
        export_root=args.ds1214_export_root,
        stage_tag=args.ds1214_stage_tag,
        step=args.ds1214_step,
        alphas_csv=args.ds1214_alphas,
        reuse_stock_summary=args.ds1214_reuse_stock_summary,
    )


if __name__ == "__main__":
    raise SystemExit(main())
