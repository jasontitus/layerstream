#!/usr/bin/env python3
"""On-Policy LayerStream DPO Driver for Mistral 5 Nano (95B-A7B) on 64 GB Apple M2 Max.

Chains cleanly after a finished K=57 SFT run (`--wait-for-sft` polls until
`<sft-work-dir>/gate_comparison.json` exists and port 18427 is free):
  1. Select clean K=57 SFT warmstart adapter + best non-regressing rollout-mining adapter.
  2. Mine Mistral 5's own on-policy failures across all 48 train + 12 canary prompts using
     real hardware verifiers (`xcrun metal -std=metal4.0` on M5 CPU, `clang`/`rustc`/`zig`,
     live `coremltools` `ct.convert` on M1 mini, `clang -fobjc-arc -fsyntax-only`).
     Strict failure-only rule: never put a verified-passing rollout into `rejected`.
  3. Run warm-`.lscache` LayerStream DPO (`--objective dpo`, K=57, pin=15, `--dpo-beta 0.05`,
     `--eval-every 2` on failure-mined val pairs) warm-started from the clean K=57 SFT adapter.
  4. Gate Clean-Stock WiSE-FT `{0.35, 0.55, 0.80, 1.00}` on the matched `max_tokens=8192 / rbt=2048`
     8-Task 4-Pillar Gate (reusing verified Stock 3/8) and save side-by-side comparison vs SFT.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path(
    "/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch"
)
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(DEFAULT_SCRATCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from layerstream.fast_tournament import EvalProtocolSpec, validate_matched_eval_protocol  # noqa: E402
from layerstream.zero_regression_gate import export_clean_stock_wiseft_qwen4_lora  # noqa: E402
from run_layerstream_4pillar_ablation_and_eval import (  # noqa: E402
    ABL_DIR,
    CANARY_12,
    COMBINED_48,
    FENCED_RE,
    FORBIDDEN_OBJC,
    LOCAL_PY,
    M1_HOST,
    M1_PY,
    M5_CACHE_K57,
    M5_HOST,
    _adapter_signature,
    _boot_local_mistral5,
    _chat_completion,
    _check_8task_4pillar_gate,
    _compute_gate_verdicts,
    _expected_cpu_langs,
    _extract_stderr_error,
    _try_reuse_stock_summary,
    _wait_port_down,
)

PILLAR_MAP: dict[str, str] = {
    "metal3_msl": "metal_nax",
    "metal4_mpp_msl": "metal_nax",
    "cpu-xray": "cpu_xray",
    "cpu_xray_embedded_additive": "cpu_xray",
    "coreml_mil_ane": "ane_mil",
    "universal_hybrid_objc": "univ_hybrid_objc",
}

MAX_REJECTED_REASONING_CHARS = 4500
REASONING_HEAD_CHARS = 2200
REASONING_TAIL_CHARS = 2200
ROLLOUT_PORT = 18427


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"[{ts}] [mistral5-dpo] {msg}", flush=True)


def _classify_pillar(row: dict[str, Any], idx: int, split: str) -> str:
    raw = str(row.get("pillar") or row.get("domain") or "").strip()
    if raw in PILLAR_MAP:
        return PILLAR_MAP[raw]
    if split == "train":
        if 0 <= idx < 12:
            return "metal_nax"
        if 12 <= idx < 24:
            return "cpu_xray"
        if 24 <= idx < 36:
            return "ane_mil"
        if 36 <= idx < 48:
            return "univ_hybrid_objc"
    elif split == "val":
        if 0 <= idx < 3:
            return "metal_nax"
        if 3 <= idx < 6:
            return "cpu_xray"
        if 6 <= idx < 9:
            return "ane_mil"
        if 9 <= idx < 12:
            return "univ_hybrid_objc"
    raise ValueError(f"Cannot classify pillar for split={split} idx={idx} raw={raw!r} id={row.get('id')!r}")


def _trim_reasoning(reasoning: str) -> str:
    if len(reasoning) <= MAX_REJECTED_REASONING_CHARS:
        return reasoning
    return f"{reasoning[:REASONING_HEAD_CHARS]}\n...\n{reasoning[-REASONING_TAIL_CHARS:]}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _select_sft_adapters(sft_work_dir: Path) -> tuple[Path, Path, dict[str, Any]]:
    pur_ad = sft_work_dir / "run_purified_final/exported_adapters/sushi_adapter"
    comb_ad = sft_work_dir / "run_combined48/exported_adapters/sushi_adapter"
    if pur_ad.is_dir() and (pur_ad / "adapter.safetensors").is_file():
        warmstart_ad = pur_ad
    elif comb_ad.is_dir() and (comb_ad / "adapter.safetensors").is_file():
        warmstart_ad = comb_ad
    else:
        raise FileNotFoundError(
            f"No K=57 SFT sushi_adapter found under {pur_ad} or {comb_ad}"
        )

    rollout_ad: Path | None = None
    choice_meta: dict[str, Any] = {"warmstart_adapter": str(warmstart_ad)}
    gc_p = sft_work_dir / "gate_comparison.json"
    if gc_p.is_file():
        gc = json.loads(gc_p.read_text(encoding="utf-8"))
        arms = gc.get("arms", gc)
        verdicts = gc.get("verdicts") or {}
        if not verdicts and "stock" in arms:
            verdicts = _compute_gate_verdicts(arms)
        candidates: list[tuple[int, int, int, str]] = []
        for arm_name, v in verdicts.items():
            if not arm_name.startswith("alpha_"):
                continue
            atag = arm_name.split("alpha_", 1)[1]
            ad_p = sft_work_dir / f"wiseft_{atag}"
            if not (ad_p.is_dir() and (ad_p / "adapter.safetensors").is_file()):
                continue
            eligible = 1 if v.get("eligible") else 0
            zero_reg = 1 if len(v.get("regressions") or []) == 0 and len(v.get("infra_errors") or []) == 0 else 0
            passed = int((arms.get(arm_name) or {}).get("passed") or 0)
            if zero_reg:
                candidates.append((eligible, zero_reg, passed, arm_name))
        if candidates:
            candidates.sort(reverse=True)
            best_arm = candidates[0][3]
            atag = best_arm.split("alpha_", 1)[1]
            rollout_ad = sft_work_dir / f"wiseft_{atag}"
            choice_meta["rollout_selection"] = f"gate:{best_arm}"
            choice_meta["rollout_gate_passed"] = candidates[0][2]
            choice_meta["rollout_gate_eligible"] = bool(candidates[0][0])

    if rollout_ad is None:
        w55 = sft_work_dir / "wiseft_055"
        if w55.is_dir() and (w55 / "adapter.safetensors").is_file():
            rollout_ad = w55
            choice_meta["rollout_selection"] = "fallback:wiseft_055"
        else:
            rollout_ad = warmstart_ad
            choice_meta["rollout_selection"] = "fallback:warmstart_adapter"

    choice_meta["rollout_adapter"] = str(rollout_ad)
    return warmstart_ad, rollout_ad, choice_meta


def _verify_rollout(pillar: str, tid: str, ans: str) -> tuple[bool, bool, bool, str]:
    """Run exact hardware verifier for one rollout. Returns (ok, infra_error, missing_fence, detail)."""
    if not ans.strip():
        return False, False, True, "length_cap_empty"

    if pillar == "metal_nax":
        msl_blks = [cd for lg, cd in FENCED_RE.findall(ans) if lg.strip().lower() in ("metal", "msl")]
        json_blks = [cd for lg, cd in FENCED_RE.findall(ans) if lg.strip().lower() == "json"]
        if not msl_blks or not json_blks:
            return False, False, True, f"missing_fence:metal={bool(msl_blks)},json={bool(json_blks)}"
        try:
            from eval_stage_next_vs_baseline import batch_static_compile_on_m5_cpu

            vr = batch_static_compile_on_m5_cpu(
                M5_HOST, [{"task_id": tid, "visible_answer": ans}], metal_std="metal4.0"
            )
            st = (vr.get(tid) or {}).get("status")
            ok = st == "compile_ok"
            detail = str(st if ok else (vr.get(tid) or {}).get("error", st))[:200]
            return ok, False, False, detail
        except Exception as exc:
            return False, True, False, f"metal_verify_infra:{type(exc).__name__}:{exc}"[:200]

    if pillar == "cpu_xray":
        allowed_langs = _expected_cpu_langs(tid)
        blks = [(lg, cd) for lg, cd in FENCED_RE.findall(ans) if lg.strip().lower() in allowed_langs]
        if not blks:
            return False, False, True, f"missing_cpu_fence:expected={','.join(allowed_langs)}"
        lg0, cd0 = blks[0]
        try:
            with tempfile.TemporaryDirectory() as td:
                tp = Path(td)
                low_lg = lg0.strip().lower()
                if low_lg in ("c", "c11"):
                    sf = tp / "t.c"
                    sf.write_text(cd0, encoding="utf-8")
                    cp = subprocess.run(
                        ["clang", "-O3", "-std=c11", "-c", str(sf), "-o", str(tp / "t.o")],
                        capture_output=True, text=True, timeout=20,
                    )
                elif low_lg in ("rust", "rs"):
                    sf = tp / "t.rs"
                    sf.write_text(cd0, encoding="utf-8")
                    rustc_bin = shutil.which("rustc") or "/opt/homebrew/bin/rustc"
                    cp = subprocess.run(
                        [rustc_bin, "--crate-type", "lib", "-O", "--edition=2021", str(sf), "-o", str(tp / "t.rlib")],
                        capture_output=True, text=True, timeout=25,
                    )
                elif low_lg == "zig":
                    sf = tp / "t.zig"
                    sf.write_text(cd0, encoding="utf-8")
                    zig_bin = shutil.which("zig") or "/opt/homebrew/bin/zig"
                    cp = subprocess.run(
                        [zig_bin, "build-obj", "-O", "ReleaseFast", str(sf)],
                        cwd=td, capture_output=True, text=True, timeout=25,
                    )
                else:
                    sf = tp / "t.cpp"
                    sf.write_text(cd0, encoding="utf-8")
                    cp = subprocess.run(
                        ["clang++", "-O3", "-std=c++20", "-c", str(sf), "-o", str(tp / "t.o")],
                        capture_output=True, text=True, timeout=20,
                    )
                ok = cp.returncode == 0
                detail = "compile_ok" if ok else _extract_stderr_error(cp.stderr or "", 200)
                return ok, False, False, detail
        except subprocess.TimeoutExpired as exc:
            return False, True, False, f"timeout:cpu_compile:{exc.timeout}s"

    if pillar == "ane_mil":
        py_blks = [cd for lg, cd in FENCED_RE.findall(ans) if lg.strip().lower() in ("python", "py")]
        if not py_blks:
            return False, False, True, "missing_python_fence"
        b64 = base64.b64encode(py_blks[0].encode("utf-8")).decode("ascii")
        rem = (
            "import base64, numpy as np, coremltools as ct\n"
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
            "  print('__ERR__' + f'{type(e).__name__}: {str(e)[:180]}')\n"
        )
        try:
            cp = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", f"jasontitus@{M1_HOST}", f"{M1_PY} -"],
                input=rem, text=True, capture_output=True, timeout=120,
            )
            out_s = cp.stdout or ""
            if "__OK__" in out_s:
                return True, False, False, "ct_convert_ok"
            if "__ERR__" in out_s:
                return False, False, False, out_s.split("__ERR__", 1)[1][:200].replace("\n", " ")
            if cp.returncode != 0:
                return False, True, False, f"ssh_fail:rc={cp.returncode}:{(cp.stderr or out_s)[-140:].replace(chr(10), ' ')}"
            return False, False, False, (out_s or cp.stderr or "mil_fail")[-180:].replace("\n", " ")
        except subprocess.TimeoutExpired as exc:
            return False, True, False, f"timeout:m1_mil:{exc.timeout}s"

    if pillar == "univ_hybrid_objc":
        objc_blks = [
            cd for lg, cd in FENCED_RE.findall(ans)
            if lg.strip().lower() in ("objc", "objective-c", "m") or "#import <Foundation/Foundation.h>" in cd
        ]
        if not objc_blks:
            return False, False, True, "missing_objc_fence"
        bad = [t for t in FORBIDDEN_OBJC if t in objc_blks[0]]
        if bad:
            return False, False, False, f"forbidden_arc:{bad}"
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
            return ok, False, False, detail
        except subprocess.TimeoutExpired as exc:
            return False, True, False, f"timeout:objc_syntax:{exc.timeout}s"
        finally:
            tp.unlink(missing_ok=True)

    raise ValueError(f"Unknown pillar {pillar!r}")


def _mine_split(
    api_base: str,
    model_id: str,
    rows: list[dict[str, Any]],
    split: str,
    cache_dir: Path,
    adapter_sig: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    pairs: list[dict[str, Any]] = []
    per_pillar_counts: dict[str, dict[str, int]] = {}
    err_counter: dict[str, Counter[str]] = {}

    for idx, row in enumerate(rows):
        pillar = _classify_pillar(row, idx, split)
        tid = str(row.get("task_id") or row.get("id") or f"{split}_{idx}")
        msgs = row["messages"]
        prompt_msgs = [{"role": m["role"], "content": m["content"]} for m in msgs[:-1]]
        chosen_asst = dict(msgs[-1])
        sig = hashlib.sha256(
            json.dumps(
                {"adapter_sig": adapter_sig, "split": split, "idx": idx, "tid": tid, "msgs": prompt_msgs, "v": "dpo_mine_v1"},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:12]
        cache_p = cache_dir / f"{split}_{idx:02d}_{sig}.json"

        rec: dict[str, Any] | None = None
        if cache_p.is_file():
            try:
                loaded = json.loads(cache_p.read_text(encoding="utf-8"))
                if not loaded.get("infra_error"):
                    rec = loaded
            except Exception:
                rec = None

        if rec is None:
            _log(f"Mining {split}[{idx:02d}/{len(rows)}] {pillar}/{tid}...")
            try:
                gen = _chat_completion(
                    api_base, model_id, prompt_msgs, max_tokens=6144, reasoning_budget_tokens=1536, timeout_s=480.0
                )
                ans = gen["content"]
                rsn = gen["reasoning_content"]
                ok, infra_error, missing_fence, detail = _verify_rollout(pillar, tid, ans)
                if not ans.strip() and not infra_error and gen["finish_reason"] == "length":
                    detail = "length_cap_empty"
                rec = {
                    "split": split,
                    "idx": idx,
                    "task_id": tid,
                    "group_id": str(row.get("group_id") or tid),
                    "pillar": pillar,
                    "ok": ok,
                    "infra_error": infra_error,
                    "missing_fence": missing_fence,
                    "finish_reason": gen["finish_reason"],
                    "completion_tokens": gen["completion_tokens"],
                    "wall_s": gen["wall_s"],
                    "detail": detail,
                    "reasoning_content": rsn,
                    "content": ans,
                }
            except Exception as exc:
                rec = {
                    "split": split,
                    "idx": idx,
                    "task_id": tid,
                    "group_id": str(row.get("group_id") or tid),
                    "pillar": pillar,
                    "ok": False,
                    "infra_error": True,
                    "missing_fence": True,
                    "finish_reason": "error",
                    "completion_tokens": 0,
                    "wall_s": 0.0,
                    "detail": f"http:{exc}"[:200],
                    "reasoning_content": "",
                    "content": "",
                }
            if not rec["infra_error"]:
                cache_p.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        st = per_pillar_counts.setdefault(pillar, {"total": 0, "passed": 0, "failed_mined": 0, "infra_error": 0})
        st["total"] += 1
        if rec.get("infra_error"):
            st["infra_error"] += 1
        elif rec.get("ok"):
            st["passed"] += 1
        else:
            st["failed_mined"] += 1
            err_counter.setdefault(pillar, Counter())[str(rec.get("detail") or "")[:100]] += 1
            rej_asst = {
                "role": "assistant",
                "reasoning_content": _trim_reasoning(str(rec.get("reasoning_content") or "")),
                "content": str(rec.get("content") or ""),
            }
            pairs.append({
                "group_id": str(row.get("group_id") or tid),
                "pillar": pillar,
                "rejected_error": str(rec.get("detail") or "")[:200],
                "chosen": [*prompt_msgs, chosen_asst],
                "rejected": [*prompt_msgs, rej_asst],
            })
        _log(
            f"  {split}[{idx:02d}] {pillar}/{tid}: ok={rec['ok']} infra={rec['infra_error']} "
            f"tok={rec['completion_tokens']} detail={str(rec['detail'])[:90]}"
        )

    summary = {
        "split": split,
        "total_prompts": len(rows),
        "mined_failure_pairs": len(pairs),
        "per_pillar": per_pillar_counts,
        "top_errors": {p: c.most_common(5) for p, c in err_counter.items()},
    }
    return pairs, summary


def _kill_local_sushi(port: int = ROLLOUT_PORT) -> None:
    subprocess.run(["pkill", "-f", f"sushi --serve.*--port {port}"], check=False)
    pid_p = Path(f"/tmp/sushi_local_m5_{port}.pid")
    if pid_p.is_file():
        try:
            pid = int(pid_p.read_text(encoding="utf-8").strip())
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass


def _wait_for_sft_gate(sft_work_dir: Path, poll_s: float = 30.0) -> None:
    gc_p = sft_work_dir / "gate_comparison.json"
    _log(f"Waiting for FINAL K=57 SFT gate completion ('verdicts' key): {gc_p} (polling every {int(poll_s)}s)...")
    while True:
        if gc_p.is_file():
            try:
                obj = json.loads(gc_p.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and isinstance(obj.get("verdicts"), dict) and obj["verdicts"]:
                    break
            except Exception:
                pass
        time.sleep(poll_s)
    _log(f"Detected FINAL {gc_p} with verdicts! Waiting for port {ROLLOUT_PORT} to be free before starting DPO stage...")
    _wait_port_down("127.0.0.1", ROLLOUT_PORT, timeout_s=90.0)


def _dry_run_pillar_check() -> int:
    for split, path in (("train", COMBINED_48), ("val", CANARY_12)):
        rows = _read_jsonl(path)
        counts = Counter(_classify_pillar(r, i, split) for i, r in enumerate(rows))
        _log(f"DRY-RUN {split} ({len(rows)} rows): {dict(counts)}")
        for i, r in enumerate(rows):
            msgs = r["messages"]
            assert msgs[-1]["role"] == "assistant", f"{split}[{i}] last role is not assistant"
            assert len(msgs) >= 2, f"{split}[{i}] missing prompt turns"
    return 0


def main() -> int:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-work-dir", default=str(ABL_DIR / "mistral5_k57_spanmean_4grp"))
    ap.add_argument("--work-tag", default="mistral5_k57_onpolicy_dpo_v1")
    ap.add_argument("--warmstart-adapter", default="")
    ap.add_argument("--rollout-adapter", default="")
    ap.add_argument("--merge-prev-train-pairs", default="")
    ap.add_argument("--wait-for-sft", action="store_true")
    ap.add_argument("--dpo-beta", type=float, default=0.05)
    ap.add_argument("--dpo-norm", default="span", choices=("sum", "mean", "span"))
    ap.add_argument("--span-shares", default="0.15,0.05,0.80")
    ap.add_argument("--dpo-nll-weight", type=float, default=0.12)
    ap.add_argument("--dpo-ref-source", default="stock", choices=("stock", "warmstart"))
    ap.add_argument("--cache-dir", default=str(ABL_DIR / "caches/mistral5_K57_fp8_vnext"))
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--lr", type=float, default=5.0e-6)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--alphas", default="0.35,0.55,0.80,1.00")
    ap.add_argument(
        "--reuse-stock-summary",
        default=str(ABL_DIR / "mistral5_fast_k63/live_gate/stock/gate_summary.json"),
    )
    ap.add_argument("--dry-run-pillars", action="store_true")
    args = ap.parse_args()

    if args.dry_run_pillars:
        return _dry_run_pillar_check()

    sft_work_dir = Path(args.sft_work_dir)
    work = ABL_DIR / args.work_tag
    work.mkdir(parents=True, exist_ok=True)
    alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]

    if args.wait_for_sft:
        _wait_for_sft_gate(sft_work_dir, poll_s=30.0)

    # Stage 1: Select clean K=57 SFT (or explicit Round-2) warmstart & rollout-mining adapter
    if args.warmstart_adapter and args.rollout_adapter:
        warmstart_ad = Path(args.warmstart_adapter)
        rollout_ad = Path(args.rollout_adapter)
        for label, ad_p in (("warmstart_adapter", warmstart_ad), ("rollout_adapter", rollout_ad)):
            if not (ad_p / "adapter.safetensors").is_file():
                raise FileNotFoundError(f"Explicit --{label.replace('_', '-')} missing adapter.safetensors: {ad_p}")
        sel_meta = {
            "warmstart_adapter": str(warmstart_ad),
            "rollout_adapter": str(rollout_ad),
            "rollout_selection": "explicit_cli",
        }
    else:
        warmstart_ad, rollout_ad, sel_meta = _select_sft_adapters(sft_work_dir)
        if args.warmstart_adapter:
            warmstart_ad = Path(args.warmstart_adapter)
            if not (warmstart_ad / "adapter.safetensors").is_file():
                raise FileNotFoundError(f"Explicit --warmstart-adapter missing adapter.safetensors: {warmstart_ad}")
            sel_meta["warmstart_adapter"] = str(warmstart_ad)
        if args.rollout_adapter:
            rollout_ad = Path(args.rollout_adapter)
            if not (rollout_ad / "adapter.safetensors").is_file():
                raise FileNotFoundError(f"Explicit --rollout-adapter missing adapter.safetensors: {rollout_ad}")
            sel_meta["rollout_adapter"] = str(rollout_ad)
            sel_meta["rollout_selection"] = "explicit_cli"
    _log(f"Stage 1 adapter selection: {json.dumps(sel_meta)}")
    (work / "adapter_selection.json").write_text(json.dumps(sel_meta, indent=2) + "\n", encoding="utf-8")

    # Stage 2: On-policy failure mining across all 48 train + 12 canary prompts
    dpo_train_p = work / "onpolicy_dpo_train.jsonl"
    dpo_val_p = work / "onpolicy_dpo_val.jsonl"
    mining_report_p = work / "dpo_mining_report.json"
    if (
        dpo_train_p.is_file() and dpo_train_p.stat().st_size > 0
        and dpo_val_p.is_file() and dpo_val_p.stat().st_size > 0
        and mining_report_p.is_file() and mining_report_p.stat().st_size > 0
    ):
        train_pairs = _read_jsonl(dpo_train_p)
        val_pairs = _read_jsonl(dpo_val_p)
        mining_report = json.loads(mining_report_p.read_text(encoding="utf-8"))
        _log(
            f"Stage 2 skipped (reusing existing mined files in {work}): "
            f"train_pairs={len(train_pairs)}, val_pairs={len(val_pairs)}"
        )
    else:
        train_rows = _read_jsonl(COMBINED_48)
        val_rows = _read_jsonl(CANARY_12)
        rollout_sig = _adapter_signature(rollout_ad)
        mine_dir = work / "mined_rollouts"

        _wait_port_down("127.0.0.1", ROLLOUT_PORT, timeout_s=30.0)
        api_r, mod_r = _boot_local_mistral5(rollout_ad, port=ROLLOUT_PORT)
        try:
            train_pairs, train_sum = _mine_split(api_r, mod_r, train_rows, "train", mine_dir, rollout_sig)
            val_pairs, val_sum = _mine_split(api_r, mod_r, val_rows, "val", mine_dir, rollout_sig)
        finally:
            _kill_local_sushi(ROLLOUT_PORT)
            _wait_port_down("127.0.0.1", ROLLOUT_PORT, timeout_s=20.0)

        if args.merge_prev_train_pairs:
            prev_p = Path(args.merge_prev_train_pairs)
            if prev_p.is_file():
                prev_pairs = _read_jsonl(prev_p)
                seen = {(str(p.get("group_id") or ""), str(p.get("rejected_error") or "")) for p in train_pairs}
                merged = 0
                for p in prev_pairs:
                    key = (str(p.get("group_id") or ""), str(p.get("rejected_error") or ""))
                    if key not in seen:
                        train_pairs.append(p)
                        seen.add(key)
                        merged += 1
                _log(f"Stage 2 merged previous train pairs from {prev_p}: merged_prev_train_pairs={merged}, total_train_pairs={len(train_pairs)}")
            else:
                _log(f"WARNING: --merge-prev-train-pairs file not found: {prev_p}")

        dpo_train_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_pairs), encoding="utf-8")
        dpo_val_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_pairs), encoding="utf-8")
        mining_report = {
            "rollout_adapter": str(rollout_ad),
            "rollout_adapter_sig": rollout_sig,
            "train": train_sum,
            "val": val_sum,
        }
        mining_report_p.write_text(json.dumps(mining_report, indent=2) + "\n", encoding="utf-8")
        _log(f"Stage 2 mining complete: train_pairs={len(train_pairs)}, val_pairs={len(val_pairs)}")
    if len(train_pairs) < 6 or len(val_pairs) < 2:
        raise RuntimeError(
            f"Insufficient failure-mined DPO pairs (train={len(train_pairs)} < 6 or val={len(val_pairs)} < 2); "
            f"inspect {work / 'dpo_mining_report.json'}"
        )

    # Stage 3: Warm-.lscache LayerStream DPO training (K=57, pin=15)
    run_dir = work / "run_dpo_k57"
    if run_dir.exists():
        st_p = run_dir / "status.json"
        if not (st_p.is_file() and json.loads(st_p.read_text()).get("state") == "completed"):
            shutil.rmtree(run_dir)
    if not (run_dir / "status.json").is_file():
        run_dir.mkdir(parents=True, exist_ok=True)
        cache_dir_p = Path(args.cache_dir)
        cache_dir_p.mkdir(parents=True, exist_ok=True)
        model_p = str(Path.home() / ".sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi")
        env = {
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT / "src"),
            "LAYERSTREAM_STQ_FUSED": "1",
            "LAYERSTREAM_NEON_CODEC": "1",
            "LAYERSTREAM_PREFETCH_CACHE": "1",
            "LAYERSTREAM_CPU_OPTIM": "1",
        }
        cmd = [
            LOCAL_PY, "-m", "layerstream.cli", "train",
            "--model", model_p,
            "--data", str(dpo_train_p),
            "--val-data", str(dpo_val_p),
            "--output", str(run_dir),
            "--backend", "mlx", "--objective", "dpo",
            "--boundary-layer", "57", "--pin-suffix-layers", "15",
            "--quant-mode", "mxfp4",
            "--lora-rank", "16", "--lora-alpha", "32",
            "--warmstart-from", str(warmstart_ad),
            "--dpo-beta", str(args.dpo_beta),
            "--dpo-norm", str(args.dpo_norm),
            "--span-shares", str(args.span_shares),
            "--dpo-nll-weight", str(args.dpo_nll_weight),
            "--dpo-ref-source", str(args.dpo_ref_source),
            "--steps", str(args.steps), "--batch-size", "1", "--grad-accum", "2",
            "--lr", str(args.lr), "--max-seq-len", "8192", "--ce-chunk-tokens", "64",
            "--cache-dir", str(cache_dir_p), "--cache-dtype", "fp8",
            "--save-every", "12", "--eval-every", str(args.eval_every), "--eval-engine", "builtin",
        ]
        _log(
            f"Stage 3 launching LayerStream vNext RPO/DPO (K=57, norm={args.dpo_norm}, "
            f"span_shares={args.span_shares}, nll_weight={args.dpo_nll_weight}, "
            f"ref_source={args.dpo_ref_source}, beta={args.dpo_beta}, steps={args.steps}, "
            f"lr={args.lr}, cache_dir={cache_dir_p})..."
        )
        subprocess.run(cmd, env=env, check=True)

    st = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    if st.get("state") != "completed":
        raise RuntimeError(f"DPO run did not complete: state={st.get('state')!r}")
    dropped = int((st.get("dataset") or {}).get("dropped_overlong") or 0)
    if dropped != 0:
        raise RuntimeError(f"DPO run had dropped_overlong={dropped} (expected 0)")
    _log(f"Stage 3 DPO complete! best_val_nll={st.get('best_val_nll')} best_step={st.get('best_step')} dropped_overlong=0")

    # Non-fatal vNext critical-token / margin attribution summary
    for metric_name in ("dpo_margin", "code_head_nll"):
        try:
            cp_attr = subprocess.run(
                [LOCAL_PY, "-m", "layerstream.cli", "attribution", str(run_dir), "--metric", metric_name],
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
                capture_output=True, text=True, timeout=60,
            )
            if cp_attr.returncode == 0 and cp_attr.stdout.strip():
                (work / f"attribution_{metric_name}.json").write_text(cp_attr.stdout, encoding="utf-8")
                _log(f"Saved vNext attribution summary ({metric_name}) to {work / f'attribution_{metric_name}.json'}")
        except Exception as exc:
            _log(f"Non-fatal attribution ({metric_name}) skipped: {exc}")

    # Stage 4: Matched max_tokens=8192 / rbt=2048 8-Task 4-Pillar Gate
    src_ad = run_dir / "exported_adapters/sushi_adapter"
    gate_dir = work / "live_gate"
    gate_results: dict[str, Any] = {}
    stock_spec = EvalProtocolSpec(
        arm_name="stock", backend="local-sushi", model_id="mistral5",
        max_tokens=8192, reasoning_effort=None, reasoning_budget_tokens=2048,
    )
    reused_stock = _try_reuse_stock_summary(args.reuse_stock_summary, "mistral5-dpo")
    if reused_stock is not None:
        gate_results["stock"] = reused_stock
    else:
        api_s, mod_s = _boot_local_mistral5(None, port=ROLLOUT_PORT)
        try:
            gate_results["stock"] = _check_8task_4pillar_gate(
                api_s, mod_s, "mistral5_stock", gate_dir / "stock",
                adapter_sig="stock", max_tokens=8192, reasoning_budget_tokens=2048,
            )
        finally:
            _kill_local_sushi(ROLLOUT_PORT)

    cand_specs = []
    for alpha in alphas:
        atag = f"{int(round(alpha * 100)):03d}"
        ad_out = work / f"wiseft_{atag}"
        export_clean_stock_wiseft_qwen4_lora(src_ad, ad_out, alpha)
        cand_specs.append(EvalProtocolSpec(
            arm_name=f"a{atag}", backend="local-sushi", model_id="mistral5",
            max_tokens=8192, reasoning_effort=None, reasoning_budget_tokens=2048,
        ))
    validate_matched_eval_protocol(stock_spec, cand_specs, forbid_reasoning_budget_prosthetic=False)

    for alpha in alphas:
        atag = f"{int(round(alpha * 100)):03d}"
        ad_out = work / f"wiseft_{atag}"
        api_c, mod_c = _boot_local_mistral5(ad_out, port=ROLLOUT_PORT)
        try:
            gate_results[f"alpha_{atag}"] = _check_8task_4pillar_gate(
                api_c, mod_c, f"mistral5_dpo_a{atag}", gate_dir / f"alpha_{atag}",
                adapter_sig=_adapter_signature(ad_out), max_tokens=8192, reasoning_budget_tokens=2048,
            )
        finally:
            _kill_local_sushi(ROLLOUT_PORT)
        (work / "gate_comparison.json").write_text(json.dumps(gate_results, indent=2) + "\n", encoding="utf-8")

    verdicts = _compute_gate_verdicts(gate_results)
    sft_gc_p = sft_work_dir / "gate_comparison.json"
    sft_verdicts = None
    if sft_gc_p.is_file():
        sft_gc = json.loads(sft_gc_p.read_text(encoding="utf-8"))
        sft_verdicts = sft_gc.get("verdicts")
    out_obj = {
        "arms": gate_results,
        "verdicts": verdicts,
        "sft_baseline_work_dir": str(sft_work_dir),
        "sft_baseline_verdicts": sft_verdicts,
        "mining_summary": mining_report,
    }
    (work / "gate_comparison.json").write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    _log(f"Stage 4 DPO Gate COMPLETE! Verdicts: {verdicts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
