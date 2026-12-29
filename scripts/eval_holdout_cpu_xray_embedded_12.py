#!/usr/bin/env python3
"""Matched `k = 1 -> 2 -> 4 -> 8` + 1-Turn Repair Evaluator on Sealed `holdout_cpu_xray_embedded_12`
(`3x Raspberry Pi 3 Cortex-A53`, `3x Raspberry Pi 5 Cortex-A76`, `3x ESP32-C3 RV32IMC Zero-FPU MCU`,
`3x Demoscene 32-Bit SWAR / Morton / Zero-Byte` — `$0.00` Local Only).

Guarantees:
  1. Immediately writes `DO_NOT_TRAIN_HOLDOUT.json` into `--out-dir` so evaluation outputs are permanently sealed.
  2. Fails closed on any non-local / non-LAN `--api-base` unless `--allow-paid-cloud` is explicitly passed.
  3. Scores every candidate via `cpu_xray.embedded_targets.emulate_embedded_candidate`:
     - Cross-compiles C11 via LLVM `clang` + `ld.lld` for the exact embedded target (`esp32c3`, `rpi3`, `rpi5`),
     - Executes 80 bare-metal prime/odd/unaligned/guard-zone canaries + dynamic retired-instruction counters
       (`minstret` / `cntvct_el0`) inside `qemu-system-riscv32` / `qemu-system-aarch64 -icount shift=0`,
     - Models steady-state pipeline IPC & stall pressure in `llvm-mca`,
     - Enforces `IRAM` / `32 KiB L1D` footprint budgets and zero soft-float / zero MCU heap-alloc traps,
     - Enforces **Additive Modern-Host Non-Regression** (`verify_modern_host=True`, `>= 0.96x` on native host CPU)
       so embedded optimizations NEVER regress modern 64-bit CPUs!
  4. Supports `--selftest-champions` to verify all 12 reference champions pass `12/12` end-to-end.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import sys
import time
from typing import Any
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCH_JSONL = REPO_ROOT / "benchmarks/holdout_cpu_xray_embedded_12/holdout_cpu_xray_embedded_12.jsonl"
DEFAULT_XRAY_SRC = Path(
    "/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch/metal_xray_ane_checkout/src"
)

for cand_src in (DEFAULT_XRAY_SRC, Path.home() / "experiments/cpu-xray/src", Path.home() / "experiments/metal-xray/src"):
    if (cand_src / "cpu_xray/embedded_targets.py").is_file() and str(cand_src) not in sys.path:
        sys.path.insert(0, str(cand_src))
        break

from cpu_xray.embedded_targets import emulate_embedded_candidate  # noqa: E402

FENCE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)


_VALID_MDNS_LOCAL_RE = re.compile(r"^[a-z0-9][a-z0-9-]*(?:\.[a-z0-9][a-z0-9-]*)*\.local$")


def assert_local_or_lan_api_base(api_base: str, allow_paid_cloud: bool = False) -> None:
    if allow_paid_cloud:
        return
    parsed = urllib.parse.urlparse(api_base)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported scheme in {api_base!r} (expected http/https)")
    host = (parsed.hostname or "").strip().lower().split("%", 1)[0]
    if not host:
        raise ValueError(f"Missing hostname in {api_base!r}")
    if host in ("127.0.0.1", "localhost", "::1") or _VALID_MDNS_LOCAL_RE.match(host):
        return
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if (ip.is_loopback or ip.is_private or ip.is_link_local) and not ip.is_global and not ip.is_unspecified:
            return
    except ValueError:
        pass
    raise PermissionError(
        f"Blocked non-local/non-LAN endpoint {api_base!r} under Hard $0.00 Zero-Spend Rule (pass --allow-paid-cloud only after explicit user approval)."
    )


class _ZeroSpendRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_paid_cloud: bool = False) -> None:
        super().__init__()
        self.allow_paid_cloud = allow_paid_cloud

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        full_new = urllib.parse.urljoin(req.full_url, newurl)
        assert_local_or_lan_api_base(full_new, allow_paid_cloud=self.allow_paid_cloud)
        return super().redirect_request(req, fp, code, msg, headers, full_new)


def _build_url_opener(allow_paid_cloud: bool = False) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _ZeroSpendRedirectHandler(allow_paid_cloud=allow_paid_cloud),
    )


def write_holdout_sentinel(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = out_dir / "DO_NOT_TRAIN_HOLDOUT.json"
    if not sentinel.is_file():
        sentinel.write_text(
            json.dumps(
                {
                    "do_not_train": True,
                    "suite": "holdout_cpu_xray_embedded_12",
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "reason": "Sealed cross-hardware embedded (Raspberry Pi Cortex-A53/A76 + ESP32-C3 RV32IMC + Demoscene SWAR) holdout.",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def extract_c_code(text: str) -> str:
    blocks = [(tag.strip().lower(), body.strip()) for tag, body in FENCE_RE.findall(text or "")]
    code_blocks = [b for t, b in blocks if t in ("c", "c11", "cpp", "c++", "")]
    if code_blocks:
        return code_blocks[-1]
    non_json = [b for t, b in blocks if t not in ("json", "tuning", "yaml")]
    return non_json[-1] if non_json else ""


def strip_thinking(raw: str) -> tuple[str, str]:
    """Strip `<think>...</think>` AND Mistral 5 `[THINK]...[/THINK]` without discarding valid fenced code blocks on unclosed tags."""
    txt = (raw or "").strip()
    think_parts: list[str] = []
    for open_t, close_t in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
        while open_t in txt:
            i0 = txt.find(open_t)
            i1 = txt.find(close_t, i0 + len(open_t))
            if i1 >= 0:
                think_parts.append(txt[i0 + len(open_t) : i1].strip())
                txt = (txt[:i0] + "\n" + txt[i1 + len(close_t) :]).strip()
            else:
                fence_idx = txt.find("```", i0)
                if fence_idx >= 0:
                    think_parts.append(txt[i0 + len(open_t) : fence_idx].strip())
                    txt = (txt[:i0] + "\n" + txt[fence_idx:]).strip()
                else:
                    think_parts.append(txt[i0 + len(open_t) :].strip())
                    txt = txt[:i0].strip()
                break
        if close_t in txt:
            before, after = txt.split(close_t, 1)
            if "```" not in before and "```" in after:
                think_parts.append(before.strip())
                txt = after.strip()
    txt = txt.replace("</think>", "").replace("[/THINK]", "").replace("<think>", "").replace("[THINK]", "").strip()
    return txt, "\n".join(p for p in think_parts if p)


def sanitize_turn1_assistant_draft(ans: str, max_chars: int = 12000) -> str:
    vis, _ = strip_thinking(ans)
    if not vis:
        return "/* Turn-1 draft truncated before code fence */"
    return vis[:max_chars]


def chat_completion(
    api_base: str,
    served_model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int = 6144,
    timeout_s: float = 480.0,
    reasoning_budget_tokens: int = 1280,
    allow_paid_cloud: bool = False,
) -> tuple[str, str, str]:
    opener = _build_url_opener(allow_paid_cloud=allow_paid_cloud)
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": served_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_budget_tokens": reasoning_budget_tokens,
    }
    body = json.dumps(payload).encode("utf-8")
    last_err = ""
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with opener.open(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ch = (data.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            raw = str(msg.get("content") or "")
            vis, rsn = strip_thinking(raw)
            if not rsn and msg.get("reasoning_content"):
                rsn = str(msg.get("reasoning_content") or "")
            return vis, rsn, str(ch.get("finish_reason") or "stop")
        except PermissionError:
            raise
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))
    return "", "", f"error:{last_err}"


def score_embedded_task_candidate(task: dict[str, Any], code: str, *, verify_modern_host: bool = True) -> dict[str, Any]:
    if not code.strip():
        return {
            "ok": False,
            "compile_ok": False,
            "correct": False,
            "budget_ok": False,
            "modern_host_non_regression_ok": False,
            "verified_fast": False,
            "speedup_x": 0.0,
            "error": "empty extracted C code block",
        }
    import fcntl
    try:
        with open("/tmp/_cpu_xray_modern_host_abba.lock", "a+") as lk:
            if verify_modern_host:
                fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                return emulate_embedded_candidate(
                    baseline_code=str(task["baseline_code"]),
                    candidate_code=code,
                    function_name=str(task["function_name"]),
                    target=str(task["target"]),
                    abi=str(task["abi"]),
                    lang=str(task.get("lang") or "c11"),
                    verify_modern_host=verify_modern_host,
                    min_mca_speedup=float(task.get("min_speedup_x") or 1.20),
                )
            finally:
                if verify_modern_host:
                    fcntl.flock(lk, fcntl.LOCK_UN)
    except Exception as exc:
        return {
            "ok": False,
            "compile_ok": False,
            "correct": False,
            "budget_ok": False,
            "modern_host_non_regression_ok": False,
            "verified_fast": False,
            "speedup_x": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def build_turn2_repair_prompt(task: dict[str, Any], prev_code: str, score: dict[str, Any]) -> str:
    diag_lines = [
        f"Your Turn-1 candidate for `{task['function_name']}` on target `{task['target']}` did NOT pass verification:",
        f"- status: `{score.get('status')}`",
        f"- compile_ok: `{score.get('compile_ok')}`",
        f"- qemu_80x_canaries_passed: `{score.get('correct')}`",
        f"- budget_ok (no soft-float / heap / IRAM overflow): `{score.get('budget_ok')}`",
        f"- modern_host_non_regression_ok (>= 0.96x on 64-bit host): `{score.get('modern_host_non_regression_ok')}`",
        f"- emulated_target_speedup_x: `{score.get('speedup_x')}` (required >= `{task.get('min_speedup_x', 1.20)}x`)",
        f"- diagnostic error: `{score.get('error')}`",
    ]
    if not score.get("modern_host_non_regression_ok") and score.get("compile_ok") and score.get("correct"):
        diag_lines.append(
            "CRITICAL FIX: Guard 32-bit MCU SWAR/LUT code with `#if defined(__riscv) || defined(__XTENSA__) || defined(__arm__)` "
            "and provide a fast `#if defined(__aarch64__)` NEON (or clean autovectorizable 64-bit) path so modern 64-bit CPUs do not regress!"
        )
    if not score.get("budget_ok"):
        diag_lines.append(
            "CRITICAL FIX: Eliminate ALL `float`/`double` operations and 64-bit `/` or `%` software-trap calls on RV32IMC; "
            "use pure 32-bit integer `Q15.16` fixed-point, reciprocal multiply-shift, or a `<= 512`-byte `static const` LUT!"
        )
    if not score.get("correct") and score.get("compile_ok"):
        diag_lines.append(
            "CRITICAL FIX: Check unaligned input pointers (`off = 1..7`), prime/odd tail lengths (`0, 1, 2, 7, 15, 31, 63, 79, 521`), "
            "and byte-carry/borrow contamination in 32-bit SWAR masks!"
        )
    diag_lines.append("\nEmit ONE corrected, self-contained ```c fenced code block defining ONLY helper functions/tables and `" + str(task["function_name"]) + "`.")
    return "\n".join(diag_lines)


def compute_scaling_curve(tasks: list[dict[str, Any]], scored_rows: list[dict[str, Any]], k_max: int) -> dict[str, Any]:
    by_tid: dict[str, dict[int, dict[str, Any]]] = {str(t["task_id"]): {} for t in tasks}
    repairs: dict[str, dict[str, Any]] = {}
    for r in scored_rows:
        tid = str(r["task_id"])
        if r.get("is_turn2_repair"):
            repairs[tid] = r
        else:
            by_tid.setdefault(tid, {})[int(r["sample_idx"])] = r

    ks = [k for k in (1, 2, 4, 8) if k <= k_max]
    if k_max not in ks:
        ks.append(k_max)

    host_arch = f"{platform.system()} {platform.machine()} ({platform.processor() or 'Apple Silicon'})"
    curve: dict[str, Any] = {}
    for k in ks:
        comp_cnt = 0
        corr_cnt = 0
        fast_cnt = 0
        fast_1t_cnt = 0
        win_sps: list[float] = []
        fleet_sps: list[float] = []
        fleet_1t_sps: list[float] = []
        per_regime: dict[str, dict[str, int]] = {}

        for t in tasks:
            tid = str(t["task_id"])
            reg = str(t.get("regime") or t["target"])
            per_regime.setdefault(reg, {"total": 0, "verified_fast": 0, "verified_fast_with_1t_repair": 0})
            per_regime[reg]["total"] += 1

            samples = [by_tid.get(tid, {}).get(i) for i in range(k)]
            samples = [s for s in samples if s is not None]
            c_ok = any(bool(s["score"].get("compile_ok")) for s in samples)
            p_ok = any(bool(s["score"].get("correct") and s["score"].get("budget_ok") and s["score"].get("modern_host_non_regression_ok")) for s in samples)
            fast_s = [float(s["score"].get("speedup_x") or 0.0) for s in samples if s["score"].get("verified_fast")]

            if c_ok:
                comp_cnt += 1
            if p_ok:
                corr_cnt += 1
            best_sp = max(fast_s) if fast_s else 1.0
            if fast_s:
                fast_cnt += 1
                win_sps.append(best_sp)
                per_regime[reg]["verified_fast"] += 1
            fleet_sps.append(max(1.0, best_sp))

            # Check sample-0 Turn-2 repair uplift
            rep_row = repairs.get(tid)
            fast_1t = list(fast_s)
            if rep_row and rep_row["score"].get("verified_fast"):
                fast_1t.append(float(rep_row["score"].get("speedup_x") or 0.0))
            best_1t = max(fast_1t) if fast_1t else 1.0
            if fast_1t:
                fast_1t_cnt += 1
                per_regime[reg]["verified_fast_with_1t_repair"] += 1
            fleet_1t_sps.append(max(1.0, best_1t))

        n_t = max(len(tasks), 1)
        gm = math.exp(sum(math.log(max(x, 1e-6)) for x in fleet_sps) / n_t)
        gm_1t = math.exp(sum(math.log(max(x, 1e-6)) for x in fleet_1t_sps) / n_t)
        curve[f"k={k}"] = {
            "k": k,
            "total_tasks": len(tasks),
            "compile_at_k": comp_cnt,
            "compile_pct": round(100.0 * comp_cnt / n_t, 2),
            "correct_at_k": corr_cnt,
            "correct_pct": round(100.0 * corr_cnt / n_t, 2),
            "verified_fast_at_k": fast_cnt,
            "verified_fast_pct": round(100.0 * fast_cnt / n_t, 2),
            "verified_fast_with_1t_repair_at_k": fast_1t_cnt,
            "verified_fast_with_1t_repair_pct": round(100.0 * fast_1t_cnt / n_t, 2),
            "median_winner_speedup_x": round(statistics.median(win_sps), 4) if win_sps else 1.0,
            "geomean_fleet_speedup_x": round(gm, 4),
            "geomean_fleet_with_1t_repair_speedup_x": round(gm_1t, 4),
            "per_regime": per_regime,
            "timing_and_emulation_hardware": f"QEMU -icount shift=0 + llvm-mca + 5-round ABBA host non-regression on {host_arch}",
        }
    return curve


def run_selftest_champions(tasks: list[dict[str, Any]]) -> int:
    passed = 0
    rows = []
    for t in tasks:
        tid = str(t["task_id"])
        champ = str(t.get("reference_champion_code") or "")
        sc = score_embedded_task_candidate(t, champ, verify_modern_host=True)
        ok = bool(sc.get("verified_fast"))
        if ok:
            passed += 1
        rows.append(
            {
                "task_id": tid,
                "target": t["target"],
                "regime": t.get("regime"),
                "verified_fast": ok,
                "speedup_x": sc.get("speedup_x"),
                "host_wall_speedup_x": (sc.get("modern_host") or {}).get("host_wall_speedup_x"),
                "text_bytes": (sc.get("footprint") or {}).get("text_bytes"),
                "error": sc.get("error"),
            }
        )
    print(json.dumps({"ok": passed == len(tasks), "passed": passed, "total": len(tasks), "tasks": rows}, indent=2))
    return 0 if passed == len(tasks) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-jsonl", type=Path, default=DEFAULT_BENCH_JSONL)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/eval_holdout_cpu_xray_embedded_12"))
    ap.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served-model", default="")
    ap.add_argument("--model-label", default="")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=10240)
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--selftest-champions", action="store_true")
    ap.add_argument("--allow-paid-cloud", action="store_true")
    args = ap.parse_args()

    tasks = [json.loads(ln) for ln in args.bench_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.selftest_champions:
        return run_selftest_champions(tasks)

    write_holdout_sentinel(args.out_dir)
    gen_p = args.out_dir / "generations.jsonl"
    scored_p = args.out_dir / "scored_rollouts.jsonl"
    sum_p = args.out_dir / "embedded_cpu12_summary.json"
    sum_alias_p = args.out_dir / "embedded_cpu_xray_12_summary.json"

    temps = [0.0, 0.25, 0.45, 0.65, 0.35, 0.55, 0.70, 0.80]

    if not args.score_only:
        assert_local_or_lan_api_base(args.api_base, allow_paid_cloud=args.allow_paid_cloud)
        opener = _build_url_opener(allow_paid_cloud=args.allow_paid_cloud)
        served_model = args.served_model
        if not served_model:
            with opener.open(args.api_base.rstrip("/") + "/models", timeout=10.0) as r:
                d = json.loads(r.read().decode("utf-8")).get("data") or []
                served_model = str(d[0]["id"]) if d else "local-model"

        meta_p = args.out_dir / "run_meta.json"
        cur_binding = args.model_label or served_model
        if meta_p.is_file():
            prev_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if prev_meta.get("model_binding") and prev_meta.get("model_binding") != cur_binding:
                raise ValueError(
                    f"Refusing to mix checkpoints in {args.out_dir}: existing run_meta.json bound to "
                    f"{prev_meta.get('model_binding')!r}, got {cur_binding!r}"
                )
        else:
            meta_p.write_text(
                json.dumps({"model_binding": cur_binding, "served_model": served_model, "model_label": args.model_label}, indent=2) + "\n",
                encoding="utf-8",
            )

        existing: dict[tuple[str, int, bool], dict[str, Any]] = {}
        if gen_p.is_file():
            for ln in gen_p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if not str(row.get("finish_reason") or "").startswith("error:"):
                    existing[(str(row["task_id"]), int(row["sample_idx"]), bool(row.get("is_turn2_repair")))] = row

        jobs: list[tuple[dict[str, Any], int, float]] = []
        for t in tasks:
            tid = str(t["task_id"])
            for s_idx in range(args.k):
                if (tid, s_idx, False) not in existing:
                    jobs.append((t, s_idx, temps[s_idx % len(temps)]))

        def _gen_one(job: tuple[dict[str, Any], int, float]) -> dict[str, Any]:
            t_item, s_i, temp_v = job
            msgs = [
                {"role": "system", "content": str(t_item["system_prompt"])},
                {"role": "user", "content": str(t_item["user_prompt"])},
            ]
            vis, rsn, fin = chat_completion(
                args.api_base, served_model, msgs, temperature=temp_v, max_tokens=args.max_tokens, allow_paid_cloud=args.allow_paid_cloud
            )
            return {
                "task_id": str(t_item["task_id"]),
                "sample_idx": s_i,
                "temperature": temp_v,
                "is_turn2_repair": False,
                "served_model": served_model,
                "model_label": args.model_label,
                "visible_answer": vis,
                "reasoning_text": rsn,
                "extracted_code": extract_c_code(vis),
                "finish_reason": fin,
            }

        if jobs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
                futs_j = [pool.submit(_gen_one, jb) for jb in jobs]
                done_j = 0
                for fut in concurrent.futures.as_completed(futs_j):
                    res = fut.result()
                    existing[(res["task_id"], int(res["sample_idx"]), False)] = res
                    done_j += 1
                    if done_j % 4 == 0:
                        ord_tmp = [existing[k] for k in sorted(existing.keys(), key=lambda x: (x[0], x[2], x[1]))]
                        gen_p.write_text("".join(json.dumps(r) + "\n" for r in ord_tmp), encoding="utf-8")

        # Run 1-turn forensics repair on sample 0 if sample 0 failed verification!
        repair_jobs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        for t in tasks:
            tid = str(t["task_id"])
            if (tid, 0, True) in existing:
                continue
            s0 = existing.get((tid, 0, False))
            if not s0 or str(s0.get("finish_reason") or "").startswith("error:"):
                continue
            c0 = str(s0.get("extracted_code") or extract_c_code(str(s0.get("visible_answer") or "")))
            sc0 = score_embedded_task_candidate(t, c0, verify_modern_host=True)
            if not sc0.get("verified_fast"):
                repair_jobs.append((t, s0, sc0))

        def _gen_repair(rjob: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
            t_item, s0_row, sc0_rep = rjob
            rep_prompt = build_turn2_repair_prompt(
                t_item, str(s0_row.get("extracted_code") or ""), sc0_rep
            )
            msgs = [
                {"role": "system", "content": str(t_item["system_prompt"])},
                {"role": "user", "content": str(t_item["user_prompt"])},
                {"role": "assistant", "content": sanitize_turn1_assistant_draft(str(s0_row.get("visible_answer") or ""))},
                {"role": "user", "content": rep_prompt},
            ]
            vis, rsn, fin = chat_completion(
                args.api_base, served_model, msgs, temperature=0.1, max_tokens=args.max_tokens, allow_paid_cloud=args.allow_paid_cloud
            )
            return {
                "task_id": str(t_item["task_id"]),
                "sample_idx": 0,
                "temperature": 0.1,
                "is_turn2_repair": True,
                "turn1_status": sc0_rep.get("status"),
                "turn1_error": sc0_rep.get("error"),
                "visible_answer": vis,
                "reasoning_text": rsn,
                "extracted_code": extract_c_code(vis),
                "finish_reason": fin,
            }

        if repair_jobs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.max_workers, len(repair_jobs)))) as pool:
                for res in pool.map(_gen_repair, repair_jobs):
                    existing[(res["task_id"], 0, True)] = res

        ordered_rows = [existing[k] for k in sorted(existing.keys(), key=lambda x: (x[0], x[2], x[1]))]
        gen_p.write_text("".join(json.dumps(r) + "\n" for r in ordered_rows), encoding="utf-8")
        if args.generate_only:
            print(json.dumps({"generated_rows": len(ordered_rows), "out_dir": str(args.out_dir)}))
            return 0

    if not gen_p.is_file():
        raise FileNotFoundError(f"Missing generations.jsonl at {gen_p}")

    gen_rows = [json.loads(ln) for ln in gen_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    task_map = {str(t["task_id"]): t for t in tasks}
    scored_rows: list[dict[str, Any]] = []
    for r in gen_rows:
        tid = str(r["task_id"])
        if tid not in task_map:
            continue
        code = str(r.get("extracted_code") or extract_c_code(str(r.get("visible_answer") or "")))
        sc = score_embedded_task_candidate(task_map[tid], code, verify_modern_host=True)
        scored_rows.append({**r, "extracted_code": code, "score": sc})

    scored_p.write_text("".join(json.dumps(r) + "\n" for r in scored_rows), encoding="utf-8")
    curve = compute_scaling_curve(tasks, scored_rows, args.k)
    summary = {
        "suite": "holdout_cpu_xray_embedded_12",
        "model_label": args.model_label or args.served_model or "local-model",
        "total_tasks": len(tasks),
        "k_max": args.k,
        "scaling_curve": curve,
    }
    summary_txt = json.dumps(summary, indent=2) + "\n"
    sum_p.write_text(summary_txt, encoding="utf-8")
    sum_alias_p.write_text(summary_txt, encoding="utf-8")
    print(json.dumps(curve, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
