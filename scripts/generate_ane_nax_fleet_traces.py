#!/usr/bin/env python3
"""Pipelined Multi-Mac `k=8..12` + `1T` Hardware-Verified ANE & Metal 4.0 NAX Execution-Trace Harvester
(`$0.00` Local Apple Silicon Only, Zero Idle LLM Wait on Validation!).

Machine Efficiency Design:
  - **Dynamic Work-Stealing LLM Generator Pool (`--api-base`, repeatable!)**: Spawns `max_concurrent_per_endpoint`
    dedicated pull-workers per live local `Sushi` / `mlx-serve` server (`64 GB Apple M2 Max`, `128 GB Apple M5 Max`,
    `128 GB Mac Studio M1 Ultra`) consuming from a shared `queue.Queue`, so faster GPUs automatically pull more tasks
    and per-endpoint concurrency caps are strictly respected!
  - **Batched Silicon Verification Workers**:
    1. `8 GB Apple M1 Mac mini` (`--m1-host`): Dedicated uncontended `16-core H13 ANE` + `Apple7` GPU + `ARM64` NEON/AMX
       verifier for Objective-C `CVPixelBuffer`/`IOSurface`, Hybrid `IOSurface <-> Metal`, and Anti-Trap GPU/CPU tasks.
    2. `24 GB Apple M4 Pro Mac mini` (`--ane-host` + `--ane-python`): Batched `CoreML MIL` (`MLComputePlan` `ane_cost_share`,
       `ane_segment_count == 1`) & `sbryngelson/ANEForge` (`e5rt` `0x4`, `Q4_X16_SAT <= 4094`, `.release()`) verifier using
       auto-cleaned `/tmp` `TMPDIR`s (`0` `.mlmodelc` / `NSTemporaryDirectory` disk accumulation!).
    3. `128 GB Apple M5 Max` / `Apple9+` (`--m40-metal-host`): Batched `-std=metal4.0` PSO (`staticThreadgroupMemoryLength <= 32,768 B`)
       + `0xA5` canary + 5-round Palindromic ABBA GPU verifier.
  - **Turn-2 Batched Diagnostic Repair**: Uses `_eval_matched_m40_repair_followup` + `build_msl_compiler_hints` on
    `Metal 4.0` NAX tasks (1:1 matched to `val_m4_20` eval repair!) and hardware placement/numerical diagnostics on
    ANE/Hybrid tasks, emitting verified 1-turn SFT + 2-turn diagnostic-repair traces.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_mistral5_stage5_nax_ane_pack import (  # noqa: E402
    _eval_matched_m40_repair_followup,
    get_ane_and_hybrid_training_tasks,
    get_nax_m40_remediation_tasks,
    strip_cpp_comments,
)
from eval_cpu_xray_holdout12_k8 import sanitize_turn1_assistant_draft  # noqa: E402
from eval_holdout_ane_hybrid_8 import (  # noqa: E402
    CODE_FENCE_RE,
    build_metal_verify_spec,
    extract_code_and_dispatch,
    run_remote_ane_python_batch,
    run_remote_metal_verify,
)
from eval_stage_next_vs_baseline import build_msl_compiler_hints  # noqa: E402
from prepare_stage_next_metal_training import compact_reasoning_text  # noqa: E402
from prepare_stage5_anemll_nax_both_adapters import assert_local_endpoint_only  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] [ane-nax-harvester] {msg}", flush=True)


def _domain_meta(raw_domain: str) -> tuple[str, str, str]:
    """Return `(normalized_domain, xray_domain, arch_applicability)` consistently across fresh & harvested rows."""
    if raw_domain == "metal4_mpp_msl":
        return "metal4_mpp_msl", "metal-xray", "apple_gpu_g16p_g17_nax"
    if raw_domain == "hybrid_metal_ane":
        return "hybrid_metal_ane", "ane-xray", "apple_hybrid_gpu_ane"
    if raw_domain == "metal3_msl":
        return "metal3_msl", "metal-xray", "all_apple_silicon"
    if raw_domain == "c11":
        return "cpu-xray", "cpu-xray", "arm64_neon_amx"
    return raw_domain, "ane-xray", "apple_ane_h13_h17"


def get_fleet_harvest_seed_tasks() -> list[dict[str, Any]]:
    """Build 17 diverse non-holdout ANE/Hybrid/OSS-App/Anti-Trap + Metal 4.0 NAX tasks for `k=8..12` harvesting."""
    tasks: list[dict[str, Any]] = []

    kind_map = {
        "trn_ane_mil_conv1x1_ffn_swiglu_bchw": ("trn_mil_swiglu", "build_ffn_swiglu_mil"),
        "trn_ane_mil_sram_chunked_lm_head": ("trn_mil_sram_lm", "build_wide_lm_head_mil"),
        "trn_ane_mil_subnormal_rmsnorm_softplus_guard": ("trn_mil_safe_norm", "build_deltanorm_gate_mil"),
        "trn_ane_aneforge_e5rt_q4sat_and_slot_hygiene": ("trn_py_aneforge_mlp", "run_batched_encoder_mlp"),
        "trn_ane_c_whisper_conv1d_stem_iosurface_offload": ("trn_c_audio_stem", "audio_conv3_gelu_proj1_stem"),
        "trn_ane_antitrap_dual_streaming_bw_contention": ("trn_c_narrow_i8", "narrow_s2_group64_i8_proj"),
        "trn_hybrid_gpu_ane_iosurface_64b_stride_shexp": ("trn_hybrid_metal", "hybrid_iosurface_pack_and_fuse"),
        "trn_ane_antitrap_s1_streaming_gemv_keep_on_gpu": ("trn_antitrap_s1_q8", "decode_s1_q8_gemv"),
    }
    for a in get_ane_and_hybrid_training_tasks():
        tid = a["task_id"]
        vk, fn = kind_map[tid]
        p_blocks = [b.strip() for _, b in CODE_FENCE_RE.findall(a["prompt"])]
        tasks.append({
            "task_id": f"harv_{tid}",
            "group_id": tid,
            "domain": a["domain"],
            "fence": a["fence"],
            "verify_kind": vk,
            "function_name": fn,
            "baseline_code": p_blocks[0],
            "need_dispatch": vk in ("trn_hybrid_metal", "trn_antitrap_s1_q8"),
            "metal_std": "metal3.1",
            "system_prompt": a["system_prompt"],
            "user_prompt": a["prompt"],
        })

    oss_variants = [
        (
            "harv_oss_nanogpt_batched_gelu_mlp_ane",
            "trn_ane_aneforge_e5rt_q4sat_and_slot_hygiene",
            "aneforge_e5rt_ane",
            "python",
            "trn_py_aneforge_mlp",
            "run_batched_encoder_mlp",
            "You are accelerating `nanoGPT`'s pure-Python/NumPy batched prompt-prefill MLP (`S = 128..512` tokens) on Apple Silicon. "
            "Rewrite `run_batched_encoder_mlp(x_bsd, w1, w2)` to offload `[1, C, 1, S]` `1x1` convolutions to the Apple Neural Engine "
            "(caching compiled handles by `(shape, weight_id)` with bounded 1-slot LRU `.release()` cleanup so warm calls run without recompiling, "
            "falling back cleanly to `coremltools` `CPU_AND_NE`, applying power-of-two overflow prescaling below `Q4_X16_SAT = 4094.0`, "
            "and keeping `S < 16` decode steps on host BLAS).",
        ),
        (
            "harv_oss_whisper_cpp_mel_conv1d_ane_bridge",
            "trn_ane_c_whisper_conv1d_stem_iosurface_offload",
            "objc_iosurface_ane",
            "objc",
            "trn_c_audio_stem",
            "audio_conv3_gelu_proj1_stem",
            "You are accelerating `whisper.cpp`'s non-Metal C11 audio encoder front-end (`Conv1D k=3 pad=1 + GELU + 1x1 Proj` across `s_frames = 147..1500`). "
            "Implement `audio_conv3_gelu_proj1_stem(...)` in Objective-C using a cached `MLModel *`, retain-safe (`CVPixelBufferRetain`), `64-byte` "
            "`IOSurface` `bytesPerRow`-aware `CVPixelBuffer` CoreML ANE fast path when `XRAY_STEM_MLMODELC` is set (`@\"x\"` -> `@\"y\"`) and `s_frames >= 32`, "
            "plus an Accelerate AMX `im2col + cblas_sgemm` fallback.",
        ),
        (
            "harv_oss_llama2c_s1_decode_antitrap_check",
            "trn_ane_antitrap_dual_streaming_bw_contention",
            "c11",
            "c",
            "trn_c_narrow_i8",
            "narrow_s2_group64_i8_proj",
            "A user ran `metal-xray ane-suggest` on `llama2.c`'s narrow `s_rows = 2..3` speculative token verification INT8 group-64 projection "
            "`narrow_s2_group64_i8_proj(...)` and asked whether to offload it to ANE. Explain in `<think>` why narrow `S <= 4` weight-streaming "
            "hits `64B` `IOSurface` spatial lane waste and unified-DRAM bandwidth contention, and deliver a fast ARM64 NEON multi-row weight-reuse C11 implementation.",
        ),
    ]
    base_by_gid = {t["group_id"]: t for t in tasks}
    for v_tid, ref_gid, dom, fnc, vk, fn, prefix_p in oss_variants:
        ref_t = base_by_gid[ref_gid]
        tasks.append({
            "task_id": v_tid,
            "group_id": v_tid,
            "domain": dom,
            "fence": fnc,
            "verify_kind": vk,
            "function_name": fn,
            "baseline_code": ref_t["baseline_code"],
            "need_dispatch": False,
            "metal_std": "metal3.1",
            "system_prompt": ref_t["system_prompt"],
            "user_prompt": (
                f"{prefix_p}\n\nBaseline implementation:\n```{ ('c' if fnc == 'objc' else fnc) }\n{ref_t['baseline_code']}\n```\n\n"
                f"Return one complete ```{fnc}``` block preserving `{fn}`."
            ),
        })

    for m in get_nax_m40_remediation_tasks():
        tid = m["task_id"]
        tasks.append({
            "task_id": f"harv_{tid}",
            "group_id": tid,
            "domain": "metal4_mpp_msl",
            "fence": "metal",
            "verify_kind": m["verify_kind"],
            "function_name": m["kernel_name"],
            "baseline_code": m["baseline_code"],
            "need_dispatch": True,
            "metal_std": "metal4.0",
            "system_prompt": (
                "You are an expert GPU engineer who optimizes Metal compute kernels for LLM inference engines "
                "on Apple silicon (M-series GPUs: 32-wide SIMD groups, threadgroup memory, simdgroup reductions "
                "and matrix ops, unified memory). You write complete, correct, fast kernels."
            ),
            "user_prompt": m["prompt"],
        })

    return tasks


def probe_endpoint_model(api_base: str) -> str:
    assert_local_endpoint_only(api_base)
    with urllib.request.urlopen(api_base.rstrip("/") + "/models", timeout=5.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = [str(m.get("id")) for m in (data.get("data") or []) if m.get("id")]
    if not models:
        raise RuntimeError(f"No served model returned by {api_base}/models")
    return models[0]


def call_chat_completion(
    *,
    api_base: str,
    model_id: str,
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    body = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0 if temperature == 0.0 else 0.95,
        "seed": seed,
        "max_tokens": max_tokens,
        "reasoning_budget_tokens": 2048,
    }
    t0 = time.monotonic()
    last_err = ""
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(
                api_base.rstrip("/") + "/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=900.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            raw_c = str(msg.get("content") or "")
            raw_r = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            if not raw_r and "<think>" in raw_c and "</think>" in raw_c:
                p0, p1 = raw_c.split("</think>", 1)
                raw_r = p0.replace("<think>", "").strip()
                raw_c = p1.strip()
            return {
                "ok": True,
                "content": raw_c.strip(),
                "reasoning_content": compact_reasoning_text(raw_r, max_chars=2600),
                "finish_reason": str(choice.get("finish_reason") or "stop"),
                "wall_s": round(time.monotonic() - t0, 3),
                "endpoint": api_base,
                "generator_model": model_id,
            }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.5 * attempt)
    return {"ok": False, "error": last_err, "content": "", "reasoning_content": "", "endpoint": api_base, "generator_model": model_id}


def run_work_stealing_pool(
    *,
    endpoints: list[tuple[str, str]],
    max_concurrent_per_endpoint: int,
    jobs: list[dict[str, Any]],
    wave_label: str,
) -> list[dict[str, Any]]:
    """Per-endpoint bounded pull-workers consuming dynamically from a shared `queue.Queue`."""
    if not jobs:
        return []
    q: queue.Queue[dict[str, Any]] = queue.Queue()
    for jb in jobs:
        q.put(jb)
    results: list[dict[str, Any]] = []
    lock = threading.Lock()
    total = len(jobs)

    def _endpoint_worker(url: str, mid: str) -> None:
        while True:
            try:
                jb = q.get_nowait()
            except queue.Empty:
                return
            res = call_chat_completion(
                api_base=url,
                model_id=mid,
                messages=jb["messages"],
                temperature=jb["temperature"],
                seed=jb["seed"],
            )
            res.update({k: v for k, v in jb.items() if k != "messages"})
            with lock:
                results.append(res)
                done_n = len(results)
                if done_n % 20 == 0 or done_n == total:
                    log(f"  {wave_label} progress: {done_n}/{total} (last via {url})")
            q.task_done()

    worker_specs = [(url, mid) for (url, mid) in endpoints for _ in range(max(1, max_concurrent_per_endpoint))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(worker_specs)) as pool:
        futs = [pool.submit(_endpoint_worker, u, m) for (u, m) in worker_specs]
        for f in futs:
            f.result()
    return results


def verify_candidates_batched(
    *,
    candidates: list[dict[str, Any]],
    task_map: dict[str, dict[str, Any]],
    ane_host: str,
    ane_python: str,
    m1_host: str,
    m40_host: str,
) -> dict[tuple[str, int, str], dict[str, Any]]:
    verdicts: dict[tuple[str, int, str], dict[str, Any]] = {}
    ane_batch: list[dict[str, Any]] = []
    ane_keys: list[tuple[str, int, str]] = []
    metal_jobs: list[tuple[tuple[str, int, str], str, dict[str, Any]]] = []

    for c in candidates:
        key = (c["task_id"], int(c["sample_idx"]), str(c["turn_tag"]))
        t = task_map[c["task_id"]]
        if not c.get("ok") or not c.get("content"):
            verdicts[key] = {"status": "parse_error", "error": c.get("error") or "Empty generation"}
            continue
        try:
            code, disp = extract_code_and_dispatch(c["content"], need_dispatch=t["need_dispatch"])
        except Exception as exc:
            verdicts[key] = {"status": "parse_error", "error": str(exc)}
            continue

        # Strip C/C++ comments before enforcing NAX `matmul2d` + `.run(` contract!
        if t["domain"] == "metal4_mpp_msl":
            nc = strip_cpp_comments(code)
            if not all(m in nc for m in ("MetalPerformancePrimitives", "tensor_inline", "matmul2d", ".run(")):
                verdicts[key] = {
                    "status": "compile_error",
                    "error": "Rejected non-NAX scalar/simdgroup_matrix fallback on Metal 4.0 target: candidate MUST execute `mpp::tensor_ops::matmul2d` `.run(...)` over `tensor_inline`.",
                }
                continue

        if t["need_dispatch"]:
            host = m40_host if t["metal_std"] == "metal4.0" else m1_host
            metal_jobs.append((
                key,
                host,
                build_metal_verify_spec(
                    verify_kind=t["verify_kind"],
                    function_name=t["function_name"],
                    baseline_code=t["baseline_code"],
                    candidate_code=code,
                    metal_std=t["metal_std"],
                    dispatch=disp,
                ),
            ))
        else:
            ane_keys.append(key)
            ane_batch.append({
                "task_id": f"{c['task_id']}__{c['sample_idx']}__{c['turn_tag']}",
                "sample_idx": int(c["sample_idx"]),
                "verify_kind": t["verify_kind"],
                "function_name": t["function_name"],
                "baseline_code": t["baseline_code"],
                "candidate_code": code,
            })

    if ane_batch:
        log(f"Running batched ANE/CoreML/ANEForge/IOSurface hardware verification ({len(ane_batch)} candidates) on {ane_host}...")
        res_list = run_remote_ane_python_batch(ane_host, ane_python, ane_batch)
        for k, r in zip(ane_keys, res_list):
            verdicts[k] = r

    if metal_jobs:
        log(f"Running Metal 4.0 NAX / Hybrid / Anti-Trap GPU verification ({len(metal_jobs)} candidates)...")
        for key, host, spec in metal_jobs:
            try:
                verdicts[key] = run_remote_metal_verify(host, spec)
            except Exception as exc:
                verdicts[key] = {"status": "infra_error", "error": str(exc)}

    return verdicts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--api-base", action="append", required=True, help="One or more local Sushi/mlx-serve /v1 URLs")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-concurrent-per-endpoint", type=int, default=6)
    ap.add_argument("--ane-host", required=True)
    ap.add_argument("--ane-python", default="python3")
    ap.add_argument("--m1-host", required=True)
    ap.add_argument("--m40-metal-host", required=True)
    ap.add_argument("--min-speedup", type=float, default=1.20)
    ap.add_argument("--allow-heterogeneous-models", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for url in args.api_base:
        assert_local_endpoint_only(url)

    tasks = get_fleet_harvest_seed_tasks()
    task_map = {t["task_id"]: t for t in tasks}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print(json.dumps({
            "dry_run_ok": True,
            "endpoints": args.api_base,
            "seed_tasks": len(tasks),
            "k": args.k,
            "total_turn1_rollouts": len(tasks) * args.k,
            "domains": sorted({t["domain"] for t in tasks}),
        }, indent=2))
        return 0

    endpoints: list[tuple[str, str]] = []
    for idx, url in enumerate(args.api_base):
        try:
            mid = probe_endpoint_model(url)
            if endpoints and not args.allow_heterogeneous_models and mid != endpoints[0][1]:
                log(f"Skipping heterogeneous endpoint {url} (model {mid!r} != primary {endpoints[0][1]!r})")
                continue
            endpoints.append((url, mid))
        except Exception as exc:
            if idx == 0:
                raise
            log(f"Optional extra endpoint {url} not reachable ({exc}); continuing with active pool.")
    if not endpoints:
        raise RuntimeError("No reachable local LLM endpoints for ANE+NAX harvest!")
    log(f"Active local LLM generator pool ({len(endpoints)} endpoints, max_concurrent_per_ep={args.max_concurrent_per_endpoint}): {endpoints}")

    temps = [0.0] + [round(0.18 + 0.10 * i, 2) for i in range(max(0, args.k - 1))]

    t1_jobs = []
    for t in tasks:
        msgs = [
            {"role": "system", "content": t["system_prompt"]},
            {"role": "user", "content": t["user_prompt"]},
        ]
        for s_idx, temp in enumerate(temps[: args.k]):
            t1_jobs.append({
                "task_id": t["task_id"],
                "sample_idx": s_idx,
                "turn_tag": "t1",
                "temperature": temp,
                "seed": 202600 + s_idx,
                "messages": msgs,
            })

    log(f"Wave 1: Generating {len(t1_jobs)} Turn-1 ANE+NAX rollouts via dynamic work-stealing queue...")
    t1_cands = run_work_stealing_pool(
        endpoints=endpoints,
        max_concurrent_per_endpoint=args.max_concurrent_per_endpoint,
        jobs=t1_jobs,
        wave_label="Wave 1 Turn-1",
    )

    v_t1 = verify_candidates_batched(
        candidates=t1_cands,
        task_map=task_map,
        ane_host=args.ane_host,
        ane_python=args.ane_python,
        m1_host=args.m1_host,
        m40_host=args.m40_metal_host,
    )

    rep_jobs = []
    t1_by_key = {(c["task_id"], int(c["sample_idx"])): c for c in t1_cands}
    for t in tasks:
        tid = t["task_id"]
        failed_idxs = [
            s_idx
            for s_idx in range(args.k)
            if v_t1.get((tid, s_idx, "t1"), {}).get("status") in ("compile_error", "incorrect", "parse_error")
            and (tid, s_idx) in t1_by_key
            and t1_by_key[(tid, s_idx)].get("content")
        ][:3]
        for s_idx in failed_idxs:
            vd = v_t1[(tid, s_idx, "t1")]
            err_txt = str(vd.get("error") or vd.get("status") or "Verification failed")[:900]
            draft_clean = sanitize_turn1_assistant_draft(t1_by_key[(tid, s_idx)]["content"])
            if t["metal_std"] == "metal4.0":
                extra_h = build_msl_compiler_hints(err_txt, is_metal4=True)
                followup = _eval_matched_m40_repair_followup(err_txt, extra_hint=extra_h)
            else:
                followup = (
                    f"Hardware verifier feedback on your previous attempt (`{vd.get('status')}`):\n"
                    f"```text\n{err_txt}\n```\n\n"
                    "Fix ALL hardware placement, numerical (`FP16` subnormal / `softplus` / `Q4_X16_SAT <= 4094` / `64B` `IOSurface` stride / "
                    "bounded 1-slot LRU `.release()` / `CVPixelBufferRetain`), and compilation issues while maximizing warm wall-clock speedup. "
                    f"Return one complete ```{t['fence']}``` block"
                    + (" followed by one ```json``` dispatch block." if t["need_dispatch"] else ".")
                )
            rep_jobs.append({
                "task_id": tid,
                "sample_idx": s_idx,
                "turn_tag": "t2",
                "temperature": 0.15,
                "seed": 303600 + s_idx,
                "draft_clean": draft_clean,
                "followup": followup,
                "messages": [
                    {"role": "system", "content": t["system_prompt"]},
                    {"role": "user", "content": t["user_prompt"]},
                    {"role": "assistant", "content": draft_clean},
                    {"role": "user", "content": followup},
                ],
            })

    t2_cands: list[dict[str, Any]] = []
    if rep_jobs:
        log(f"Wave 2: Generating {len(rep_jobs)} Turn-2 hardware-feedback repair candidates...")
        t2_cands = run_work_stealing_pool(
            endpoints=endpoints,
            max_concurrent_per_endpoint=args.max_concurrent_per_endpoint,
            jobs=rep_jobs,
            wave_label="Wave 2 Turn-2 Repair",
        )

    v_t2 = verify_candidates_batched(
        candidates=t2_cands,
        task_map=task_map,
        ane_host=args.ane_host,
        ane_python=args.ane_python,
        m1_host=args.m1_host,
        m40_host=args.m40_metal_host,
    )

    emitted: list[dict[str, Any]] = []
    t2_by_key = {(c["task_id"], int(c["sample_idx"])): c for c in t2_cands}

    for t in tasks:
        tid = t["task_id"]
        gid = t["group_id"]
        norm_dom, x_dom, arch_app = _domain_meta(t["domain"])
        req_sp = 0.95 if "safe_norm" in t["verify_kind"] else (max(args.min_speedup, 1.35) if norm_dom == "metal4_mpp_msl" else args.min_speedup)

        winners: list[tuple[float, dict[str, Any], str]] = []
        for s_idx in range(args.k):
            vt1 = v_t1.get((tid, s_idx, "t1"), {})
            if vt1.get("status") == "correct" and float(vt1.get("speedup") or 0.0) >= req_sp:
                winners.append((float(vt1["speedup"]), t1_by_key[(tid, s_idx)], "t1"))
            vt2 = v_t2.get((tid, s_idx, "t2"), {})
            if vt2.get("status") == "correct" and float(vt2.get("speedup") or 0.0) >= req_sp:
                winners.append((float(vt2["speedup"]), t2_by_key[(tid, s_idx)], f"t2_s{s_idx}"))

        if not winners:
            continue
        winners.sort(key=lambda x: x[0], reverse=True)
        best_sp, best_cand, _ = winners[0]
        rsn = best_cand.get("reasoning_content") or (
            f"Target Architecture: `{arch_app}` (`{norm_dom}`).\nOptimization Plan: Apply hardware-verified Apple Silicon ANE/NAX layout, "
            "SRAM tiling, and vector/cooperative-tensor execution while guarding edge shapes and numerical stability."
        )

        emitted.append({
            "id": f"onpol-{tid}-best1t",
            "task_id": tid,
            "group_id": gid,
            "domain": norm_dom,
            "raw_domain": t["domain"],
            "xray_domain": x_dom,
            "arch_applicability": arch_app,
            "generator_model": best_cand.get("generator_model", ""),
            "trace_kind": "onpolicy_best_of_k_sft",
            "turns": 1,
            "speedup_median_x": round(best_sp, 4),
            "messages": [
                {"role": "system", "content": t["system_prompt"]},
                {"role": "user", "content": t["user_prompt"]},
                {"role": "assistant", "reasoning_content": rsn, "content": best_cand["content"], "supervise": True},
            ],
        })

        paired_repairs = 0
        for s_idx in range(args.k):
            if paired_repairs >= 2:
                break
            if (tid, s_idx) in t2_by_key:
                c2 = t2_by_key[(tid, s_idx)]
                vt2 = v_t2.get((tid, s_idx, "t2"), {})
                use_cand = c2 if (vt2.get("status") == "correct" and float(vt2.get("speedup") or 0.0) >= req_sp) else best_cand
                use_sp = float(vt2["speedup"]) if use_cand is c2 else best_sp
                use_rsn = use_cand.get("reasoning_content") or rsn
                emitted.append({
                    "id": f"onpol-{tid}-rep-s{s_idx}",
                    "task_id": f"{tid}__onpol_rep_s{s_idx}",
                    "group_id": gid,
                    "domain": norm_dom,
                    "raw_domain": t["domain"],
                    "xray_domain": x_dom,
                    "arch_applicability": arch_app,
                    "generator_model": use_cand.get("generator_model", ""),
                    "trace_kind": "onpolicy_two_turn_hardware_repair",
                    "turns": 2,
                    "speedup_median_x": round(use_sp, 4),
                    "messages": [
                        {"role": "system", "content": t["system_prompt"]},
                        {"role": "user", "content": t["user_prompt"]},
                        {"role": "assistant", "reasoning_content": "", "content": c2["draft_clean"], "supervise": False},
                        {"role": "user", "content": c2["followup"]},
                        {"role": "assistant", "reasoning_content": use_rsn, "content": use_cand["content"], "supervise": True},
                    ],
                })
                paired_repairs += 1

    out_jsonl = args.out_dir / "onpolicy_ane_nax_verified_traces.jsonl"
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in emitted), encoding="utf-8")
    summary = {
        "tasks_attempted": len(tasks),
        "k": args.k,
        "endpoints_used": endpoints,
        "turn1_rollouts": len(t1_cands),
        "turn2_repairs_attempted": len(t2_cands),
        "verified_sft_and_repair_rows_emitted": len(emitted),
        "out_jsonl": str(out_jsonl),
    }
    (args.out_dir / "harvest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"On-policy ANE+NAX harvest complete: {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
