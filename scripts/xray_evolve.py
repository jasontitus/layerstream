#!/usr/bin/env python3
"""CLI Entry Point for the Overnight Evolutionary X-Ray Optimization Grinder (`xray-evolve`, `$0.00` Local-First)."""
from __future__ import annotations

import argparse
import atexit
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from layerstream.xray_evolve import (  # noqa: E402
    EvolutionaryXRayGrinder,
    PreOptimizationGateConfig,
    assert_local_or_lan_endpoint,
    build_custom_cmd_evaluator,
    build_embedded_c_evaluator,
    build_multi_shape_c_evaluator,
    build_zero_spend_url_opener,
    make_openai_local_proposer,
    verify_five_pre_optimization_gates,
)


def _terminate_server_process_group(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()


def _maybe_spawn_local_engine(args: argparse.Namespace) -> tuple[subprocess.Popen[bytes] | None, str]:
    if not args.spawn_local_server:
        return None, args.api_base
    if not args.model_path:
        raise ValueError("--model-path is required when --spawn-local-server is set")
    port = args.port
    api_base = f"http://127.0.0.1:{port}/v1"
    if args.engine == "sushi":
        sbin_cand = shutil.which("sushi") or str(Path.home() / ".local/bin/sushi")
        sbin = str(Path(sbin_cand).resolve())
        cmd = [
            sbin, "--serve", "--model", args.model_path,
            "--host", "127.0.0.1", "--port", str(port),
            "--ctx-size", str(args.ctx_size), "--max-concurrent", "2", "--prefix-cache-disk", "off",
        ]
        if args.lora_dir:
            cmd.extend(["--lora", args.lora_dir])
    elif args.engine == "mlx-serve":
        mbin_cand = shutil.which("mlx-serve") or str(Path.home() / ".local/bin/mlx-serve")
        mbin = str(Path(mbin_cand).resolve())
        cmd = [mbin, "serve", "--model", args.model_path, "--host", "127.0.0.1", "--port", str(port)]
    else:
        raise ValueError(f"--spawn-local-server supports --engine sushi|mlx-serve (got {args.engine!r})")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.work_dir / f"{args.engine}_server.log"
    with log_path.open("ab") as lf:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)

    atexit.register(_terminate_server_process_group, proc)
    for sig_name in ("SIGTERM", "SIGHUP", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            def _handler(signum: int, _frame: object, p: subprocess.Popen[bytes] = proc) -> None:
                _terminate_server_process_group(p)
                raise SystemExit(128 + signum)
            signal.signal(sig, _handler)

    opener = build_zero_spend_url_opener(allow_paid_cloud=False)
    t0 = time.time()
    ready = False
    while time.time() - t0 < 240.0:
        if proc.poll() is not None:
            break
        try:
            with opener.open(f"{api_base}/models", timeout=2.0) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.5)
    if not ready:
        _terminate_server_process_group(proc)
        raise RuntimeError(f"Local {args.engine} server failed to boot; check {log_path}")
    return proc, api_base


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", choices=("sushi", "mlx-serve", "local-openai"), default="sushi")
    ap.add_argument("--model", default="", help="Exact versioned model label for reports (e.g. 'Mistral 5 Nano (95B-A7B)')")
    ap.add_argument("--served-model", default="", help="Served model ID for /v1/chat/completions (auto-detected if omitted)")
    ap.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--spawn-local-server", action="store_true", help="Auto-boot and tear down a local Sushi or mlx-serve daemon")
    ap.add_argument("--model-path", default="", help="Local model directory when --spawn-local-server is set")
    ap.add_argument("--lora-dir", default="", help="Optional Sushi --lora adapter directory when --spawn-local-server is set")
    ap.add_argument("--port", type=int, default=18491)
    ap.add_argument("--ctx-size", type=int, default=24576)
    ap.add_argument("--allow-paid-cloud", action="store_true")

    ap.add_argument("--domain", choices=("cpu", "embedded", "metal", "custom"), default="cpu")
    ap.add_argument("--embedded-target", default="esp32c3", help="Target for --domain embedded (esp32c3, rpi3, rpi4, rpi5)")
    ap.add_argument("--baseline-file", type=Path, required=True)
    ap.add_argument("--function", required=True)
    ap.add_argument("--abi", choices=("byte_reduce", "byte_transform"), default="byte_reduce")
    ap.add_argument("--lang", default="c11")
    ap.add_argument("--eval-cmd", default="", help="Custom JSON evaluator command when --domain metal|custom")
    ap.add_argument("--hw-lock-path", default="", help="Optional hardware lock file path (shares lock with with_gpu_lock.sh)")

    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--max-evals", type=int, default=100)
    ap.add_argument("--budget-hours", type=float, default=8.0)
    ap.add_argument("--islands", type=int, default=4)
    ap.add_argument("--migrate-every", type=int, default=12)
    ap.add_argument("--abba-rounds", type=int, default=5)
    ap.add_argument("--no-turn2-repair", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=4096)

    # Gate 0 parameters (measured profiling inputs required unless --force-sub-amdahl is explicitly passed)
    ap.add_argument("--target-wall-ms", type=float, default=None, help="Measured target hotspot wall time (ms)")
    ap.add_argument("--e2e-wall-ms", type=float, default=None, help="Measured end-to-end step/token wall time (ms)")
    ap.add_argument("--live-dispatches", type=int, default=1, help="Verified live dispatches from profiler trace (> 0)")
    ap.add_argument("--force-sub-amdahl", action="store_true", help="Explicitly override Gate 2 for standalone micro-kernel work")
    ap.add_argument("--speculative-or-looped", action="store_true", help="Enforce 0-ULP for DSpark / MTP / T>1 looped models")
    ap.add_argument("--require-zero-ulp", action="store_true")
    ap.add_argument("--upstream-repo", default="")
    ap.add_argument("--target-rel-file", default="")
    ap.add_argument("--skip-upstream-pr-check", action="store_true")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()

    if not args.force_sub_amdahl and (args.target_wall_ms is None or args.e2e_wall_ms is None):
        ap.error("Gate 2 requires measured --target-wall-ms and --e2e-wall-ms (or explicit --force-sub-amdahl for standalone micro-kernels).")

    tgt_ms = float(args.target_wall_ms) if args.target_wall_ms is not None else 0.0
    e2e_ms = float(args.e2e_wall_ms) if args.e2e_wall_ms is not None else 100.0
    baseline_code = args.baseline_file.read_text(encoding="utf-8")

    gate_cfg = PreOptimizationGateConfig(
        live_path_verified=args.live_dispatches > 0,
        live_dispatches=args.live_dispatches,
        target_wall_ms=tgt_ms,
        e2e_wall_ms=e2e_ms,
        force_sub_amdahl=args.force_sub_amdahl,
        production_shapes_count=4,
        multi_pass_abba_rounds=max(3, args.abba_rounds),
        speculative_or_looped_decoding=args.speculative_or_looped,
        require_zero_ulp=args.require_zero_ulp or args.speculative_or_looped,
        upstream_repo_dir=args.upstream_repo or None,
        target_rel_file=args.target_rel_file or str(args.baseline_file),
        skip_upstream_pr_check=args.skip_upstream_pr_check,
    )

    # Run Gate 0 BEFORE booting any local 35B-552B server!
    gate_rep = verify_five_pre_optimization_gates(gate_cfg)
    if not gate_rep.passed:
        print(json.dumps({"ok": False, "status": "blocked_by_pre_optimization_gate", "gate_report": gate_rep.__dict__}, indent=2))
        return 1

    if args.domain in ("metal", "custom") or args.eval_cmd:
        if not args.eval_cmd:
            raise ValueError("--eval-cmd is required when --domain is 'metal' or 'custom'")
        ext_name = "candidate.metal" if args.domain == "metal" else "candidate.c"
        evaluator = build_custom_cmd_evaluator(args.eval_cmd, code_filename=ext_name)
        fence_lang = "metal" if args.domain == "metal" else "c"
        extra_ctx = f"Domain: `{args.domain}` custom harness."
    elif args.domain == "embedded":
        evaluator = build_embedded_c_evaluator(
            baseline_code=baseline_code,
            function_name=args.function,
            target=args.embedded_target,
            abi=args.abi,
            lang=args.lang,
        )
        fence_lang = "c"
        extra_ctx = (
            f"Embedded Target: `{args.embedded_target}` (`abi={args.abi}`). Use additive `#if defined(__aarch64__)` + "
            "`#else` guards so modern 64-bit host CPUs do not regress (`>= 0.95x`), and never use soft-float or heap allocations."
        )
    else:
        evaluator = build_multi_shape_c_evaluator(
            baseline_code=baseline_code,
            function_name=args.function,
            abi=args.abi,
            lang=args.lang,
            abba_rounds=args.abba_rounds,
            lock_path=args.hw_lock_path or None,
        )
        fence_lang = "cpp" if args.lang.lower() in ("cpp", "cpp20", "c++") else "c"
        extra_ctx = f"Host multi-shape CPU target (`abi={args.abi}`, shapes: `64B, 2048B, 4099B, 262144B`)."

    srv_proc = None
    try:
        srv_proc, api_base = _maybe_spawn_local_engine(args)
        assert_local_or_lan_endpoint(api_base, allow_paid_cloud=args.allow_paid_cloud)
        proposer = make_openai_local_proposer(
            api_base=api_base,
            served_model=args.served_model or None,
            allow_paid_cloud=args.allow_paid_cloud,
            max_tokens=args.max_tokens,
        )
        grinder = EvolutionaryXRayGrinder(
            work_dir=args.work_dir,
            baseline_code=baseline_code,
            baseline_file_path=args.baseline_file,
            function_name=args.function,
            domain=args.domain,
            engine_name=args.engine,
            model_label=args.model or args.served_model or "local-model",
            evaluator=evaluator,
            proposer=proposer,
            gate_cfg=gate_cfg,
            num_islands=args.islands,
            migrate_every=args.migrate_every,
            enable_turn2_repair=not args.no_turn2_repair,
            code_fence_lang=fence_lang,
            extra_task_context=extra_ctx,
        )
        rep = grinder.run(max_evals=args.max_evals, budget_hours=args.budget_hours)
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("ok") else 1
    finally:
        _terminate_server_process_group(srv_proc)


if __name__ == "__main__":
    raise SystemExit(main())
