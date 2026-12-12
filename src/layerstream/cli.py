"""Command-Line Interface for LayerStream (`layerstream plan|train|resume|stop|status|eval|cache|ui`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .config import (
     VALID_BACKENDS,
    VALID_CACHE_DTYPES,
    VALID_EVAL_ENGINES,
    VALID_OBJECTIVES,
    VALID_QUANTS,
    CacheConfig,
    EvalConfig,
    RunConfig,
)
from .evaluator import build_engine_launch_commands, run_external_engine_evaluation
from .hardware import detect_hardware, plan_training_fit
from .quant_cache import discover_caches, purge_cache_dir
from .server import serve_studio
from .supervisor import JobSupervisor, read_run_snapshot
from .trainer import LayerStreamTrainer


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2))


def cmd_plan(args: argparse.Namespace) -> int:
    hw = detect_hardware(".")
    plan = plan_training_fit(
        args.model,
        hardware=hw,
        target_memory_gb=args.target_memory_gb,
        boundary_layer=args.boundary_layer,
        quant_mode=args.quant_mode,
        rco_target_bpw=args.rco_bpw,
        cache_dtype=args.cache_dtype,
        objective=args.objective,
        lora_rank=args.lora_rank,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        est_num_examples=args.est_examples,
        avg_tokens_per_example=args.avg_tokens,
        purge_prefix_shards=args.purge_prefix_shards,
    )
    if args.json:
        _print_json({"hardware": hw.to_dict(), "plan": plan.to_dict()})
        return 0

    verdict = "FITS IN MEMORY" if plan.fits_in_memory else "EXCEEDS TARGET MEMORY"
    if plan.two_tier_streaming and plan.fits_in_memory:
        verdict += " (TWO-TIER SUFFIX STREAMING)"
    print(f"=== LayerStream Hardware & Fit Plan [{verdict}] ===")
    print(
        f"Hardware      : {hw.device_name} ({hw.accelerator.upper()}) · "
        f"Target Budget {plan.machine_budget_gb} GB (Usable {plan.usable_compute_gb} GB, Reserve {plan.system_reserve_gb} GB)"
    )
    print(
        f"Model         : {plan.model_id} ({plan.total_params_b}B params, {plan.num_layers} layers) · "
        f"Full BF16 = {plan.full_model_bf16_gb} GB"
    )
    print(
        f"Quantization  : {plan.quant_mode} ({plan.effective_bpw} bpw) · "
        f"Backend = {plan.recommended_backend}"
    )
    print(
        f"Layer Split   : Frozen Pre-Cached L0..{max(0, plan.boundary_layer - 1)} (K={plan.boundary_layer}) | "
        f"Trainable Suffix L{plan.boundary_layer}..{plan.num_layers - 1} "
        f"({plan.pinned_suffix_layers} pinned, {plan.streamed_suffix_layers} streamed)"
    )
    print(
        f"Memory Peaks  : Phase 1 Pre-Cache = {plan.precache_peak_gb} GB | "
        f"Phase 2 Training = {plan.training_peak_gb} GB (L1 StemHostCache = {plan.stem_ram_cache_gb} GB)"
    )
    print(
        f"Disk Cache    : {plan.cache_disk_gb} GB ({plan.cache_dtype.upper()}, "
        f"{plan.cache_compression_ratio}x smaller than {plan.bf16_uncompressed_cache_gb} GB BF16)"
    )
    for note in plan.notes:
        print(f"  * {note}")
    return 0


def _build_run_config_from_args(args: argparse.Namespace) -> RunConfig:
    if getattr(args, "config", None):
        cfg = RunConfig.load(args.config)
    else:
        if not args.model or not args.data or not args.output:
            raise ValueError("Provide --config <file.yaml|json> OR --model, --data, and --output")
        cfg = RunConfig(
            model=args.model,
            data=args.data,
            output_dir=args.output,
            val_data=args.val_data,
            backend=args.backend,
            target_memory_gb=args.target_memory_gb,
            boundary_layer=args.boundary_layer,
            pin_suffix_layers=args.pin_suffix_layers,
            quant_mode=args.quant_mode,
            rco_target_bpw=args.rco_bpw,
            objective=args.objective,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            freeze_readout_layers=args.freeze_readout_layers,
            train_full_suffix=args.train_full_suffix,
            loop_core_span=args.loop_core_span,
            freeze_lora_steps=args.freeze_lora_steps,
            delta_rms_match=not args.no_delta_rms_match,
            anchor_dropout=args.anchor_dropout,
            prog_margin_w=args.prog_margin_w,
            pass_tokens=args.pass_tokens,
            per_doc_ce=args.per_doc_ce,
            warmstart_from=args.warmstart_from,
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            learning_rate=args.lr,
            max_seq_len=args.max_seq_len,
            ce_chunk_tokens=args.ce_chunk_tokens,
            save_every_steps=args.save_every,
            tracker=args.tracker,
            cache=CacheConfig(
                cache_dir=args.cache_dir,
                cache_dtype=args.cache_dtype,
                stem_ram_cache_gb=args.stem_ram_gb,
                disk_quota_gb=args.disk_quota_gb,
                purge_prefix_shards=args.purge_prefix_shards,
            ),
            eval=EvalConfig(
                engine=args.eval_engine,
                eval_every_steps=args.eval_every,
                server_url=args.eval_url,
                lm_eval_tasks=[t.strip() for t in args.eval_tasks.split(",") if t.strip()] if args.eval_tasks else [],
                custom_command=args.eval_cmd,
                compare_generations=bool(args.gen_compare and not args.no_gen_compare),
            ),
        )
    return cfg


def cmd_train(args: argparse.Namespace) -> int:
    cfg = _build_run_config_from_args(args)
    if args.detach:
        sup = JobSupervisor(".")
        info = sup.launch_run(cfg, resume=args.resume)
        _print_json({"launched_detached": True, **info})
        return 0

    trainer = LayerStreamTrainer(cfg)
    summary = trainer.run(resume=args.resume)
    _print_json(
        {
            "state": summary.get("state"),
            "step": summary.get("step"),
            "output_dir": cfg.output_dir,
            "best_val_nll": summary.get("best_val_nll"),
            "exports": summary.get("exports"),
            "eval_builtin": (summary.get("eval_report") or {}).get("builtin"),
        }
    )
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    cfg = RunConfig.load(args.config)
    trainer = LayerStreamTrainer(cfg)
    trainer.run(resume=args.resume)
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).expanduser().resolve()
    cfg = RunConfig.load(run_dir / "run_config.json")
    if args.steps is not None:
        cfg.steps = max(cfg.steps, int(args.steps))
        cfg.save(run_dir / "run_config.json")
    if args.detach:
        sup = JobSupervisor(".")
        _print_json(sup.launch_run(cfg, resume=True))
        return 0
    trainer = LayerStreamTrainer(cfg)
    summary = trainer.run(resume=True)
    _print_json({"state": summary.get("state"), "step": summary.get("step"), "best_val_nll": summary.get("best_val_nll")})
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    sup = JobSupervisor(".")
    _print_json(sup.request_safe_stop(args.run_dir))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    if args.run_dir:
        snap = read_run_snapshot(args.run_dir, max_events=10)
        _print_json(
            {
                "run_dir": snap["run_dir"],
                "alive": snap["alive"],
                "status": snap["status"],
                "latest_train": snap["train_curve"][-1] if snap["train_curve"] else None,
                "latest_val": snap["val_curve"][-1] if snap["val_curve"] else None,
            }
        )
    else:
        sup = JobSupervisor(".")
        _print_json({"runs": sup.list_runs()})
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).expanduser().resolve()
    cfg = RunConfig.load(run_dir / "run_config.json")
    if args.engine:
        cfg.eval.engine = args.engine
    if args.server_url:
        cfg.eval.server_url = args.server_url
    if args.tasks:
        cfg.eval.lm_eval_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if args.custom_cmd:
        cfg.eval.custom_command = args.custom_cmd

    exp_file = run_dir / "export_manifest.json"
    exports = (
        json.loads(exp_file.read_text())
        if exp_file.is_file()
        else {
            "peft_dir": str(run_dir / "exported_adapters" / "peft"),
            "mlx_adapter_dir": str(run_dir / "exported_adapters" / "mlx_adapter"),
            "sushi_adapter_dir": str(run_dir / "exported_adapters" / "sushi_adapter"),
        }
    )

    if cfg.eval.engine == "builtin":
        rep_path = run_dir / "eval_report.json"
        rep = json.loads(rep_path.read_text()) if rep_path.is_file() else {}
        rep["launch_commands"] = build_engine_launch_commands(cfg, exports)
        _print_json(rep)
        return 0

    res = run_external_engine_evaluation(cfg, exports, run_dir)
    _print_json(res)
    return 0


def cmd_cache(args: argparse.Namespace) -> int:
    if args.cache_action == "list":
        _print_json({"caches": discover_caches(args.path)})
        return 0
    if args.cache_action == "purge":
        _print_json(purge_cache_dir(args.path))
        return 0
    return 1


def cmd_ui(args: argparse.Namespace) -> int:
    serve_studio(
        host=args.host,
        port=args.port,
        workspace_dir=args.workspace,
        open_browser=not args.no_open,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="layerstream",
        description="Train models larger than device memory via space-efficient frozen-prefix pre-caching (Apple Silicon MLX + Linux CUDA).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # plan
    sp_plan = sub.add_parser("plan", help="Auto-plan boundary layer K, RCO/STQ quantization, memory fit, and disk cache size")
    sp_plan.add_argument("--model", required=True, help="HF repo ID, local model directory, or preset name")
    sp_plan.add_argument("--target-memory-gb", type=float, default=None, help="Override machine budget (e.g. 64 or 128)")
    sp_plan.add_argument("--boundary-layer", type=int, default=None)
    sp_plan.add_argument("--quant-mode", choices=VALID_QUANTS, default="auto")
    sp_plan.add_argument("--rco-bpw", type=float, default=2.25)
    sp_plan.add_argument("--cache-dtype", choices=VALID_CACHE_DTYPES, default="fp8")
    sp_plan.add_argument("--objective", choices=VALID_OBJECTIVES, default="sft")
    sp_plan.add_argument("--lora-rank", type=int, default=16)
    sp_plan.add_argument("--max-seq-len", type=int, default=4096)
    sp_plan.add_argument("--batch-size", type=int, default=1)
    sp_plan.add_argument("--est-examples", type=int, default=1000)
    sp_plan.add_argument("--avg-tokens", type=int, default=1024)
    sp_plan.add_argument("--purge-prefix-shards", action="store_true")
    sp_plan.add_argument("--json", action="store_true")
    sp_plan.set_defaults(func=cmd_plan)

    # train
    sp_train = sub.add_parser("train", help="Pre-cache frozen prefix layers and train suffix/looped adapters")
    sp_train.add_argument("--config", default=None, help="YAML or JSON RunConfig file")
    sp_train.add_argument("--model", default=None)
    sp_train.add_argument("--data", default=None)
    sp_train.add_argument("--val-data", default=None)
    sp_train.add_argument("--output", default=None)
    sp_train.add_argument("--backend", choices=VALID_BACKENDS, default="auto")
    sp_train.add_argument("--target-memory-gb", type=float, default=None)
    sp_train.add_argument("--boundary-layer", type=int, default=None)
    sp_train.add_argument("--pin-suffix-layers", type=int, default=None)
    sp_train.add_argument("--quant-mode", choices=VALID_QUANTS, default="auto")
    sp_train.add_argument("--rco-bpw", type=float, default=2.25)
    sp_train.add_argument("--objective", choices=VALID_OBJECTIVES, default="sft")
    sp_train.add_argument("--lora-rank", type=int, default=16)
    sp_train.add_argument("--lora-alpha", type=float, default=32.0)
    sp_train.add_argument("--freeze-readout-layers", type=int, default=0)
    sp_train.add_argument("--train-full-suffix", action="store_true")
    sp_train.add_argument("--loop-core-span", default=None)
    sp_train.add_argument("--freeze-lora-steps", type=int, default=0, help="Phase-A frozen LoRA steps while gates open")
    sp_train.add_argument("--no-delta-rms-match", action="store_true", help="Disable RMS-matched workspace entry delta")
    sp_train.add_argument("--anchor-dropout", type=float, default=0.0, help="50%% partial-span forced state carry probability")
    sp_train.add_argument("--prog-margin-w", type=float, default=0.0, help="Sequence-Mean Dual Progressive Margin weight")
    sp_train.add_argument("--pass-tokens", type=int, default=24576, help="Token-budget micro-batch cap (0 = disabled)")
    sp_train.add_argument("--per-doc-ce", choices=("mean", "sqrt"), default="mean")
    sp_train.add_argument("--warmstart-from", default=None, help="Donor checkpoint path with loud copied/skipped audit")
    sp_train.add_argument("--steps", type=int, default=100)
    sp_train.add_argument("--batch-size", type=int, default=1)
    sp_train.add_argument("--grad-accum", type=int, default=4)
    sp_train.add_argument("--lr", type=float, default=1e-4)
    sp_train.add_argument("--max-seq-len", type=int, default=4096)
    sp_train.add_argument("--ce-chunk-tokens", type=int, default=256)
    sp_train.add_argument("--save-every", type=int, default=25)
    sp_train.add_argument("--tracker", default="jsonl", choices=("jsonl", "trackio", "wandb"))
    sp_train.add_argument("--cache-dir", default=None)
    sp_train.add_argument("--cache-dtype", choices=VALID_CACHE_DTYPES, default="fp8")
    sp_train.add_argument("--stem-ram-gb", type=float, default=None)
    sp_train.add_argument("--disk-quota-gb", type=float, default=256.0)
    sp_train.add_argument("--purge-prefix-shards", action="store_true")
    sp_train.add_argument("--eval-engine", choices=VALID_EVAL_ENGINES, default="builtin")
    sp_train.add_argument("--eval-every", type=int, default=25)
    sp_train.add_argument("--eval-url", default=None)
    sp_train.add_argument("--eval-tasks", default=None)
    sp_train.add_argument("--eval-cmd", default=None)
    sp_train.add_argument("--gen-compare", action="store_true", help="Opt into layer-streamed sample generations after training")
    sp_train.add_argument("--no-gen-compare", action="store_true")
    sp_train.add_argument("--resume", action="store_true")
    sp_train.add_argument("--detach", action="store_true", help="Run in background supervised worker")
    sp_train.set_defaults(func=cmd_train)

    # hidden background worker
    sp_worker = sub.add_parser("worker")
    sp_worker.add_argument("--config", required=True)
    sp_worker.add_argument("--resume", action="store_true")
    sp_worker.set_defaults(func=cmd_worker)

    # resume
    sp_res = sub.add_parser("resume", help="Resume an interrupted or stopped LayerStream run")
    sp_res.add_argument("run_dir")
    sp_res.add_argument("--steps", type=int, default=None, help="Optional increased total step horizon")
    sp_res.add_argument("--detach", action="store_true")
    sp_res.set_defaults(func=cmd_resume)

    # stop
    sp_stop = sub.add_parser("stop", help="Request graceful checkpoint-and-stop after current step")
    sp_stop.add_argument("run_dir")
    sp_stop.set_defaults(func=cmd_stop)

    # status
    sp_stat = sub.add_parser("status", help="Inspect live run status or list all workspace runs")
    sp_stat.add_argument("run_dir", nargs="?", default=None)
    sp_stat.set_defaults(func=cmd_status)

    # eval
    sp_eval = sub.add_parser("eval", help="Evaluate a trained run across builtin, sushi, vllm, llamacpp, lm_eval, or custom scripts")
    sp_eval.add_argument("run_dir")
    sp_eval.add_argument("--engine", choices=VALID_EVAL_ENGINES, default=None)
    sp_eval.add_argument("--server-url", default=None)
    sp_eval.add_argument("--tasks", default=None)
    sp_eval.add_argument("--custom-cmd", default=None)
    sp_eval.set_defaults(func=cmd_eval)

    # cache
    sp_cache = sub.add_parser("cache", help="List or purge packed boundary caches")
    sp_cache.add_argument("cache_action", choices=("list", "purge"))
    sp_cache.add_argument("path", nargs="?", default=".")
    sp_cache.set_defaults(func=cmd_cache)

    # ui
    sp_ui = sub.add_parser("ui", help="Launch LayerStream Observatory local web dashboard")
    sp_ui.add_argument("--host", default="127.0.0.1")
    sp_ui.add_argument("--port", type=int, default=8765)
    sp_ui.add_argument("--workspace", default=".")
    sp_ui.add_argument("--no-open", action="store_true")
    sp_ui.set_defaults(func=cmd_ui)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
