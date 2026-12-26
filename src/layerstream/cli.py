"""Command-Line Interface for LayerStream (`layerstream plan|train|resume|stop|status|eval|cache|ui`)."""

from __future__ import annotations

import argparse
import json
import os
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
    lora_targets,
    parse_lora_layers,
    resolve_model_spec,
)
from .evaluator import HTTP_ENGINES, build_engine_launch_commands, run_external_engine_evaluation
from .hardware import detect_hardware
from .preflight import preflight
from .quant_cache import discover_caches, purge_cache_dir
from .server import serve_studio
from .supervisor import JobSupervisor, read_run_snapshot
from .trainer import LayerStreamTrainer


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2))


def cmd_plan(args: argparse.Namespace) -> int:
    hw = detect_hardware(".")
    report = preflight(
        args.model,
        backend=args.backend,
        require_cache=args.require_cache,
        check_files=args.check_files,
        reserve_memory_gb=args.reserve_memory_gb,
        stem_ram_cache_gb=args.stem_ram_gb,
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
    compatibility = report["compatibility"]
    status = compatibility["status"]
    spec = resolve_model_spec(args.model)
    if not spec.resolved and status == "estimate_only":
        caution = (
            f"Unrecognized model {args.model!r}; architecture ({spec.model_type}, "
            f"{spec.num_layers} layers, ~{spec.total_params_b:g}B params) was heuristically estimated."
        )
        if caution not in compatibility["cautions"]:
            compatibility["cautions"].append(caution)
    hard_failed = (
        status == "blocked"
        or bool(compatibility["issues"])
        or not report["fits_in_memory"]
    )
    strict_failed = (
        hard_failed
        or status == "estimate_only"
        or report["machine_budget_gb"] > hw.accelerator_total_gb
        or (not args.require_cache and report["cache_disk_gb"] > hw.disk_free_gb)
    )
    code = 2 if (hard_failed or (args.strict and strict_failed)) else 0
    if args.json:
        _print_json({"hardware": hw.to_dict(), "plan": report})
        return code

    verdict = "estimated fit" if report["fits_in_memory"] else "exceeds target memory"
    print(f"LayerStream  ·  {status.replace('_', ' ').upper()}")
    print(compatibility["summary"])
    for issue in compatibility["issues"]:
        print(f"  Fix: {issue}")
    print(
        f"Model         {report['model_id']} ({report['model_type']}, {report['num_layers']} layers)"
        f"\nBackend       {report['recommended_backend']} on {hw.device_name} · {report['quant_mode']}"
        f"\nBudget        {report['usable_compute_gb']} GiB usable of {report['machine_budget_gb']} GiB · {verdict}"
        f"\nCache         {report['cache_disk_gb']} GiB {report['cache_dtype'].upper()} for "
        f"{report['est_dataset_tokens']:,} tokens · {hw.disk_free_gb} GiB free here"
    )
    if report["layer_options"]:
        print("\n  Adapted layers   Boundary   Precompute     Training     Estimate")
        for row in report["layer_options"]:
            start = row["boundary_layer"]
            last = report["num_layers"] - 1
            span = str(start) if start == last else f"{start}–{last}"
            selected = "*" if start == report["boundary_layer"] else " "
            fits = "fits" if row["fits_in_memory"] else "over target"
            print(
                f"{selected} {span:<15}{start:>6}    {row['precache_peak_gb']:>7.2f} GiB"
                f"  {row['training_peak_gb']:>7.2f} GiB     {fits}"
            )
        print("  * selected. Use --boundary-layer K to change the first adapted layer.\n")
    print(f"Export        {compatibility['export']}")
    print(f"Evaluation    {compatibility['generation']}")
    for note in compatibility["cautions"] + report["notes"]:
        print(f"  • {note}")
    return code


def _build_run_config_from_args(args: argparse.Namespace) -> RunConfig:
    explicit: set[str] = set(getattr(args, "_explicit_dests", set()) or ())
    if getattr(args, "config", None):
        cfg = RunConfig.load(args.config)
        direct_overrides = {
            "model": "model",
            "data": "data",
            "val_data": "val_data",
            "output": "output_dir",
            "backend": "backend",
            "target_memory_gb": "target_memory_gb",
            "reserve_memory_gb": "reserve_memory_gb",
            "boundary_layer": "boundary_layer",
            "pin_suffix_layers": "pin_suffix_layers",
            "quant_mode": "quant_mode",
            "rco_bpw": "rco_target_bpw",
            "objective": "objective",
            "lora_rank": "lora_rank",
            "lora_alpha": "lora_alpha",
            "freeze_readout_layers": "freeze_readout_layers",
            "train_full_suffix": "train_full_suffix",
            "loop_core_span": "loop_core_span",
            "freeze_lora_steps": "freeze_lora_steps",
            "anchor_dropout": "anchor_dropout",
            "prog_margin_w": "prog_margin_w",
            "pass_tokens": "pass_tokens",
            "pack_bfd": "pack_bfd",
            "per_doc_ce": "per_doc_ce",
            "span_shares": "span_shares",
            "export_sushi_fold": "export_sushi_fold",
            "cache_only": "cache_only",
            "require_cache": "require_cache",
            "warmstart_from": "warmstart_from",
            "steps": "steps",
            "batch_size": "batch_size",
            "grad_accum": "grad_accum_steps",
            "lr": "learning_rate",
            "max_seq_len": "max_seq_len",
            "ce_chunk_tokens": "ce_chunk_tokens",
            "save_every": "save_every_steps",
            "early_stopping_patience": "early_stopping_patience",
            "phone_gradient": "phone_gradient",
            "phone_target": "phone_target",
            "tracker": "tracker",
        }
        for arg_name, cfg_field in direct_overrides.items():
            if arg_name in explicit or (
                not explicit
                and arg_name in ("model", "data", "val_data", "output", "warmstart_from", "span_shares")
                and getattr(args, arg_name, None) is not None
            ):
                setattr(cfg, cfg_field, getattr(args, arg_name))
        if "no_delta_rms_match" in explicit or getattr(args, "no_delta_rms_match", False):
            cfg.delta_rms_match = not bool(args.no_delta_rms_match)

        cache_overrides = {
            "cache_dir": "cache_dir",
            "cache_dtype": "cache_dtype",
            "stem_ram_gb": "stem_ram_cache_gb",
            "disk_quota_gb": "disk_quota_gb",
            "purge_prefix_shards": "purge_prefix_shards",
        }
        for arg_name, cache_field in cache_overrides.items():
            if arg_name in explicit:
                setattr(cfg.cache, cache_field, getattr(args, arg_name))

        eval_overrides = {
            "eval_engine": "engine",
            "eval_every": "eval_every_steps",
            "eval_url": "server_url",
            "eval_model": "server_model",
            "eval_cmd": "custom_command",
        }
        for arg_name, eval_field in eval_overrides.items():
            if arg_name in explicit:
                setattr(cfg.eval, eval_field, getattr(args, arg_name))
        if "eval_tasks" in explicit:
            cfg.eval.lm_eval_tasks = (
                [t.strip() for t in args.eval_tasks.split(",") if t.strip()]
                if args.eval_tasks
                else []
            )
        if "gen_compare" in explicit and args.gen_compare:
            cfg.eval.compare_generations = True
        if "no_gen_compare" in explicit and args.no_gen_compare:
            cfg.eval.compare_generations = False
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
            reserve_memory_gb=args.reserve_memory_gb,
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
            pack_bfd=bool(getattr(args, "pack_bfd", False)),
            per_doc_ce=args.per_doc_ce,
            span_shares=getattr(args, "span_shares", None),
            export_sushi_fold=bool(getattr(args, "export_sushi_fold", False)),
            cache_only=args.cache_only,
            require_cache=args.require_cache,
            warmstart_from=args.warmstart_from,
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            learning_rate=args.lr,
            max_seq_len=args.max_seq_len,
            ce_chunk_tokens=args.ce_chunk_tokens,
            eigen_swa=bool(getattr(args, "eigen_swa", False))
            and not bool(getattr(args, "no_eigen_swa", False)),
            eigen_swa_val_gate=not bool(getattr(args, "no_eigen_swa_val_gate", False)),
            eigen_swa_procrustes=not bool(getattr(args, "no_eigen_swa_procrustes", False)),
            eigen_swa_tau=getattr(args, "eigen_swa_tau", None),
            eigen_swa_start_frac=(
                args.eigen_swa_start_frac
                if getattr(args, "eigen_swa_start_frac", None) is not None
                else 0.70
            ),
            eigen_swa_lam_min=(
                args.eigen_swa_lam_min
                if getattr(args, "eigen_swa_lam_min", None) is not None
                else -0.2
            ),
            eigen_swa_lam_max=(
                args.eigen_swa_lam_max
                if getattr(args, "eigen_swa_lam_max", None) is not None
                else 1.0
            ),
            rank_teleport=bool(getattr(args, "rank_teleport", False))
            and not bool(getattr(args, "no_rank_teleport", False)),
            teleport_every_steps=(
                args.teleport_every
                if getattr(args, "teleport_every", None) is not None
                else 15
            ),
            teleport_start_frac=(
                args.teleport_start_frac
                if getattr(args, "teleport_start_frac", None) is not None
                else 0.20
            ),
            teleport_alpha=(
                args.teleport_alpha
                if getattr(args, "teleport_alpha", None) is not None
                else 0.25
            ),
            teleport_max_scale=(
                args.teleport_max_scale
                if getattr(args, "teleport_max_scale", None) is not None
                else 1.5
            ),
            save_every_steps=args.save_every,
            early_stopping_patience=args.early_stopping_patience,
            phone_gradient=args.phone_gradient,
            phone_target=args.phone_target,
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
                server_model=args.eval_model,
                lm_eval_tasks=[t.strip() for t in args.eval_tasks.split(",") if t.strip()] if args.eval_tasks else [],
                custom_command=args.eval_cmd,
                compare_generations=bool(args.gen_compare and not args.no_gen_compare),
            ),
        )
    if getattr(args, "config", None):
        if getattr(args, "eigen_swa", False):
            cfg.eigen_swa = True
        if getattr(args, "no_eigen_swa", False):
            cfg.eigen_swa = False
        if getattr(args, "no_eigen_swa_val_gate", False):
            cfg.eigen_swa_val_gate = False
        if getattr(args, "no_eigen_swa_procrustes", False):
            cfg.eigen_swa_procrustes = False
        if getattr(args, "eigen_swa_tau", None) is not None:
            cfg.eigen_swa_tau = args.eigen_swa_tau
        if getattr(args, "eigen_swa_start_frac", None) is not None:
            cfg.eigen_swa_start_frac = args.eigen_swa_start_frac
        if getattr(args, "eigen_swa_lam_min", None) is not None:
            cfg.eigen_swa_lam_min = args.eigen_swa_lam_min
        if getattr(args, "eigen_swa_lam_max", None) is not None:
            cfg.eigen_swa_lam_max = args.eigen_swa_lam_max
        if getattr(args, "rank_teleport", False):
            cfg.rank_teleport = True
        if getattr(args, "no_rank_teleport", False):
            cfg.rank_teleport = False
        if getattr(args, "teleport_every", None) is not None:
            cfg.teleport_every_steps = args.teleport_every
        if getattr(args, "teleport_start_frac", None) is not None:
            cfg.teleport_start_frac = args.teleport_start_frac
        if getattr(args, "teleport_alpha", None) is not None:
            cfg.teleport_alpha = args.teleport_alpha
        if getattr(args, "teleport_max_scale", None) is not None:
            cfg.teleport_max_scale = args.teleport_max_scale
    if getattr(args, "lora_layers", None) is not None:
        cfg.lora_layers = parse_lora_layers(args.lora_layers)
    if getattr(args, "lora_sites", None):
        if cfg.train_full_suffix or cfg.lora_rank < 1:
            raise ValueError("--lora-sites requires positive-rank LoRA training")
        cfg.target_modules = lora_targets(resolve_model_spec(cfg.model).model_type, args.lora_sites)
    if args.stq_resident_gb is not None:
        cfg.stq_resident_gb = args.stq_resident_gb
    if args.loop_eval_depths is not None:
        cfg.eval.loop_eval_depths = args.loop_eval_depths
    if args.min_train_passes is not None:
        cfg.min_train_passes = args.min_train_passes
    if args.max_train_passes is not None:
        cfg.max_train_passes = args.max_train_passes
    if args.t2_prob is not None:
        cfg.t2_prob = args.t2_prob
    if args.generate_bank:
        if args.no_gen_compare:
            raise ValueError("Choose either --generate-bank or --no-gen-compare")
        cfg.eval.generate_bank = cfg.eval.compare_generations = True
        cfg.eval.max_new_tokens = args.answer_tokens or 16
    elif args.answer_tokens:
        raise ValueError("--answer-tokens requires --generate-bank")
    # Keep YAML/JSON values unless the user supplied explicit native overrides.
    for key in ("native_workspace", "native_model", "native_target", "native_rows", "native_timeout"):
        override = getattr(args, key, None)
        if override is not None:
            setattr(cfg, key, override)
    if args.native_workspace is not None:
        cfg.native_verify = True
        if args.backend != "auto":
            cfg.backend = args.backend
    if args.native_trust_results:
        cfg.native_verify = False
    if cfg.native_workspace is not None:
        if args.phone_gradient:
            raise ValueError("Choose either native sharing or browser tiles")
        cfg.validate()
        # Keep the same coordinator when a detached or resumed process changes cwd.
        cfg.native_workspace = str(Path(cfg.native_workspace).expanduser().resolve())
    elif any(getattr(args, key, None) is not None for key in (
        "native_model", "native_target", "native_rows", "native_timeout"
    )) or args.native_trust_results:
        raise ValueError("Supply --native-workspace to opt in before setting native sharing options")
    for key in ("deepseek_group_size", "deepseek_expert_cache_gb", "deepseek_skip_prompt_experts"):
        if getattr(args, key, None) is not None:
            setattr(cfg, key, getattr(args, key))
    cfg.validate()
    return cfg


def cmd_train(args: argparse.Namespace) -> int:
    cfg = _build_run_config_from_args(args)
    ring = None
    if args.deepseek_rows is not None:
        from .deepseek_ring import Ring

        if args.detach or args.resume:
            raise ValueError("Run all MLX ranks together in the foreground without --resume")
        ring = Ring(cfg, args.deepseek_rows)
    if args.detach:
        sup = JobSupervisor(".")
        info = sup.launch_run(cfg, resume=args.resume)
        _print_json({"launched_detached": True, **info})
        return 0

    trainer = LayerStreamTrainer(cfg)
    trainer.deepseek_ring = ring
    summary = trainer.run(resume=args.resume)
    _print_json(
        {
            "state": summary.get("state"),
            "step": summary.get("step"),
            "output_dir": cfg.output_dir,
            "best_val_nll": summary.get("best_val_nll"),
            "timings": summary.get("timings"),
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


def cmd_verify(args: argparse.Namespace) -> int:
    from .verify import inspect_export, verify_adapter

    fn = inspect_export if getattr(args, "inspect_only", False) else verify_adapter
    if getattr(args, "peft_cpu", False):
        from .peft_check import verify_peft_cpu

        fn = verify_peft_cpu
    _print_json(fn(Path(args.run_dir).expanduser().resolve()))
    return 0


def _eval_count(value: str) -> int:
    if value.lower() == "all":
        return -1
    if not value.isdecimal() or int(value) > 10000:
        raise argparse.ArgumentTypeError("Choose all or a count from 0 to 10000")
    return int(value)


def _eval_tokens(value: str) -> int:
    if not value.isdecimal() or not 1 <= int(value) <= 128:
        raise argparse.ArgumentTypeError("Choose a token limit from 1 to 128")
    return int(value)


def cmd_eval(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).expanduser().resolve()
    cfg = RunConfig.load(run_dir / "run_config.json")
    if args.engine:
        cfg.eval.engine = args.engine
    if args.server_url:
        cfg.eval.server_url = args.server_url
    if args.server_model:
        cfg.eval.server_model = args.server_model
    if args.prompts:
        cfg.eval.prompt_file = args.prompts
    if (
        args.server_url or args.server_model or args.prompts
    ) and cfg.eval.engine not in HTTP_ENGINES:
        raise ValueError(
            "Select an HTTP runner with --engine before setting server or prompt options"
        )
    if args.direct or args.replica_url or args.answer_tokens is not None or args.request_timeout is not None:
        if args.fresh or cfg.eval.engine not in HTTP_ENGINES:
            raise ValueError("Replica and server options require an HTTP engine without --fresh")
        if args.replica_url and (not args.server_url or not args.prompts):
            raise ValueError("For replicas pass explicit --server-url and --prompts")
        if args.answer_tokens is not None:
            if not 1 <= args.answer_tokens <= 65536:
                raise ValueError("Choose 1–65536 tokens per external answer")
            cfg.eval.max_new_tokens = args.answer_tokens
    if args.fresh:
        if args.model_dir and cfg.quant_mode not in ("stq_175", "stq_270"):
            raise ValueError("--model-dir only applies to native DeepSeek rescoring")
        if args.prompts or args.server_model or args.server_url:
            raise ValueError(
                "Use --dataset with --fresh. Server and prompt-file options require an HTTP runner."
            )
        import time

        from .studio_eval import main as evaluate_job
        from .trainer import _atomic_write_json

        if cfg.eval.engine != "builtin":
            raise ValueError("--fresh uses --engine builtin")
        generate = args.generate if args.generate is not None else (-1 if args.answers_only else 0)
        if args.answers_only and not generate:
            raise ValueError("--answers-only requires generation. Omit --generate or set a positive count.")
        if args.tokens is not None and not generate:
            raise ValueError("--tokens requires --generate all or a positive count")
        if args.limit is not None and not 1 <= args.limit <= 10000:
            raise ValueError("--limit must be from 1 to 10000")
        request = dict(
            engine="builtin",
            model_dir=args.model_dir,
            checkpoints=["final"],
            limit=args.limit if args.limit is not None else 32,
            dataset=args.dataset,
            generate=generate,
            answers_only=args.answers_only,
            tokens=args.tokens or 16,
        )
        job = run_dir / "evaluations" / str(time.time_ns())
        job.mkdir(parents=True)
        if generate:
            print(
                "Generating greedy answers. Uncached prompts can require repeated reads of "
                "the frozen layers. See progress in Studio or " + str(job / "status.json"),
                file=sys.stderr,
            )
        _atomic_write_json(
            job / "status.json",
            dict(id=job.name, request=request, created=time.time(), state="initializing"),
        )
        last = 0.0

        def progress(record):
            nonlocal last
            now = time.monotonic()
            if now - last < 1 and record["state"] == "running":
                return
            last = now
            phase = record.get("phase", "working") if record["state"] == "running" else record["state"]
            count = f" {record.get('done', 0)}/{record['total']}" if record.get("total") else ""
            stats = record.get("generation") or {}
            cache = (
                f" · {stats.get('prefix_passes', 0)} frozen passes"
                f" · {stats.get('answer_hits', 0)} answers reused"
                if stats else ""
            )
            print(f"{phase}{count}{cache}", file=sys.stderr, flush=True)

        if sys.stderr.isatty():
            evaluate_job(job, on_progress=progress)
        else:
            evaluate_job(job)
        _print_json(json.loads((job / "report.json").read_text()))
        return 0
    if (
        args.answers_only
        or any(v is not None for v in (args.dataset, args.model_dir, args.generate, args.tokens))
        or (args.limit is not None and cfg.eval.engine not in HTTP_ENGINES)
    ):
        raise ValueError(
            "Dataset, model directory, generation options, and builtin row limit require --fresh"
        )
    if (getattr(args, "score", "exact") != "exact" or getattr(args, "allow_paid_cloud", False)) and (
        cfg.eval.engine not in HTTP_ENGINES
    ):
        raise ValueError("--score and --allow-paid-cloud apply to HTTP evaluation engines")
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
        if not rep_path.is_file():
            raise ValueError(
                f"Missing eval_report.json in {run_dir}. Complete training first or run with --fresh."
            )
        if not exp_file.is_file():
            raise ValueError(
                f"Missing export_manifest.json in {run_dir}. Complete adapter export or run with --fresh."
            )
        has_export_files = (run_dir / "exported_adapters").is_dir() or any(
            isinstance(exports.get(k), str) and Path(exports[k]).exists()
            for k in (
                "peft_dir",
                "mlx_adapter_dir",
                "sushi_adapter_dir",
                "deepseek_dir",
                "native_adapter_dir",
            )
        )
        if not has_export_files:
            raise ValueError(
                f"Exported adapter directory is missing in {run_dir}. Re-run training or evaluate a valid checkpoint with --fresh."
            )
        rep = json.loads(rep_path.read_text())
        sealed = exports.get("sha256")
        rep_sealed = (rep.get("exports") or {}).get("sha256")
        if sealed is not None and rep_sealed != sealed:
            raise ValueError(
                "Recorded eval_report.json does not match export_manifest.json. Re-run evaluation with --fresh."
            )
        if isinstance(sealed, dict) and isinstance(sealed.get("files"), dict):
            from .verify import _fingerprints

            current_hashes = _fingerprints(
                run_dir / "exported_adapters", Path(cfg.model).expanduser()
            )
            if current_hashes["files"] != sealed["files"]:
                raise ValueError(
                    "Exported adapter files changed since eval_report.json was recorded. Re-run evaluation with --fresh."
                )
        rep["cached_report"] = True
        rep["launch_commands"] = build_engine_launch_commands(cfg, exports)
        _print_json(rep)
        return 0

    import time

    from .trainer import _atomic_write_json

    job = run_dir / "evaluations" / str(time.time_ns())
    job.mkdir(parents=True)
    status = dict(
        id=job.name,
        request=dict(engine=cfg.eval.engine),
        created=time.time(),
        state="running",
        pid=os.getpid(),
    )
    _atomic_write_json(job / "status.json", status)
    try:
        def answered(item, done, total):
            status.update(phase="Generating answers", done=done, total=total)
            _atomic_write_json(job / "status.json", status)
            print(
                f"Generated {done}/{total} · question {item['index'] + 1}",
                file=sys.stderr,
                flush=True,
            )

        res = run_external_engine_evaluation(
            cfg,
            exports,
            job,
            replicas=args.replica_url,
            timeout=args.request_timeout if args.request_timeout is not None else 120,
            on_answer=answered,
            direct=args.direct,
            limit=args.limit,
            score=getattr(args, "score", "exact"),
            allow_paid_cloud=bool(getattr(args, "allow_paid_cloud", False)),
        )
        _atomic_write_json(job / "report.json", dict(external=res))
        ok = res.get("status") in ("ok", "completed", "success")
        status.update(state="completed" if ok else "failed")
        _print_json(res)
        return 0 if ok else 1
    except Exception as exc:
        status.update(state="failed", error=str(exc))
        raise
    finally:
        _atomic_write_json(job / "status.json", status)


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


_WRAPPED_ACTION_TYPES: dict[type[argparse.Action], type[argparse.Action]] = {}


def _track_action(action: argparse.Action) -> argparse.Action:
    cls = type(action)
    if cls is argparse._SubParsersAction or getattr(cls, "_tracks_explicit", False):
        return action
    tracked = _WRAPPED_ACTION_TYPES.get(cls)
    if tracked is None:
        class _TrackedAction(cls):
            _tracks_explicit = True

            def __call__(self, parser, namespace, values, option_string=None):
                explicit = getattr(namespace, "_explicit_dests", None)
                if explicit is None:
                    explicit = set()
                    setattr(namespace, "_explicit_dests", explicit)
                explicit.add(self.dest)
                return super().__call__(parser, namespace, values, option_string)

        _TrackedAction.__name__ = f"Tracked{cls.__name__}"
        _WRAPPED_ACTION_TYPES[cls] = tracked = _TrackedAction
    action.__class__ = tracked
    return action


class _ExplicitTrackingParser(argparse.ArgumentParser):
    """Records explicitly supplied CLI option dests on `namespace._explicit_dests`."""

    def add_argument(self, *args, **kwargs):
        return _track_action(super().add_argument(*args, **kwargs))


def build_parser() -> argparse.ArgumentParser:
    p = _ExplicitTrackingParser(
        prog="layerstream",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Train LLMs larger than device memory via frozen-prefix pre-caching and layer streaming "
            "(Apple Silicon MLX + Linux CUDA)."
        ),
        epilog=(
            "Quickstart:\n"
            "  layerstream plan   --model Qwen/Qwen2.5-7B-Instruct --target-memory-gb 16\n"
            "  layerstream train  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \\\n"
            "                     --data examples/sft_sample.jsonl --output runs/hello --steps 8\n"
            "  layerstream status runs/hello\n"
            "  layerstream verify runs/hello --inspect-only\n"
            "  layerstream ui     --port 8765\n"
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify", help="Check an exported adapter or reload it and compare validation loss")
    verify.add_argument("run_dir")
    verify_mode = verify.add_mutually_exclusive_group()
    verify_mode.add_argument("--peft-cpu", action="store_true", help="Run an independent PEFT check on CPU for small dense models")
    verify_mode.add_argument("--inspect-only", action="store_true", help="Check export integrity and deployment routes without GPU execution")
    verify.set_defaults(func=cmd_verify)

    # plan
    sp_plan = sub.add_parser("plan", help="Auto-plan boundary layer K, RCO/STQ quantization, memory fit, and disk cache size")
    sp_plan.add_argument("--model", required=True, help="HF repo ID, local model directory, or preset name")
    sp_plan.add_argument("--target-memory-gb", type=float, default=None, help="Override machine budget (e.g. 64 or 128)")
    sp_plan.add_argument("--backend", choices=VALID_BACKENDS, default="auto")
    sp_plan.add_argument("--reserve-memory-gb", type=float)
    sp_plan.add_argument("--stem-ram-gb", type=float)
    sp_plan.add_argument("--require-cache", action="store_true", help="Plan for a worker with cached rows and suffix files")
    sp_plan.add_argument("--check-files", action="store_true", help="Parse the local tokenizer and check indexed tensor names and file bounds")
    sp_plan.add_argument("--strict", action="store_true", help="Exit 2 on blocked configurations, missing local model or insufficient estimated resources")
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
    sp_train.add_argument("--reserve-memory-gb", type=float, default=None)
    sp_train.add_argument("--boundary-layer", type=int, default=None)
    sp_train.add_argument("--pin-suffix-layers", type=int, default=None)
    sp_train.add_argument("--quant-mode", choices=VALID_QUANTS, default="auto")
    sp_train.add_argument("--rco-bpw", type=float, default=2.25)
    sp_train.add_argument("--objective", choices=VALID_OBJECTIVES, default="sft")
    sp_train.add_argument("--lora-rank", type=int, default=16)
    sp_train.add_argument("--lora-sites", choices=["attention", "mlp"], help="Restrict LoRA to a projection family")
    sp_train.add_argument("--lora-layers", help="Train only these zero-based layers within the MLX suffix, e.g. 18,20-22")
    sp_train.add_argument("--lora-alpha", type=float, default=32.0)
    sp_train.add_argument("--freeze-readout-layers", type=int, default=0)
    sp_train.add_argument("--train-full-suffix", action="store_true")
    sp_train.add_argument("--loop-core-span", default=None)
    sp_train.add_argument("--min-train-passes", type=int, help="Minimum depth before long-row caps. Set equal to maximum for fixed depth")
    sp_train.add_argument("--max-train-passes", type=int, help="Maximum recurrent depth for looped SFT")
    sp_train.add_argument("--t2-prob", type=float, help="Share of two-pass steps, with the rest uniform over deeper passes")
    sp_train.add_argument("--loop-eval-depths", nargs="+", type=int, help="Pass counts to score on each loop validation")
    sp_train.add_argument("--stq-resident-gb", type=float, help="GiB for decoded Qwen4 STQ suffix weights, or routed weights per layer with --cache-only")
    sp_train.add_argument("--freeze-lora-steps", type=int, default=0, help="Phase-A frozen LoRA steps while gates open")
    sp_train.add_argument("--no-delta-rms-match", action="store_true", help="Disable RMS-matched workspace entry delta")
    sp_train.add_argument("--anchor-dropout", type=float, default=0.0, help="50%% partial-span forced state carry probability")
    sp_train.add_argument("--prog-margin-w", type=float, default=0.0, help="Sequence-Mean Dual Progressive Margin weight")
    sp_train.add_argument("--pass-tokens", type=int, default=24576, help="Token-budget micro-batch cap (0 = disabled)")
    sp_train.add_argument("--pack-bfd", action="store_true", help="Pack micro-batches with O(1) 3-level bitset BFD")
    sp_train.add_argument("--per-doc-ce", choices=("mean", "sqrt"), default="mean")
    sp_train.add_argument("--span-shares", default=None, help="Fixed-share loss weights 'think,delim,final' for reasoning traces (e.g. 0.45,0.05,0.50)")
    sp_train.add_argument("--export-sushi-fold", action="store_true", help="Fold Mistral 5 trunk LoRA weights into a zero-overhead Sushi pack on export")
    sp_train.add_argument("--cache-only", action="store_true", help="Produce the frozen prefix cache and stop")
    sp_train.add_argument("--require-cache", action="store_true", help="Verify all cache records, refuse misses")
    sp_train.add_argument("--early-stopping-patience", type=int, default=0, help="Stop after N validations without improvement, 0 disables")
    sp_train.add_argument("--phone-gradient", action="store_true", help="Share private LoRA gradient tiles with paired browsers")
    sp_train.add_argument("--native-workspace", help="Opt in to sharing tensors through this LAN broker workspace")
    sp_train.add_argument("--native-model", help="Paired model alias")
    sp_train.add_argument("--native-target", help="Torch projection path or suffix, MLX head only")
    sp_train.add_argument("--native-rows", type=int, help="Rows per native job (default 128)")
    sp_train.add_argument("--native-timeout", type=float, help="Seconds per native microbatch (default 300)")
    sp_train.add_argument("--native-trust-results", action="store_true", help="Skip independent local gradient verification")
    sp_train.add_argument("--phone-target", default="", help="Restrict browser tiles to a projection suffix, e.g. q_proj")
    sp_train.add_argument("--warmstart-from", default=None, help="Donor checkpoint path with loud copied/skipped audit")
    sp_train.add_argument("--steps", type=int, default=100)
    sp_train.add_argument("--batch-size", type=int, default=1)
    sp_train.add_argument("--grad-accum", type=int, default=4)
    sp_train.add_argument("--lr", type=float, default=1e-4)
    sp_train.add_argument("--max-seq-len", type=int, default=4096)
    sp_train.add_argument("--ce-chunk-tokens", type=int, default=256)
    eswa_grp = sp_train.add_mutually_exclusive_group()
    eswa_grp.add_argument("--eigen-swa", action="store_true", help="Enable zero-FLOP Curvature-Conditioned LoRA Eigen-SWA readout")
    eswa_grp.add_argument("--no-eigen-swa", action="store_true", help="Disable Eigen-SWA even if enabled in --config")
    sp_train.add_argument("--no-eigen-swa-val-gate", action="store_true", help="Apply Eigen-SWA unconditionally without requiring val NLL improvement")
    sp_train.add_argument("--no-eigen-swa-procrustes", action="store_true", help="Disable r x r orthogonal Procrustes gauge alignment before Eigen-SWA")
    sp_train.add_argument("--eigen-swa-tau", type=float, default=None, help="Trailing EMA time constant tau > 1.0 in steps (default: auto 0.08 * steps)")
    sp_train.add_argument("--eigen-swa-start-frac", type=float, default=None, help="Fraction of steps to begin Eigen-SWA EMA accumulation (default: 0.70)")
    sp_train.add_argument("--eigen-swa-lam-min", type=float, default=None, help="Minimum curvature filter weight for flat modes (default: -0.2)")
    sp_train.add_argument("--eigen-swa-lam-max", type=float, default=None, help="Maximum curvature filter weight for canyon modes (default: 1.0)")
    tp_grp = sp_train.add_mutually_exclusive_group()
    tp_grp.add_argument("--rank-teleport", action="store_true", help="Enable exact Δy=0 bilinear LoRA rank-gauge symmetry teleportation")
    tp_grp.add_argument("--no-rank-teleport", action="store_true", help="Disable LoRA rank teleportation even if enabled in --config")
    sp_train.add_argument("--teleport-every", type=int, default=None, help="Step interval between LoRA rank-gauge teleportations (default: 15)")
    sp_train.add_argument("--teleport-start-frac", type=float, default=None, help="Fraction of steps before rank teleportation begins (default: 0.20)")
    sp_train.add_argument("--teleport-alpha", type=float, default=None, help="Damping exponent in (0, 1] for LoRA rank teleportation (default: 0.25)")
    sp_train.add_argument("--teleport-max-scale", type=float, default=None, help="Per-jump maximum factor scale > 1.0 for LoRA rank teleportation (default: 1.5)")
    sp_train.add_argument("--save-every", type=int, default=25)
    sp_train.add_argument("--tracker", default="jsonl", choices=("jsonl", "trackio", "wandb"))
    sp_train.add_argument("--deepseek-group-size", type=int, choices=range(1, 9), help="Share expert reads across DeepSeek rows during prefix caching and gradient accumulation")
    sp_train.add_argument("--deepseek-expert-cache-gb", type=int, choices=range(9), help="Enable experimental DeepSeek prefetch and keep up to 0–8 GB of decoded suffix experts in memory (0 for prefetch alone)")
    sp_train.add_argument("--deepseek-skip-prompt-experts", action="store_true", default=None, help="Experimental DeepSeek final-layer optimization for short answers. Retain full attention and skip routed experts at unsupervised positions")
    sp_train.add_argument("--deepseek-rows", help="Per-rank row counts for MLX ring training, e.g. 2,1 with --grad-accum 3")
    sp_train.add_argument("--cache-dir", default=None)
    sp_train.add_argument("--cache-dtype", choices=VALID_CACHE_DTYPES, default="fp8")
    sp_train.add_argument("--stem-ram-gb", type=float, default=None)
    sp_train.add_argument("--disk-quota-gb", type=float, default=256.0)
    sp_train.add_argument("--purge-prefix-shards", action="store_true")
    sp_train.add_argument("--eval-model",help="Model ID on the evaluation server")
    sp_train.add_argument("--eval-engine", choices=VALID_EVAL_ENGINES, default="builtin")
    sp_train.add_argument("--eval-every", type=int, default=25)
    sp_train.add_argument("--eval-url", default=None)
    sp_train.add_argument("--eval-tasks", default=None)
    sp_train.add_argument("--eval-cmd", default=None)
    sp_train.add_argument("--gen-compare", action="store_true", help="Opt into layer-streamed sample generations after training")
    sp_train.add_argument("--no-gen-compare", action="store_true")
    sp_train.add_argument("--generate-bank", action="store_true",
                          help="Generate direct answers to all selected validation questions after Qwen4, Inkling 2 Mini, Qwen2 or Llama MLX SFT")
    sp_train.add_argument("--answer-tokens", type=_eval_tokens, help="Per-answer limit for --generate-bank (default 16)")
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
    from .search import SCORE_MODES

    sp_eval = sub.add_parser("eval", help="Evaluate a trained run across builtin, sushi, vllm, llamacpp, lm_eval, or custom scripts")
    sp_eval.add_argument("run_dir")
    sp_eval.add_argument("--engine", choices=VALID_EVAL_ENGINES, default=None)
    sp_eval.add_argument("--server-url", default=None)
    sp_eval.add_argument("--prompts",help="Local JSONL generation bank with prompt and optional answer")
    sp_eval.add_argument("--replica-url",action="append",default=[],help="Additional URL serving the same model and adapter. Repeat for multiple replicas")
    sp_eval.add_argument("--answer-tokens",type=int, help="Maximum output tokens for an HTTP runner")
    sp_eval.add_argument("--request-timeout",type=int,help="Seconds allowed for an HTTP completion")
    sp_eval.add_argument("--direct",action="store_true",help="Ask a compatible HTTP runner to disable thinking")
    sp_eval.add_argument("--score", choices=SCORE_MODES, default="exact", help="Grading contract for HTTP --prompts banks")
    sp_eval.add_argument("--allow-paid-cloud", action="store_true", help="Explicitly permit external/cloud HTTP endpoints after user approval")
    sp_eval.add_argument("--server-model", help="Exact served model name or alias")
    sp_eval.add_argument("--model-dir", help="Relocated identical DeepSeek pack for --fresh")
    sp_eval.add_argument("--fresh", action="store_true", help="Score base and final adapter again in a new evaluation job")
    sp_eval.add_argument("--dataset", help="Independent holdout for --fresh (default: saved validation split)")
    sp_eval.add_argument("--limit", type=int, help="Rows to evaluate (default: 32 for --fresh, full bank for HTTP --prompts)")
    sp_eval.add_argument(
        "--generate", type=_eval_count, metavar="N|all",
        help="With --fresh, generate greedy answers for the first N or all selected rows "
        "(0–10000, default 0). --limit still applies. Uncached generation can be slow.",
    )
    sp_eval.add_argument(
        "--tokens", type=_eval_tokens, metavar="N",
        help="Maximum new tokens per generated answer (1–128, default 16)",
    )
    sp_eval.add_argument(
        "--answers-only", action="store_true",
        help="With --fresh, skip statistical scoring and generate answers for all selected "
        "questions unless --generate N is given (Qwen4, Inkling 2 Mini, Qwen2 or Llama MLX). Closes a trailing empty "
        "<think> block for direct answers. Use --generate alone to retain the original prompt.",
    )
    sp_eval.add_argument("--tasks", default=None)
    sp_eval.add_argument("--custom-cmd", default=None)
    sp_eval.set_defaults(func=cmd_eval)

    # cache
    sp_cache = sub.add_parser("cache", help="List or purge packed boundary caches")
    sp_cache.add_argument("cache_action", choices=("list", "purge"))
    sp_cache.add_argument("path", nargs="?", default=".")
    sp_cache.set_defaults(func=cmd_cache)

    # ui
    from .nodes import serve_node
    node = sub.add_parser("node", help="Join a trusted shared LayerStream workspace as a training worker")
    node.add_argument("--workspace", required=True)
    node.add_argument("--name", required=True)
    node.add_argument("--keep-warm", type=int, default=0, metavar="SECONDS", help="Keep compatible Qwen4 MLX suffix resident between cached trials")
    node.add_argument("--replica", nargs=2, metavar=("SHARED_PATH","LOCAL_PATH"), help="Use a verified local replica of this shared cache")
    node.set_defaults(func=serve_node)

    sp_ui = sub.add_parser("ui", help="Launch LayerStream Observatory local web dashboard")
    sp_ui.add_argument("--host", default="127.0.0.1")
    sp_ui.add_argument("--port", type=int, default=8765)
    sp_ui.add_argument("--workspace", default=".")
    sp_ui.add_argument("--no-open", action="store_true")
    sp_ui.set_defaults(func=cmd_ui)

    from .practice import add_parser
    add_parser(sub)
    from .search import add_search
    add_search(sub)
    from .tune_cli import add_tune
    add_tune(sub)
    from .local_model import add_local
    add_local(sub)
    from . import livecodebench
    livecodebench.add_commands(sub)
    from .gguf_export import add_commands as add_gguf
    add_gguf(sub)
    from .relay import add_commands
    add_commands(sub)
    from . import feedback
    feedback.add_commands(sub)
    from . import attribution
    attribution.add_commands(sub)
    from .native_service import add_commands as add_native
    add_native(sub)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.func is cmd_plan:
        try:
            return cmd_plan(args)
        except (ValueError, OSError, TypeError) as exc:
            parser.error(f"cannot plan training: {exc}")
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
