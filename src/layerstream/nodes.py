"""Opt-in workers on a trusted shared filesystem. No public listener or remote shell."""

import concurrent.futures
import fcntl
import importlib.util
import multiprocessing
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

from .config import RunConfig, resolve_model_spec
from .hardware import HardwareProfile, detect_hardware, plan_training_fit
from .telemetry import json_file, sample_host
from .trainer import _atomic_write_json

STALE = 20


def valid_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,48}", name) or name == "local":
        raise ValueError("Use a unique worker name with letters, numbers, underscores and dashes")
    return name


def describe(name, hw, busy=None):
    return dict(
        name=name,
        host=socket.gethostname(),
        ts=time.time(),
        hardware=hw,
        backends=[k for k in ("mlx", "torch") if importlib.util.find_spec(k)],
        current=busy,
        online=True,
        **sample_host(),
    )


def workers(workspace):
    nodes = []
    for p in (workspace / "runs" / ".nodes").glob("*/heartbeat.json"):
        data = json_file(p, {})
        if data.get("name") != p.parent.name or not data.get("hardware"):
            continue
        data["online"] = 0 <= time.time() - data.get("ts", 0) < STALE
        data["queued"] = (p.parent / "pending.json").exists() or (
            p.parent / "claimed.json"
        ).exists()
        nodes.append(data)
    return nodes


def check_capacity(cfg, node):
    if not node.get("online"):
        raise ValueError("Worker offline")
    if node.get("current") or node.get("queued"):
        raise ValueError("Worker busy")
    hw = HardwareProfile(**node["hardware"])
    if cfg.target_memory_gb and cfg.target_memory_gb > hw.accelerator_total_gb + 0.1:
        raise ValueError("Target exceeds worker capacity")
    spec = resolve_model_spec(cfg.model)
    plan = plan_training_fit(
        spec,
        hardware=hw,
        target_memory_gb=cfg.target_memory_gb,
        reserve_memory_gb=cfg.reserve_memory_gb,
        boundary_layer=cfg.boundary_layer,
        objective=cfg.objective,
        quant_mode=cfg.quant_mode,
        lora_rank=cfg.lora_rank,
        max_seq_len=cfg.max_seq_len,
        batch_size=cfg.batch_size,
        cache_dtype=cfg.cache.cache_dtype,
        stem_ram_cache_gb=cfg.cache.stem_ram_cache_gb,
        rco_target_bpw=cfg.rco_target_bpw,
    )
    engine = plan.recommended_backend if cfg.backend == "auto" else cfg.backend
    if engine == "mlx" and hw.accelerator != "metal":
        raise ValueError("MLX jobs need a Metal worker")
    if engine not in node["backends"]:
        raise ValueError(f"{engine} unavailable on worker")
    need = max(
        0 if cfg.require_cache else plan.precache_peak_gb,
        0 if cfg.cache_only else plan.training_peak_gb,
    )
    if need > min(plan.usable_compute_gb, hw.accelerator_free_gb):
        raise ValueError(f"Insufficient available memory for estimated {need:.2f} GiB")
    if cfg.native_workspace:
        raise ValueError("Launch native-assisted steps on the coordinator")
    if cfg.eval.engine != "builtin" or cfg.cache.purge_prefix_shards or cfg.tracker != "jsonl":
        raise ValueError(
            "Shared workers accept built-in evaluation, JSONL tracking and retained weights only"
        )


def dispatch(workspace, name, cfg, resume):
    directory = workspace / "runs" / ".nodes" / valid_name(name)
    node = next((n for n in workers(workspace) if n["name"] == name), None)
    if not node:
        raise ValueError("Unknown worker")
    check_capacity(cfg, node)
    run = Path(cfg.output_dir)
    if not resume:
        run.mkdir()
    cfg.save(run / "run_config.json")
    pending = directory / "pending.json"
    temp = directory / f".job-{os.getpid()}-{time.time_ns()}"
    _atomic_write_json(
        temp, dict(run=run.name, config=cfg.to_dict(), resume=resume, created=time.time())
    )
    try:
        _atomic_write_json(
            run / "status.json",
            dict(state="queued", phase="assigned", node=name, updated_at=time.time()),
        )
        os.link(temp, pending)
    except Exception:
        _atomic_write_json(
            run / "status.json",
            dict(state="failed", error="Dispatch conflict", updated_at=time.time()),
        )
        raise
    finally:
        temp.unlink(missing_ok=True)
    return dict(run_dir=str(run), node=name, queued=True)


def serve_node(args):
    root = Path(args.workspace).expanduser().resolve()
    name = valid_name(args.name)
    directory = root / "runs" / ".nodes" / name
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / "agent.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pending = directory / "pending.json"
    claimed = directory / "claimed.json"
    if claimed.exists():
        raise RuntimeError(f"Review unfinished job before restarting: {claimed}")
    from . import warm

    child = run = pool = future = key = None
    until = 0
    ttl = getattr(args, "keep_warm", 0)
    replica = getattr(args, "replica", None)
    if replica and ttl <= 0:
        raise ValueError("--replica requires --keep-warm")
    print(f"{name} listening for training jobs in {root}", flush=True)
    while True:
        if future is not None and future.done():
            try:
                future.result()
            except Exception as exc:
                status = json_file(run / "status.json", {})
                if status.get("state") != "failed":
                    status.update(state="failed", error=str(exc), updated_at=time.time())
                    _atomic_write_json(run / "status.json", status)
                pool.shutdown()
                pool = key = None
            claimed.unlink()
            future = run = None
            until = time.monotonic() + ttl
        if pool and future is None and time.monotonic() >= until:
            pool.shutdown()
            pool = key = None
        hw = detect_hardware(root).to_dict()
        if child is not None and child.poll() is not None:
            if child.returncode:
                _atomic_write_json(
                    run / "status.json",
                    dict(state="failed", error="Worker exited. See log.", updated_at=time.time()),
                )
            claimed.unlink()
            child = run = None
        node = describe(name, hw, run.name if run else None)
        node["resident"] = bool(pool)
        node["keep_warm"] = ttl
        node["replica"] = replica[0] if replica else None
        _atomic_write_json(directory / "heartbeat.json", node)
        if not child and future is None and pending.exists():
            pending.rename(claimed)
            try:
                job = json_file(claimed)
                cfg = RunConfig.from_dict(job["config"])
                candidate = (root / "runs" / job["run"]).resolve()
                if candidate.parent != root / "runs" or str(candidate) != cfg.output_dir:
                    raise ValueError("Use identical workspace mount paths")
                run = candidate
                if time.time() - job["created"] > 60:
                    raise ValueError("Expired assignment")
                use_warm = ttl > 0 and warm.compatible(cfg, job["resume"])
                if use_warm:
                    spec = resolve_model_spec(cfg.model)
                    use_warm = spec.model_type.startswith("qwen4") and spec.native_quant == "stq_4"
                signature = warm.signature(cfg) if use_warm else None
                if pool and signature != key:
                    pool.shutdown()
                    pool = key = None
                    node["hardware"] = detect_hardware(root).to_dict()
                check_capacity(cfg, node)
                cfg.save(run / "run_config.json")
                if use_warm:
                    local = None
                    if (
                        replica
                        and cfg.cache.cache_dir
                        and (root / Path(cfg.cache.cache_dir).expanduser()).resolve()
                        == (root / replica[0]).resolve()
                    ):
                        shared = root / replica[0]
                        local = Path(replica[1]).expanduser().resolve()
                        if not (local / "binding.json").is_file() or json_file(
                            local / "binding.json"
                        ) != json_file(shared / "binding.json"):
                            raise ValueError("Replica binding mismatch")
                        if not (local / "index.json").is_file():
                            raise ValueError("Replica index missing")
                        local = str(local)
                    if not pool:
                        key = signature
                        pool = concurrent.futures.ProcessPoolExecutor(
                            max_workers=1, mp_context=multiprocessing.get_context("spawn")
                        )
                    future = pool.submit(warm.run_job, root, run / "run_config.json", local)
                    continue
                cmd = [
                    sys.executable,
                    "-m",
                    "layerstream.cli",
                    "worker",
                    "--config",
                    str(run / "run_config.json"),
                ]
                if job["resume"]:
                    cmd.append("--resume")
                with (run / "worker.log").open("a") as log:
                    child = subprocess.Popen(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            except Exception as exc:
                if run:
                    _atomic_write_json(
                        run / "status.json",
                        dict(state="failed", error=str(exc), updated_at=time.time()),
                    )
                print(f"Job rejected: {exc}", flush=True)
                claimed.unlink(missing_ok=True)
                run = None
        time.sleep(1 if ttl else 3)
