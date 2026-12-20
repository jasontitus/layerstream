"""Background job supervisor, workspace run registry, and live telemetry reader."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import psutil

from .config import RunConfig
from .quant_cache import discover_caches, purge_cache_dir
from .studio_eval import checkpoints
from .telemetry import LIVE, Journal, history, json_file
from .trainer import _atomic_write_json


def _worker_env() -> dict[str, str]:
    """Ensure detached workers load this worktree's `layerstream` package even with a shared `.venv`."""
    env = os.environ.copy()
    src_root = str(Path(__file__).resolve().parents[1])
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if not parts or parts[0] != src_root:
        parts = [src_root] + [p for p in parts if p != src_root]
        env["PYTHONPATH"] = os.pathsep.join(parts)
    _arch_to_chip = {
        "applegpu_g13": "M1",
        "applegpu_g14": "M2",
        "applegpu_g15": "M3",
        "applegpu_g16": "M4",
        "applegpu_g17": "M5",
    }
    gpu_arch = env.get("MLX_METAL_GPU_ARCH", "")
    req_chip = next((chip for pfx, chip in _arch_to_chip.items() if gpu_arch.startswith(pfx)), None)
    if req_chip is not None:
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2
            )
            if req_chip not in brand:
                env.pop("MLX_METAL_GPU_ARCH", None)
        except (OSError, subprocess.SubprocessError):
            pass
    return env


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        proc = psutil.Process(int(pid))
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


@lru_cache(maxsize=16)
def _journal(path):
    return Journal()


def tail(path):
    try:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 16000))
            return f.read().decode("utf8", "replace")
    except OSError:
        return ""


def _state(run):
    st = json_file(run / "status.json", {"state": "unknown"})
    node = st.get("node")
    live = st.get("state") in LIVE
    if node and node != "local":
        heartbeat = (
            json_file(run.parent / ".nodes" / node / "heartbeat.json", {})
            if Path(node).name == node
            else {}
        )
        alive = live and time.time() - heartbeat.get("ts", 0) < 20
        if st.get("state") == "queued" and time.time() - st.get("updated_at", 0) > 60:
            st["state"] = "interrupted"
    else:
        alive = live and _pid_alive(st.get("pid"))
    if live and st.get("pid") and not alive:
        st["state"] = "interrupted"
    return st, alive


def jobs(run):
    items = []
    for path in sorted((run / "evaluations").glob("*/status.json"), reverse=True):
        item = json_file(path)
        if not item:
            continue
        if item.get("state") in LIVE and not _pid_alive(item.get("pid")):
            item.update(
                state="failed",
                error=tail(path.parent / "worker.log")[-500:] or "Evaluation process exited",
            )
        if len(items) < 5:
            item["report"] = json_file(path.parent / "report.json")
            if (item["report"] or {}).get("dataset") == "LiveCodeBench v6":
                from .livecodebench import show_grades

                show_grades(path.parent, item["report"])
        if item.get("state") in LIVE:
            samples, _, peak = _journal(path.parent / "telemetry.jsonl").read(
                path.parent / "telemetry.jsonl"
            )
            item["memory"] = samples[-1] if samples else {}
            item["peak"] = peak
        items.append(item)
        if len(items) >= 30:
            break
    return items


def read_run_snapshot(run_dir: str | Path, max_events: int = 400) -> dict[str, Any]:
    rdir = Path(run_dir).expanduser().resolve()
    status, alive = _state(rdir)
    cfg = json_file(rdir / "run_config.json", {})
    events, start, peak = _journal(rdir / "events.jsonl").read(rdir / "events.jsonl")
    samples, _, sample_peak = _journal(rdir / "telemetry.jsonl").read(rdir / "telemetry.jsonl")
    reports = {}
    for name in ("test_report", "best_test_report", "verification", "audit"):
        report = json_file(rdir / (name + ".json"))
        if report:
            reports[name] = report
    test_path = rdir / "test.jsonl"
    source = Path(cfg.get("data") or "").parent
    if (
        source.name
        and (source / "manifest.json").is_file()
        and source.name == json_file(source / "manifest.json", {}).get("version")
    ):
        test_path = source / "test.jsonl"
    return dict(
        bank=json_file(rdir / "questions.json"),
        run_dir=str(rdir),
        name=rdir.name,
        alive=alive,
        status=status,
        config=cfg,
        plan=json_file(rdir / "fit_plan.json", status.get("plan")),
        eval_report=json_file(rdir / "eval_report.json", status.get("eval_report")),
        train_curve=[e for e in events if e.get("event") == "train_step"][-max_events:],
        val_curve=[e for e in events if e.get("event") == "validation"][-max_events:],
        recent_events=events[-80:],
        log_tail=tail(rdir / "worker.log"),
        telemetry=history(events, samples, status, cfg, start, max(peak, sample_peak)),
        reports=reports,
        evaluations=jobs(rdir),
        checkpoints=checkpoints(rdir),
        test_path=str(test_path) if test_path.is_file() else None,
        stopping=(rdir / "stop.request").exists(),
    )


class JobSupervisor:
    """Manages detached/child LayerStream training runs and workspace caches."""

    def __init__(self, workspace_dir: str | Path = "."):
        self.workspace_dir = Path(workspace_dir).expanduser().resolve()
        self.runs_root = self.workspace_dir / "runs"
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._children: dict[str, subprocess.Popen[str]] = {}
        self._serving_jobs = set()

    def studio_run(self, value, *, new=False):
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = self.workspace_dir / path
        run = path.resolve()
        if run.parent != self.runs_root or run.name.startswith(".") or path.is_symlink():
            raise ValueError("Select a direct child of the workspace runs folder")
        if any(
            (run / name).is_symlink()
            for name in (
                "run_config.json",
                "status.json",
                "worker.log",
                "stop.request",
                "evaluations",
                "checkpoints",
            )
        ):
            raise ValueError("Run control files must be local")
        if not new and not (run / "run_config.json").is_file():
            raise ValueError("Unknown run")
        return run

    def start(self, cfg, *, node="local", resume=False):
        from .nodes import dispatch

        with self._lock:
            run = self.studio_run(cfg.output_dir, new=not resume)
            if str(run) in self._children:
                raise ValueError("Run busy")
            cfg.output_dir = str(run)
            if (
                cfg.steps < 1
                or cfg.max_seq_len < 2
                or cfg.ce_chunk_tokens < 1
                or cfg.eval.eval_every_steps < 1
                or cfg.save_every_steps < 1
            ):
                raise ValueError("Steps, sequence length and intervals must be positive")
            for key in (
                "steps",
                "max_seq_len",
                "batch_size",
                "grad_accum_steps",
                "lora_rank",
                "save_every_steps",
                "ce_chunk_tokens",
                "boundary_layer",
            ):
                v = getattr(cfg, key)
                if v is not None and type(v) is not int:
                    raise ValueError(f"{key} must be a whole number")
            if cfg.eval.max_eval_samples < 1 or cfg.save_total_limit < 1 or cfg.learning_rate <= 0:
                raise ValueError(
                    "Set a positive validation size, checkpoint count and learning rate"
                )
            if cfg.reserve_memory_gb is not None and cfg.reserve_memory_gb < 0:
                raise ValueError("Invalid reserve")
            if cfg.target_memory_gb is not None and cfg.target_memory_gb <= 0:
                raise ValueError("Invalid budget")
            if not resume:
                if run.exists():
                    raise ValueError("Run already exists. Choose a new name or resume.")
                if not (self.workspace_dir / Path(cfg.data).expanduser()).exists():
                    raise ValueError("Dataset does not exist")
            else:
                st, _ = _state(run)
                for assignment in self.runs_root.glob(".nodes/*/*.json"):
                    if (
                        assignment.name in ("pending.json", "claimed.json")
                        and json_file(assignment, {}).get("run") == run.name
                    ):
                        raise ValueError(
                            "Worker still holds this assignment. Check the worker before resuming."
                        )
                if st.get("state") in LIVE | {"queued"} or any(
                    j["state"] in LIVE for j in jobs(run)
                ):
                    raise ValueError("Run busy")
                saved = checkpoints(run)
                if not saved or cfg.steps <= saved[-1]["step"]:
                    raise ValueError("Resume requires a checkpoint and a higher target step")
            cfg.validate()
            if node != "local":
                return dispatch(self.workspace_dir, node, cfg, resume)
            if not resume:
                run.mkdir()
            return self.launch_run(cfg, resume=resume)

    def evaluate(self, run, request):
        from . import deployment
        from .evaluator import HTTP_ENGINES

        with self._lock, deployment.LOCK:
            request = dict(request)
            request.pop("managed_launch", None)
            launch = None
            if request.get("engine") in HTTP_ENGINES:
                launch = deployment.evaluation_source(self, request)
                if launch:
                    request["managed_launch"] = launch
            status, _ = _state(run)
            if str(run) in self._children or status.get("state") not in ("completed", "stopped"):
                raise ValueError("Wait for training to finish")
            if any(j["state"] in LIVE for j in jobs(run)):
                raise ValueError("An evaluation is already running")
            name = str(time.time_ns())
            job = run / "evaluations" / name
            job.mkdir(parents=True)
            record = dict(
                id=name, request=request, created=time.time(), state="initializing", pid=os.getpid()
            )
            _atomic_write_json(job / "status.json", record)
            with (job / "worker.log").open("a") as log:
                proc = subprocess.Popen(
                    [sys.executable, "-m", "layerstream.studio_eval", str(job)],
                    cwd=self.workspace_dir,
                    env=_worker_env(),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

            if launch:
                self._serving_jobs.add(job)

            def monitor():
                code = proc.wait()
                if launch:
                    with deployment.LOCK:
                        self._serving_jobs.discard(job)
                if code:
                    state = json_file(job / "status.json", record)
                    if state["state"] in LIVE:
                        state.update(
                            state="failed",
                            error=tail(job / "worker.log")[-500:] or "Evaluation failed",
                        )
                        _atomic_write_json(job / "status.json", state)

            threading.Thread(target=monitor, daemon=True).start()
            return dict(id=name, pid=proc.pid)

    def list_runs(self) -> list[dict[str, Any]]:
        found: set[Path] = set()
        for search_root in (self.runs_root,):
            if not search_root.is_dir():
                continue
            for sf in search_root.glob("*/run_config.json"):
                if not sf.parent.is_symlink() and not sf.parent.name.startswith("."):
                    try:
                        found.add(self.studio_run(sf.parent))
                    except ValueError:
                        continue

        items: list[dict[str, Any]] = []
        for rdir in sorted(found, key=lambda p: p.stat().st_mtime, reverse=True):
            st, alive = _state(rdir)
            cfg = json_file(rdir / "run_config.json", {})
            items.append(
                {
                    "run_dir": str(rdir),
                    "name": rdir.name,
                    "bank_id": json_file(rdir / "questions.json", {}).get("id"),
                    "state": st.get("state", "unknown"),
                    "phase": st.get("phase", ""),
                    "model": st.get("model") or cfg.get("model", ""),
                    "objective": st.get("objective") or cfg.get("objective", "sft"),
                    "step": st.get("step", 0),
                    "total_steps": st.get("total_steps") or cfg.get("steps", 0),
                    "best_val_nll": st.get("best_val_nll"),
                    "updated_at": st.get("updated_at", rdir.stat().st_mtime),
                    "alive": alive,
                    "node": st.get("node") or "local",
                }
            )
        return items

    def launch_run(self, config: RunConfig, *, resume: bool = False) -> dict[str, Any]:
        """Launch a training run in a supervised background worker process."""
        with self._lock:
            out_dir = Path(config.output_dir).expanduser()
            if not out_dir.is_absolute():
                out_dir = (self.workspace_dir / out_dir).resolve()
            config.output_dir = str(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            existing_status = out_dir / "status.json"
            if existing_status.is_file():
                st = json.loads(existing_status.read_text())
                if st.get("state") in ("running", "initializing") and _pid_alive(st.get("pid")):
                    raise RuntimeError(f"Run at {out_dir} is already active (PID {st.get('pid')})")

            cfg_path = config.save(out_dir / "run_config.json")
            _atomic_write_json(
                existing_status,
                dict(
                    state="initializing",
                    phase="launching",
                    node="local",
                    updated_at=time.time(),
                    pid=os.getpid(),
                ),
            )
            log_path = out_dir / "worker.log"
            cmd = [
                sys.executable,
                "-m",
                "layerstream.cli",
                "worker",
                "--config",
                str(cfg_path),
            ]
            if resume:
                cmd.append("--resume")

            with log_path.open("a", encoding="utf-8") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                    cwd=str(self.workspace_dir),
                    env=_worker_env(),
                    start_new_session=True,
                )
            self._children[str(out_dir)] = proc

            def watch():
                code = proc.wait()
                with self._lock:
                    if self._children.get(str(out_dir)) is not proc:
                        return
                    self._children.pop(str(out_dir), None)
                    status = json_file(existing_status, {})
                    if code and status.get("state") != "failed":
                        status.update(
                            state="failed",
                            phase="error",
                            error=tail(log_path)[-600:] or f"Worker exited {code}",
                            updated_at=time.time(),
                        )
                        _atomic_write_json(existing_status, status)

            threading.Thread(target=watch, daemon=True).start()
            time.sleep(0.15)
            return {
                "run_dir": str(out_dir),
                "pid": proc.pid,
                "config_path": str(cfg_path),
                "log_path": str(log_path),
                "resumed": resume,
            }

    def request_safe_stop(self, run_dir: str | Path) -> dict[str, Any]:
        rdir = Path(run_dir).expanduser().resolve()
        if not rdir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {rdir}")
        stop_file = rdir / "stop.request"
        stop_file.write_text(str(time.time()))
        return {
            "run_dir": str(rdir),
            "message": "Safe stop requested. Current step will finish and save an atomic checkpoint.",
        }

    def list_caches(self) -> list[dict[str, Any]]:
        return discover_caches(self.workspace_dir)

    def purge_cache(self, cache_dir: str | Path) -> dict[str, Any]:
        return purge_cache_dir(cache_dir)
