"""Background job supervisor, workspace run registry, and live telemetry reader."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from .config import RunConfig
from .quant_cache import discover_caches, purge_cache_dir


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        proc = psutil.Process(int(pid))
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def read_run_snapshot(run_dir: str | Path, max_events: int = 400) -> dict[str, Any]:
    """Read `status.json`, `run_config.json`, `fit_plan.json`, and recent `events.jsonl` for a run."""
    rdir = Path(run_dir).expanduser().resolve()
    status_file = rdir / "status.json"
    cfg_file = rdir / "run_config.json"
    plan_file = rdir / "fit_plan.json"
    eval_file = rdir / "eval_report.json"
    events_file = rdir / "events.jsonl"
    log_file = rdir / "worker.log"

    status = json.loads(status_file.read_text()) if status_file.is_file() else {"state": "unknown"}
    pid = status.get("pid")
    alive = _pid_alive(pid)
    if status.get("state") in ("running", "initializing") and pid and not alive:
        # Process exited unexpectedly without updating final status
        status["state"] = "interrupted"

    config = json.loads(cfg_file.read_text()) if cfg_file.is_file() else None
    plan = json.loads(plan_file.read_text()) if plan_file.is_file() else status.get("plan")
    eval_rep = json.loads(eval_file.read_text()) if eval_file.is_file() else status.get("eval_report")

    train_curve: list[dict[str, Any]] = []
    val_curve: list[dict[str, Any]] = []
    recent_events: list[dict[str, Any]] = []

    if events_file.is_file():
        lines = events_file.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines:
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            etype = ev.get("event")
            if etype == "train_step":
                train_curve.append(ev)
            elif etype == "validation":
                val_curve.append(ev)
            recent_events.append(ev)

    log_tail = ""
    if log_file.is_file():
        raw_log = log_file.read_bytes()
        log_tail = raw_log[-16000:].decode("utf-8", errors="replace")

    return {
        "run_dir": str(rdir),
        "name": rdir.name,
        "alive": alive,
        "status": status,
        "config": config,
        "plan": plan,
        "eval_report": eval_rep,
        "train_curve": train_curve[-max_events:],
        "val_curve": val_curve[-max_events:],
        "recent_events": recent_events[-80:],
        "log_tail": log_tail,
    }


class JobSupervisor:
    """Manages detached/child LayerStream training runs and workspace caches."""

    def __init__(self, workspace_dir: str | Path = "."):
        self.workspace_dir = Path(workspace_dir).expanduser().resolve()
        self.runs_root = self.workspace_dir / "runs"
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._children: dict[str, subprocess.Popen[str]] = {}

    def list_runs(self) -> list[dict[str, Any]]:
        found: set[Path] = set()
        for search_root in (self.runs_root, self.workspace_dir):
            if not search_root.is_dir():
                continue
            for sf in search_root.glob("*/status.json"):
                found.add(sf.parent.resolve())
            for sf in search_root.glob("*/run_config.json"):
                found.add(sf.parent.resolve())

        items: list[dict[str, Any]] = []
        for rdir in sorted(found, key=lambda p: p.stat().st_mtime, reverse=True):
            snap = read_run_snapshot(rdir, max_events=5)
            st = snap["status"]
            items.append(
                {
                    "run_dir": str(rdir),
                    "name": rdir.name,
                    "state": st.get("state", "unknown"),
                    "phase": st.get("phase", ""),
                    "model": st.get("model") or (snap["config"] or {}).get("model", ""),
                    "objective": st.get("objective") or (snap["config"] or {}).get("objective", "sft"),
                    "step": st.get("step", 0),
                    "total_steps": st.get("total_steps") or (snap["config"] or {}).get("steps", 0),
                    "best_val_nll": st.get("best_val_nll"),
                    "updated_at": st.get("updated_at", rdir.stat().st_mtime),
                    "alive": snap["alive"],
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
                    start_new_session=True,
                )
            self._children[str(out_dir)] = proc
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
