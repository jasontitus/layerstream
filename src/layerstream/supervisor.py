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
from .trainer import _atomic_write_json, resume_preflight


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


@lru_cache(maxsize=256)
def _journal(path):
    return Journal()


_JSON_META_LOCK = threading.Lock()
_JSON_META_CACHE: dict[Path, tuple[int, int, Any]] = {}


def _cached_json_file(path: Path, default: Any = None, *, extract_key: str | None = None) -> Any:
    """Stat-keyed `(st_mtime_ns, st_size)` JSON reader avoiding O(N) re-parses in `list_runs()`."""
    try:
        st = path.stat()
    except OSError:
        return default
    sig = (st.st_mtime_ns, st.st_size)
    cache_key = (path, extract_key) if extract_key is not None else path
    with _JSON_META_LOCK:
        hit = _JSON_META_CACHE.get(cache_key)
        if hit is not None and hit[0] == sig[0] and hit[1] == sig[1]:
            val = hit[2]
            return dict(val) if isinstance(val, dict) else val
    parsed = json_file(path, None)
    if parsed is None:
        return default
    stored = parsed.get(extract_key) if (extract_key is not None and isinstance(parsed, dict)) else parsed
    with _JSON_META_LOCK:
        if len(_JSON_META_CACHE) > 2048:
            _JSON_META_CACHE.clear()
        _JSON_META_CACHE[cache_key] = (sig[0], sig[1], stored)
    return dict(stored) if isinstance(stored, dict) else stored


def tail(path):
    try:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 16000))
            return f.read().decode("utf8", "replace")
    except OSError:
        return ""


def _state(run, *, use_stat_cache: bool = False):
    st = (
        _cached_json_file(run / "status.json", {"state": "unknown"})
        if use_stat_cache
        else json_file(run / "status.json", {"state": "unknown"})
    )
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
    all_vals = [e for e in events if e.get("event") == "validation"]
    val_curve = all_vals[-max_events:] if max_events > 0 else []
    if (
        max_events > 0
        and all_vals
        and all_vals[0].get("step") == 0
        and (not val_curve or val_curve[0].get("step") != 0)
    ):
        val_curve = [all_vals[0], *val_curve[-(max_events - 1) :]] if max_events > 1 else [all_vals[0]]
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
        val_curve=val_curve,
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
            if node != "local":
                cfg.validate()
                if resume:
                    resume_preflight(cfg)
                return dispatch(self.workspace_dir, node, cfg, resume)
            if not resume:
                cfg.validate()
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
                id=name, request=request, created=time.time(), state="initializing", pid=None
            )
            _atomic_write_json(job / "status.json", record)
            try:
                with (job / "worker.log").open("a") as log:
                    proc = subprocess.Popen(
                        [sys.executable, "-m", "layerstream.studio_eval", str(job)],
                        cwd=self.workspace_dir,
                        env=_worker_env(),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
            except Exception as exc:
                record.update(state="failed", error=str(exc))
                _atomic_write_json(job / "status.json", record)
                raise

            cur_job_st = json_file(job / "status.json", record)
            if not cur_job_st.get("pid"):
                cur_job_st["pid"] = proc.pid
                _atomic_write_json(job / "status.json", cur_job_st)
            record["pid"] = proc.pid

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
        import stat as _stat

        if not self.runs_root.is_dir() or self.runs_root.is_symlink():
            return []

        control_names = (
            "run_config.json",
            "status.json",
            "worker.log",
            "stop.request",
            "evaluations",
            "checkpoints",
        )
        found: list[tuple[int, float, Path, tuple[int, int], tuple[int, int] | None, tuple[int, int] | None]] = []
        try:
            entries = list(os.scandir(self.runs_root))
        except OSError:
            return []

        for entry in entries:
            ename = entry.name
            if ename.startswith(".") or entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                continue
            rdir_str = entry.path
            try:
                cfg_lst = os.lstat(f"{rdir_str}/run_config.json")
            except OSError:
                continue
            if not _stat.S_ISREG(cfg_lst.st_mode):
                continue
            bad_link = False
            st_sig: tuple[int, int] | None = None
            for cname in control_names[1:]:
                try:
                    clst = os.lstat(f"{rdir_str}/{cname}")
                except OSError:
                    continue
                if _stat.S_ISLNK(clst.st_mode):
                    bad_link = True
                    break
                if cname == "status.json" and _stat.S_ISREG(clst.st_mode):
                    st_sig = (clst.st_mtime_ns, clst.st_size)
            if bad_link:
                continue
            q_sig: tuple[int, int] | None = None
            try:
                qlst = os.lstat(f"{rdir_str}/questions.json")
                if _stat.S_ISREG(qlst.st_mode):
                    q_sig = (qlst.st_mtime_ns, qlst.st_size)
            except OSError:
                pass
            try:
                dir_st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            found.append(
                (
                    dir_st.st_mtime_ns,
                    dir_st.st_mtime,
                    Path(rdir_str),
                    (cfg_lst.st_mtime_ns, cfg_lst.st_size),
                    st_sig,
                    q_sig,
                )
            )

        found.sort(key=lambda item: item[0], reverse=True)
        items: list[dict[str, Any]] = []
        for _, mtime, rdir, cfg_sig, st_sig, q_sig in found:
            row_cache_key = ("__run_row__", rdir)
            combined_sig = (cfg_sig, st_sig, q_sig)
            cached_row: dict[str, Any] | None = None
            with _JSON_META_LOCK:
                hit = _JSON_META_CACHE.get(row_cache_key)
                if hit is not None and hit[0] == combined_sig:
                    cached_row = dict(hit[2])

            if cached_row is not None and cached_row.get("state") not in LIVE:
                items.append(cached_row)
                continue

            st, alive = _state(rdir, use_stat_cache=True)
            cfg = _cached_json_file(rdir / "run_config.json", {})
            bank_id = _cached_json_file(rdir / "questions.json", None, extract_key="id") if q_sig is not None else None
            row = {
                "run_dir": str(rdir),
                "name": rdir.name,
                "bank_id": bank_id,
                "state": st.get("state", "unknown"),
                "phase": st.get("phase", ""),
                "model": st.get("model") or cfg.get("model", ""),
                "objective": st.get("objective") or cfg.get("objective", "sft"),
                "step": st.get("step", 0),
                "total_steps": st.get("total_steps") or cfg.get("steps", 0),
                "best_val_nll": st.get("best_val_nll"),
                "updated_at": st.get("updated_at", mtime),
                "alive": alive,
                "node": st.get("node") or "local",
            }
            if row["state"] not in LIVE:
                with _JSON_META_LOCK:
                    if len(_JSON_META_CACHE) > 2048:
                        _JSON_META_CACHE.clear()
                    _JSON_META_CACHE[row_cache_key] = (combined_sig, 0, dict(row))
            items.append(row)
        return items

    def launch_run(self, config: RunConfig, *, resume: bool = False) -> dict[str, Any]:
        """Launch a training run in a supervised background worker process."""
        with self._lock:
            out_dir = Path(config.output_dir).expanduser()
            if not out_dir.is_absolute():
                out_dir = (self.workspace_dir / out_dir).resolve()
            config.output_dir = str(out_dir)

            existing_status = out_dir / "status.json"
            if existing_status.is_file():
                st = json.loads(existing_status.read_text())
                if st.get("state") in ("running", "initializing") and _pid_alive(st.get("pid")):
                    raise RuntimeError(f"Run at {out_dir} is already active (PID {st.get('pid')})")

            if resume:
                config.validate()
                resume_preflight(config)
            cfg_path = config.save(out_dir / "run_config.json")
            init_status = dict(
                state="initializing",
                phase="launching",
                node="local",
                updated_at=time.time(),
                pid=None,
            )
            _atomic_write_json(existing_status, init_status)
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

            try:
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
            except Exception as exc:
                init_status.update(
                    state="failed",
                    phase="error",
                    error=str(exc),
                    updated_at=time.time(),
                )
                _atomic_write_json(existing_status, init_status)
                raise

            cur_st = json_file(existing_status, init_status)
            if not cur_st.get("pid"):
                cur_st["pid"] = proc.pid
                _atomic_write_json(existing_status, cur_st)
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
