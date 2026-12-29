#!/usr/bin/env python3
"""Cooperative GPU-lock inspection & yielding helpers for sharing an Apple Silicon GPU host
(`gpu-lock.sh` / `with_gpu_lock.sh`) cleanly between long resumable MLX training runs and
short uncontended `metal-xray` / `kbench` hardware benchmark scorers (e.g. `val_m4_20`).
"""
from __future__ import annotations

import os
from pathlib import Path
import platform
import subprocess
import time

EXIT_COOPERATIVE_YIELD = 75
DEFAULT_GPU_LOCK_DIR = Path("/tmp/sushi-gpu.lock.d")
BACKGROUND_LOW_PRIORITY_JOBS: tuple[str, ...] = ("eigen-swa-ab", "eigen_swa_ab")


def make_ignore_substrings(own_lock_job: str = "m5-ds1214-stage4") -> tuple[str, ...]:
    return (own_lock_job, *BACKGROUND_LOW_PRIORITY_JOBS)


def resolve_gpu_lock_dir(lock_dir: Path | None = None) -> Path:
    if lock_dir is not None:
        return Path(lock_dir)
    raw = (os.environ.get("GPU_LOCK_DIR") or "").strip()
    return Path(raw) if raw else DEFAULT_GPU_LOCK_DIR


def resolve_gpu_lock_queue_dir(lock_dir: Path | None = None) -> Path:
    ld = resolve_gpu_lock_dir(lock_dir)
    return ld.parent / f"{ld.name}.queue"


def pid_is_alive(pid: int) -> bool:
    """Fast POSIX liveness check matching `gpu-lock.sh`'s `live()` semantics without spawning `ps`."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except (ProcessLookupError, OSError):
        return False


def pgrp_is_alive(pgid: int) -> bool:
    """Process-group liveness check matching `with_gpu_lock.sh`'s `group_alive` (`pgrep -g`)."""
    if pgid <= 0:
        return False
    try:
        os.kill(-pgid, 0)
        return True
    except PermissionError:
        return True
    except (ProcessLookupError, OSError):
        return False


def detect_pending_gpu_lock_waiters(
    queue_dir: Path | None = None,
    *,
    ignore_substrings: tuple[str, ...] = ("m5-ds1214-stage4", *BACKGROUND_LOW_PRIORITY_JOBS),
) -> list[str]:
    """Inspect `$GPU_LOCK_DIR.queue/<ticket>` symlinks created by `gpu-lock.sh` and return live external waiters.

    In `gpu-lock.sh`:
      - Pending waiter ticket `$Q/<n>` (`n` digits) is a symlink reading `"<pid> <owner>"`.
      - Served tickets are replaced atomically with a symlink reading `"done"`.
      - Dead waiter tickets (`!pid_is_alive(pid)`) are ignored.
    """
    qd = Path(queue_dir) if queue_dir is not None else resolve_gpu_lock_queue_dir()
    if not qd.is_dir():
        return []
    waiters: list[tuple[int, str]] = []
    try:
        entries = list(qd.iterdir())
    except OSError:
        return []

    for p in entries:
        name = p.name
        if not name.isdigit():
            continue
        try:
            target = os.readlink(p)
        except OSError:
            continue
        if not target or target == "done":
            continue
        parts = target.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_str, owner = parts
        try:
            wpid = int(pid_str)
        except ValueError:
            continue
        if not pid_is_alive(wpid):
            continue
        if any(ig and ig in owner for ig in ignore_substrings):
            continue
        waiters.append((int(name), f"ticket={name} pid={wpid} owner={owner}"))

    waiters.sort(key=lambda x: x[0])
    return [w[1] for w in waiters]


def current_gpu_lock_holder(lock_dir: Path | None = None) -> tuple[str | None, int | None]:
    """Return `(owner_name, holder_pid)` if `$GPU_LOCK_DIR` is held by a live process/PGID, else `(None, None)`.

    Handles BOTH:
      1. `gpu-lock.sh run` / `acquire --pid` holders that write `$L/pid`, AND
      2. `with_gpu_lock.sh` holders (`train:mlxtrainer-<job>:<attempt>:<PGID>`) that omit `--pid` and encode
         their process-group leader PID as the trailing `:<PGID>` token in `$L/owner` (`HIGH-1` fix).
    """
    ld = resolve_gpu_lock_dir(lock_dir)
    if not (ld.exists() or ld.is_symlink()):
        return None, None
    try:
        owner_raw = (ld / "owner").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None, None
    owner = owner_raw.split()[0] if owner_raw else None
    if not owner:
        return None, None

    hpid: int | None = None
    try:
        pid_txt = (ld / "pid").read_text(encoding="utf-8", errors="replace").strip()
        if pid_txt.isdigit():
            hpid = int(pid_txt)
    except OSError:
        hpid = None

    if hpid is not None:
        if not pid_is_alive(hpid):
            return None, None
        return owner, hpid

    # Check `with_gpu_lock.sh` fleet owner grammar: `train:mlxtrainer-<job>:<attempt>:<PGID>`
    if owner.startswith("train:mlxtrainer-"):
        parts = owner.split(":")
        if len(parts) >= 4 and parts[-1].isdigit():
            pgid = int(parts[-1])
            if not pid_is_alive(pgid) and not pgrp_is_alive(pgid):
                return None, None
            return owner, pgid

    return owner, None


def wait_until_external_gpu_scorers_finish(
    *,
    lock_dir: Path | None = None,
    ignore_substrings: tuple[str, ...] = ("m5-ds1214-stage4", *BACKGROUND_LOW_PRIORITY_JOBS),
    poll_seconds: float = 5.0,
    log_fn=print,
) -> None:
    """Wait on CPU (0 B Metal memory) while any external scorer is queued in `$Q` or holding `$GPU_LOCK_DIR`."""
    ld = resolve_gpu_lock_dir(lock_dir)
    qd = resolve_gpu_lock_queue_dir(ld)
    logged_wait = False
    while True:
        waiters = detect_pending_gpu_lock_waiters(qd, ignore_substrings=ignore_substrings)
        holder, hpid = current_gpu_lock_holder(ld)
        ext_holder = (
            holder is not None
            and not any(ig and ig in holder for ig in ignore_substrings)
        )
        if not waiters and not ext_holder:
            if logged_wait:
                log_fn("[gpu-coop] External GPU scorer finished and released lock; resuming Stage-4.")
            return
        if not logged_wait:
            log_fn(
                f"[gpu-coop] Yielding GPU cleanly to external work (holder={holder!r} pid={hpid}, waiters={waiters})..."
            )
            logged_wait = True
        time.sleep(max(1.0, float(poll_seconds)))


def assert_not_mac_studio(*, allow_studio: bool = False) -> None:
    """Fail-closed guard keeping `128 GB Mac Studio M1 Ultra` free when user reserved Mac Studio."""
    if allow_studio:
        return
    host = platform.node().lower()
    brand = ""
    try:
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip().lower()
    except Exception:
        pass
    if "studio" in host or "m1 ultra" in brand:
        raise RuntimeError(
            f"BLOCKED: Mac Studio M1 Ultra ({platform.node()} / {brand}) is reserved hands-off; run on M5 Max!"
        )
