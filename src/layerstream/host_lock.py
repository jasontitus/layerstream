"""Cross-session & cross-project GPU/ANE/RAM host coordination guard for LayerStream.

Integrates with `sushi/scripts/gpu-lock.sh`, `/tmp/agy_memory_schedule.json` reservations,
and OS physical-RAM / swap-pressure preflight (`vm_stat` on macOS, `/proc/meminfo` on Linux)
so multi-agent sessions on shared Apple Silicon / Linux workstations never collide or trigger
unified-memory compressor/swap thrash.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_GPU_LOCK_SH = Path.home() / "experiments/sushi/scripts/gpu-lock.sh"
DEFAULT_SCHEDULE_PATH = Path("/tmp/agy_memory_schedule.json")


def _fallback_uid_schedule_path(schedule_path: Path) -> Path:
    return schedule_path.with_name(f"{schedule_path.stem}_{os.getuid()}{schedule_path.suffix}")


@contextmanager
def _schedule_flock(schedule_path: Path):
    lock_path = schedule_path.with_suffix(schedule_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    except PermissionError:
        fb_lock = _fallback_uid_schedule_path(schedule_path).with_suffix(schedule_path.suffix + ".lock")
        fd = os.open(str(fb_lock), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            os.fchmod(fd, 0o666)
        except OSError:
            pass
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


@dataclass(frozen=True)
class HostMemorySnapshot:
    total_gb: float
    available_gb: float
    compressor_gb: float
    swap_used_gb: float


def _parse_macos_vm_stat(vm_out: str, hw_memsize_bytes: int, swap_out: str = "") -> HostMemorySnapshot:
    page_size = 16384
    m_ps = re.search(r"page size of (\d+) bytes", vm_out)
    if m_ps:
        page_size = int(m_ps.group(1))

    def _pages(key: str) -> int:
        m = re.search(rf"^{re.escape(key)}:\s+(\d+)\.", vm_out, flags=re.MULTILINE)
        return int(m.group(1)) if m else 0

    free_p = _pages("Pages free")
    spec_p = _pages("Pages speculative")
    inact_p = _pages("Pages inactive")
    purge_p = _pages("Pages purgeable")
    comp_p = _pages("Pages occupied by compressor")

    avail_bytes = (free_p + spec_p + inact_p + purge_p) * page_size
    comp_bytes = comp_p * page_size

    swap_used_gb = 0.0
    m_sw = re.search(r"used\s*=\s*([0-9]+(?:[.,][0-9]+)?)([MG])", swap_out)
    if m_sw:
        val = float(m_sw.group(1).replace(",", "."))
        swap_used_gb = (val * (1024.0 ** 2 if m_sw.group(2) == "M" else 1024.0 ** 3)) / 1e9

    return HostMemorySnapshot(
        total_gb=hw_memsize_bytes / 1e9,
        available_gb=avail_bytes / 1e9,
        compressor_gb=comp_bytes / 1e9,
        swap_used_gb=swap_used_gb,
    )


def _parse_linux_meminfo(meminfo_txt: str) -> HostMemorySnapshot:
    vals_kb: dict[str, int] = {}
    for line in meminfo_txt.splitlines():
        m = re.match(r"^([A-Za-z_()]+):\s+(\d+)\s*kB", line.strip())
        if m:
            vals_kb[m.group(1)] = int(m.group(2))
    tot_kb = vals_kb.get("MemTotal", 0)
    avail_kb = vals_kb.get("MemAvailable", vals_kb.get("MemFree", 0) + vals_kb.get("Cached", 0))
    sw_tot = vals_kb.get("SwapTotal", 0)
    sw_free = vals_kb.get("SwapFree", 0)
    return HostMemorySnapshot(
        total_gb=(tot_kb * 1024) / 1e9,
        available_gb=(avail_kb * 1024) / 1e9,
        compressor_gb=0.0,
        swap_used_gb=(max(0, sw_tot - sw_free) * 1024) / 1e9,
    )


def probe_host_memory() -> HostMemorySnapshot:
    """Measure live physical RAM availability and compressor/swap pressure on macOS or Linux."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        return _parse_linux_meminfo(meminfo.read_text(encoding="utf-8"))
    c_env = {**os.environ, "LC_ALL": "C"}
    mem_bytes = int(
        subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5, env=c_env).strip()
    )
    vm_txt = subprocess.check_output(["vm_stat"], text=True, timeout=5, env=c_env)
    sw_txt = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5, env=c_env
    ).stdout
    return _parse_macos_vm_stat(vm_txt, mem_bytes, sw_txt)


def check_memory_preflight(
    required_gb: float,
    *,
    headroom_gb: float = 12.0,
    max_compressor_gb: float = 24.0,
    snapshot: HostMemorySnapshot | None = None,
) -> HostMemorySnapshot:
    """Fail-closed memory check before launching a multi-GB training or inference job."""
    snap = probe_host_memory() if snapshot is None else snapshot
    needed = float(required_gb) + float(headroom_gb)
    if snap.available_gb < needed:
        raise RuntimeError(
            f"Insufficient physical RAM: available={snap.available_gb:.1f} GB < "
            f"required={required_gb:.1f} GB + headroom={headroom_gb:.1f} GB "
            f"(total={snap.total_gb:.1f} GB, compressor={snap.compressor_gb:.1f} GB)"
        )
    if snap.compressor_gb > max_compressor_gb:
        raise RuntimeError(
            f"Host VM compressor pressure too high ({snap.compressor_gb:.1f} GB > {max_compressor_gb:.1f} GB); "
            "reduce pinned QMM layers or close co-resident workloads before launching."
        )
    return snap


def read_memory_schedule(schedule_path: Path = DEFAULT_SCHEDULE_PATH) -> dict[str, Any]:
    for cand in (schedule_path, _fallback_uid_schedule_path(schedule_path)):
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
    return {}


def publish_memory_reservation(
    session_id: str,
    *,
    role: str,
    reserved_ram_gb: float,
    uses_gpu: bool,
    uses_ane: bool = False,
    status: str = "active",
    schedule_path: Path = DEFAULT_SCHEDULE_PATH,
) -> dict[str, Any]:
    """Publish or update a flock-protected cross-session memory reservation in `/tmp/agy_memory_schedule.json`."""
    with _schedule_flock(schedule_path):
        cur = read_memory_schedule(schedule_path)
        sessions = dict(cur.get("sessions") or {})
        reservations = dict(cur.get("reservations") or {})
        ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        gb_val = round(float(reserved_ram_gb), 2)
        entry = {
            "pid": os.getpid(),
            "role": role,
            "reserved_ram_gb": gb_val,
            "gb": gb_val,
            "uses_gpu": bool(uses_gpu),
            "uses_ane": bool(uses_ane),
            "status": status,
            "updated_at": ts,
        }
        sessions[session_id] = entry
        if status == "released" or gb_val <= 0.0:
            reservations.pop(session_id, None)
        else:
            reservations[session_id] = entry
        payload = {
            "updated_at": ts,
            "sessions": sessions,
            "reservations": reservations,
        }
        txt = json.dumps(payload, indent=2) + "\n"
        for target in (schedule_path, _fallback_uid_schedule_path(schedule_path)):
            tmp = target.with_suffix(f".tmp.{os.getpid()}")
            try:
                tmp.write_text(txt, encoding="utf-8")
                try:
                    os.chmod(tmp, 0o666)
                except OSError:
                    pass
                tmp.replace(target)
                return payload
            except PermissionError:
                continue
            finally:
                tmp.unlink(missing_ok=True)
        return payload


def gpu_lock_status(gpu_lock_sh: Path = DEFAULT_GPU_LOCK_SH) -> str:
    if not gpu_lock_sh.is_file():
        return "unavailable"
    r = subprocess.run(
        [str(gpu_lock_sh), "status"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return (r.stdout or r.stderr).strip() or "unknown"


@contextmanager
def acquire_host_gpu_lock(
    tag: str,
    *,
    required_ram_gb: float = 0.0,
    headroom_gb: float = 12.0,
    gpu_lock_sh: Path = DEFAULT_GPU_LOCK_SH,
    schedule_path: Path = DEFAULT_SCHEDULE_PATH,
    wait_timeout_s: float = 0.0,
    poll_s: float = 2.0,
):
    """Acquire `gpu-lock.sh` + verify physical RAM headroom + record `/tmp/agy_memory_schedule.json`."""
    if required_ram_gb > 0.0:
        check_memory_preflight(required_ram_gb, headroom_gb=headroom_gb)

    acquired_script = False
    if gpu_lock_sh.is_file():
        deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
        while True:
            r = subprocess.run(
                [str(gpu_lock_sh), "acquire", tag, "--owner-pid", str(os.getpid())],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if r.returncode == 0:
                acquired_script = True
                break
            if time.monotonic() >= deadline:
                holder = gpu_lock_status(gpu_lock_sh)
                raise RuntimeError(f"GPU lock busy ({holder}); refusing concurrent GPU workload {tag!r}")
            time.sleep(min(poll_s, max(0.05, deadline - time.monotonic())))

    # Enter `try:` immediately after acquiring `gpu-lock.sh` so any schedule exception still releases GPU lock (fixes H7.1)
    try:
        publish_memory_reservation(
            tag,
            role=tag,
            reserved_ram_gb=required_ram_gb,
            uses_gpu=True,
            status="active",
            schedule_path=schedule_path,
        )
        yield
    finally:
        try:
            publish_memory_reservation(
                tag,
                role=tag,
                reserved_ram_gb=0.0,
                uses_gpu=False,
                status="released",
                schedule_path=schedule_path,
            )
        finally:
            if acquired_script:
                subprocess.run(
                    [str(gpu_lock_sh), "release", tag],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )


@contextmanager
def acquire_host_ane_lock(
    tag: str,
    *,
    required_ram_gb: float = 1.5,
    headroom_gb: float = 12.0,
    max_compressor_gb: float = 16.0,
    max_ane_ram_gb: float = 3.5,
    schedule_path: Path = DEFAULT_SCHEDULE_PATH,
):
    """Acquire a zero-Metal ANE sidecar reservation (`uses_gpu=False, uses_ane=True`) safely alongside `gpu-lock.sh`."""
    if required_ram_gb > max_ane_ram_gb:
        raise ValueError(
            f"ANE sidecar {tag!r} requested {required_ram_gb:.2f} GB > {max_ane_ram_gb:.2f} GB safety cap"
        )
    if required_ram_gb > 0.0:
        check_memory_preflight(
            required_ram_gb,
            headroom_gb=headroom_gb,
            max_compressor_gb=max_compressor_gb,
        )
    publish_memory_reservation(
        f"ane:{tag}",
        role=tag,
        reserved_ram_gb=required_ram_gb,
        uses_gpu=False,
        uses_ane=True,
        status="active",
        schedule_path=schedule_path,
    )
    try:
        yield
    finally:
        publish_memory_reservation(
            f"ane:{tag}",
            role=tag,
            reserved_ram_gb=0.0,
            uses_gpu=False,
            uses_ane=False,
            status="released",
            schedule_path=schedule_path,
        )
