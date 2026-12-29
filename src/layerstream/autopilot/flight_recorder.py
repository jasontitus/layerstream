"""Zero-sudo daytime CPU + GPU process flight recorder and SQLite ledger for:
  1. Apple Silicon macOS (`proc_pid_rusage` + `proc_pidpath` + IOKit `IOAccelerator` `accumulatedGPUTime`
     + `IOHIDSystem` `HIDIdleTime`, with zero-compile `ps` + `ioreg` fallback).
  2. Omarchy / Arch Linux (`procfs` `/proc/<pid>/stat` + `/proc/<pid>/exe` + `/proc/<pid>/maps`
     + user-space `NVML` `libnvidia-ml.so.1` / `nvidia-smi` delta integration + `hypridle` / `loginctl` idle state).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_URL_USERINFO_RE = re.compile(r"(://[^/\s:@]+:)[^@\s/]+(@)")
_URL_QUERY_SECRET_RE = re.compile(
    r"([?&](?:api[-_]?key|token|secret|password|passwd|auth|access_token|client_secret|key)=)[^&\s\"']+",
    re.IGNORECASE,
)
_HEADER_SECRET_RE = re.compile(
    r"((?:authorization|x-api-key|api-key)\s*:\s*(?:bearer\s+|basic\s+|token\s+)?)[^\s\"']+",
    re.IGNORECASE,
)
_ENV_SECRET_RE = re.compile(
    r"\b([A-Za-z0-9_]*(?:KEY|TOKEN|SECRET|PASS(?:WORD|WD)?|AUTH|CREDENTIAL|COOKIE)[A-Za-z0-9_]*=)[^\s\"'&]+",
    re.IGNORECASE,
)
_SECRET_ARG_RE = re.compile(
    r"(--?(?:api[-_]?key|token|secret|password|passwd|auth|bearer)[=\s]+)(\S+)",
    re.IGNORECASE,
)
_SHORT_AUTH_RE = re.compile(r"(\s-(?:u|p))(\S+)")
_TOKEN_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{10,}|gh[pousr]_[A-Za-z0-9]{14,}|github_pat_[A-Za-z0-9_]{16,}"
    r"|hf_[A-Za-z0-9]{14,}|glpat-[A-Za-z0-9_-]{12,}|xox[baprs]-[A-Za-z0-9-]{12,}"
    r"|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{12,})\b"
)


def redact_cmdline(argv: list[str] | str) -> str:
    """Redact API keys, URL userinfo, query secrets, headers, env vars, and tokens before storing."""
    raw = " ".join(argv) if isinstance(argv, list) else str(argv or "")
    raw = _URL_USERINFO_RE.sub(r"\1<REDACTED>\2", raw)
    raw = _URL_QUERY_SECRET_RE.sub(r"\1<REDACTED>", raw)
    raw = _HEADER_SECRET_RE.sub(r"\1<REDACTED>", raw)
    raw = _ENV_SECRET_RE.sub(r"\1<REDACTED>", raw)
    raw = _SECRET_ARG_RE.sub(r"\1<REDACTED>", raw)
    raw = _SHORT_AUTH_RE.sub(r"\1<REDACTED>", raw)
    raw = _TOKEN_PREFIX_RE.sub("<REDACTED_TOKEN>", raw)
    return raw[:1024]


def file_sha256_fast(path: str | Path) -> str:
    """Compute SHA-256 of an executable file (returns '' if unreadable)."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


def _clean_path_without_overlay() -> str:
    """Return `$PATH` with any `xray-optimized` / `overlay/bin` shim directories removed."""
    parts = [
        p for p in os.environ.get("PATH", "").split(os.pathsep)
        if p and "xray-optimized" not in p and "/overlay/bin" not in p
    ]
    return os.pathsep.join(parts)


def _has_external_gpu_quiet_or_lock() -> bool:
    """Respect `metal-xray` / `Sushi` QUIET markers and active GPU lock files (`H-8`)."""
    quiet_p = Path.home() / ".sushi/runs/QUIET"
    if quiet_p.exists():
        return True
    for lk in (Path("/tmp/metal-xray-gpu.lock"), Path.home() / ".metal-xray/gpu.lock"):
        if lk.is_file():
            try:
                import fcntl
                with open(lk, "a+") as fh:
                    try:
                        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(fh, fcntl.LOCK_UN)
                    except BlockingIOError:
                        return True
            except OSError:
                pass
    return False


@dataclass
class ProcessSample:
    pid: int
    exe_path: str
    comm: str
    cpu_ns: int
    gpu_ns: int = 0
    rss_bytes: int = 0
    cmdline: str = ""
    start_key: str = ""
    proc_start_epoch_s: float = 0.0
    gpu_ns_is_delta: bool = False
    links_metal: bool = False
    links_coreml: bool = False
    links_cuda: bool = False


@dataclass
class HostStatusSnapshot:
    platform_kind: str  # "darwin_apple_silicon" | "omarchy_linux" | "other"
    arch: str
    on_ac_power: bool
    hid_idle_seconds: float
    load_avg_1m: float
    cpu_count: int
    gpu_busy: bool = False
    thermal_ok: bool = True
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tiny zero-sudo macOS C/IOKit probe (`libproc` + `IOAccelerator` + `IOHIDSystem`)
# ---------------------------------------------------------------------------

_DARWIN_PROBE_C = r"""
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <libproc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/proc_info.h>

static int64_t cfnum_i64(CFTypeRef v) {
    if (!v || CFGetTypeID(v) != CFNumberGetTypeID()) return 0;
    int64_t out = 0;
    CFNumberGetValue((CFNumberRef)v, kCFNumberSInt64Type, &out);
    return out;
}

static void json_escape_print(const char* s) {
    putchar('"');
    for (const unsigned char* p = (const unsigned char*)s; p && *p; ++p) {
        if (*p == '"' || *p == '\\') { putchar('\\'); putchar(*p); }
        else if (*p < 0x20) { printf("\\u%04x", (unsigned int)*p); }
        else { putchar(*p); } /* preserve valid UTF-8 >= 0x80 */
    }
    putchar('"');
}

static double query_hid_idle_sec(void) {
    io_iterator_t iter = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOHIDSystem"), &iter) != KERN_SUCCESS)
        return 0.0;
    io_registry_entry_t entry = IOIteratorNext(iter);
    IOObjectRelease(iter);
    if (!entry) return 0.0;
    CFTypeRef prop = IORegistryEntryCreateCFProperty(entry, CFSTR("HIDIdleTime"), kCFAllocatorDefault, 0);
    IOObjectRelease(entry);
    int64_t ns = cfnum_i64(prop);
    if (prop) CFRelease(prop);
    return ns > 0 ? (double)ns / 1e9 : 0.0;
}

typedef struct { int pid; int64_t gpu_ns; } pid_gpu_t;

static size_t collect_iokit_gpu_ns(pid_gpu_t** out_ptr, int64_t* total_gpu_ns_out) {
    size_t n = 0, cap = 256;
    int64_t tot = 0;
    pid_gpu_t* out = (pid_gpu_t*)calloc(cap, sizeof(pid_gpu_t));
    if (!out) { *out_ptr = NULL; *total_gpu_ns_out = 0; return 0; }
    io_iterator_t accel_it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &accel_it) != KERN_SUCCESS) {
        *out_ptr = out; *total_gpu_ns_out = 0; return 0;
    }
    io_registry_entry_t accel = 0;
    while ((accel = IOIteratorNext(accel_it)) != 0) {
        io_iterator_t child_it = 0;
        if (IORegistryEntryGetChildIterator(accel, kIOServicePlane, &child_it) == KERN_SUCCESS) {
            io_registry_entry_t child = 0;
            while ((child = IOIteratorNext(child_it)) != 0) {
                CFTypeRef creator = IORegistryEntryCreateCFProperty(child, CFSTR("IOUserClientCreator"), kCFAllocatorDefault, 0);
                CFTypeRef usage = IORegistryEntryCreateCFProperty(child, CFSTR("AppUsage"), kCFAllocatorDefault, 0);
                int pid = 0;
                if (creator && CFGetTypeID(creator) == CFStringGetTypeID()) {
                    char buf[128] = {0};
                    if (CFStringGetCString((CFStringRef)creator, buf, sizeof(buf), kCFStringEncodingUTF8)) {
                        const char* p = strstr(buf, "pid ");
                        if (p) pid = atoi(p + 4);
                    }
                }
                int64_t gns = 0;
                if (pid > 0 && usage && CFGetTypeID(usage) == CFArrayGetTypeID()) {
                    CFIndex cnt = CFArrayGetCount((CFArrayRef)usage);
                    for (CFIndex i = 0; i < cnt; ++i) {
                        CFTypeRef item = CFArrayGetValueAtIndex((CFArrayRef)usage, i);
                        if (item && CFGetTypeID(item) == CFDictionaryGetTypeID()) {
                            CFTypeRef t = CFDictionaryGetValue((CFDictionaryRef)item, CFSTR("accumulatedGPUTime"));
                            gns += cfnum_i64(t);
                        }
                    }
                }
                if (pid > 0 && gns > 0) {
                    tot += gns;
                    size_t idx = 0;
                    for (; idx < n; ++idx) {
                        if (out[idx].pid == pid) { out[idx].gpu_ns += gns; break; }
                    }
                    if (idx == n) {
                        if (n == cap) {
                            cap *= 2;
                            pid_gpu_t* grown = (pid_gpu_t*)realloc(out, cap * sizeof(pid_gpu_t));
                            if (!grown) break;
                            out = grown;
                        }
                        out[n].pid = pid;
                        out[n].gpu_ns = gns;
                        n++;
                    }
                }
                if (creator) CFRelease(creator);
                if (usage) CFRelease(usage);
                IOObjectRelease(child);
            }
            IOObjectRelease(child_it);
        }
        IOObjectRelease(accel);
    }
    IOObjectRelease(accel_it);
    *out_ptr = out;
    *total_gpu_ns_out = tot;
    return n;
}

int main(int argc, char** argv) {
    pid_gpu_t* gpu_map = NULL;
    int64_t total_gpu_ns = 0;
    size_t n_gpu = collect_iokit_gpu_ns(&gpu_map, &total_gpu_ns);
    if (argc > 1 && strcmp(argv[1], "--idle-only") == 0) {
        printf("{\"hid_idle_sec\":%.3f,\"total_gpu_ns\":%lld}\n",
               query_hid_idle_sec(), (long long)total_gpu_ns);
        free(gpu_map);
        return 0;
    }

    int n_est = proc_listallpids(NULL, 0);
    if (n_est <= 0) n_est = 1024;
    int* pids = (int*)calloc((size_t)(n_est + 512), sizeof(int));
    if (!pids) { free(gpu_map); return 1; }
    int bytes = proc_listallpids(pids, (n_est + 512) * (int)sizeof(int));
    int count = bytes > 0 ? (bytes / (int)sizeof(int)) : 0;

    printf("{\"hid_idle_sec\":%.3f,\"total_gpu_ns\":%lld,\"procs\":[",
           query_hid_idle_sec(), (long long)total_gpu_ns);
    int first = 1;
    for (int i = 0; i < count; ++i) {
        int pid = pids[i];
        if (pid <= 0) continue;
        char path[PROC_PIDPATHINFO_MAXSIZE] = {0};
        if (proc_pidpath(pid, path, sizeof(path)) <= 0) continue;
        rusage_info_v4 ri;
        memset(&ri, 0, sizeof(ri));
        if (proc_pid_rusage(pid, RUSAGE_INFO_V4, (rusage_info_t*)&ri) != 0) continue;
        uint64_t cpu_ns = ri.ri_user_time + ri.ri_system_time;
        int64_t gpu_ns = 0;
        for (size_t g = 0; g < n_gpu; ++g) {
            if (gpu_map[g].pid == pid) { gpu_ns = gpu_map[g].gpu_ns; break; }
        }
        if (cpu_ns == 0 && gpu_ns == 0) continue;
        struct proc_bsdinfo bsd;
        uint64_t start_sec = 0;
        if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &bsd, sizeof(bsd)) == (int)sizeof(bsd)) {
            start_sec = bsd.pbi_start_tvsec;
        }
        if (!first) putchar(',');
        first = 0;
        printf("{\"pid\":%d,\"exe\":", pid);
        json_escape_print(path);
        printf(",\"cpu_ns\":%llu,\"gpu_ns\":%lld,\"rss\":%llu,\"start\":%llu}",
               (unsigned long long)cpu_ns, (long long)gpu_ns,
               (unsigned long long)ri.ri_phys_footprint, (unsigned long long)start_sec);
    }
    printf("]}\n");
    free(pids);
    free(gpu_map);
    return 0;
}
"""


def _parse_ps_cputime_to_ns(raw: str) -> int:
    s = raw.strip()
    if not s:
        return 0
    days = 0
    if "-" in s:
        d_part, s = s.split("-", 1)
        days = int(d_part)
    parts = s.split(":")
    try:
        if len(parts) == 3:
            sec = days * 86400 + int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        elif len(parts) == 2:
            sec = days * 86400 + int(parts[0]) * 60 + float(parts[1])
        else:
            sec = float(parts[0])
        return max(0, int(sec * 1e9))
    except ValueError:
        return 0


def parse_ioreg_gpu_ns(ioreg_text: str) -> dict[int, int]:
    out: dict[int, int] = {}
    cur_pid: int | None = None
    pid_re = re.compile(r'"IOUserClientCreator"\s*=\s*"pid\s+(\d+),')
    gpu_re = re.compile(r'"accumulatedGPUTime"\s*=\s*(\d+)')
    for line in ioreg_text.splitlines():
        mp = pid_re.search(line)
        if mp:
            cur_pid = int(mp.group(1))
        if cur_pid is not None:
            for mg in gpu_re.finditer(line):
                out[cur_pid] = out.get(cur_pid, 0) + int(mg.group(1))
    return out


class DarwinFlightRecorder:
    """Apple Silicon macOS zero-sudo CPU + Metal GPU flight recorder."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self._probe_bin: Path | None = None
        self._probe_attempted = False
        self._linkage_cache: dict[str, tuple[bool, bool]] = {}

    def _ensure_probe_binary(self) -> Path | None:
        if self._probe_attempted:
            return self._probe_bin
        self._probe_attempted = True
        clang = shutil.which("clang") or "/usr/bin/clang"
        if not Path(clang).is_file():
            return None
        sha = hashlib.sha256(_DARWIN_PROBE_C.encode("utf-8")).hexdigest()[:16]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        bin_p = self.cache_dir / f"darwin_flight_probe_{sha}"
        if bin_p.is_file() and os.access(bin_p, os.X_OK):
            self._probe_bin = bin_p
            return bin_p
        src_p = self.cache_dir / f"darwin_flight_probe_{sha}.c"
        tmp_b = self.cache_dir / f"darwin_flight_probe_{sha}.tmp.{os.getpid()}"
        try:
            src_p.write_text(_DARWIN_PROBE_C, encoding="utf-8")
            cp = subprocess.run(
                [
                    clang, "-O2", "-Wall", str(src_p),
                    "-framework", "CoreFoundation", "-framework", "IOKit",
                    "-o", str(tmp_b),
                ],
                capture_output=True,
                timeout=20,
            )
            if cp.returncode == 0 and tmp_b.is_file():
                tmp_b.chmod(0o755)
                os.replace(tmp_b, bin_p)
                self._probe_bin = bin_p
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            try:
                tmp_b.unlink(missing_ok=True)
            except OSError:
                pass
        return self._probe_bin

    def _inspect_macho_frameworks(self, exe_path: str) -> tuple[bool, bool]:
        if exe_path in self._linkage_cache:
            return self._linkage_cache[exe_path]
        links_metal, links_coreml = False, False
        otool = shutil.which("otool") or "/usr/bin/otool"
        if Path(otool).is_file() and Path(exe_path).is_file():
            try:
                out = subprocess.run(
                    [otool, "-L", exe_path], capture_output=True, text=True, timeout=4
                ).stdout
                links_metal = "Metal.framework" in out or "MetalPerformance" in out
                links_coreml = "CoreML.framework" in out
            except (OSError, subprocess.SubprocessError):
                pass
        self._linkage_cache[exe_path] = (links_metal, links_coreml)
        return links_metal, links_coreml

    def host_status(self) -> HostStatusSnapshot:
        on_ac = True
        try:
            batt = subprocess.run(
                ["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True, timeout=4
            ).stdout
            if "Battery Power" in batt and "AC Power" not in batt:
                on_ac = False
        except (OSError, subprocess.SubprocessError):
            pass

        idle_s = 0.0
        gpu_busy = _has_external_gpu_quiet_or_lock()
        probe = self._ensure_probe_binary()
        if probe is not None:
            try:
                r1 = json.loads(
                    subprocess.run([str(probe), "--idle-only"], capture_output=True, text=True, timeout=4).stdout
                )
                idle_s = float(r1.get("hid_idle_sec") or 0.0)
                if not gpu_busy:
                    g1 = int(r1.get("total_gpu_ns") or 0)
                    time.sleep(0.15)
                    r2 = json.loads(
                        subprocess.run([str(probe), "--idle-only"], capture_output=True, text=True, timeout=4).stdout
                    )
                    g2 = int(r2.get("total_gpu_ns") or 0)
                    # >= 5% active GPU time over 150 ms window = 7.5 ms = 7_500_000 ns
                    if (g2 - g1) >= 7_500_000:
                        gpu_busy = True
            except Exception:  # noqa: BLE001
                idle_s = 0.0

        if idle_s == 0.0:
            try:
                io_txt = subprocess.run(
                    ["/usr/sbin/ioreg", "-c", "IOHIDSystem", "-d", "4"],
                    capture_output=True, text=True, timeout=4,
                ).stdout
                m = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', io_txt)
                if m:
                    idle_s = int(m.group(1)) / 1e9
            except (OSError, subprocess.SubprocessError):
                pass

        thermal_ok = True
        try:
            th = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.xcpm.cpu_thermal_level"],
                capture_output=True, text=True, timeout=2,
            )
            if th.returncode == 0 and th.stdout.strip().isdigit():
                thermal_ok = int(th.stdout.strip()) < 50
        except (OSError, subprocess.SubprocessError):
            pass

        try:
            load1 = float(os.getloadavg()[0])
        except OSError:
            load1 = 0.0
        ncpu = os.cpu_count() or 8
        return HostStatusSnapshot(
            platform_kind="darwin_apple_silicon",
            arch=platform.machine(),
            on_ac_power=on_ac,
            hid_idle_seconds=round(idle_s, 2),
            load_avg_1m=round(load1, 2),
            cpu_count=ncpu,
            gpu_busy=gpu_busy,
            thermal_ok=thermal_ok,
        )

    def sample_processes(self, *, include_self_fallback: bool = False) -> list[ProcessSample]:
        probe = self._ensure_probe_binary()
        samples: list[ProcessSample] = []
        cmd_map: dict[int, str] = {}
        try:
            ps_cmd = subprocess.run(
                ["/bin/ps", "-axo", "pid=,args="], capture_output=True, text=True, timeout=5
            ).stdout
            for ln in ps_cmd.splitlines():
                parts = ln.strip().split(None, 1)
                if parts and parts[0].isdigit():
                    cmd_map[int(parts[0])] = redact_cmdline(parts[1] if len(parts) > 1 else "")
        except (OSError, subprocess.SubprocessError):
            pass

        if probe is not None:
            try:
                cp = subprocess.run([str(probe)], capture_output=True, text=True, timeout=6)
                if cp.returncode == 0 and cp.stdout.strip().startswith("{"):
                    data = json.loads(cp.stdout)
                    for row in data.get("procs") or []:
                        exe = str(row.get("exe") or "")
                        if not exe:
                            continue
                        pid = int(row["pid"])
                        start_s = float(row.get("start") or 0.0)
                        lm, lc = self._inspect_macho_frameworks(exe)
                        samples.append(
                            ProcessSample(
                                pid=pid,
                                exe_path=exe,
                                comm=Path(exe).name,
                                cpu_ns=int(row.get("cpu_ns") or 0),
                                gpu_ns=int(row.get("gpu_ns") or 0),
                                rss_bytes=int(row.get("rss") or 0),
                                cmdline=cmd_map.get(pid, ""),
                                start_key=f"{pid}:{int(start_s)}:{exe}",
                                proc_start_epoch_s=start_s,
                                links_metal=lm or int(row.get("gpu_ns") or 0) > 0,
                                links_coreml=lc,
                            )
                        )
                    if samples:
                        return samples
            except Exception:  # noqa: BLE001
                pass

        # Tier-2 fallback (`ps` + `ioreg`), stripping overlay bin from PATH so `which` never self-shadows (`H-3`)
        gpu_by_pid: dict[int, int] = {}
        try:
            io_out = subprocess.run(
                ["/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-w", "0"],
                capture_output=True, text=True, timeout=5,
            ).stdout
            gpu_by_pid = parse_ioreg_gpu_ns(io_out)
        except (OSError, subprocess.SubprocessError):
            pass

        clean_path = _clean_path_without_overlay()
        try:
            ps_out = subprocess.run(
                ["/bin/ps", "-axo", "pid=,cputime=,rss=,comm="],
                capture_output=True, text=True, timeout=5,
            ).stdout
            for ln in ps_out.splitlines():
                parts = ln.strip().split(None, 3)
                if len(parts) < 4 or not parts[0].isdigit():
                    continue
                pid = int(parts[0])
                cpu_ns = _parse_ps_cputime_to_ns(parts[1])
                rss_b = int(parts[2]) * 1024 if parts[2].isdigit() else 0
                exe_raw = parts[3].strip()
                gpu_ns = gpu_by_pid.get(pid, 0)
                if cpu_ns == 0 and gpu_ns == 0:
                    continue
                exe_resolved = shutil.which(exe_raw, path=clean_path) or exe_raw
                lm, lc = (
                    self._inspect_macho_frameworks(exe_resolved)
                    if Path(exe_resolved).is_file()
                    else (False, False)
                )
                samples.append(
                    ProcessSample(
                        pid=pid,
                        exe_path=exe_resolved,
                        comm=Path(exe_resolved).name,
                        cpu_ns=cpu_ns,
                        gpu_ns=gpu_ns,
                        rss_bytes=rss_b,
                        cmdline=cmd_map.get(pid, ""),
                        start_key=f"{pid}:{exe_resolved}",
                        links_metal=lm or gpu_ns > 0,
                        links_coreml=lc,
                    )
                )
        except (OSError, subprocess.SubprocessError):
            pass
        if samples:
            return samples

        # Tier-3 fallback (`psutil`)
        try:
            import psutil  # type: ignore

            for proc in psutil.process_iter(["pid", "name", "exe", "cpu_times", "memory_info", "cmdline", "create_time"]):
                try:
                    info = proc.info
                    exe_p = str(info.get("exe") or info.get("name") or "")
                    ct = info.get("cpu_times")
                    if not exe_p or ct is None:
                        continue
                    c_ns = int((float(getattr(ct, "user", 0.0)) + float(getattr(ct, "system", 0.0))) * 1e9)
                    mi = info.get("memory_info")
                    rss_b = int(getattr(mi, "rss", 0)) if mi is not None else 0
                    pid = int(info["pid"])
                    g_ns = gpu_by_pid.get(pid, 0)
                    if c_ns == 0 and g_ns == 0:
                        continue
                    c_ts = float(info.get("create_time") or 0.0)
                    samples.append(
                        ProcessSample(
                            pid=pid,
                            exe_path=exe_p,
                            comm=Path(exe_p).name,
                            cpu_ns=c_ns,
                            gpu_ns=g_ns,
                            rss_bytes=rss_b,
                            cmdline=redact_cmdline(info.get("cmdline") or []),
                            start_key=f"{pid}:{int(c_ts)}:{exe_p}",
                            proc_start_epoch_s=c_ts,
                            links_metal=g_ns > 0,
                        )
                    )
                except (psutil.Error, OSError, ValueError):
                    continue
        except ImportError:
            pass
        if samples or not include_self_fallback:
            return samples

        import resource
        import sys

        ru = resource.getrusage(resource.RUSAGE_SELF)
        self_exe = sys.executable or "python3"
        return [
            ProcessSample(
                pid=os.getpid(),
                exe_path=self_exe,
                comm=Path(self_exe).name,
                cpu_ns=max(1, int((ru.ru_utime + ru.ru_stime) * 1e9)),
                rss_bytes=int(ru.ru_maxrss),
                cmdline=redact_cmdline(sys.argv),
                start_key=f"{os.getpid()}:{self_exe}",
            )
        ]


# ---------------------------------------------------------------------------
# Omarchy (Arch Linux + Hyprland) `/proc` + NVML Delta Flight Recorder
# ---------------------------------------------------------------------------

class OmarchyLinuxFlightRecorder:
    """Omarchy (Arch Linux + Hyprland) zero-sudo `/proc` + NVML GPU delta recorder."""

    def __init__(
        self,
        proc_root: str | Path = "/proc",
        sys_root: str | Path = "/sys",
        gpu_util_provider: Any | None = None,
    ) -> None:
        self.proc_root = Path(proc_root)
        self.sys_root = Path(sys_root)
        self._gpu_util_provider = gpu_util_provider
        self._last_poll_ts: float | None = None
        try:
            self._clk_tck = int(os.sysconf("SC_CLK_TCK"))
        except (AttributeError, ValueError, OSError):
            self._clk_tck = 100
        try:
            self._page_size = int(os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, ValueError, OSError):
            self._page_size = 4096
        self._boot_time_s = self._read_boot_time_s()

    def _read_boot_time_s(self) -> float:
        st_p = self.proc_root / "stat"
        if st_p.is_file():
            try:
                for ln in st_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ln.startswith("btime "):
                        return float(ln.split()[1])
            except (OSError, ValueError, IndexError):
                pass
        return 0.0

    def _query_nvidia_sm_pct_by_pid(self) -> dict[int, float]:
        """Return instantaneous SM utilization % (`0..100`) per PID via NVML `ctypes` or `nvidia-smi` (`H-2`)."""
        if callable(self._gpu_util_provider):
            return dict(self._gpu_util_provider())

        out: dict[int, float] = {}
        # Try fast zero-subprocess `libnvidia-ml.so.1` first
        try:
            nvml = ctypes.CDLL("libnvidia-ml.so.1")
            if nvml.nvmlInit_v2() == 0:
                try:
                    dev_count = ctypes.c_uint(0)
                    if nvml.nvmlDeviceGetCount_v2(ctypes.byref(dev_count)) == 0:
                        class _ProcUtilSample(ctypes.Structure):
                            _fields_ = [
                                ("pid", ctypes.c_uint),
                                ("timeStamp", ctypes.c_ulonglong),
                                ("smUtil", ctypes.c_uint),
                                ("memUtil", ctypes.c_uint),
                                ("encUtil", ctypes.c_uint),
                                ("decUtil", ctypes.c_uint),
                            ]

                        for d_idx in range(dev_count.value):
                            handle = ctypes.c_void_p()
                            if nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(d_idx), ctypes.byref(handle)) != 0:
                                continue
                            cnt = ctypes.c_uint(64)
                            arr = (_ProcUtilSample * 64)()
                            rc = nvml.nvmlDeviceGetProcessUtilization(
                                handle, arr, ctypes.byref(cnt), ctypes.c_ulonglong(0)
                            )
                            if rc == 0:
                                for i in range(min(cnt.value, 64)):
                                    if arr[i].pid > 0 and arr[i].smUtil <= 100 and arr[i].smUtil > 0:
                                        out[int(arr[i].pid)] = out.get(int(arr[i].pid), 0.0) + float(arr[i].smUtil)
                finally:
                    nvml.nvmlShutdown()
                if out:
                    return out
        except OSError:
            pass

        smi = shutil.which("nvidia-smi")
        if not smi:
            return out
        try:
            cp = subprocess.run(
                [smi, "pmon", "-c", "1", "-s", "u"],
                capture_output=True, text=True, timeout=3,
            )
            for ln in cp.stdout.splitlines():
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                cols = s.split()
                if len(cols) >= 4 and cols[1].isdigit() and cols[3].isdigit():
                    sm_pct = float(cols[3])
                    if sm_pct > 0:
                        pid = int(cols[1])
                        out[pid] = out.get(pid, 0.0) + sm_pct
        except (OSError, subprocess.SubprocessError):
            pass
        return out

    def host_status(self) -> HostStatusSnapshot:
        on_ac = True
        ps_dir = self.sys_root / "class/power_supply"
        if ps_dir.is_dir():
            ac_online_vals: list[str] = []
            for entry in ps_dir.iterdir():
                t_p = entry / "type"
                o_p = entry / "online"
                try:
                    if t_p.is_file() and t_p.read_text().strip().lower() == "mains" and o_p.is_file():
                        ac_online_vals.append(o_p.read_text().strip())
                except OSError:
                    pass
            if ac_online_vals and all(v == "0" for v in ac_online_vals):
                on_ac = False

        idle_s = 0.0
        hypr_idle_state = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "xray-hypridle-since"
        if hypr_idle_state.is_file():
            try:
                idle_s = max(0.0, time.time() - float(hypr_idle_state.read_text().strip()))
            except (OSError, ValueError):
                pass
        elif shutil.which("loginctl"):
            try:
                lc = subprocess.run(
                    ["loginctl", "show-session", "auto", "-p", "IdleHint", "-p", "IdleSinceHintMonotonic"],
                    capture_output=True, text=True, timeout=3,
                ).stdout
                if "IdleHint=yes" in lc:
                    m = re.search(r"IdleSinceHintMonotonic=(\d+)", lc)
                    if m and int(m.group(1)) > 0:
                        now_mono_us = int(time.monotonic() * 1e6)
                        idle_s = max(0.0, (now_mono_us - int(m.group(1))) / 1e6)
            except (OSError, subprocess.SubprocessError):
                pass

        load1 = 0.0
        la_p = self.proc_root / "loadavg"
        if la_p.is_file():
            try:
                load1 = float(la_p.read_text().split()[0])
            except (OSError, ValueError, IndexError):
                pass

        # Real thermal & GPU contention checks (`H-8`)
        thermal_ok = True
        th_root = self.sys_root / "class/thermal"
        if th_root.is_dir():
            for tz in th_root.glob("thermal_zone*/temp"):
                try:
                    millideg = int(tz.read_text().strip())
                    if millideg >= 85000:
                        thermal_ok = False
                        break
                except (OSError, ValueError):
                    pass

        sm_by_pid = self._query_nvidia_sm_pct_by_pid()
        gpu_busy = _has_external_gpu_quiet_or_lock() or (sum(sm_by_pid.values()) >= 5.0)

        return HostStatusSnapshot(
            platform_kind="omarchy_linux",
            arch=platform.machine(),
            on_ac_power=on_ac,
            hid_idle_seconds=round(idle_s, 2),
            load_avg_1m=round(load1, 2),
            cpu_count=os.cpu_count() or 8,
            gpu_busy=gpu_busy,
            thermal_ok=thermal_ok,
            details={"wayland_compositor": os.environ.get("HYPRLAND_INSTANCE_SIGNATURE", "") != ""},
        )

    def sample_processes(self, *, now_ts: float | None = None) -> list[ProcessSample]:
        samples: list[ProcessSample] = []
        if not self.proc_root.is_dir():
            return samples
        ts = time.time() if now_ts is None else now_ts
        dt_s = 1.0 if self._last_poll_ts is None else max(0.2, min(60.0, ts - self._last_poll_ts))
        self._last_poll_ts = ts

        sm_pct_by_pid = self._query_nvidia_sm_pct_by_pid()
        ns_per_tick = int(1_000_000_000 // max(1, self._clk_tck))

        for entry in self.proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                stat_raw = (entry / "stat").read_text(encoding="utf-8", errors="replace")
                rparen = stat_raw.rfind(")")
                if rparen < 0:
                    continue
                comm = stat_raw[stat_raw.find("(") + 1 : rparen]
                after = stat_raw[rparen + 2 :].split()
                if len(after) < 22:
                    continue
                utime_ticks = int(after[11])
                stime_ticks = int(after[12])
                start_ticks = int(after[19])
                rss_pages = int(after[21])
                cpu_ns = (utime_ticks + stime_ticks) * ns_per_tick
                sm_pct = sm_pct_by_pid.get(pid, 0.0)
                delta_gpu_ns = int((sm_pct / 100.0) * dt_s * 1_000_000_000) if sm_pct > 0 else 0
                if cpu_ns == 0 and delta_gpu_ns == 0:
                    continue
                try:
                    exe_path = os.readlink(entry / "exe")
                    if exe_path.endswith(" (deleted)"):
                        exe_path = exe_path[: -len(" (deleted)")]
                except OSError:
                    continue
                cmd_bytes = b""
                try:
                    cmd_bytes = (entry / "cmdline").read_bytes()
                except OSError:
                    pass
                argv = [a.decode("utf-8", errors="replace") for a in cmd_bytes.split(b"\x00") if a]
                links_cuda = sm_pct > 0
                maps_p = entry / "maps"
                if not links_cuda and maps_p.is_file():
                    try:
                        mtxt = maps_p.read_text(encoding="utf-8", errors="ignore")[:65536]
                        links_cuda = ("libcuda.so" in mtxt) or ("libcudart.so" in mtxt)
                    except OSError:
                        pass
                proc_epoch = (
                    (self._boot_time_s + start_ticks / max(1, self._clk_tck))
                    if self._boot_time_s > 0
                    else 0.0
                )
                samples.append(
                    ProcessSample(
                        pid=pid,
                        exe_path=exe_path,
                        comm=comm or Path(exe_path).name,
                        cpu_ns=cpu_ns,
                        gpu_ns=delta_gpu_ns,
                        rss_bytes=max(0, rss_pages * self._page_size),
                        cmdline=redact_cmdline(argv),
                        start_key=f"{pid}:{start_ticks}:{exe_path}",
                        proc_start_epoch_s=proc_epoch,
                        gpu_ns_is_delta=True,
                        links_cuda=links_cuda,
                    )
                )
            except (OSError, ValueError):
                continue
        return samples


def create_host_recorder(state_dir: Path) -> DarwinFlightRecorder | OmarchyLinuxFlightRecorder:
    if platform.system() == "Darwin":
        return DarwinFlightRecorder(cache_dir=Path(state_dir) / "cache")
    return OmarchyLinuxFlightRecorder()


# ---------------------------------------------------------------------------
# Persistent SQLite Ledger (`~/.xray-autopilot/ledger.sqlite3`)
# ---------------------------------------------------------------------------

class AutopilotLedger:
    """Monotonic delta accumulator for per-executable CPU/GPU time, resolved targets, and one-click installs."""

    def __init__(self, db_path: str | Path, *, watcher_boot_ts: float | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.watcher_boot_ts = time.time() if watcher_boot_ts is None else watcher_boot_ts
        self._last_pid_totals: dict[str, tuple[int, int]] = {}
        self._sha_cache: dict[tuple[str, int], str] = {}
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS binary_usage (
                    exe_path TEXT PRIMARY KEY,
                    comm TEXT NOT NULL,
                    binary_sha256 TEXT NOT NULL DEFAULT '',
                    total_cpu_ns INTEGER NOT NULL DEFAULT 0,
                    total_gpu_ns INTEGER NOT NULL DEFAULT 0,
                    peak_rss_bytes INTEGER NOT NULL DEFAULT 0,
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    links_metal INTEGER NOT NULL DEFAULT 0,
                    links_coreml INTEGER NOT NULL DEFAULT 0,
                    links_cuda INTEGER NOT NULL DEFAULT 0,
                    sample_cmdline TEXT NOT NULL DEFAULT '',
                    first_seen_ts REAL NOT NULL,
                    last_seen_ts REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS optimization_builds (
                    build_id TEXT PRIMARY KEY,
                    exe_path TEXT NOT NULL,
                    bin_name TEXT NOT NULL,
                    source_kind TEXT NOT NULL,
                    package_or_repo TEXT NOT NULL,
                    xray_tool TEXT NOT NULL,
                    optimization_scope TEXT NOT NULL,
                    upstream_pr_safe INTEGER NOT NULL,
                    speedup_x REAL NOT NULL,
                    speedup_ci_low REAL NOT NULL,
                    speedup_ci_high REAL NOT NULL,
                    baseline_ms REAL NOT NULL,
                    candidate_ms REAL NOT NULL,
                    parity_verdict TEXT NOT NULL,
                    test_suite_passed INTEGER NOT NULL,
                    stock_sha256 TEXT NOT NULL,
                    candidate_bin_path TEXT NOT NULL,
                    candidate_sha256 TEXT NOT NULL,
                    patch_path TEXT NOT NULL,
                    pr_summary_path TEXT NOT NULL,
                    summary_headline TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    installed INTEGER NOT NULL DEFAULT 0,
                    installed_symlink TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS autopilot_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def get_meta(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM autopilot_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO autopilot_meta (key, value) VALUES (?, ?)",
                (key, value),
            )

    def _cached_sha(self, exe_path: str) -> str:
        try:
            st = os.stat(exe_path)
            key = (exe_path, int(st.st_mtime_ns))
        except OSError:
            return ""
        if key not in self._sha_cache:
            self._sha_cache[key] = file_sha256_fast(exe_path)
        return self._sha_cache[key]

    def _store_build_to_stock_map(self) -> dict[str, str]:
        """Map `<build_id>` -> canonical `stock_exe_path` so running an installed turbo shim
        still accrues daytime usage to the underlying tool (`H-3`)."""
        with self._connect() as conn:
            rows = conn.execute("SELECT build_id, exe_path FROM optimization_builds").fetchall()
        return {str(r["build_id"]): str(r["exe_path"]) for r in rows}

    def ingest_samples(
        self,
        samples: list[ProcessSample],
        *,
        treat_first_sighting_as_delta: bool = False,
        now_ts: float | None = None,
    ) -> int:
        """Ingest a process snapshot and accumulate positive `(cpu_ns, gpu_ns)` deltas per executable."""
        ts = time.time() if now_ts is None else now_ts
        agg: dict[str, dict[str, Any]] = {}
        active_keys: set[str] = set()
        store_map: dict[str, str] | None = None

        for s in samples:
            canon_exe = s.exe_path
            if "/store/" in canon_exe and ("xray-optimized" in canon_exe or "/overlay/store/" in canon_exe):
                if store_map is None:
                    store_map = self._store_build_to_stock_map()
                build_id_cand = Path(canon_exe).parent.name
                canon_exe = store_map.get(build_id_cand, canon_exe)

            key = s.start_key or f"{s.pid}:{canon_exe}"
            active_keys.add(key)
            prev = self._last_pid_totals.get(key)

            # `H-4`: Processes spawned AFTER `watcher_boot_ts` record their full accumulated CPU/GPU on first poll!
            spawned_since_watch = (
                s.proc_start_epoch_s > 0.0 and s.proc_start_epoch_s >= (self.watcher_boot_ts - 1.0)
            )

            if prev is None:
                self._last_pid_totals[key] = (s.cpu_ns, 0 if s.gpu_ns_is_delta else s.gpu_ns)
                if not (treat_first_sighting_as_delta or spawned_since_watch):
                    if not s.gpu_ns_is_delta or s.gpu_ns == 0:
                        continue
                    d_cpu = 0
                    d_gpu = max(0, s.gpu_ns)
                else:
                    d_cpu = max(0, s.cpu_ns)
                    d_gpu = max(0, s.gpu_ns)
            else:
                d_cpu = max(0, s.cpu_ns - prev[0])
                d_gpu = max(0, s.gpu_ns) if s.gpu_ns_is_delta else max(0, s.gpu_ns - prev[1])
                self._last_pid_totals[key] = (s.cpu_ns, 0 if s.gpu_ns_is_delta else s.gpu_ns)

            if d_cpu == 0 and d_gpu == 0 and prev is not None:
                continue

            slot = agg.get(canon_exe)
            if slot is None:
                agg[canon_exe] = {
                    "comm": Path(canon_exe).name or s.comm,
                    "d_cpu": d_cpu,
                    "d_gpu": d_gpu,
                    "rss": s.rss_bytes,
                    "links_metal": int(s.links_metal),
                    "links_coreml": int(s.links_coreml),
                    "links_cuda": int(s.links_cuda),
                    "cmdline": s.cmdline,
                }
            else:
                slot["d_cpu"] += d_cpu
                slot["d_gpu"] += d_gpu
                slot["rss"] = max(slot["rss"], s.rss_bytes)
                slot["links_metal"] |= int(s.links_metal)
                slot["links_coreml"] |= int(s.links_coreml)
                slot["links_cuda"] |= int(s.links_cuda)
                if not slot["cmdline"] and s.cmdline:
                    slot["cmdline"] = s.cmdline

        if len(self._last_pid_totals) > 8192:
            self._last_pid_totals = {k: v for k, v in self._last_pid_totals.items() if k in active_keys}

        if not agg:
            return 0

        with self._connect() as conn:
            for exe_path, info in agg.items():
                sha = self._cached_sha(exe_path)
                conn.execute(
                    """
                    INSERT INTO binary_usage (
                        exe_path, comm, binary_sha256, total_cpu_ns, total_gpu_ns,
                        peak_rss_bytes, sample_count, links_metal, links_coreml, links_cuda,
                        sample_cmdline, first_seen_ts, last_seen_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(exe_path) DO UPDATE SET
                        comm = excluded.comm,
                        binary_sha256 = CASE WHEN excluded.binary_sha256 != '' THEN excluded.binary_sha256 ELSE binary_usage.binary_sha256 END,
                        total_cpu_ns = binary_usage.total_cpu_ns + excluded.total_cpu_ns,
                        total_gpu_ns = binary_usage.total_gpu_ns + excluded.total_gpu_ns,
                        peak_rss_bytes = MAX(binary_usage.peak_rss_bytes, excluded.peak_rss_bytes),
                        sample_count = binary_usage.sample_count + 1,
                        links_metal = MAX(binary_usage.links_metal, excluded.links_metal),
                        links_coreml = MAX(binary_usage.links_coreml, excluded.links_coreml),
                        links_cuda = MAX(binary_usage.links_cuda, excluded.links_cuda),
                        sample_cmdline = CASE WHEN excluded.sample_cmdline != '' THEN excluded.sample_cmdline ELSE binary_usage.sample_cmdline END,
                        last_seen_ts = excluded.last_seen_ts
                    """,
                    (
                        exe_path,
                        info["comm"],
                        sha,
                        info["d_cpu"],
                        info["d_gpu"],
                        info["rss"],
                        info["links_metal"],
                        info["links_coreml"],
                        info["links_cuda"],
                        info["cmdline"],
                        ts,
                        ts,
                    ),
                )
        return len(agg)

    def top_consumers(self, *, limit: int = 25, min_total_seconds: float = 0.0) -> list[dict[str, Any]]:
        min_ns = int(min_total_seconds * 1e9)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT *, (total_cpu_ns + total_gpu_ns) AS combined_ns
                FROM binary_usage
                WHERE (total_cpu_ns + total_gpu_ns) >= ?
                ORDER BY combined_ns DESC
                LIMIT ?
                """,
                (min_ns, limit),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["cpu_seconds"] = round(d["total_cpu_ns"] / 1e9, 3)
            d["gpu_seconds"] = round(d["total_gpu_ns"] / 1e9, 3)
            d["combined_seconds"] = round(d["combined_ns"] / 1e9, 3)
            out.append(d)
        return out

    def record_build(self, build: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO optimization_builds (
                    build_id, exe_path, bin_name, source_kind, package_or_repo,
                    xray_tool, optimization_scope, upstream_pr_safe,
                    speedup_x, speedup_ci_low, speedup_ci_high,
                    baseline_ms, candidate_ms, parity_verdict, test_suite_passed,
                    stock_sha256, candidate_bin_path, candidate_sha256,
                    patch_path, pr_summary_path, summary_headline,
                    created_ts, installed, installed_symlink
                ) VALUES (
                    :build_id, :exe_path, :bin_name, :source_kind, :package_or_repo,
                    :xray_tool, :optimization_scope, :upstream_pr_safe,
                    :speedup_x, :speedup_ci_low, :speedup_ci_high,
                    :baseline_ms, :candidate_ms, :parity_verdict, :test_suite_passed,
                    :stock_sha256, :candidate_bin_path, :candidate_sha256,
                    :patch_path, :pr_summary_path, :summary_headline,
                    :created_ts, :installed, :installed_symlink
                )
                """,
                build,
            )

    def list_builds(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM optimization_builds ORDER BY created_ts DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_build(self, build_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM optimization_builds WHERE build_id = ?", (build_id,)
            ).fetchone()
        return dict(row) if row else None

    def set_build_installed(self, build_id: str, *, installed: bool, symlink_path: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE optimization_builds SET installed = ?, installed_symlink = ? WHERE build_id = ?",
                (1 if installed else 0, symlink_path, build_id),
            )
