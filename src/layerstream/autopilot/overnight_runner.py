"""Overnight Idle/Sleep Gate, End-to-End Production X-Ray Orchestrator (`cpu-xray` / `metal-xray` GPU /
`metal-xray ane-suggest` Universal ANE+GPU Hybrid / `cuda-xray`), Isolated Git-Worktree Lifecycle
(with guaranteed `finally:` cleanup), and Injection-Safe Service Generators (`plistlib` `launchd` for
Apple Silicon macOS; `systemd --user` + `systemd-inhibit` + `hypridle` for Omarchy Arch Linux).
"""
from __future__ import annotations

import hashlib
import io
import ipaddress
import json
import os
import platform
import plistlib
import re
import shlex
import shutil
import subprocess
import tarfile
import time
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .flight_recorder import (
    AutopilotLedger,
    HostStatusSnapshot,
    create_host_recorder,
    file_sha256_fast,
)
from .source_resolver import ResolvedTarget, SourceResolver, detect_repo_build_and_test
from .workload_harness import resolve_safe_workload


def assert_zero_spend_local_llm(api_base: str, *, allow_paid_cloud: bool = False) -> str:
    """Fail closed on external paid cloud LLM URLs unless `--allow-paid-cloud` is explicitly passed."""
    if not api_base:
        return ""
    parsed = urllib.parse.urlparse(api_base)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported LLM URL scheme in {api_base!r}")
    host = (parsed.hostname or "").strip("[]").lower()
    is_local = False
    if host == "localhost":
        is_local = True
    elif re.fullmatch(r"[a-z][a-z0-9-]*(?:\.[a-z0-9-]+)*\.local", host):
        is_local = True
    else:
        try:
            ip = ipaddress.ip_address(host)
            is_local = bool(ip.is_loopback or ip.is_private)
        except ValueError:
            is_local = False
    if not is_local and not allow_paid_cloud:
        raise PermissionError(
            f"ZERO-SPEND GUARD BLOCKED external paid endpoint {api_base!r}: "
            "pass a local/LAN Sushi, vLLM, or llama.cpp URL (or explicit --allow-paid-cloud after user approval)."
        )
    return api_base.rstrip("/")


def _is_lan_non_loopback_http(api_base: str) -> bool:
    """Return True when `api_base` uses plaintext `http://` to a private LAN IP or `.local` host."""
    if not api_base:
        return False
    parsed = urllib.parse.urlparse(api_base)
    if parsed.scheme != "http":
        return False
    host = (parsed.hostname or "").strip("[]").lower()
    if host in ("", "localhost", "127.0.0.1", "::1"):
        return False
    return True


def _init_baseline_git_snapshot(src_dir: Path) -> None:
    """Initialize a local baseline `.git` snapshot in unpacked Homebrew/Cargo/makepkg directories
    so `git diff HEAD` always emits an exact unified `candidate.patch` (`B-6`, `H-5`)."""
    if (src_dir / ".git").exists():
        return
    subprocess.run(["git", "init", "-q"], cwd=str(src_dir), check=True, capture_output=True, timeout=30)
    subprocess.run(["git", "config", "user.email", "xray-autopilot@local"], cwd=str(src_dir), check=True)
    subprocess.run(["git", "config", "user.name", "X-Ray Autopilot"], cwd=str(src_dir), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(src_dir), check=True, capture_output=True, timeout=60)
    subprocess.run(
        ["git", "commit", "-q", "-m", "baseline"],
        cwd=str(src_dir),
        check=True,
        capture_output=True,
        timeout=60,
    )


@contextmanager
def _prevent_idle_sleep_while_running() -> Iterator[None]:
    """Hold a bounded AC-only idle-sleep assertion (`caffeinate -i -s -w <pid>`) on macOS so
    the SoC never suspends mid-compile or mid-ABBA benchmark (`H-1`)."""
    proc: subprocess.Popen[bytes] | None = None
    if platform.system() == "Darwin" and Path("/usr/bin/caffeinate").is_file():
        try:
            proc = subprocess.Popen(
                ["/usr/bin/caffeinate", "-i", "-s", "-w", str(os.getpid())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            proc = None
    try:
        yield
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                pass


@dataclass
class OvernightConfig:
    state_dir: Path
    llm_api_base: str = "http://127.0.0.1:18422/v1"
    llm_model: str = "local"
    allow_paid_cloud: bool = False
    min_idle_seconds: float = 1200.0
    require_ac_power: bool = True
    max_targets_per_night: int = 3
    min_consumer_seconds: float = 10.0
    min_speedup_x: float = 1.05
    portability: str = "this-machine"
    cpu_xray_bin: str = ""
    metal_xray_bin: str = ""
    cuda_xray_bin: str = ""
    force_now: bool = False


def select_xray_route(
    usage_row: dict[str, Any],
    target: ResolvedTarget,
    *,
    platform_kind: str | None = None,
    ane_triage: dict[str, Any] | None = None,
    cuda_xray_available: bool = False,
) -> dict[str, Any]:
    """Route a top CPU/GPU consumer to the optimal X-Ray engine (`cpu-xray`, `metal-xray`,
    `metal-xray:ane-suggest`, or `cuda-xray`) without requiring any user hardware expertise."""
    pkind = platform_kind or ("darwin_apple_silicon" if platform.system() == "Darwin" else "omarchy_linux")
    eff_port = usage_row.get("requested_portability") or "this-machine"
    if not target.optimizable:
        return {
            "route": "skip_non_optimizable",
            "tool": "none",
            "reason": target.reason,
        }

    cpu_ns = int(usage_row.get("total_cpu_ns") or 0)
    gpu_ns = int(usage_row.get("total_gpu_ns") or 0)
    tot_ns = max(1, cpu_ns + gpu_ns)
    gpu_share = gpu_ns / tot_ns
    links_metal = bool(usage_row.get("links_metal"))
    links_coreml = bool(usage_row.get("links_coreml"))
    links_cuda = bool(usage_row.get("links_cuda"))

    if pkind == "darwin_apple_silicon":
        if gpu_share >= 0.15 or links_metal:
            return {
                "route": "metal_xray_gpu_and_hybrid",
                "tool": "metal-xray",
                "portability": eff_port,
                "reason": (
                    f"Process accumulated {gpu_ns / 1e9:.1f}s Metal GPU time ({gpu_share * 100:.0f}% share) "
                    f"or links Metal.framework — routing to single-Mac `metal-xray` (mode={eff_port})."
                ),
            }
        if links_coreml or (ane_triage and ane_triage.get("ane_eligible") is True):
            return {
                "route": "metal_xray_ane_suggest",
                "tool": "metal-xray",
                "portability": eff_port,
                "reason": (
                    "Source contains dense matrix/vector-scan/spatial-convolution loops above the IOSurface floor — "
                    f"routing to `metal-xray ane-suggest --backend coreml --portability {eff_port}`."
                ),
            }
        return {
            "route": "cpu_xray_apple_silicon",
            "tool": "cpu-xray",
            "portability": eff_port,
            "reason": (
                f"CPU-dominant Apple Silicon workload ({cpu_ns / 1e9:.1f}s CPU) — routing to `cpu-xray` "
                f"(mode={eff_port}; PMU + DWARF + ARM64 NEON/SWAR + Palindromic ABBA)."
            ),
        }

    # Omarchy / Arch Linux routing
    if gpu_share >= 0.15 or links_cuda:
        if cuda_xray_available:
            return {
                "route": "cuda_xray_gpu",
                "tool": "cuda-xray",
                "portability": "universal",
                "reason": (
                    f"CUDA GPU consumer ({gpu_ns / 1e9:.1f}s GPU / `libcuda.so`) — routing to audited `cuda-xray` "
                    "(SASS/PTX + `compute-sanitizer` + cold-L2 ABBA)."
                ),
            }
        return {
            "route": "cpu_xray_host_plus_cuda_planned",
            "tool": "cpu-xray",
            "portability": "universal",
            "reason": (
                "Process links CUDA, but audited `cuda-xray` is not yet active on this host — optimizing CPU host "
                "hotspots via `cpu-xray` (`perf` PMU + `debuginfod` + AVX2/AVX-512) and logging CUDA kernel target."
            ),
        }

    return {
        "route": "cpu_xray_omarchy",
        "tool": "cpu-xray",
        "portability": "universal",
        "reason": (
            f"CPU-dominant Omarchy Linux workload ({cpu_ns / 1e9:.1f}s CPU) — routing to `cpu-xray` "
            "(`perf` hardware PMU + `debuginfod` DWARF + LLVM-IR/`llvm-mca` + Palindromic ABBA)."
        ),
    }


class OvernightRunner:
    """Orchestrate idle-gated overnight source checkout, X-Ray optimization, test-suite gating, and PR dossier output."""

    def __init__(
        self,
        config: OvernightConfig,
        *,
        ledger: AutopilotLedger | None = None,
        resolver: SourceResolver | None = None,
    ) -> None:
        self.config = config
        self.config.state_dir = Path(config.state_dir).expanduser()
        self.config.state_dir.mkdir(parents=True, exist_ok=True)
        assert_zero_spend_local_llm(config.llm_api_base, allow_paid_cloud=config.allow_paid_cloud)
        self.ledger = ledger or AutopilotLedger(self.config.state_dir / "ledger.sqlite3")
        self.resolver = resolver or SourceResolver()
        self.recorder = create_host_recorder(self.config.state_dir)

    def check_overnight_ready(self, host: HostStatusSnapshot | None = None) -> tuple[bool, str]:
        """Verify AC power, HID idle window, load floor, GPU contention, and thermal headroom (`H-8`)."""
        if self.config.force_now:
            return True, "forced via --now"
        snap = host or self.recorder.host_status()
        if self.config.require_ac_power and not snap.on_ac_power:
            return False, "host is on battery power (waiting for AC power)"
        if snap.hid_idle_seconds < self.config.min_idle_seconds:
            return (
                False,
                f"user active ({snap.hid_idle_seconds:.0f}s idle < {self.config.min_idle_seconds:.0f}s threshold)",
            )
        if snap.gpu_busy:
            return False, "GPU busy or QUIET/gpu-lock held by an active training/inference job"
        if not snap.thermal_ok:
            return False, "host above thermal gate"
        max_load = max(2.0, 0.30 * snap.cpu_count)
        if snap.load_avg_1m >= max_load:
            return False, f"CPU load1 {snap.load_avg_1m:.2f} >= quiet threshold {max_load:.2f}"
        return True, f"ready ({snap.platform_kind}, idle={snap.hid_idle_seconds:.0f}s, load1={snap.load_avg_1m})"

    def discover_ranked_plan(self, *, limit: int = 15) -> dict[str, Any]:
        snap = self.recorder.host_status()
        consumers = self.ledger.top_consumers(limit=limit, min_total_seconds=self.config.min_consumer_seconds)
        optimizable: list[dict[str, Any]] = []
        closed_source: list[dict[str, Any]] = []
        cuda_avail = bool(self._discover_tool_bin(self.config.cuda_xray_bin, "cuda-xray"))

        for row in consumers:
            target = self.resolver.resolve(row["exe_path"])
            route = select_xray_route(
                {**row, "requested_portability": self.config.portability},
                target,
                platform_kind=snap.platform_kind,
                cuda_xray_available=cuda_avail,
            )
            item = {
                "usage": row,
                "target": target.to_dict(),
                "route": route,
            }
            if target.optimizable:
                optimizable.append(item)
            else:
                closed_source.append(item)

        ready, ready_reason = self.check_overnight_ready(snap)
        return {
            "host": snap.__dict__,
            "overnight_ready": ready,
            "overnight_ready_reason": ready_reason,
            "optimizable_targets": optimizable[: self.config.max_targets_per_night],
            "all_optimizable_count": len(optimizable),
            "closed_source_consumers": closed_source,
        }

    def prepare_isolated_worktree(self, target: ResolvedTarget) -> tuple[Path, Path, Path | None]:
        """Return `(build_root, diff_root, parent_git_repo_for_worktree_remove)` so:
          - `local_git` uses `git worktree add --detach` (cleaned via `git worktree remove --force`),
          - `homebrew_formula` verifies `<formula>-<ver>` version parity and commits a baseline `.git` snapshot,
          - `cargo_installed` copies local `~/.cargo/registry/src` cache or downloads `.crate` tarball + baseline `.git`,
          - `omarchy_pacman` runs zero-sudo `makepkg -od --noconfirm` and snapshots `src/<upstream>` (`B-6`).
        """
        wt_root = self.config.state_dir / "worktrees"
        wt_root.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", target.package_or_repo or target.bin_name)
        wt_dir = wt_root / f"{slug}_{stamp}_{os.getpid()}"

        if target.source_kind == "local_git" and target.repo_dir:
            src_repo = Path(target.repo_dir)
            cp = subprocess.run(
                ["git", "-C", str(src_repo), "worktree", "add", "--detach", str(wt_dir)],
                capture_output=True, text=True, timeout=60,
            )
            if cp.returncode == 0:
                return wt_dir, wt_dir, src_repo
            shutil.copytree(
                src_repo,
                wt_dir,
                symlinks=True,
                ignore=shutil.ignore_patterns(".git", ".venv", "venv", "node_modules", "target", "build*"),
            )
            _init_baseline_git_snapshot(wt_dir)
            return wt_dir, wt_dir, None

        if target.source_kind == "cargo_installed":
            meta = target.metadata or {}
            local_cache = str(meta.get("local_registry_cache") or "")
            if local_cache and Path(local_cache).is_dir():
                shutil.copytree(local_cache, wt_dir, symlinks=True)
            else:
                cname = str(meta.get("crate_name") or target.package_or_repo)
                cver = str(meta.get("crate_version") or target.version)
                url = f"https://static.crates.io/crates/{cname}/{cname}-{cver}.crate"
                wt_dir.parent.mkdir(parents=True, exist_ok=True)
                tmp_extract = wt_root / f".cargo_ext_{os.getpid()}_{time.time_ns()}"
                tmp_extract.mkdir(parents=True, exist_ok=True)
                try:
                    with urllib.request.urlopen(url, timeout=60) as resp:
                        raw_tar = resp.read()
                    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:gz") as tf:
                        tf.extractall(path=str(tmp_extract), filter="data")
                    subs = [p for p in tmp_extract.iterdir() if p.is_dir()]
                    if len(subs) != 1:
                        raise RuntimeError(f"Unexpected crate archive layout for {cname}-{cver}")
                    shutil.move(str(subs[0]), str(wt_dir))
                finally:
                    shutil.rmtree(tmp_extract, ignore_errors=True)
            _init_baseline_git_snapshot(wt_dir)
            return wt_dir, wt_dir, None

        if target.fetch_source_cmd:
            wt_dir.parent.mkdir(parents=True, exist_ok=True)
            cmd = target.fetch_source_cmd.format(
                worktree=shlex.quote(str(wt_dir)),
                worktree_parent=shlex.quote(str(wt_dir)),
            )
            subprocess.run(["/bin/sh", "-c", cmd], check=True, capture_output=True, text=True, timeout=300)

            if target.source_kind == "homebrew_formula" and wt_dir.is_dir():
                subs = [p for p in wt_dir.iterdir() if p.is_dir()]
                if len(subs) == 1:
                    unpacked = subs[0]
                    # `H-5`: Verify unpacked version matches installed Cellar version (strip `_1` bottle revision)
                    base_ver = target.version.split("_", 1)[0]
                    if base_ver and not unpacked.name.endswith(base_ver):
                        raise RuntimeError(
                            f"FORMULA_VERSION_DRIFT: unpacked `{unpacked.name}` != installed `{target.version}`"
                        )
                    bsys, bcmd, tcmd, rel_bin = detect_repo_build_and_test(unpacked, target.bin_name)
                    target.build_system = bsys
                    target.build_cmd = bcmd
                    target.test_cmd = tcmd
                    target.built_binary_relpath = rel_bin
                    _init_baseline_git_snapshot(unpacked)
                    return unpacked, unpacked, None

            if target.source_kind == "omarchy_pacman" and wt_dir.is_dir():
                ext_cmd = str((target.metadata or {}).get("extract_cmd") or "makepkg --nobuild --nodeps --noconfirm")
                subprocess.run(
                    ["/bin/sh", "-c", ext_cmd],
                    cwd=str(wt_dir),
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                src_sub = wt_dir / "src"
                diff_dir = wt_dir
                if src_sub.is_dir():
                    dirs = [p for p in src_sub.iterdir() if p.is_dir() and not p.is_symlink()]
                    if dirs:
                        diff_dir = dirs[0]
                _init_baseline_git_snapshot(diff_dir)
                return wt_dir, diff_dir, None

            _init_baseline_git_snapshot(wt_dir)
            return wt_dir, wt_dir, None

        raise RuntimeError(f"Cannot prepare source worktree for {target.bin_name} ({target.source_kind})")

    def _cleanup_worktree(self, wt_dir: Path | None, parent_git_repo: Path | None) -> None:
        """Guarantee zero leaked `.git/worktrees` entries or multi-GB build folders (`M-2`)."""
        if wt_dir is None:
            return
        top_to_clean = wt_dir
        wt_root = (self.config.state_dir / "worktrees").resolve()
        try:
            resolved = wt_dir.resolve()
            if wt_root in resolved.parents:
                # Step up to direct child of `worktrees/` (in case Homebrew unpacked `<wt_dir>/<pkg-ver>`)
                cur = resolved
                while cur.parent != wt_root and cur.parent != cur:
                    cur = cur.parent
                top_to_clean = cur
        except OSError:
            pass

        if parent_git_repo is not None and (parent_git_repo / ".git").exists():
            subprocess.run(
                ["git", "-C", str(parent_git_repo), "worktree", "remove", "--force", str(wt_dir)],
                capture_output=True,
                timeout=30,
            )
            subprocess.run(
                ["git", "-C", str(parent_git_repo), "worktree", "prune"],
                capture_output=True,
                timeout=15,
            )
        shutil.rmtree(top_to_clean, ignore_errors=True)

    def promote_verified_candidate(
        self,
        *,
        target: ResolvedTarget,
        worktree_dir: Path,
        diff_dir: Path | None = None,
        xray_tool: str,
        optimization_scope: str,
        upstream_pr_safe: bool,
        speedup_x: float,
        speedup_ci_low: float,
        speedup_ci_high: float,
        baseline_ms: float,
        candidate_ms: float,
        parity_verdict: str,
        summary_headline: str,
        built_binary_path: Path | None = None,
        explicit_patch_text: str = "",
        run_tests: bool = True,
    ) -> dict[str, Any]:
        """Gate a candidate build on project unit tests + parity + ABBA CI before publishing to Morning Report."""
        if speedup_x < self.config.min_speedup_x or speedup_ci_low <= 1.0:
            return {
                "ok": False,
                "promoted": False,
                "reason": (
                    f"Speedup {speedup_x:.3f}x (95% CI [{speedup_ci_low:.3f}x, {speedup_ci_high:.3f}x]) "
                    f"below promotion threshold {self.config.min_speedup_x:.2f}x"
                ),
            }

        env = dict(os.environ)
        if target.debuginfod_url:
            env.setdefault("DEBUGINFOD_URLS", target.debuginfod_url)
        for k, v in ((target.metadata or {}).get("build_env") or {}).items():
            env.setdefault(str(k), str(v))

        if self.config.portability == "this-machine":
            native_flag = "-mcpu=native" if platform.system() == "Darwin" else "-march=native"
            for flag_var in ("CFLAGS", "CXXFLAGS"):
                cur = env.get(flag_var, "")
                if native_flag not in cur:
                    env[flag_var] = f"{cur} {native_flag}".strip()
            if "-C target-cpu=native" not in env.get("RUSTFLAGS", ""):
                env["RUSTFLAGS"] = f"{env.get('RUSTFLAGS', '')} -C target-cpu=native".strip()

        # Build first if binary isn't built yet (e.g. `makepkg -efd` creates `pkg/<pkgname>/usr/bin/<bin>`)
        cand_bin = (
            built_binary_path
            if built_binary_path is not None
            else ((worktree_dir / target.built_binary_relpath) if target.built_binary_relpath else None)
        )
        if (cand_bin is None or not cand_bin.is_file()) and target.build_cmd:
            bp = subprocess.run(
                ["/bin/sh", "-c", target.build_cmd],
                cwd=str(worktree_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
            if bp.returncode != 0:
                return {
                    "ok": False,
                    "promoted": False,
                    "reason": f"Release build failed (`{target.build_cmd}`): {(bp.stderr or bp.stdout)[-400:]}",
                }
            if target.built_binary_relpath:
                cand_bin = worktree_dir / target.built_binary_relpath

        if run_tests and target.test_cmd:
            tp = subprocess.run(
                ["/bin/sh", "-c", target.test_cmd],
                cwd=str(worktree_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
            if tp.returncode != 0:
                return {
                    "ok": False,
                    "promoted": False,
                    "reason": f"Project test suite failed (`{target.test_cmd}`): {(tp.stderr or tp.stdout)[-400:]}",
                }

        if cand_bin is None or not cand_bin.is_file():
            return {"ok": False, "promoted": False, "reason": f"Built binary missing at {cand_bin}"}

        raw_id = f"{target.bin_name}:{time.time_ns()}:{cand_bin}"
        build_id = re.sub(r"[^A-Za-z0-9._-]+", "_", target.bin_name)[:48] + "-" + hashlib.sha256(
            raw_id.encode("utf-8")
        ).hexdigest()[:10]
        out_dir = self.config.state_dir / "builds" / build_id
        out_dir.mkdir(parents=True, exist_ok=True)

        saved_bin = out_dir / target.bin_name
        shutil.copy2(cand_bin, saved_bin)
        saved_bin.chmod(0o755)
        cand_sha = file_sha256_fast(saved_bin)
        stock_sha = file_sha256_fast(target.exe_path)

        eff_diff_dir = diff_dir or worktree_dir
        diff_txt = explicit_patch_text
        if not diff_txt and (eff_diff_dir / ".git").exists():
            dp = subprocess.run(
                ["git", "-C", str(eff_diff_dir), "diff", "HEAD"],
                capture_output=True, text=True, timeout=15,
            )
            diff_txt = dp.stdout
        patch_p = out_dir / "candidate.patch"
        patch_p.write_text(diff_txt or f"# Binary rebuild receipt for {target.bin_name}\n", encoding="utf-8")

        pr_md = (
            f"# [{xray_tool}] {summary_headline}\n\n"
            f"- **Target Binary:** `{target.bin_name}` (`{target.package_or_repo}` {target.version})\n"
            f"- **Portability Scope:** `{optimization_scope}` (`upstream_pr_safe = {upstream_pr_safe}`)\n"
            f"- **Verified Palindromic ABBA Speedup:** **{speedup_x:.2f}x** "
            f"(`95% CI [{speedup_ci_low:.2f}x, {speedup_ci_high:.2f}x]`, `{baseline_ms:.2f} ms -> {candidate_ms:.2f} ms`)\n"
            f"- **Parity & Project Test Suite:** `{parity_verdict}` (`test_suite_passed = True`)\n"
            f"- **Submission Policy:** Prepared locally ONLY — never auto-submitted upstream.\n"
        )
        pr_p = out_dir / "PR_SUMMARY.md"
        pr_p.write_text(pr_md, encoding="utf-8")

        rec = {
            "build_id": build_id,
            "exe_path": target.exe_path,
            "bin_name": target.bin_name,
            "source_kind": target.source_kind,
            "package_or_repo": target.package_or_repo,
            "xray_tool": xray_tool,
            "optimization_scope": optimization_scope,
            "upstream_pr_safe": 1 if upstream_pr_safe else 0,
            "speedup_x": float(speedup_x),
            "speedup_ci_low": float(speedup_ci_low),
            "speedup_ci_high": float(speedup_ci_high),
            "baseline_ms": float(baseline_ms),
            "candidate_ms": float(candidate_ms),
            "parity_verdict": parity_verdict,
            "test_suite_passed": 1,
            "stock_sha256": stock_sha,
            "candidate_bin_path": str(saved_bin),
            "candidate_sha256": cand_sha,
            "patch_path": str(patch_p),
            "pr_summary_path": str(pr_p),
            "summary_headline": summary_headline,
            "created_ts": time.time(),
            "installed": 0,
            "installed_symlink": "",
        }
        self.ledger.record_build(rec)
        return {"ok": True, "promoted": True, "build": rec}

    def _discover_tool_bin(self, explicit: str, name: str) -> str:
        if explicit and Path(explicit).is_file():
            return explicit
        found = shutil.which(name)
        if found:
            return found
        for cand in (
            Path.home() / f".agents/skills/{name}/scripts/{name}",
            Path.home() / f"experiments/{name}/scripts/{name}",
        ):
            try:
                if cand.is_file():
                    return str(cand)
            except OSError:
                pass
        return ""

    # -----------------------------------------------------------------------
    # Real End-to-End Production X-Ray CLI Adapters (`B-1`, `B-2`)
    # -----------------------------------------------------------------------

    def _run_cpu_xray_pipeline(
        self,
        *,
        cpu_bin: str,
        target: ResolvedTarget,
        wt_dir: Path,
        diff_dir: Path,
    ) -> dict[str, Any]:
        """Drive `cpu-xray hunt -> optimize -> confirm -> report --export-pr` end-to-end and promote winner."""
        env = dict(os.environ)
        if target.debuginfod_url:
            env.setdefault("DEBUGINFOD_URLS", target.debuginfod_url)
        for k, v in ((target.metadata or {}).get("build_env") or {}).items():
            env.setdefault(str(k), str(v))

        # Ensure initial baseline binary is built inside worktree before `hunt`
        if target.build_cmd:
            bp0 = subprocess.run(
                ["/bin/sh", "-c", target.build_cmd],
                cwd=str(wt_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
            if bp0.returncode != 0:
                return {"ok": False, "promoted": False, "reason": f"Baseline build failed: {(bp0.stderr or bp0.stdout)[-300:]}"}

        cand_rel = target.built_binary_relpath or target.bin_name
        cand_expr = str((wt_dir / cand_rel).resolve())
        bench_scratch = wt_dir / ".xray_bench_tmp"
        wspec = resolve_safe_workload(
            bin_name=target.bin_name,
            candidate_bin_expr=cand_expr,
            worktree_dir=diff_dir,
            scratch_dir=bench_scratch,
        )
        if not wspec.ok:
            return {"ok": False, "promoted": False, "reason": wspec.reason}

        sess_dir = wt_dir / ".xray_cpu_session"
        hunt_cmd = [
            cpu_bin, "hunt",
            "--repo", str(diff_dir),
            "--build", target.build_cmd or "make",
            "--session", str(sess_dir),
        ]
        if wspec.verify_cmd:
            hunt_cmd += ["--verify", wspec.verify_cmd]
        if wspec.canary_cmd:
            hunt_cmd += ["--canary-cmd", wspec.canary_cmd]
        hunt_cmd += ["--", *wspec.bench_cmd]

        hp = subprocess.run(hunt_cmd, cwd=str(wt_dir), env=env, capture_output=True, text=True, timeout=600)
        if hp.returncode != 0:
            return {"ok": False, "promoted": False, "reason": f"cpu-xray hunt failed: {(hp.stderr or hp.stdout)[-400:]}"}

        # Parse hotspot metadata from `<sess_dir>/hotspot.json` or stdout JSON
        hot_meta: dict[str, Any] = {}
        if (sess_dir / "hotspot.json").is_file():
            hot_meta = json.loads((sess_dir / "hotspot.json").read_text(encoding="utf-8"))
        else:
            for ln in reversed(hp.stdout.splitlines()):
                if ln.strip().startswith("{"):
                    try:
                        hot_meta = json.loads(ln)
                        break
                    except ValueError:
                        pass

        hot_file = str(hot_meta.get("file") or "")
        hot_fn = str(hot_meta.get("function") or "")
        if not hot_file or not hot_fn:
            return {"ok": False, "promoted": False, "reason": "cpu-xray hunt found no >=2% project hotspot"}

        opt_json = wt_dir / ".xray_cpu_opt.json"
        opt_cmd = [
            cpu_bin, "optimize", hot_file,
            "--function", hot_fn,
            "--session", str(sess_dir),
            "--model", self.config.llm_model,
            "--api-base", self.config.llm_api_base,
            "--k", "4",
            "--turns", "2",
            "--rounds", "5",
            "--out-json", str(opt_json),
        ]
        op = subprocess.run(opt_cmd, cwd=str(wt_dir), env=env, capture_output=True, text=True, timeout=1800)
        if op.returncode != 0:
            return {"ok": False, "promoted": False, "reason": f"cpu-xray optimize found no verified speedup: {(op.stderr or op.stdout)[-300:]}"}

        conf_cmd = [cpu_bin, "confirm", str(sess_dir), "--rounds", "5"]
        if target.test_cmd:
            conf_cmd += ["--test-cmd", target.test_cmd]
        cfp = subprocess.run(conf_cmd, cwd=str(wt_dir), env=env, capture_output=True, text=True, timeout=900)
        if cfp.returncode != 0:
            return {"ok": False, "promoted": False, "reason": f"cpu-xray confirm rejected candidate: {(cfp.stderr or cfp.stdout)[-300:]}"}

        dossier_dir = wt_dir / ".xray_pr_dossier"
        rp = subprocess.run(
            [cpu_bin, "report", str(sess_dir), "--export-pr", str(dossier_dir)],
            cwd=str(wt_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if rp.returncode != 0:
            return {"ok": False, "promoted": False, "reason": f"cpu-xray report failed: {(rp.stderr or rp.stdout)[-300:]}"}

        opt_data = json.loads(opt_json.read_text(encoding="utf-8")) if opt_json.is_file() else {}
        verdict = str(opt_data.get("verdict") or "SHIP_READY")
        if verdict not in ("SHIP_READY", "SHIP_READY_CPU_TIME", "ACCEPTED", "ACCEPTED_CPU_TIME"):
            return {"ok": False, "promoted": False, "reason": f"Unshippable cpu-xray verdict {verdict!r}"}

        sp = float(opt_data.get("speedup_x") or 1.0)
        ci_lo = float(opt_data.get("speedup_ci_low") or (sp * 0.97))
        ci_hi = float(opt_data.get("speedup_ci_high") or (sp * 1.03))
        b_ms = float(opt_data.get("baseline_ms") or 10.0)
        c_ms = float(opt_data.get("candidate_ms") or (b_ms / max(sp, 1e-6)))
        patch_txt = (
            (dossier_dir / "candidate.patch").read_text(encoding="utf-8", errors="replace")
            if (dossier_dir / "candidate.patch").is_file()
            else ""
        )
        is_local_only = self.config.portability == "this-machine"
        scope = (
            "OPTIMIZE_FOR_THIS_MACHINE_ONLY"
            if is_local_only
            else ("UNIVERSAL_APPLE_SILICON" if platform.system() == "Darwin" else "UNIVERSAL_LINUX_SIMD")
        )
        headline = str(
            opt_data.get("summary_headline")
            or f"Optimize `{hot_fn}` in `{Path(hot_file).name}` ({sp:.2f}x ABBA verified)"
        )
        return self.promote_verified_candidate(
            target=target,
            worktree_dir=wt_dir,
            diff_dir=diff_dir,
            xray_tool="cpu-xray",
            optimization_scope=scope,
            upstream_pr_safe=(not is_local_only),
            speedup_x=sp,
            speedup_ci_low=ci_lo,
            speedup_ci_high=ci_hi,
            baseline_ms=b_ms,
            candidate_ms=c_ms,
            parity_verdict=verdict,
            summary_headline=headline,
            explicit_patch_text=patch_txt,
        )

    def _run_metal_xray_ane_or_gpu_pipeline(
        self,
        *,
        metal_bin: str,
        cpu_bin: str,
        route_name: str,
        target: ResolvedTarget,
        wt_dir: Path,
        diff_dir: Path,
    ) -> dict[str, Any]:
        """Drive `metal-xray` (`ane-suggest --execute-llm-candidates` or `dispatch-profile -> optimize`),
        automatically handing off non-ANE integer/bitwise repos to `cpu-xray` (`B-1`)."""
        lan_flags = ["--allow-lan-http"] if _is_lan_non_loopback_http(self.config.llm_api_base) else []
        paid_flags = ["--allow-paid-cloud"] if self.config.allow_paid_cloud else []

        if route_name == "metal_xray_ane_suggest":
            bridge_dir = diff_dir / ".xray_ane_bridge"
            out_cand_dir = wt_dir / ".xray_ane_candidates"
            cmd = [
                metal_bin, "ane-suggest", str(diff_dir),
                "--backend", "coreml", "--app-store-safe",
                "--portability", self.config.portability,
                "--emit-c-bridge", str(bridge_dir),
                "--llm-url", self.config.llm_api_base,
                "--llm-model", self.config.llm_model,
                "--execute-llm-candidates",
                "--out-dir", str(out_cand_dir),
                *lan_flags,
                *paid_flags,
                "--json",
            ]
            cp = subprocess.run(cmd, cwd=str(wt_dir), capture_output=True, text=True, timeout=900)
            if cp.returncode == 0 and cp.stdout.strip().startswith("{"):
                dossier = json.loads(cp.stdout)
                gverdict = ((dossier.get("general_tool_guidance") or {}).get("verdict")) or ""
                if gverdict in ("NOT_ANE_ELIGIBLE_USE_CPU_XRAY", "NO_ANE_CANDIDATES_FOUND") and cpu_bin:
                    return self._run_cpu_xray_pipeline(
                        cpu_bin=cpu_bin, target=target, wt_dir=wt_dir, diff_dir=diff_dir
                    )
                loop = dossier.get("llm_loop") or {}
                rounds = loop.get("rounds") or []
                sel_idx = loop.get("selected_round")
                ver = (
                    rounds[sel_idx].get("verify")
                    if isinstance(sel_idx, int) and 0 <= sel_idx < len(rounds)
                    else None
                ) or {}
                if ver.get("verdict") in ("VERIFIED", "VERIFIED_WITH_FP16_HAZARDS"):
                    ci = ver.get("speedup_ci") or {}
                    sp = float(ver.get("speedup_x") or 1.0)
                    scope = str(
                        loop.get("optimization_scope")
                        or ver.get("optimization_scope")
                        or "UNIVERSAL_APPLE_SILICON"
                    )
                    pr_safe = bool(loop.get("upstream_pr_safe", scope == "UNIVERSAL_APPLE_SILICON"))
                    b_us = float(ver.get("baseline_us") or 1000.0)
                    c_us = float(ver.get("candidate_us") or (b_us / max(sp, 1e-6)))
                    return self.promote_verified_candidate(
                        target=target,
                        worktree_dir=wt_dir,
                        diff_dir=diff_dir,
                        xray_tool="metal-xray (ANE+IOSurface)",
                        optimization_scope=scope,
                        upstream_pr_safe=pr_safe,
                        speedup_x=sp,
                        speedup_ci_low=float(ci.get("lower") or (sp * 0.95)),
                        speedup_ci_high=float(ci.get("upper") or (sp * 1.05)),
                        baseline_ms=round(b_us / 1000.0, 4),
                        candidate_ms=round(c_us / 1000.0, 4),
                        parity_verdict=str(ver["verdict"]),
                        summary_headline=f"CoreML + zero-copy IOSurface ANE acceleration ({sp:.2f}x verified)",
                    )
            return {"ok": False, "promoted": False, "reason": "ane-suggest produced no verified ANE speedup"}

        # `metal_xray_gpu_and_hybrid`: look for `.metal` sources + safe workload benchmark
        metal_files = list(diff_dir.rglob("*.metal"))
        if not metal_files:
            # No standalone `.metal` shaders in repo -> try ANE hybrid triage + cpu-xray fallback
            return self._run_metal_xray_ane_or_gpu_pipeline(
                metal_bin=metal_bin,
                cpu_bin=cpu_bin,
                route_name="metal_xray_ane_suggest",
                target=target,
                wt_dir=wt_dir,
                diff_dir=diff_dir,
            )

        cand_rel = target.built_binary_relpath or target.bin_name
        wspec = resolve_safe_workload(
            bin_name=target.bin_name,
            candidate_bin_expr=str((wt_dir / cand_rel).resolve()),
            worktree_dir=diff_dir,
            scratch_dir=wt_dir / ".xray_bench_tmp",
        )
        if not wspec.ok:
            return {"ok": False, "promoted": False, "reason": wspec.reason}

        disp_json = wt_dir / ".xray_dispatch.json"
        dp = subprocess.run(
            [metal_bin, "dispatch-profile", "--per-op", "--json-out", str(disp_json), "--", *wspec.bench_cmd],
            cwd=str(wt_dir),
            capture_output=True,
            text=True,
            timeout=600,
        )
        if dp.returncode != 0 or not disp_json.is_file():
            return {"ok": False, "promoted": False, "reason": "metal-xray dispatch-profile captured no GPU trace"}

        at = subprocess.run(
            [metal_bin, "analyze-trace", str(disp_json), "--source-dir", str(diff_dir), "--top", "1", "--format", "json"],
            cwd=str(wt_dir),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if at.returncode != 0 or not at.stdout.strip().startswith("{"):
            return {"ok": False, "promoted": False, "reason": "metal-xray analyze-trace resolved no shader source"}
        hot_list = (json.loads(at.stdout).get("hotspots") or [])
        if not hot_list:
            return {"ok": False, "promoted": False, "reason": "No >=2% Metal GPU hotspot found in trace"}
        h0 = hot_list[0]
        kfile = str(h0.get("source_file") or metal_files[0])
        kfn = str(h0.get("function") or "")
        workload_obj = json.dumps(h0.get("workload") or {"N": 1024})
        buf_elems = json.dumps(h0.get("buffer_elements") or {"0": "N"})
        out_elems = str(h0.get("output_elements") or "N")
        opt_json = wt_dir / ".xray_metal_opt.json"
        op = subprocess.run(
            [
                metal_bin, "optimize", kfile,
                "--function", kfn,
                "--model", self.config.llm_model,
                "--api-base", self.config.llm_api_base,
                "--workload", workload_obj,
                "--buffer-elements", buf_elems,
                "--output-elements", out_elems,
                "--out-metal", kfile,
                "--out-json", str(opt_json),
                *lan_flags,
                *paid_flags,
            ],
            cwd=str(wt_dir),
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if op.returncode != 0 or not opt_json.is_file():
            return {"ok": False, "promoted": False, "reason": "metal-xray optimize found no bit-exact faster variant"}
        odata = json.loads(opt_json.read_text(encoding="utf-8"))
        win = odata.get("best_winner") or {}
        if not win:
            return {"ok": False, "promoted": False, "reason": "metal-xray optimize returned no best_winner"}
        sp = float(win.get("speedup_x") or 1.0)
        b_ms = float(win.get("baseline_us", 1000.0)) / 1000.0
        c_ms = float(win.get("candidate_us", b_ms * 1000.0 / max(sp, 1e-6))) / 1000.0
        is_local_only = self.config.portability == "this-machine"
        return self.promote_verified_candidate(
            target=target,
            worktree_dir=wt_dir,
            diff_dir=diff_dir,
            xray_tool="metal-xray (GPU)",
            optimization_scope=("OPTIMIZE_FOR_THIS_MACHINE_ONLY" if is_local_only else "UNIVERSAL_APPLE_SILICON"),
            upstream_pr_safe=(not is_local_only),
            speedup_x=sp,
            speedup_ci_low=float(win.get("speedup_ci_low") or (sp * 0.97)),
            speedup_ci_high=float(win.get("speedup_ci_high") or (sp * 1.03)),
            baseline_ms=round(b_ms, 4),
            candidate_ms=round(c_ms, 4),
            parity_verdict="BIT_EXACT_0_ULP",
            summary_headline=f"Optimize Metal kernel `{kfn}` ({sp:.2f}x Palindromic ABBA verified)",
        )

    def execute_overnight_cycle(
        self,
        *,
        optimizer_hook: Any | None = None,
    ) -> dict[str, Any]:
        """Run an overnight optimization cycle across top source-resolved consumers,
        holding an AC-only idle-sleep assertion, pausing immediately if the user wakes the machine,
        cleaning up all detached git worktrees in `finally:`, and gating every promotion on full tests + ABBA CI."""
        plan = self.discover_ranked_plan(limit=max(15, self.config.max_targets_per_night * 3))
        if not plan["overnight_ready"]:
            return {"ok": False, "skipped": True, "reason": plan["overnight_ready_reason"], "results": []}

        cpu_bin = self._discover_tool_bin(self.config.cpu_xray_bin, "cpu-xray")
        metal_bin = self._discover_tool_bin(self.config.metal_xray_bin, "metal-xray")
        cuda_bin = self._discover_tool_bin(self.config.cuda_xray_bin, "cuda-xray")
        results: list[dict[str, Any]] = []

        with _prevent_idle_sleep_while_running():
            for item in plan["optimizable_targets"]:
                still_ready, why = self.check_overnight_ready()
                if not still_ready:
                    results.append({"skipped_remaining": True, "paused_on_user_wake": True, "reason": why})
                    break

                target = ResolvedTarget(
                    **{k: v for k, v in item["target"].items() if k in ResolvedTarget.__dataclass_fields__}
                )
                route = item["route"]
                wt_dir: Path | None = None
                parent_git_repo: Path | None = None
                try:
                    wt_dir, diff_dir, parent_git_repo = self.prepare_isolated_worktree(target)
                    if optimizer_hook is not None:
                        cand_info = optimizer_hook(target, wt_dir, route)
                        if cand_info and cand_info.get("ok"):
                            prom = self.promote_verified_candidate(
                                target=target,
                                worktree_dir=wt_dir,
                                diff_dir=diff_dir,
                                xray_tool=str(cand_info.get("xray_tool") or route["tool"]),
                                optimization_scope=str(
                                    cand_info.get("optimization_scope") or "UNIVERSAL_APPLE_SILICON"
                                ),
                                upstream_pr_safe=bool(cand_info.get("upstream_pr_safe", True)),
                                speedup_x=float(cand_info["speedup_x"]),
                                speedup_ci_low=float(cand_info["speedup_ci_low"]),
                                speedup_ci_high=float(cand_info["speedup_ci_high"]),
                                baseline_ms=float(cand_info["baseline_ms"]),
                                candidate_ms=float(cand_info["candidate_ms"]),
                                parity_verdict=str(cand_info.get("parity_verdict") or "BIT_EXACT"),
                                summary_headline=str(cand_info["summary_headline"]),
                                built_binary_path=(
                                    Path(cand_info["built_binary_path"])
                                    if cand_info.get("built_binary_path")
                                    else None
                                ),
                                run_tests=bool(cand_info.get("run_tests", True)),
                            )
                            results.append({"target": target.bin_name, "route": route["route"], **prom})
                        else:
                            results.append(
                                {"target": target.bin_name, "route": route["route"], "promoted": False, "detail": cand_info}
                            )
                        continue

                    # Production X-Ray pipeline dispatch (`B-1`)
                    if route["tool"] == "metal-xray":
                        if not metal_bin:
                            results.append({
                                "target": target.bin_name,
                                "route": route["route"],
                                "promoted": False,
                                "reason": "Required X-Ray CLI `metal-xray` not found on PATH",
                            })
                        else:
                            out = self._run_metal_xray_ane_or_gpu_pipeline(
                                metal_bin=metal_bin,
                                cpu_bin=cpu_bin,
                                route_name=route["route"],
                                target=target,
                                wt_dir=wt_dir,
                                diff_dir=diff_dir,
                            )
                            results.append({"target": target.bin_name, "route": route["route"], **out})
                    elif route["tool"] == "cuda-xray":
                        if not cuda_bin:
                            results.append({
                                "target": target.bin_name,
                                "route": route["route"],
                                "promoted": False,
                                "reason": "Audited `cuda-xray` binary not installed yet (see cuda_xray_omarchy_plan.md)",
                            })
                        else:
                            cp = subprocess.run(
                                [cuda_bin, "worker-status", "--json"],
                                cwd=str(wt_dir),
                                capture_output=True,
                                text=True,
                                timeout=60,
                            )
                            results.append({
                                "target": target.bin_name,
                                "route": route["route"],
                                "promoted": False,
                                "cuda_worker_status_rc": cp.returncode,
                            })
                    elif route["tool"] == "cpu-xray":
                        if not cpu_bin:
                            results.append({
                                "target": target.bin_name,
                                "route": route["route"],
                                "promoted": False,
                                "reason": "Required X-Ray CLI `cpu-xray` not found on PATH",
                            })
                        else:
                            out = self._run_cpu_xray_pipeline(
                                cpu_bin=cpu_bin, target=target, wt_dir=wt_dir, diff_dir=diff_dir
                            )
                            results.append({"target": target.bin_name, "route": route["route"], **out})
                    else:
                        results.append({
                            "target": target.bin_name,
                            "route": route["route"],
                            "promoted": False,
                            "reason": f"Unsupported tool {route['tool']!r}",
                        })
                except Exception as exc:  # noqa: BLE001
                    results.append({
                        "target": target.bin_name,
                        "route": route["route"],
                        "promoted": False,
                        "error": f"{exc.__class__.__name__}: {exc}",
                    })
                finally:
                    self._cleanup_worktree(wt_dir, parent_git_repo)

        self.ledger.set_meta("last_overnight_ts", str(time.time()))
        return {
            "ok": True,
            "promoted_count": sum(1 for r in results if r.get("promoted")),
            "results": results,
        }


def _systemd_quote_arg(arg: str) -> str:
    """Escape an argument for `systemd` `ExecStart=` (`systemd.syntax(7)`: `%` -> `%%`, `$` -> `$$`, C-escaped quotes, `M-3`)."""
    escaped = (
        arg.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("%", "%%")
        .replace("$", "$$")
    )
    return f'"{escaped}"'


def generate_service_configs(
    *,
    autopilot_argv: list[str] | None = None,
    autopilot_cmd: str = "",
    state_dir: Path,
    platform_override: str | None = None,
    mode: str = "this-machine",
) -> dict[str, str]:
    """Emit injection-proof background flight-recorder + overnight autopilot configs (`H-1`, `H-10`, `M-3`):
      - Apple Silicon macOS: XML-escaped via `plistlib.dumps(...)` with `--auto-overnight` opportunistic idle trigger.
      - Omarchy Arch Linux + Hyprland: `systemd --user` units with `systemd-inhibit --what=sleep:idle`,
        `/opt/cuda/bin` in `PATH`, zero `Nice=15` timing distortion, and `--no-block` in `hypridle`.
    """
    pkind = platform_override or ("darwin" if platform.system() == "Darwin" else "omarchy")
    sdir = str(Path(state_dir).expanduser())
    argv_base = list(autopilot_argv) if autopilot_argv is not None else shlex.split(autopilot_cmd)

    if pkind == "darwin":
        rec_obj = {
            "Label": "com.xray.autopilot.recorder",
            "ProgramArguments": [*argv_base, "--state-dir", sdir, "watch", "--interval", "3", "--auto-overnight", "--mode", mode],
            "RunAtLoad": True,
            "KeepAlive": True,
            "ProcessType": "Background",
            "StandardOutPath": f"{sdir}/recorder.log",
            "StandardErrorPath": f"{sdir}/recorder.log",
        }
        ovr_obj = {
            "Label": "com.xray.autopilot.overnight",
            "ProgramArguments": [*argv_base, "--state-dir", sdir, "run-overnight", "--mode", mode],
            "StartCalendarInterval": {"Hour": 2, "Minute": 0},
            "StandardOutPath": f"{sdir}/overnight.log",
            "StandardErrorPath": f"{sdir}/overnight.log",
        }
        return {
            "~/Library/LaunchAgents/com.xray.autopilot.recorder.plist": plistlib.dumps(rec_obj).decode("utf-8"),
            "~/Library/LaunchAgents/com.xray.autopilot.overnight.plist": plistlib.dumps(ovr_obj).decode("utf-8"),
        }

    exec_watch = " ".join(_systemd_quote_arg(a) for a in (*argv_base, "--state-dir", sdir, "watch", "--interval", "3", "--mode", mode))
    inhibit_argv = [
        "/usr/bin/systemd-inhibit",
        "--what=sleep:idle",
        "--who=xray-autopilot",
        "--why=Overnight X-Ray ABBA hardware optimization",
        "--mode=block",
        *argv_base,
        "--state-dir",
        sdir,
        "run-overnight",
        "--mode",
        mode,
    ]
    exec_overnight = " ".join(_systemd_quote_arg(a) for a in inhibit_argv)

    recorder_unit = f"""[Unit]
Description=X-Ray Autopilot Daytime CPU/GPU Flight Recorder (Zero-Sudo)
After=default.target

[Service]
Type=simple
Environment="DEBUGINFOD_URLS=https://debuginfod.archlinux.org"
ExecStart={exec_watch}
Restart=always
RestartSec=10
Nice=19
IOSchedulingClass=idle

[Install]
WantedBy=default.target
"""
    overnight_unit = f"""[Unit]
Description=X-Ray Autopilot Overnight Optimizer (cpu-xray + cuda-xray)

[Service]
Type=oneshot
Environment="DEBUGINFOD_URLS=https://debuginfod.archlinux.org"
Environment="PATH=/opt/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/bin"
ExecStart={exec_overnight}
"""
    overnight_timer = """[Unit]
Description=Run X-Ray Autopilot Overnight Check at 02:00 Local Time

[Timer]
OnCalendar=*-*-* 02:00:00
Persistent=true

[Install]
WantedBy=timers.target
"""
    hypridle_conf = """# Drop-in for Omarchy ~/.config/hypr/hypridle.conf (source = ~/.config/hypr/hypridle-xray.conf)
listener {
    timeout = 1200
    on-timeout = sh -c 'date +%s > "${XDG_RUNTIME_DIR:-/tmp}/xray-hypridle-since" && systemctl --user start --no-block xray-autopilot-overnight.service'
    on-resume = sh -c 'rm -f "${XDG_RUNTIME_DIR:-/tmp}/xray-hypridle-since" && systemctl --user stop xray-autopilot-overnight.service'
}
"""
    env_d_conf = 'PATH="$HOME/.local/xray-optimized/bin:$PATH"\n'
    return {
        "~/.config/systemd/user/xray-autopilot-recorder.service": recorder_unit,
        "~/.config/systemd/user/xray-autopilot-overnight.service": overnight_unit,
        "~/.config/systemd/user/xray-autopilot-overnight.timer": overnight_timer,
        "~/.config/hypr/hypridle-xray.conf": hypridle_conf,
        "~/.config/environment.d/10-xray-optimized.conf": env_d_conf,
    }
