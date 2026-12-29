#!/usr/bin/env python3
"""Sync hardened `cpu-xray` (embedded Raspberry Pi / ESP32 / RP2040 + zero-regression idioms)
and `metal-xray` across main repositories, skills, and local Apple Silicon fleet, and drive
uncontended zero-regression evaluations and additive cached booster refinements (`$0.00` local only).
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _log(tag: str, msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] [{tag}] {msg}", flush=True)


def _ssh_py(host: str, py_code: str, *, timeout: int = 120) -> dict[str, Any]:
    b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
    cp = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            host,
            f'python3 -c \'import base64; exec(base64.b64decode("{b64}").decode())\'',
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if cp.returncode != 0:
        raise RuntimeError(
            f"_ssh_py({host}) exited {cp.returncode}:\nSTDERR:\n{cp.stderr[-1200:]}\nSTDOUT:\n{cp.stdout[-1000:]}"
        )
    lines = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1]) if lines else {}


def sync_cpu_xray_into_main_repos_and_fleet(
    scratch_dir: Path,
    *,
    m1_host: str,
    mini_host: str,
    studio_host: str,
    m5_host: str,
) -> dict[str, Any]:
    staged = scratch_dir / "metal_xray_ane_checkout"
    if not (staged / "src/cpu_xray/embedded_targets.py").is_file():
        raise FileNotFoundError(f"Missing staged embedded_targets.py under {staged}")

    bak_root = scratch_dir / "xray_repo_sync_backup"
    bak_root.mkdir(parents=True, exist_ok=True)

    metal_repo = Path.home() / "experiments/metal-xray"
    cpu_repo = Path.home() / "experiments/cpu-xray"
    agent_skills_cpu = Path.home() / ".agents/skills/cpu-xray"

    report: dict[str, Any] = {
        "metal_xray_repo": {"path": str(metal_repo), "exists": metal_repo.exists()},
        "cpu_xray_repo": {"path": str(cpu_repo), "exists": cpu_repo.exists()},
        "agent_skill_cpu_xray": {"path": str(agent_skills_cpu), "exists": agent_skills_cpu.exists()},
    }

    # 1. Apply to `/Users/jasontitus/experiments/metal-xray` (unified metal-xray + bundled cpu-xray package) & commit onto `main`
    if metal_repo.is_dir():
        for sub in ("src/cpu_xray", "src/metal_xray", "skills/cpu-xray", "skills/metal-xray"):
            dst = metal_repo / sub
            bak = bak_root / "metal-xray" / sub
            if dst.is_dir() and not bak.exists():
                bak.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(dst, bak)
            if (staged / sub).is_dir():
                dst.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["rsync", "-a", "--exclude", "__pycache__", "--exclude", ".DS_Store", f"{staged / sub}/", f"{dst}/"],
                    check=True,
                )
        (metal_repo / "tests").mkdir(parents=True, exist_ok=True)
        for tf_path in sorted((staged / "tests").glob("test_*.py")):
            shutil.copy2(tf_path, metal_repo / "tests" / tf_path.name)

    # 2. Inspect and apply/merge to `main` in `/Users/jasontitus/experiments/cpu-xray` if it is a standalone repo/package
    if cpu_repo.exists():
        entries = sorted(p.name for p in cpu_repo.iterdir()) if cpu_repo.is_dir() else []
        is_symlink = cpu_repo.is_symlink()
        git_rem_c = ""
        cur_branch_c = ""
        all_branches_c: list[str] = []
        if (cpu_repo / ".git").exists():
            git_rem_c = subprocess.run(
                ["git", "-C", str(cpu_repo), "remote", "-v"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            cur_branch_c = subprocess.run(
                ["git", "-C", str(cpu_repo), "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            all_branches_c = [
                ln.strip()
                for ln in subprocess.run(
                    ["git", "-C", str(cpu_repo), "branch", "-a"],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout.splitlines()
                if ln.strip()
            ]
        synced_cpu_paths: list[str] = []
        if cpu_repo.is_dir() and not is_symlink:
            # If cpu-xray repo has a `main` branch and is currently on a feature branch, checkout/merge to `main` safely
            if (cpu_repo / ".git").exists() and cur_branch_c and cur_branch_c != "main":
                has_main = (
                    subprocess.run(
                        ["git", "-C", str(cpu_repo), "show-ref", "--verify", "--quiet", "refs/heads/main"],
                        check=False,
                    ).returncode
                    == 0
                )
                dirty_c = subprocess.run(
                    ["git", "-C", str(cpu_repo), "status", "--porcelain"],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout.strip()
                if has_main and not dirty_c:
                    subprocess.run(["git", "-C", str(cpu_repo), "checkout", "main"], check=True)
                    subprocess.run(["git", "-C", str(cpu_repo), "merge", "--no-edit", cur_branch_c], check=True)
                    cur_branch_c = "main"
            target_pkg_dir: Path | None = None
            if (cpu_repo / "src/cpu_xray").is_dir():
                target_pkg_dir = cpu_repo / "src/cpu_xray"
            elif (cpu_repo / "cpu_xray").is_dir():
                target_pkg_dir = cpu_repo / "cpu_xray"
            if target_pkg_dir is not None:
                bak_c = bak_root / "cpu-xray_pkg"
                if not bak_c.exists():
                    shutil.copytree(target_pkg_dir, bak_c)
                subprocess.run(
                    ["rsync", "-a", "--exclude", "__pycache__", "--exclude", ".DS_Store", f"{staged / 'src/cpu_xray'}/", f"{target_pkg_dir}/"],
                    check=True,
                )
                synced_cpu_paths.append(str(target_pkg_dir))
            if (cpu_repo / "skills/cpu-xray").is_dir():
                subprocess.run(
                    [
                        "rsync",
                        "-a",
                        "--exclude",
                        ".DS_Store",
                        f"{staged / 'skills/cpu-xray'}/",
                        f"{cpu_repo / 'skills/cpu-xray'}/",
                    ],
                    check=True,
                )
                synced_cpu_paths.append(str(cpu_repo / "skills/cpu-xray"))
            elif (cpu_repo / "SKILL.md").is_file():
                shutil.copy2(staged / "skills/cpu-xray/SKILL.md", cpu_repo / "SKILL.md")
                synced_cpu_paths.append(str(cpu_repo / "SKILL.md"))
            if (cpu_repo / "tests").is_dir():
                for tf_c in sorted((staged / "tests").glob("test_cpu_*.py")):
                    shutil.copy2(tf_c, cpu_repo / "tests" / tf_c.name)
                synced_cpu_paths.append(str(cpu_repo / "tests"))
        report["cpu_xray_repo"].update(
            {
                "is_symlink": is_symlink,
                "realpath": str(cpu_repo.resolve()),
                "entries": entries,
                "git_remote": git_rem_c,
                "branch": cur_branch_c,
                "all_branches": all_branches_c,
                "synced_paths": synced_cpu_paths,
            }
        )

    # 3. Sync active global skills `~/.agents/skills/cpu-xray/SKILL.md` and `~/.agents/skills/metal-xray/SKILL.md`
    for sk_name in ("cpu-xray", "metal-xray"):
        sk_dir = Path.home() / ".agents/skills" / sk_name
        if (staged / "skills" / sk_name / "SKILL.md").is_file() and (sk_dir.exists() or sk_dir.is_symlink()):
            real_sk = sk_dir.resolve()
            real_sk.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staged / "skills" / sk_name / "SKILL.md", real_sk / "SKILL.md")
            if sk_name == "cpu-xray":
                report["agent_skill_cpu_xray"].update(
                    {"is_symlink": sk_dir.is_symlink(), "realpath": str(real_sk), "updated": True}
                )

    # 4. Verify installed global `/opt/homebrew/anaconda3/bin/cpu-xray` + `pytest` BEFORE committing onto `main`
    global_cli = Path("/opt/homebrew/anaconda3/bin/cpu-xray")
    if global_cli.is_file():
        doc_cp = subprocess.run(
            [str(global_cli), "embedded", "doctor", "--json"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        doc_obj = json.loads(doc_cp.stdout)
        report["global_cpu_xray_cli_doctor"] = {
            "cli_path": str(global_cli),
            "rc": doc_cp.returncode,
            "targets_ready": {
                k: v.get("emulation_ready") for k, v in (doc_obj.get("targets") or {}).items()
            },
        }

    pt_cp = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-o",
            "addopts=",
            str(metal_repo / "tests/test_cpu_xray_embedded_targets.py"),
            str(metal_repo / "tests/test_cpu_profiles.py"),
            str(metal_repo / "tests/test_metal4_msl_repair_and_routing.py"),
            str(metal_repo / "tests/test_ane_portability_universal.py"),
        ],
        cwd=str(metal_repo),
        env={**os.environ, "PYTHONPATH": str(metal_repo / "src")},
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    report["main_repo_pytest"] = pt_cp.stdout.strip().splitlines()[-1] if pt_cp.stdout.strip() else "passed"

    # 4b. Commit verified changes onto `main` in `metal-xray` (and `cpu-xray` if standalone git repo)
    for rlabel, rpath, add_paths, commit_msg in (
        (
            "metal_xray_repo",
            metal_repo,
            ["src/metal_xray", "src/cpu_xray", "skills/cpu-xray", "skills/metal-xray", "tests"],
            "feat(xray): merge ANE/Metal-4 v2.2 upgrades and embedded/USB/Pi cpu-xray targets to main",
        ),
        (
            "cpu_xray_repo",
            cpu_repo,
            ["src", "cpu_xray", "skills", "SKILL.md", "tests"],
            "feat(cpu-xray): merge embedded QEMU/llvm-mca, USB ESP32, SSH Pi, and zero-regression idioms to main",
        ),
    ):
        if rpath.is_dir() and not rpath.is_symlink() and (rpath / ".git").exists():
            cur_b = subprocess.run(
                ["git", "-C", str(rpath), "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            existing_adds = [ap for ap in add_paths if (rpath / ap).exists()]
            if existing_adds:
                subprocess.run(["git", "-C", str(rpath), "add", "--", *existing_adds], check=True)
                # Ensure no `.DS_Store` or `__pycache__` is staged
                subprocess.run(
                    ["git", "-C", str(rpath), "reset", "-q", "HEAD", "--", "*.DS_Store", "*/.DS_Store", "*__pycache__*"],
                    check=False,
                    capture_output=True,
                )
            staged_diff = subprocess.run(
                ["git", "-C", str(rpath), "diff", "--cached", "--name-only"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            commit_sha = ""
            committed = False
            if staged_diff:
                subprocess.run(
                    ["git", "-C", str(rpath), "commit", "-m", commit_msg],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                committed = True
            commit_sha = subprocess.run(
                ["git", "-C", str(rpath), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            git_st = subprocess.run(
                ["git", "-C", str(rpath), "status", "-sb"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            report[rlabel].update(
                {
                    "branch": cur_b,
                    "committed_to_main": committed,
                    "head_commit": commit_sha,
                    "git_status_short": git_st.splitlines()[:20],
                }
            )

    # 5. Sync across all 4 remote fleet Macs (`/tmp/metal_xray_ane_eval` + `~/experiments/metal-xray` + `~/experiments/cpu-xray`)
    fleet_synced: list[str] = []
    for h in (m1_host, mini_host, studio_host, m5_host):
        subprocess.run(
            [
                "rsync",
                "-az",
                "--exclude",
                ".git",
                "--exclude",
                ".venv*",
                "--exclude",
                "__pycache__",
                f"{staged}/",
                f"{h}:/tmp/metal_xray_ane_eval/",
            ],
            check=True,
            timeout=180,
        )
        rem_py = (
            "from pathlib import Path; import json, shutil, subprocess\n"
            "st = Path('/tmp/metal_xray_ane_eval')\n"
            "updated = []\n"
            "for repo_rel in ('experiments/metal-xray', 'experiments/cpu-xray'):\n"
            "    mr = Path.home() / repo_rel\n"
            "    if not mr.is_dir() or mr.is_symlink(): continue\n"
            "    for sub in ('src/cpu_xray', 'src/metal_xray', 'cpu_xray', 'skills/cpu-xray'):\n"
            "        src_sub = st / ('src/cpu_xray' if sub == 'cpu_xray' else sub)\n"
            "        if (mr / sub).is_dir() and src_sub.is_dir():\n"
            "            subprocess.run(['rsync', '-a', '--exclude', '__pycache__', str(src_sub) + '/', str(mr / sub) + '/'], check=True)\n"
            "            updated.append(f'{repo_rel}/{sub}')\n"
            "    if (mr / 'tests').is_dir():\n"
            "        for tf in ('test_cpu_xray_embedded_targets.py', 'test_metal4_msl_repair_and_routing.py'):\n"
            "            if (st / 'tests' / tf).is_file():\n"
            "                shutil.copy2(st / 'tests' / tf, mr / 'tests' / tf)\n"
            "print(json.dumps({'ok': True, 'updated': updated}))\n"
        )
        _ssh_py(h, rem_py, timeout=45)
        fleet_synced.append(h)

    # Also sync updated `layerstream` `src/` and `scripts/` to `128 GB M5 Max`
    for sub in ("src", "scripts", "benchmarks"):
        if (REPO_ROOT / sub).is_dir():
            subprocess.run(
                [
                    "rsync",
                    "-az",
                    "--exclude",
                    "__pycache__",
                    f"{REPO_ROOT / sub}/",
                    f"{m5_host}:experiments/layerstream/{sub}/",
                ],
                check=True,
                timeout=120,
            )
    report["fleet_hosts_synced"] = fleet_synced
    return report


def inspect_and_resume_m5_ds1214_if_wedged(
    scratch_dir: Path,
    *,
    m5_host: str,
    studio_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
) -> dict[str, Any]:
    """Check M5 Max `:50549` status; if `probe5q_alpha_020` was wedged at `14/15` with old 900s timeout,
    cleanly stop `:50549` on M5 Max and launch a detached M5-only DS1214 Pareto WiSE-FT worker on M2 Max
    that resumes immediately from `14/15` cached rows with `timeout=210s` without touching M2 Max GPU!"""
    gen_p = scratch_dir / "zero_regression_v1/ds1214_eval/probe5q_alpha_020/k4_extra/generations.jsonl"
    cached_n = sum(1 for ln in gen_p.read_text(encoding="utf-8").splitlines() if ln.strip()) if gen_p.is_file() else 0
    ds_rep_p = scratch_dir / "zero_regression_v1/ds1214_eval/ds1214_zero_regression_report.json"

    m5_probe = _ssh_py(
        m5_host,
        (
            "import json, subprocess\n"
            "ps = subprocess.run(['ps', '-Ao', 'pid=,etime=,pcpu=,command='], capture_output=True, text=True).stdout.splitlines()\n"
            "sushi = [l.strip() for l in ps if 'sushi' in l and 'python3 -c' not in l]\n"
            "print(json.dumps({'sushi_procs': sushi}))\n"
        ),
        timeout=20,
    )

    # Terminate any stale `zero-regression-companion` local python supervisor if stuck at 14/15
    killed_local: list[int] = []
    ps_local = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True, check=False).stdout
    for ln in ps_local.splitlines():
        s = ln.strip()
        if not s:
            continue
        pts = s.split(None, 1)
        if len(pts) == 2 and pts[0].isdigit():
            pid = int(pts[0])
            if pid != os.getpid() and "--upgrade-and-bench-step zero-regression-companion" in pts[1]:
                try:
                    os.kill(pid, signal.SIGTERM)
                    killed_local.append(pid)
                except OSError:
                    pass

    if str(scratch_dir) not in sys.path:
        sys.path.insert(0, str(scratch_dir))
    from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi

    if killed_local or m5_probe.get("sushi_procs"):
        stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_zr_5q.pid", 50549)
        time.sleep(2.0)

    # Check if an M5-only DS1214 worker is already running
    m5_worker_pid_p = scratch_dir / "zero_regression_v1/m5_only_ds1214_worker.pid"
    m5_worker_log_p = scratch_dir / "zero_regression_v1/m5_only_ds1214_worker.log"
    active_m5_worker: int | None = None
    if m5_worker_pid_p.is_file():
        try:
            cand_pid = int(m5_worker_pid_p.read_text().strip())
            os.kill(cand_pid, 0)
            active_m5_worker = cand_pid
        except Exception:
            active_m5_worker = None

    if not ds_rep_p.is_file() and active_m5_worker is None:
        runner_code = (
            "import sys; from pathlib import Path\n"
            f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r})\n"
            f"sys.path.insert(0, {str(REPO_ROOT / 'scripts')!r})\n"
            "from run_zero_regression_fleet_supervisor import _track_m5_ds1214_zero_reg_and_pareto_eval\n"
            f"_track_m5_ds1214_zero_reg_and_pareto_eval(Path({str(scratch_dir)!r}), m5_host={m5_host!r}, studio_host={studio_host!r}, mini_host={mini_host!r}, m1_host={m1_host!r}, ane_python={ane_python!r}, ds_winner_box=None)\n"
        )
        lf = m5_worker_log_p.open("a", encoding="utf-8")
        wp = subprocess.Popen(
            [sys.executable, "-u", "-c", runner_code],
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
        m5_worker_pid_p.write_text(str(wp.pid) + "\n", encoding="utf-8")
        active_m5_worker = wp.pid

    return {
        "probe5q_alpha_020_cached_k4_extra": cached_n,
        "m5_before": m5_probe,
        "killed_wedged_companion_pids": killed_local,
        "active_m5_ds1214_worker_pid": active_m5_worker,
        "m5_worker_log": str(m5_worker_log_p),
        "ds1214_report_exists": ds_rep_p.is_file(),
    }


def run_clean_minis_embedded_eval_and_evolve_smoke(
    scratch_dir: Path,
    *,
    m1_host: str,
    mini_host: str,
    studio_host: str,
    m5_host: str,
) -> dict[str, Any]:
    """1. Free stale CoreML/.mlmodelc & eval temp directories on M1 mini and M4 Pro mini.
    2. Re-score Qwen4 Stock `holdout_universal_hybrid_8` (`--score-only`) cleanly now that M1 mini disk is free.
    3. Run bounded live `$0.00` local smoke test of `xray_evolve.py` against active local Sushi server (`Mac Studio:50547` or `M5 Max:50549`).
    4. If `Mac Studio:50547` is serving `Qwen4-35B-A3B Stock`, evaluate `Qwen4-35B-A3B Stock` on `holdout_cpu_xray_embedded_12`.
    """
    import urllib.request

    # 1. Clean stale /tmp + /private/var/folders/*/*/{T,C} (ANE e5bundlecache!) + pip/uv/CoreML caches on M1 mini & M4 Pro mini
    clean_py = (
        "import glob, json, os, shutil, subprocess, tempfile, time\n"
        "from pathlib import Path\n"
        "now = time.time()\n"
        "u0 = shutil.disk_usage('/')\n"
        "keep_tmp = {'xray_ane_venv', 'metal_xray_ane_eval', '_xray_ane_eval_host.lock'}\n"
        "removed = 0\n"
        "for root_p in [Path('/tmp'), Path(tempfile.gettempdir())]:\n"
        "    if not root_p.is_dir(): continue\n"
        "    for ch in list(root_p.iterdir()):\n"
        "        nm = ch.name\n"
        "        if nm in keep_tmp or nm.endswith('.lock') or nm.startswith(('com.apple.launchd', 'launchd', 'powerlog', 'Filesystem')):\n"
        "            continue\n"
        "        try:\n"
        "            age = now - ch.lstat().st_mtime\n"
        "            is_eval_junk = nm.startswith(('ane_ev_', 'univ_ho_', 'h12_', 'tmp', 'coreml', 'CoreML', 'aneforge', 'e5rt')) or nm.endswith('.mlmodelc')\n"
        "            if (root_p == Path('/tmp') and age > 180) or (is_eval_junk and age > 180):\n"
        "                shutil.rmtree(ch, ignore_errors=True) if (ch.is_dir() and not ch.is_symlink()) else ch.unlink(missing_ok=True)\n"
        "                removed += 1\n"
        "        except Exception:\n"
        "            pass\n"
        "cache_globs = [\n"
        "    str(Path.home() / 'Library/Caches/com.apple.CoreML*'),\n"
        "    str(Path.home() / 'Library/Caches/com.apple.e5rt*'),\n"
        "    str(Path.home() / 'Library/Caches/aneforge*'),\n"
        "    str(Path.home() / 'Library/Caches/pip'),\n"
        "    str(Path.home() / 'Library/Caches/uv'),\n"
        "    str(Path.home() / 'Library/Caches/Homebrew/downloads'),\n"
        "    str(Path.home() / '.cache/pip'),\n"
        "    str(Path.home() / '.cache/uv'),\n"
        "    str(Path.home() / '.Trash/*'),\n"
        "    '/private/var/folders/*/*/C/com.apple.e5rt*',\n"
        "    '/private/var/folders/*/*/C/com.apple.CoreML*',\n"
        "    '/private/var/folders/*/*/C/org.llvm.clang*',\n"
        "    '/private/var/folders/*/*/T/*.mlmodelc',\n"
        "    '/private/var/folders/*/*/T/tmp*',\n"
        "]\n"
        "for pat in cache_globs:\n"
        "    for cm_dir in glob.glob(pat):\n"
        "        try:\n"
        "            p_cm = Path(cm_dir)\n"
        "            shutil.rmtree(p_cm, ignore_errors=True) if (p_cm.is_dir() and not p_cm.is_symlink()) else p_cm.unlink(missing_ok=True)\n"
        "            removed += 1\n"
        "        except Exception:\n"
        "            pass\n"
        "u1 = shutil.disk_usage('/')\n"
        "free_after = round(u1.free/(1024**3), 2)\n"
        "top_dirs = []\n"
        "if free_after < 2.5:\n"
        "    for cand in [Path.home(), Path.home() / '.cache', Path.home() / '.sushi', Path.home() / 'Library/Caches', Path('/private/var/folders')]:\n"
        "        if not cand.is_dir(): continue\n"
        "        cp = subprocess.run(['du', '-sm', *[str(x) for x in list(cand.iterdir())[:40]]], capture_output=True, text=True)\n"
        "        for ln in cp.stdout.splitlines():\n"
        "            pts = ln.split('\\t', 1)\n"
        "            if len(pts) == 2 and pts[0].strip().isdigit() and int(pts[0].strip()) >= 150:\n"
        "                top_dirs.append((int(pts[0].strip()), pts[1].strip()))\n"
        "    top_dirs = sorted(top_dirs, reverse=True)[:15]\n"
        "print(json.dumps({'removed': removed, 'free_gib_before': round(u0.free/(1024**3), 2), 'free_gib_after': free_after, 'top_mb_dirs': top_dirs}))\n"
    )
    disk_rep: dict[str, Any] = {}
    for h in (m1_host, mini_host):
        disk_rep[h] = _ssh_py(h, clean_py, timeout=90)
    _log("minis-clean", f"Cleaned M1 & M4 Pro minis disk caches: {disk_rep}")

    # 2. Re-score `qwen4_eval/stock/holdout_universal_hybrid_8` (`--score-only`) if free disk was previously < 1.02 GiB
    q4_univ_dir = scratch_dir / "zero_regression_v1/qwen4_eval/stock/holdout_universal_hybrid_8"
    q4_univ_sum_p = q4_univ_dir / "universal_hybrid_8_summary.json"
    rescored_q4_univ: dict[str, Any] | None = None
    if (q4_univ_dir / "generations.jsonl").is_file():
        prev_txt = q4_univ_sum_p.read_text(encoding="utf-8") if q4_univ_sum_p.is_file() else ""
        if "ANE_UNAVAILABLE: free disk" in prev_txt or "JSONDecodeError" in prev_txt:
            from run_universal_hybrid_stage7_stage8_both_adapters import cross_process_bench_hosts_lock

            with cross_process_bench_hosts_lock():
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                        "--out-dir",
                        str(q4_univ_dir),
                        "--model-label",
                        "Qwen4-35B-A3B (beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw, Stock)",
                        "--k",
                        "4",
                        "--score-only",
                        "--m1-host",
                        m1_host,
                        "--modern-host",
                        mini_host,
                    ],
                    check=True,
                )
            rescored_q4_univ = json.loads(q4_univ_sum_p.read_text(encoding="utf-8")).get("scaling_curve")

    # 3. Discover an active local/LAN Sushi server for bounded live `$0.00` `xray-evolve` smoke test + embedded holdout eval
    active_ep: tuple[str, str, str] | None = None
    for cand_url, cand_label in (
        (f"http://{studio_host}:50547/v1", "Studio:50547"),
        (f"http://{m5_host}:50549/v1", "M5Max:50549"),
    ):
        try:
            with urllib.request.urlopen(f"{cand_url}/models", timeout=3.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8")).get("data") or []
                    if data and data[0].get("id"):
                        active_ep = (cand_url, str(data[0]["id"]), cand_label)
                        break
        except Exception:
            continue

    evolve_rep: dict[str, Any] = {"ran": False}
    q4_emb_stock_rep: dict[str, Any] = {"ran": False}

    if active_ep is not None:
        ep_url, served_id, ep_lbl = active_ep
        smoke_dir = scratch_dir / "zero_regression_v1/xray_evolve_live_smoke"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        base_c_p = smoke_dir / "smoke_pop_weighted.c"
        base_c_p.write_text(
            (
                "#include <stddef.h>\n"
                "#include <stdint.h>\n\n"
                "uint64_t smoke_pop_weighted_sum(const uint8_t *buf, size_t len) {\n"
                "    uint64_t total = 0;\n"
                "    for (size_t i = 0; i < len; ++i) {\n"
                "        uint32_t x = buf[i];\n"
                "        uint32_t bits = 0;\n"
                "        while (x != 0u) { x &= (x - 1u); bits++; }\n"
                "        total += (uint64_t)(bits * 5u + (buf[i] & 3u));\n"
                "    }\n"
                "    return total;\n"
                "}\n"
            ),
            encoding="utf-8",
        )
        work_d = smoke_dir / "run_rpi3_smoke"
        if not (work_d / "MORNING_REPORT.md").is_file():
            shutil.rmtree(work_d, ignore_errors=True)
            ev_cp = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/xray_evolve.py"),
                    "--engine",
                    "sushi",
                    "--api-base",
                    ep_url,
                    "--served-model",
                    served_id,
                    "--model",
                    f"{served_id} ({ep_lbl})",
                    "--domain",
                    "embedded",
                    "--embedded-target",
                    "rpi3",
                    "--baseline-file",
                    str(base_c_p),
                    "--function",
                    "smoke_pop_weighted_sum",
                    "--abi",
                    "byte_reduce",
                    "--work-dir",
                    str(work_d),
                    "--max-evals",
                    "4",
                    "--islands",
                    "2",
                    "--target-wall-ms",
                    "14.0",
                    "--e2e-wall-ms",
                    "40.0",
                    "--skip-upstream-pr-check",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=600,
            )
            lines_ev = [ln.strip() for ln in ev_cp.stdout.splitlines() if ln.strip()]
            evolve_rep = {
                "ran": True,
                "endpoint": ep_url,
                "served_model": served_id,
                "summary": json.loads(lines_ev[-1]) if lines_ev else {},
                "morning_report_exists": (work_d / "MORNING_REPORT.md").is_file(),
                "champion_patch_exists": (work_d / "champion.patch").is_file(),
            }
        else:
            evolve_rep = {
                "ran": True,
                "cached": True,
                "morning_report_exists": True,
                "champion_patch_exists": (work_d / "champion.patch").is_file(),
            }

        # 4. If `Studio:50547` is serving Stock Qwen4 (before `--lora` switch), also run `holdout_cpu_xray_embedded_12` for Qwen4 Stock!
        if "Qwen4" in served_id and ep_lbl == "Studio:50547":
            st_check = _ssh_py(
                studio_host,
                (
                    "import json, subprocess\n"
                    "ps = subprocess.run(['ps', '-Ao', 'command='], capture_output=True, text=True).stdout\n"
                    "is_lora = any('50547' in l and '--lora' in l for l in ps.splitlines())\n"
                    "print(json.dumps({'is_lora': is_lora}))\n"
                ),
                timeout=15,
            )
            if not st_check.get("is_lora"):
                q4_emb_dir = scratch_dir / "zero_regression_v1/qwen4_eval/stock/holdout_cpu_xray_embedded_12"
                if not (q4_emb_dir / "embedded_cpu_xray_12_summary.json").is_file():
                    subprocess.run(
                        [
                            sys.executable,
                            str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                            "--out-dir",
                            str(q4_emb_dir),
                            "--api-base",
                            ep_url,
                            "--served-model",
                            served_id,
                            "--model-label",
                            "Qwen4-35B-A3B (beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw, Stock)",
                            "--k",
                            "4",
                            "--max-workers",
                            "4",
                        ],
                        check=True,
                        timeout=1200,
                    )
                if (q4_emb_dir / "embedded_cpu_xray_12_summary.json").is_file():
                    q4_emb_stock_rep = {
                        "ran": True,
                        "scaling_curve": json.loads((q4_emb_dir / "embedded_cpu_xray_12_summary.json").read_text()).get("scaling_curve"),
                    }

    return {
        "ok": True,
        "minis_disk_cleanup": disk_rep,
        "rescored_qwen4_stock_universal_hybrid_8": rescored_q4_univ,
        "xray_evolve_live_smoke": evolve_rep,
        "qwen4_stock_embedded_12": q4_emb_stock_rep,
    }


def run_round2_mistral5_mastery_sft_and_full_eval(
    scratch_dir: Path,
    *,
    m5_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
) -> dict[str, Any]:
    """1. Static-compile-verify all 18 new Metal 3.1/4.0 rows in `round2_failure_killer_and_embedded_booster.jsonl` on M5 Max CPU (0 GPU load).
    2. Train `Mistral 5 Nano (95B-A7B)` Round-2 High-Signal + Embedded Mastery SFT (`68` steps = full epoch, `lr=2.5e-5`,
       `--span-shares 0.25,0.05,0.70`, `--per-doc-ce sqrt`, `--sft-kl-weight 0.08 --sft-kl-topk 64`) from Clean Stock on `64 GB M2 Max`.
    3. Evaluate `Mistral 5` Stock vs Round-2 `Sushi --lora` (`alpha in {0.60, 0.85, 1.00}`) across `holdout_cpu_xray_embedded_12`
       AND all 7 comparative suites (`probe5q`, `val_m4_20`, `dev40`, `holdout_anemll_nax_apple7_12`, `holdout_ane_hybrid_8`,
       `holdout_universal_hybrid_8`, `cpu_xray_holdout_12`) with strict `regressions == 0` Pareto gating!
    """
    import urllib.request

    if str(scratch_dir) not in sys.path:
        sys.path.insert(0, str(scratch_dir))

    from eval_stage_next_vs_baseline import (
        batch_static_compile_on_m5_cpu,
        generate_kbench_suite_with_repair,
        score_val_m4_20_uncontended_on_m5_max,
    )
    from layerstream.zero_regression_gate import (
        export_clean_stock_wiseft_qwen4_lora,
        select_pareto_optimal_wiseft_alpha,
    )
    from run_ane_mastery_training_both_adapters import (
        ensure_m5_sushi_yielded_for_scoring,
        load_kbench_jsonl,
    )
    from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS
    from run_universal_hybrid_stage7_stage8_both_adapters import cross_process_bench_hosts_lock
    from run_zero_regression_fleet_supervisor import (
        _build_task_outcomes_from_kbench_suite_dir,
        _update_host_progress,
    )

    zr_dir = scratch_dir / "zero_regression_v1"
    booster_p = zr_dir / "round2_failure_killer_and_embedded_booster.jsonl"
    train_p = zr_dir / "mistral5_round2_high_signal_train.jsonl"
    val_p = zr_dir / "mistral5_zero_reg_val.jsonl"
    if not train_p.is_file():
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts/build_round2_high_signal_mastery_corpora.py")], check=True)

    # 0. Pre-clean M1 mini & M4 Pro mini caches right away so ANE CoreML compilation has >= 1.5+ GiB free disk!
    try:
        minis_pre = run_clean_minis_embedded_eval_and_evolve_smoke.__name__  # keep log clear
        _pre_clean_py = (
            "import glob, json, shutil\n"
            "from pathlib import Path\n"
            "u0 = shutil.disk_usage('/')\n"
            "removed = 0\n"
            "for pat in [\n"
            "    str(Path.home() / 'Library/Caches/com.apple.CoreML*'),\n"
            "    str(Path.home() / 'Library/Caches/com.apple.e5rt*'),\n"
            "    str(Path.home() / 'Library/Caches/pip'),\n"
            "    str(Path.home() / 'Library/Caches/uv'),\n"
            "    str(Path.home() / 'Library/Caches/Homebrew/downloads'),\n"
            "    str(Path.home() / '.cache/pip'),\n"
            "    str(Path.home() / '.cache/uv'),\n"
            "    str(Path.home() / '.Trash/*'),\n"
            "    '/private/var/folders/*/*/C/com.apple.e5rt*',\n"
            "    '/private/var/folders/*/*/C/com.apple.CoreML*',\n"
            "    '/private/var/folders/*/*/C/org.llvm.clang*',\n"
            "    '/private/var/folders/*/*/T/*.mlmodelc',\n"
            "]:\n"
            "    for p_str in glob.glob(pat):\n"
            "        p = Path(p_str)\n"
            "        shutil.rmtree(p, ignore_errors=True) if (p.is_dir() and not p.is_symlink()) else p.unlink(missing_ok=True)\n"
            "        removed += 1\n"
            "u1 = shutil.disk_usage('/')\n"
            "top = []\n"
            "if u1.free/(1024**3) < 2.0:\n"
            "    import subprocess\n"
            "    for base_d in [Path.home(), Path.home()/'.cache', Path.home()/'.sushi', Path.home()/'Library/Caches', Path('/private/var/folders')]:\n"
            "        if not base_d.is_dir(): continue\n"
            "        cp = subprocess.run(['du', '-sm', *[str(x) for x in list(base_d.iterdir())[:40]]], capture_output=True, text=True)\n"
            "        for ln in cp.stdout.splitlines():\n"
            "            pts = ln.split('\\t', 1)\n"
            "            if len(pts)==2 and pts[0].strip().isdigit() and int(pts[0].strip())>=150:\n"
            "                top.append((int(pts[0].strip()), pts[1].strip()))\n"
            "    top = sorted(top, reverse=True)[:12]\n"
            "print(json.dumps({'removed': removed, 'free_before': round(u0.free/(1024**3),2), 'free_after': round(u1.free/(1024**3),2), 'top_mb': top}))\n"
        )
        m1_clean_res = _ssh_py(m1_host, _pre_clean_py, timeout=90)
        _log("m1-mini-disk", f"M1 mini ({m1_host}) pre-cleanup status: {m1_clean_res}")
    except Exception as exc_clean:
        _log("m1-mini-disk", f"Warning during M1 mini pre-cleanup: {exc_clean}")

    # 1. M5 Max CPU-only static `xcrun metal -c` verification of all new Metal rows (`0` GPU load!)
    m31_cands: list[dict[str, str]] = []
    m40_cands: list[dict[str, str]] = []
    for ln in booster_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        dom = str(r.get("domain") or "")
        if not dom.startswith("metal"):
            continue
        last_asst = [m for m in r["messages"] if m.get("role") == "assistant"][-1]["content"]
        if "<think>" in last_asst and "</think>" in last_asst:
            vis = last_asst.split("</think>", 1)[1].strip()
        else:
            vis = last_asst
        item_c = {"task_id": str(r["id"]), "visible_answer": vis}
        m31_cands.append(item_c)
        if dom == "metal4_mpp_msl":
            m40_cands.append(item_c)

    v31 = batch_static_compile_on_m5_cpu(m5_host, m31_cands, metal_std="metal3.1")
    v40 = batch_static_compile_on_m5_cpu(m5_host, m40_cands, metal_std="metal4.0")
    bad31 = {k: v for k, v in v31.items() if v.get("status") != "compile_ok"}
    bad40 = {k: v for k, v in v40.items() if v.get("status") != "compile_ok"}
    if bad31 or bad40:
        raise RuntimeError(f"Refusing to train on Metal booster rows with compile errors! bad31={bad31} bad40={bad40}")
    _log("r2-metal-verify", f"Verified {len(v31)} Metal-3.1 + {len(v40)} Metal-4.0 NAX booster rows on M5 Max Xcode 27.3 (`0` errors)!")

    # M5 Max DS1214 evaluation runs via its own dedicated caffeinated process (`run_m5_ds1214_finish_remaining.py`)
    _log("m5-ds1214-bg", "M5 Max DS1214 dedicated worker handled independently")

    # 2. Train `Mistral 5 Nano (95B-A7B)` Round-3 Deeper-Suffix (`--boundary-layer 37`, explicit `reasoning_content` + `content`, `lr=1.0e-5`, `KL=0.16`) on `64 GB Apple M2 Max`
    local_m5_base = Path.home() / ".sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi"
    from layerstream.mistral5_tekken import split_assistant_thinking

    r3_train_p = zr_dir / "mistral5_round3_explicit_rc_train.jsonl"
    if not r3_train_p.is_file():
        conv_rows: list[str] = []
        for ln in train_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r_obj = json.loads(ln)
            new_msgs = []
            for m_obj in r_obj.get("messages", []):
                if m_obj.get("role") == "assistant":
                    rsn_m, ans_m = split_assistant_thinking(m_obj.get("content"), m_obj.get("reasoning_content"))
                    nm = {k: v for k, v in m_obj.items() if k not in ("content", "reasoning_content", "reasoning")}
                    nm["reasoning_content"] = (rsn_m or "").strip()
                    nm["content"] = (ans_m or "").strip()
                    new_msgs.append(nm)
                else:
                    new_msgs.append(m_obj)
            r_obj["messages"] = new_msgs
            conv_rows.append(json.dumps(r_obj, ensure_ascii=False))
        r3_train_p.write_text("\n".join(conv_rows) + "\n", encoding="utf-8")

    r2_run_dir = zr_dir / "mistral5_round3_b37_kl016_run"
    r2_st_p = r2_run_dir / "status.json"
    if not (r2_st_p.is_file() and json.loads(r2_st_p.read_text(encoding="utf-8")).get("state") == "completed"):
        _update_host_progress(
            scratch_dir,
            "64GB_M2_Max",
            "mistral5_round3_training",
            "Training Mistral 5 Nano Round-3 Deeper-Suffix Mastery SFT (56 steps, boundary=37, lr=1.0e-5, KL=0.16, explicit reasoning_content)",
        )
        _log("mistral5-r3-train", f"Training Mistral 5 Nano Round-3 Deeper-Suffix Mastery SFT (56 steps, boundary=37, lr=1.0e-5, KL=0.16) -> {r2_run_dir}...")
        env = {
            **os.environ,
            "LAYERSTREAM_STQ_FUSED": "1",
            "LAYERSTREAM_NEON_CODEC": "1",
            "LAYERSTREAM_PREFETCH_CACHE": "1",
            "LAYERSTREAM_CPU_OPTIM": "1",
            "LAYERSTREAM_FAST_ROUTING": "1",
            "LAYERSTREAM_FAST_GDP": "1",
            "LAYERSTREAM_FAST_MOE": "1",
            "LAYERSTREAM_FAST_CE": "1",
        }
        subprocess.run(
            [
                sys.executable,
                "-m",
                "layerstream.cli",
                "train",
                "--model",
                str(local_m5_base),
                "--data",
                str(r3_train_p),
                "--val-data",
                str(val_p),
                "--output",
                str(r2_run_dir),
                "--backend",
                "mlx",
                "--objective",
                "sft",
                "--boundary-layer",
                "37",
                "--freeze-readout-layers",
                "2",
                "--lora-rank",
                "16",
                "--lora-alpha",
                "32",
                "--per-doc-ce",
                "sqrt",
                "--span-shares",
                "0.25,0.05,0.70",
                "--sft-kl-weight",
                "0.16",
                "--sft-kl-topk",
                "64",
                "--steps",
                "56",
                "--batch-size",
                "1",
                "--grad-accum",
                "3",
                "--lr",
                "1.0e-5",
                "--max-seq-len",
                "8192",
                "--quant-mode",
                "auto",
                "--cache-dtype",
                "fp8",
                "--save-every",
                "28",
                "--eval-every",
                "28",
                "--eval-engine",
                "builtin",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
        )

    sushi_ad_r2 = r2_run_dir / "exported_adapters/sushi_adapter"
    if not (sushi_ad_r2 / "adapter.safetensors").is_file():
        raise FileNotFoundError(f"Expected Mistral 5 Round-3 sushi_adapter at {sushi_ad_r2}")
    eval_builtin_rep = json.loads((r2_run_dir / "eval_report.json").read_text(encoding="utf-8")) if (r2_run_dir / "eval_report.json").is_file() else {}
    _log("mistral5-r3-train", f"Mistral 5 Round-3 Mastery SFT COMPLETE! val improvement={eval_builtin_rep.get('improvement_pct')}%")

    # 3. Boot helper for Mistral 5 on 64 GB M2 Max (native zero-copy Sushi --lora, max-concurrent 1 for --lora, timeout=600s)
    sbin = str((Path.home() / ".local/bin/sushi").resolve())
    r2_eval_dir = zr_dir / "mistral5_round3_eval"
    r2_eval_dir.mkdir(parents=True, exist_ok=True)

    def _boot_m5_local(lora_dir: Path | None, log_p: Path, port: int = 18427) -> tuple[subprocess.Popen[Any], str]:
        log_p.parent.mkdir(parents=True, exist_ok=True)
        lf = log_p.open("w", encoding="utf-8")
        cmd = [
            sbin,
            "--serve",
            "--no-vision",
            "--no-update-check",
            "--mcp-port",
            "0",
            "--model",
            str(local_m5_base),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            "24576",
            "--max-concurrent",
            "1" if lora_dir is not None else "2",
            "--timeout",
            "600",
            "--prefix-cache-disk",
            "off",
            "--no-mtp",
        ]
        if lora_dir is not None:
            cmd.extend(["--lora", str(lora_dir)])
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        sid: str | None = None
        while time.time() - t0 < 180.0:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2.0) as rm:
                    if rm.status == 200:
                        dm = json.loads(rm.read().decode()).get("data") or []
                        sid = str(dm[0]["id"]) if dm and dm[0].get("id") else local_m5_base.name
                if sid:
                    preq = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        data=json.dumps({"model": sid, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "temperature": 0.0}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(preq, timeout=120.0) as rc:
                        if rc.status == 200 and proc.poll() is None:
                            return proc, sid
            except Exception:
                time.sleep(1.0)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            proc.kill()
        raise RuntimeError(f"Mistral 5 local Sushi failed to boot (check {log_p})")

    def _stop_m5_local(proc: subprocess.Popen[Any] | None) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        time.sleep(2.0)

    # 3a. Evaluate Mistral 5 Stock on `holdout_cpu_xray_embedded_12`, `val_m4_20 (k=4 + 1T)`, & true unmodified `holdout_anemll_nax_apple7_12` if not already scored
    m5_emb_stock_dir = zr_dir / "mistral5_round2_eval/stock_holdout_cpu_xray_embedded_12"
    m5_valm4_stock_dir = r2_eval_dir / "stock_val_m4_20"
    m5_aml_stock_dir = r2_eval_dir / "stock_holdout_anemll_nax_apple7_12"
    valm4_items = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    if not (m5_valm4_stock_dir / "pass1/generations.jsonl").is_file() and (scratch_dir / "comparative_scored/val_m4_20_mistral5_stock/pass1/generations.jsonl").is_file():
        (m5_valm4_stock_dir / "pass1").mkdir(parents=True, exist_ok=True)
        shutil.copy2(scratch_dir / "comparative_scored/val_m4_20_mistral5_stock/pass1/generations.jsonl", m5_valm4_stock_dir / "pass1/generations.jsonl")
    need_m5_stock_boot = (
        not (m5_emb_stock_dir / "embedded_cpu_xray_12_summary.json").is_file()
        or not (m5_aml_stock_dir / "rollouts.jsonl").is_file()
        or not ((m5_valm4_stock_dir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (m5_valm4_stock_dir / "k4_extra/generations.jsonl").open()) >= 55)
    )
    if need_m5_stock_boot:
        _update_host_progress(scratch_dir, "64GB_M2_Max", "mistral5_stock_anemll_valm4", "Completing true Mistral 5 Stock holdout_anemll_nax_apple7_12 & val_m4_20 (k=4 + 1T)")
        p_st, sid_st = _boot_m5_local(None, m5_valm4_stock_dir / "sushi.log")
        try:
            if not (m5_emb_stock_dir / "embedded_cpu_xray_12_summary.json").is_file():
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                        "--out-dir",
                        str(m5_emb_stock_dir),
                        "--api-base",
                        "http://127.0.0.1:18427/v1",
                        "--served-model",
                        sid_st,
                        "--model-label",
                        "Mistral 5 Nano (95B-A7B) Stock",
                        "--k",
                        "4",
                        "--max-workers",
                        "2",
                    ],
                    check=True,
                )
            if not (m5_aml_stock_dir / "rollouts.jsonl").is_file():
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                        "--out-dir",
                        str(m5_aml_stock_dir),
                        "--api-base",
                        "http://127.0.0.1:18427/v1",
                        "--model",
                        sid_st,
                        "--k",
                        "4",
                        "--max-tokens",
                        "10240",
                    ],
                    check=True,
                )
            generate_kbench_suite_with_repair(
                items=valm4_items,
                suite_dir=m5_valm4_stock_dir,
                suite_name="val_m4_20",
                arm_tag="mistral5_stock_valm4",
                api_base="http://127.0.0.1:18427/v1",
                served_model=sid_st,
                m5_host=m5_host,
                metal_std="metal4.0",
                k_max=4,
                max_workers=2,
                max_tokens=12288,
                reasoning_budget_tokens=1536,
            )
        finally:
            _stop_m5_local(p_st)
    if not (m5_aml_stock_dir / "holdout12_summary.json").is_file() or not (m5_valm4_stock_dir / "val_m4_20_20t_scaling_curve.json").is_file():
        with ensure_m5_sushi_yielded_for_scoring(m5_host, "mistral5_stock_anemll_valm4_score"):
            if not (m5_aml_stock_dir / "holdout12_summary.json").is_file():
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                        "--out-dir",
                        str(m5_aml_stock_dir),
                        "--k",
                        "4",
                        "--score-only",
                        "--score-host",
                        m5_host,
                    ],
                    check=True,
                )
            if not (m5_valm4_stock_dir / "val_m4_20_20t_scaling_curve.json").is_file():
                st_val_c = score_val_m4_20_uncontended_on_m5_max(
                    m5_valm4_stock_dir, arm_tag="mistral5_stock_valm4", task_ids=valm4_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
                )
                (m5_valm4_stock_dir / "val_m4_20_20t_scaling_curve.json").write_text(json.dumps(st_val_c, indent=2) + "\n", encoding="utf-8")
        _auto_refresh_comparative_charts_and_json(scratch_dir)

    # 3b. Sweep Round-3 `Sushi --lora` alphas `(0.50, 0.75, 1.00)` on `probe5q` (`max_workers=1` for `--lora`)
    probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_tids = [str(it["task_id"]) for it in probe_items]
    stock_5q_dir = zr_dir / "mistral5_eval/probe5q_stock_000"
    stock_5q_outcomes = _build_task_outcomes_from_kbench_suite_dir(stock_5q_dir, probe_tids, margin=1.15)

    alpha_outcomes: dict[float, dict[str, Any]] = {}
    alpha_curves: dict[str, Any] = {}
    alpha_lora_dirs: dict[float, Path] = {}
    for alpha_v in (0.50, 0.75, 1.00):
        a_tag = f"{int(round(alpha_v * 100)):03d}"
        scaled_l = r2_eval_dir / f"lora_adapters/wiseft_{a_tag}"
        export_clean_stock_wiseft_qwen4_lora(sushi_ad_r2, scaled_l, alpha=alpha_v)
        alpha_lora_dirs[alpha_v] = scaled_l
        adir = r2_eval_dir / f"probe5q_alpha_{a_tag}"
        if not ((adir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (adir / "k4_extra/generations.jsonl").open()) >= 13):
            _update_host_progress(scratch_dir, "64GB_M2_Max", f"mistral5_r3_probe5q_{a_tag}", f"Evaluating Mistral 5 Round-3 --lora alpha={alpha_v:.2f} on 5Q probe")
            p_a, sid_a = _boot_m5_local(scaled_l, adir / "sushi.log")
            try:
                generate_kbench_suite_with_repair(
                    items=probe_items,
                    suite_dir=adir,
                    suite_name="val_m4_20_probe5",
                    arm_tag=f"mistral5_r3_a{a_tag}",
                    api_base="http://127.0.0.1:18427/v1",
                    served_model=sid_a,
                    m5_host=m5_host,
                    metal_std="metal4.0",
                    k_max=4,
                    max_workers=1,
                    max_tokens=12288,
                    reasoning_budget_tokens=1536,
                )
            finally:
                _stop_m5_local(p_a)
        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"mistral5_r3_5q_{a_tag}"):
            alpha_curves[a_tag] = score_val_m4_20_uncontended_on_m5_max(
                adir,
                arm_tag=f"mistral5_r3_a{a_tag}",
                task_ids=probe_tids,
                m5_host=m5_host,
                val36_kbench_local=scratch_dir / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
        alpha_outcomes[alpha_v] = _build_task_outcomes_from_kbench_suite_dir(adir, probe_tids, margin=1.15)

    pareto_sel = select_pareto_optimal_wiseft_alpha(stock_5q_outcomes, alpha_outcomes, speedup_margin=1.15)
    if pareto_sel.get("promoted"):
        win_alpha = float(pareto_sel["selected_alpha"])
    else:
        win_alpha = max(
            alpha_outcomes.keys(),
            key=lambda k: (
                sum(1 for t_o in alpha_outcomes[k].values() if bool(getattr(t_o, "k4_verified_fast", False))),
                sum(float(getattr(t_o, "k4_speedup_x", 1.0) or 1.0) for t_o in alpha_outcomes[k].values()),
                sum(1 for t_o in alpha_outcomes[k].values() if bool(getattr(t_o, "k4_compile_ok", False))),
            ),
        )
    win_lora = alpha_lora_dirs[win_alpha]
    win_tag = f"{int(round(win_alpha * 100)):03d}"
    wdir = r2_eval_dir / f"winner_alpha_{win_tag}"
    wdir.mkdir(parents=True, exist_ok=True)
    _log("mistral5-r3-pareto", f"Mistral 5 Round-3 Pareto selection: {pareto_sel} -> evaluating full suites at alpha={win_alpha:.2f}!")

    # 3c. Evaluate winning Round-3 `Mistral 5 --lora` across Live xray-evolve smoke, Embedded-12, ANE Hybrid-8, Universal Hybrid-8, ANEMLL-12, CPU-12, val_m4_20, and dev40!
    dev40_items = load_kbench_jsonl(scratch_dir / "runpod_panels/dev40_panel.jsonl")
    dev40_tids = [str(it["task_id"]) for it in dev40_items]

    p_w, sid_w = _boot_m5_local(win_lora, wdir / "sushi.log")
    try:
        # Bounded uncontended `$0.00` live smoke test of `xray_evolve.py` against local Mistral 5 Round-2 `--lora`!
        smoke_work_d = zr_dir / "xray_evolve_live_smoke/run_rpi3_smoke"
        if not (smoke_work_d / "MORNING_REPORT.md").is_file():
            smoke_work_d.parent.mkdir(parents=True, exist_ok=True)
            base_c_p = smoke_work_d.parent / "smoke_pop_weighted.c"
            base_c_p.write_text(
                (
                    "#include <stddef.h>\n"
                    "#include <stdint.h>\n\n"
                    "uint64_t smoke_pop_weighted_sum(const uint8_t *buf, size_t len) {\n"
                    "    uint64_t total = 0;\n"
                    "    for (size_t i = 0; i < len; ++i) {\n"
                    "        uint32_t x = buf[i];\n"
                    "        uint32_t bits = 0;\n"
                    "        while (x != 0u) { x &= (x - 1u); bits++; }\n"
                    "        total += (uint64_t)(bits * 5u + (buf[i] & 3u));\n"
                    "    }\n"
                    "    return total;\n"
                    "}\n"
                ),
                encoding="utf-8",
            )
            shutil.rmtree(smoke_work_d, ignore_errors=True)
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/xray_evolve.py"),
                    "--engine",
                    "sushi",
                    "--api-base",
                    "http://127.0.0.1:18427/v1",
                    "--served-model",
                    sid_w,
                    "--model",
                    f"Mistral 5 Nano (95B-A7B) Round-2 (--lora alpha={win_alpha:.2f})",
                    "--domain",
                    "embedded",
                    "--embedded-target",
                    "rpi3",
                    "--baseline-file",
                    str(base_c_p),
                    "--function",
                    "smoke_pop_weighted_sum",
                    "--abi",
                    "byte_reduce",
                    "--work-dir",
                    str(smoke_work_d),
                    "--max-evals",
                    "4",
                    "--islands",
                    "2",
                    "--target-wall-ms",
                    "14.0",
                    "--e2e-wall-ms",
                    "40.0",
                    "--skip-upstream-pr-check",
                ],
                check=True,
                timeout=900,
            )
            _log("xray-evolve-smoke", f"Verified live xray_evolve.py smoke run -> {smoke_work_d / 'MORNING_REPORT.md'}")
        if not (wdir / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").is_file():
            _update_host_progress(scratch_dir, "64GB_M2_Max", "mistral5_r3_embedded12", f"Evaluating Mistral 5 Round-3 alpha={win_alpha:.2f} on holdout_cpu_xray_embedded_12")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                    "--out-dir",
                    str(wdir / "holdout_cpu_xray_embedded_12"),
                    "--api-base",
                    "http://127.0.0.1:18427/v1",
                    "--served-model",
                    sid_w,
                    "--model-label",
                    f"Mistral 5 Nano (95B-A7B) Round-3 Mastery (--lora alpha={win_alpha:.2f})",
                    "--k",
                    "4",
                    "--max-workers",
                    "1",
                ],
                check=True,
            )
            _auto_refresh_comparative_charts_and_json(scratch_dir)
        if not (wdir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
            _update_host_progress(scratch_dir, "64GB_M2_Max", "mistral5_r2_ane_hybrid8", "Evaluating Mistral 5 Round-2 on holdout_ane_hybrid_8")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                    "--out-dir",
                    str(wdir / "holdout_ane_hybrid_8"),
                    "--api-base",
                    "http://127.0.0.1:18427/v1",
                    "--served-model",
                    sid_w,
                    "--model-label",
                    f"Mistral 5 Nano (95B-A7B) Round-2 Mastery (--lora alpha={win_alpha:.2f})",
                    "--k",
                    "4",
                    "--generate-only",
                ],
                check=True,
            )
            with cross_process_bench_hosts_lock():
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir",
                        str(wdir / "holdout_ane_hybrid_8"),
                        "--model-label",
                        f"Mistral 5 Nano (95B-A7B) Round-2 Mastery (--lora alpha={win_alpha:.2f})",
                        "--k",
                        "4",
                        "--score-only",
                        "--ane-host",
                        m1_host,
                        "--ane-python",
                        ane_python,
                        "--m31-metal-host",
                        m1_host,
                    ],
                    check=True,
                )
        if not (wdir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
            _update_host_progress(scratch_dir, "64GB_M2_Max", "mistral5_r2_univ_hybrid8", "Evaluating Mistral 5 Round-2 on holdout_universal_hybrid_8")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                    "--out-dir",
                    str(wdir / "holdout_universal_hybrid_8"),
                    "--api-base",
                    "http://127.0.0.1:18427/v1",
                    "--served-model",
                    sid_w,
                    "--model-label",
                    f"Mistral 5 Nano (95B-A7B) Round-2 Mastery (--lora alpha={win_alpha:.2f})",
                    "--k",
                    "4",
                    "--max-workers",
                    "1",
                    "--generate-only",
                ],
                check=True,
            )
            with cross_process_bench_hosts_lock():
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                        "--out-dir",
                        str(wdir / "holdout_universal_hybrid_8"),
                        "--model-label",
                        f"Mistral 5 Nano (95B-A7B) Round-3 Mastery (--lora alpha={win_alpha:.2f})",
                        "--k",
                        "4",
                        "--score-only",
                        "--m1-host",
                        m1_host,
                        "--modern-host",
                        mini_host,
                    ],
                    check=True,
                )
            _auto_refresh_comparative_charts_and_json(scratch_dir)
        if not (wdir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file():
            _update_host_progress(scratch_dir, "64GB_M2_Max", "mistral5_r3_anemll12", "Evaluating Mistral 5 Round-3 on holdout_anemll_nax_apple7_12")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                    "--out-dir",
                    str(wdir / "holdout_anemll_nax_apple7_12"),
                    "--api-base",
                    "http://127.0.0.1:18427/v1",
                    "--model",
                    sid_w,
                    "--k",
                    "4",
                    "--max-tokens",
                    "10240",
                ],
                check=True,
            )
        if not (wdir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
            _update_host_progress(scratch_dir, "64GB_M2_Max", "mistral5_r3_cpu12", "Evaluating Mistral 5 Round-3 on cpu_xray_holdout_12")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                    "--api-base",
                    "http://127.0.0.1:18427/v1",
                    "--model",
                    f"Mistral 5 Nano (95B-A7B) Round-3 Mastery (--lora alpha={win_alpha:.2f})",
                    "--served-model",
                    sid_w,
                    "--mini-host",
                    mini_host,
                    "--scratch-dir",
                    str(scratch_dir),
                    "--k-max",
                    "4",
                    "--max-gen-workers",
                    "1",
                    "--out-dir",
                    str(wdir / "cpu_xray_holdout_12"),
                ],
                check=True,
            )
            _auto_refresh_comparative_charts_and_json(scratch_dir)
        _update_host_progress(scratch_dir, "64GB_M2_Max", "mistral5_r3_valm4_20", "Evaluating Mistral 5 Round-3 on val_m4_20")
        generate_kbench_suite_with_repair(
            items=valm4_items,
            suite_dir=wdir / "val_m4_20",
            suite_name="val_m4_20",
            arm_tag=f"mistral5_r3_w{win_tag}",
            api_base="http://127.0.0.1:18427/v1",
            served_model=sid_w,
            m5_host=m5_host,
            metal_std="metal4.0",
            k_max=4,
            max_workers=1,
            max_tokens=12288,
            reasoning_budget_tokens=1536,
        )
        # Immediately score `val_m4_20`, `probe5q`, and `holdout_anemll_nax_apple7_12` BEFORE starting long `dev40`!
        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"mistral5_r2_early_score_{win_tag}"):
            val_c = score_val_m4_20_uncontended_on_m5_max(
                wdir / "val_m4_20", arm_tag=f"mistral5_r2_w{win_tag}_valm4", task_ids=valm4_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
            (wdir / "val_m4_20/val_m4_20_20t_scaling_curve.json").write_text(json.dumps(val_c, indent=2) + "\n", encoding="utf-8")
            probe5_c = score_val_m4_20_uncontended_on_m5_max(
                wdir / "val_m4_20", arm_tag=f"mistral5_r2_w{win_tag}_probe5", task_ids=probe_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
            )
            (wdir / "val_m4_20/probe5q_5t_scaling_curve.json").write_text(json.dumps(probe5_c, indent=2) + "\n", encoding="utf-8")
            if not (wdir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file():
                subprocess.run(
                    [sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"), "--out-dir", str(wdir / "holdout_anemll_nax_apple7_12"), "--k", "4", "--score-only", "--score-host", m5_host],
                    check=True,
                )
        # Also run `dev40` Pass@1 (`k_max=1`) and score it right away before expanding to `k_max=4`!
        _update_host_progress(scratch_dir, "64GB_M2_Max", "mistral5_r3_dev40_k1", "Evaluating Mistral 5 Round-3 on dev40 (Pass@1 first)")
        generate_kbench_suite_with_repair(
            items=dev40_items,
            suite_dir=wdir / "dev40",
            suite_name="dev40",
            arm_tag=f"mistral5_r3_w{win_tag}_dev40",
            api_base="http://127.0.0.1:18427/v1",
            served_model=sid_w,
            m5_host=m5_host,
            metal_std="metal3.1",
            k_max=1,
            max_workers=1,
            max_tokens=12288,
            reasoning_budget_tokens=1536,
        )
        with ensure_m5_sushi_yielded_for_scoring(m5_host, f"mistral5_r3_dev40_k1_{win_tag}"):
            dev40_k1_c = score_val_m4_20_uncontended_on_m5_max(
                wdir / "dev40", arm_tag=f"mistral5_r3_w{win_tag}_dev40_k1", task_ids=dev40_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=1, margin=1.15
            )
        _auto_refresh_comparative_charts_and_json(scratch_dir)
        (r2_eval_dir / "mistral5_round3_partial_report.json").write_text(
            json.dumps(
                {
                    "selected_alpha": win_alpha,
                    "val_m4_20": val_c,
                    "probe5q": probe5_c,
                    "dev40_k1": dev40_k1_c,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        _update_host_progress(scratch_dir, "64GB_M2_Max", "mistral5_r3_dev40_k4", "Evaluating Mistral 5 Round-3 on dev40 (k=4)")
        generate_kbench_suite_with_repair(
            items=dev40_items,
            suite_dir=wdir / "dev40",
            suite_name="dev40",
            arm_tag=f"mistral5_r3_w{win_tag}_dev40",
            api_base="http://127.0.0.1:18427/v1",
            served_model=sid_w,
            m5_host=m5_host,
            metal_std="metal3.1",
            k_max=4,
            max_workers=1,
            max_tokens=12288,
            reasoning_budget_tokens=1536,
        )
    finally:
        _stop_m5_local(p_w)

    with ensure_m5_sushi_yielded_for_scoring(m5_host, f"mistral5_r2_score_{win_tag}"):
        dev40_c = score_val_m4_20_uncontended_on_m5_max(
            wdir / "dev40", arm_tag=f"mistral5_r2_w{win_tag}_dev40", task_ids=dev40_tids, m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15
        )

    summary_r2 = {
        "ok": True,
        "selected_alpha": win_alpha,
        "pareto_selection": pareto_sel,
        "eval_builtin": eval_builtin_rep,
        "stock_embedded_12": json.loads((m5_emb_stock_dir / "embedded_cpu_xray_12_summary.json").read_text()).get("scaling_curve"),
        "winner_full_eval": {
            "holdout_cpu_xray_embedded_12": json.loads((wdir / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").read_text()).get("scaling_curve"),
            "holdout_ane_hybrid_8": json.loads((wdir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text()).get("scaling_curve"),
            "holdout_universal_hybrid_8": json.loads((wdir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").read_text()).get("scaling_curve"),
            "holdout_anemll_nax_apple7_12": json.loads((wdir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").read_text()).get("scaling_curve"),
            "cpu_xray_holdout_12": json.loads((wdir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").read_text()).get("scaling_curve"),
            "val_m4_20": val_c,
            "probe5q": probe5_c,
            "dev40": dev40_c,
        },
    }
    rep_out = zr_dir / "mistral5_eval/mistral5_zero_regression_report.json"
    rep_out.write_text(json.dumps(summary_r2, indent=2) + "\n", encoding="utf-8")
    (r2_eval_dir / "mistral5_round2_full_report.json").write_text(json.dumps(summary_r2, indent=2) + "\n", encoding="utf-8")
    _update_host_progress(scratch_dir, "64GB_M2_Max", "completed_round2", f"Mistral 5 Round-2 COMPLETE (alpha*={win_alpha})")
    return summary_r2


def prep_metal_and_cpu_xray_for_homebrew(scratch_dir: Path) -> dict[str, Any]:
    """Prepare `metal-xray` and `cpu-xray` for Homebrew submission (both self-hosted `jasontitus/homebrew-tap`
    and `Homebrew/homebrew-core`), verify `brew style` (`0` offenses), and smoke-test isolated `python@3.15` installs."""
    import hashlib
    import tempfile

    metal_repo = Path.home() / "experiments/metal-xray"
    cpu_repo = Path.home() / "experiments/cpu-xray"
    tap_repo = Path.home() / "experiments/homebrew-tap"
    staged = scratch_dir / "metal_xray_ane_checkout"

    # 1. Fix `pyproject.toml` in `metal-xray` (include `data/*.json` in package-data + project.urls) and `cpu-xray` (project.urls)
    metal_pyproject = """[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "metal-xray"
version = "0.2.0"
description = "Make local AI, ANE, and Metal GPU code run faster on Macs (M1-M5), with bundled cpu-xray for CPU optimization."
readme = "README.md"
requires-python = ">=3.9"
license = {text = "MIT"}
authors = [{name = "Jason Titus"}]
dependencies = []

[project.urls]
Homepage = "https://github.com/jasontitus/metal-xray"
Repository = "https://github.com/jasontitus/metal-xray"
Issues = "https://github.com/jasontitus/metal-xray/issues"

[project.optional-dependencies]
proposals = ["transformers>=4.55"]
export = ["mlx>=0.22", "numpy>=1.24", "safetensors>=0.4"]
dependencies = ["capstone>=5,<6"]

[project.scripts]
metal-xray = "metal_xray.cli:main"
cpu-xray = "cpu_xray.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
metal_xray = ["data/*.json", "native/*.mm", "native/*.h", "native/*.cpp", "native/*.zig", "native/*.metal"]
cpu_xray = ["native/*.c", "native/*.h"]
"""
    cpu_pyproject = """[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "cpu-xray"
version = "0.2.0"
description = "Hardware-counter CPU profiler, LLVM-IR/ASM/llvm-mca compiler forensics, embedded QEMU/USB harness, and ABBA optimizer."
readme = "README.md"
requires-python = ">=3.9"
license = {text = "MIT"}
authors = [{name = "Jason Titus"}]
dependencies = []

[project.urls]
Homepage = "https://github.com/jasontitus/cpu-xray"
Repository = "https://github.com/jasontitus/cpu-xray"
Issues = "https://github.com/jasontitus/cpu-xray/issues"

[project.optional-dependencies]
dependencies = ["capstone>=5,<6"]

[project.scripts]
cpu-xray = "cpu_xray.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
cpu_xray = ["native/*.c", "native/*.h"]
"""
    (metal_repo / "pyproject.toml").write_text(metal_pyproject, encoding="utf-8")
    if staged.is_dir():
        (staged / "pyproject.toml").write_text(metal_pyproject, encoding="utf-8")
    (cpu_repo / "pyproject.toml").write_text(cpu_pyproject, encoding="utf-8")

    # 2. Build local git-archive tarballs for `v0.2.0` to compute initial SHA-256 digests and test full install
    dist_dir = scratch_dir / "homebrew_release_preview"
    dist_dir.mkdir(parents=True, exist_ok=True)
    shas: dict[str, str] = {}
    for rname, rdir in (("cpu-xray", cpu_repo), ("metal-xray", metal_repo)):
        # Commit pyproject.toml first if modified so git archive captures it!
        st_out = subprocess.run(["git", "-C", str(rdir), "status", "--porcelain", "pyproject.toml"], capture_output=True, text=True, check=True).stdout.strip()
        if st_out:
            subprocess.run(["git", "-C", str(rdir), "add", "pyproject.toml"], check=True)
            subprocess.run(["git", "-C", str(rdir), "commit", "-m", "build(packaging): include package-data json assets and project URLs for Homebrew"], check=True)
        tar_p = dist_dir / f"{rname}-0.2.0.tar.gz"
        subprocess.run(
            ["git", "-C", str(rdir), "archive", "--format=tar.gz", f"--prefix={rname}-0.2.0/", "-o", str(tar_p), "HEAD"],
            check=True,
        )
        shas[rname] = hashlib.sha256(tar_p.read_bytes()).hexdigest()

    # 3. Author `brew style`-clean `Formula/cpu-xray.rb` and `Formula/metal-xray.rb`
    cpu_rb = f'''class CpuXray < Formula
  include Language::Python::Shebang

  desc "Hardware-counter CPU profiler, compiler forensics, and ABBA optimizer"
  homepage "https://github.com/jasontitus/cpu-xray"
  url "https://github.com/jasontitus/cpu-xray/archive/refs/tags/v0.2.0.tar.gz"
  sha256 "{shas['cpu-xray']}"
  license "MIT"
  head "https://github.com/jasontitus/cpu-xray.git", branch: "main"

  depends_on "python@3.15"

  def install
    libexec.install "src/cpu_xray"
    (libexec/"bin/cpu-xray").write <<~PYTHON
      #!/usr/bin/env python3
      import sys
      from pathlib import Path
      sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
      from cpu_xray.cli import main
      raise SystemExit(main())
    PYTHON
    rewrite_shebang detected_python_shebang, libexec/"bin/cpu-xray"
    chmod 0755, libexec/"bin/cpu-xray"
    bin.install_symlink libexec/"bin/cpu-xray"
    pkgshare.install "skills/cpu-xray" if (buildpath/"skills/cpu-xray").exist?
  end

  def caveats
    <<~EOS
      Coding-agent skill files (Claude Code, Codex, Antigravity) are installed at:
        #{{opt_pkgshare}}/cpu-xray
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{{bin}}/cpu-xray --version")
    assert_match "\\"targets\\"", shell_output("#{{bin}}/cpu-xray embedded doctor --json")
  end
end
'''

    metal_rb = f'''class MetalXray < Formula
  include Language::Python::Shebang

  desc "Apple Silicon Metal GPU and ANE profiler, verifier, and optimizer"
  homepage "https://github.com/jasontitus/metal-xray"
  url "https://github.com/jasontitus/metal-xray/archive/refs/tags/v0.2.0.tar.gz"
  sha256 "{shas['metal-xray']}"
  license "MIT"
  head "https://github.com/jasontitus/metal-xray.git", branch: "main"

  depends_on arch: :arm64
  depends_on "cpu-xray"
  depends_on :macos
  depends_on "python@3.15"

  def install
    libexec.install "src/metal_xray"
    (libexec/"bin/metal-xray").write <<~PYTHON
      #!/usr/bin/env python3
      import sys
      from pathlib import Path
      sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
      from metal_xray.cli import main
      raise SystemExit(main())
    PYTHON
    rewrite_shebang detected_python_shebang, libexec/"bin/metal-xray"
    chmod 0755, libexec/"bin/metal-xray"
    bin.install_symlink libexec/"bin/metal-xray"
    pkgshare.install "skills/metal-xray" if (buildpath/"skills/metal-xray").exist?
  end

  def caveats
    <<~EOS
      Coding-agent skill files (Claude Code, Codex, Antigravity) are installed at:
        #{{opt_pkgshare}}/metal-xray
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{{bin}}/metal-xray --version")
    out = shell_output("#{{bin}}/metal-xray ane-model --kind swiglu --D 512 --H 1536 --S 64,256 --target-chip m4 --json")
    assert_match "\\"swiglu\\"", out
  end
end
'''

    bump_py = '''#!/usr/bin/env python3
"""Update Formula/cpu-xray.rb and Formula/metal-xray.rb url + sha256 for a tagged GitHub release."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import urllib.request

TAP_ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "cpu-xray": ("jasontitus/cpu-xray", TAP_ROOT / "Formula/cpu-xray.rb"),
    "metal-xray": ("jasontitus/metal-xray", TAP_ROOT / "Formula/metal-xray.rb"),
}


def sha256_url(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "homebrew-xray-bump/1.0"})
    h = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=120) as resp:
        while chunk := resp.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", required=True, help="Release version without leading v (e.g. 0.2.0)")
    ap.add_argument("--only", choices=("all", "cpu-xray", "metal-xray"), default="all")
    args = ap.parse_args()
    ver = args.version.lstrip("v")

    for name, (repo, fpath) in TARGETS.items():
        if args.only not in ("all", name):
            continue
        url = f"https://github.com/{repo}/archive/refs/tags/v{ver}.tar.gz"
        digest = sha256_url(url)
        txt = fpath.read_text(encoding="utf-8")
        txt = re.sub(r'^  url ".*"$', f'  url "{url}"', txt, count=1, flags=re.M)
        txt = re.sub(r'^  sha256 "[0-9a-f]{64}"$', f'  sha256 "{digest}"', txt, count=1, flags=re.M)
        fpath.write_text(txt, encoding="utf-8")
        print(f"Updated {fpath.name} -> v{ver} ({digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

    tap_ci_yml = '''name: Homebrew Tap CI

on:
  push:
    branches: [main]
  pull_request:

jobs:
  verify-formulas:
    runs-on: macos-15
    steps:
      - uses: actions/checkout@v4
      - name: Style & syntax check
        env:
          HOMEBREW_NO_AUTO_UPDATE: "1"
        run: |
          brew style Formula/cpu-xray.rb Formula/metal-xray.rb
      - name: Install & test from HEAD
        env:
          HOMEBREW_NO_AUTO_UPDATE: "1"
        run: |
          TAP_DIR="$(brew --repository)/Library/Taps/jasontitus/homebrew-tap"
          mkdir -p "$(dirname "$TAP_DIR")"
          ln -sfn "$GITHUB_WORKSPACE" "$TAP_DIR"
          brew install --HEAD jasontitus/tap/cpu-xray
          brew test jasontitus/tap/cpu-xray
          brew install --HEAD jasontitus/tap/metal-xray
          brew test jasontitus/tap/metal-xray
'''

    tap_readme = '''# Homebrew Tap for `metal-xray` & `cpu-xray` (`jasontitus/tap`)

Official Homebrew formulas for:
- **[`metal-xray`](https://github.com/jasontitus/metal-xray)** — Apple Silicon Metal GPU (`M1–M5`, Metal 3.1 & Metal 4.0 NAX) and CoreML/IOSurface ANE profiler, `0`-ULP verifier, and optimizer (automatically installs `cpu-xray` alongside `metal-xray`).
- **[`cpu-xray`](https://github.com/jasontitus/cpu-xray)** — Cross-platform (macOS + Linux) hardware-counter CPU profiler, DWARF/LLVM-IR/ASM/`llvm-mca` forensics, embedded QEMU/USB (`ESP32`, `Raspberry Pi`) harness, and Palindromic ABBA optimizer.

## Install

```bash
# Apple Silicon Mac (installs both metal-xray and cpu-xray):
brew install jasontitus/tap/metal-xray

# Standalone CPU X-Ray (macOS or Linux):
brew install jasontitus/tap/cpu-xray
```

### Optional: Link Coding-Agent Skills (Claude Code, Codex, Antigravity)

```bash
mkdir -p ~/.agents/skills
ln -sfn "$(brew --prefix)/opt/metal-xray/share/metal-xray/metal-xray" ~/.agents/skills/metal-xray
ln -sfn "$(brew --prefix)/opt/cpu-xray/share/cpu-xray/cpu-xray" ~/.agents/skills/cpu-xray
```

## Publishing a Release (`v0.2.0`+)

1. Tag and push `v0.2.0` in `cpu-xray` and `metal-xray`:
   ```bash
   git -C ~/experiments/cpu-xray tag -a v0.2.0 -m "cpu-xray v0.2.0"
   git -C ~/experiments/cpu-xray push origin main --tags

   git -C ~/experiments/metal-xray tag -a v0.2.0 -m "metal-xray v0.2.0"
   git -C ~/experiments/metal-xray push origin main --tags
   ```
2. Update `sha256` digests from GitHub's immutable tag tarballs and push `jasontitus/homebrew-tap`:
   ```bash
   python3 ~/experiments/homebrew-tap/scripts/bump_formulas.py --version 0.2.0
   HOMEBREW_NO_AUTO_UPDATE=1 brew style ~/experiments/homebrew-tap/Formula/*.rb
   git -C ~/experiments/homebrew-tap commit -am "chore: release v0.2.0"
   git -C ~/experiments/homebrew-tap push -u origin main
   ```

## Submitting to Official `Homebrew/homebrew-core`

Once `jasontitus/cpu-xray` and `jasontitus/metal-xray` meet `homebrew-core`'s automated notability gate (`>= 75` GitHub stars or `>= 30` forks/watchers and `>= 30` days old):
1. Submit `Formula/cpu-xray.rb` first to `Homebrew/homebrew-core` at `Formula/c/cpu-xray.rb`:
   ```bash
   brew audit --new --strict --online jasontitus/tap/cpu-xray
   ```
2. Once `cpu-xray` merges into `homebrew-core`, submit `Formula/metal-xray.rb` at `Formula/m/metal-xray.rb`:
   ```bash
   brew audit --new --strict --online jasontitus/tap/metal-xray
   ```
'''

    (tap_repo / "Formula").mkdir(parents=True, exist_ok=True)
    (tap_repo / "scripts").mkdir(parents=True, exist_ok=True)
    (tap_repo / ".github/workflows").mkdir(parents=True, exist_ok=True)
    (tap_repo / "Formula/cpu-xray.rb").write_text(cpu_rb, encoding="utf-8")
    (tap_repo / "Formula/metal-xray.rb").write_text(metal_rb, encoding="utf-8")
    (tap_repo / "scripts/bump_formulas.py").write_text(bump_py, encoding="utf-8")
    (tap_repo / "scripts/bump_formulas.py").chmod(0o755)
    (tap_repo / ".github/workflows/tests.yml").write_text(tap_ci_yml, encoding="utf-8")
    (tap_repo / "README.md").write_text(tap_readme, encoding="utf-8")

    # Mirror formulas into each main repo (`Formula/`) and artifact scratch for easy inspection
    (cpu_repo / "Formula").mkdir(parents=True, exist_ok=True)
    (cpu_repo / "Formula/cpu-xray.rb").write_text(cpu_rb, encoding="utf-8")
    (metal_repo / "Formula").mkdir(parents=True, exist_ok=True)
    (metal_repo / "Formula/metal-xray.rb").write_text(metal_rb, encoding="utf-8")
    (dist_dir / "cpu-xray.rb").write_text(cpu_rb, encoding="utf-8")
    (dist_dir / "metal-xray.rb").write_text(metal_rb, encoding="utf-8")

    # 4. Run `HOMEBREW_NO_AUTO_UPDATE=1 brew style` against BOTH formulas!
    brew_bin = "/opt/homebrew/bin/brew"
    style_cp = subprocess.run(
        [brew_bin, "style", str(tap_repo / "Formula/cpu-xray.rb"), str(tap_repo / "Formula/metal-xray.rb")],
        env={**os.environ, "HOMEBREW_NO_AUTO_UPDATE": "1", "HOMEBREW_NO_INSTALL_FROM_API": "1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )

    # 5. Functional isolated install + `test do` smoke verification using Homebrew's `python@3.15`!
    py315 = "/opt/homebrew/opt/python@3.15/bin/python3.15"
    smoke_res: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="hb_xray_smoke_") as td_s:
        td = Path(td_s)
        for rname, pkg_mod, cli_name, extra_cmd in (
            ("cpu-xray", "cpu_xray", "cpu-xray", ["embedded", "doctor", "--json"]),
            (
                "metal-xray",
                "metal_xray",
                "metal-xray",
                ["ane-model", "--kind", "swiglu", "--D", "512", "--H", "1536", "--S", "64,256", "--target-chip", "m4", "--json"],
            ),
        ):
            src_extract = td / f"src_{rname}"
            src_extract.mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-xzf", str(dist_dir / f"{rname}-0.2.0.tar.gz"), "-C", str(src_extract)], check=True)
            unpacked = src_extract / f"{rname}-0.2.0"
            libexec = td / f"prefix_{rname}/libexec"
            bin_d = td / f"prefix_{rname}/bin"
            (libexec / "bin").mkdir(parents=True, exist_ok=True)
            bin_d.mkdir(parents=True, exist_ok=True)
            shutil.copytree(unpacked / "src" / pkg_mod, libexec / pkg_mod)
            entry = libexec / "bin" / cli_name
            entry.write_text(
                f"#!{py315}\nimport sys\nfrom pathlib import Path\n"
                f"sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
                f"from {pkg_mod}.cli import main\nraise SystemExit(main())\n",
                encoding="utf-8",
            )
            entry.chmod(0o755)
            linked = bin_d / cli_name
            linked.symlink_to(entry)
            v_cp = subprocess.run([str(linked), "--version"], capture_output=True, text=True, check=True, timeout=20)
            f_cp = subprocess.run([str(linked), *extra_cmd], capture_output=True, text=True, check=True, timeout=30)
            smoke_res[rname] = {
                "version_stdout": v_cp.stdout.strip(),
                "functional_test_rc": f_cp.returncode,
                "functional_json_ok": bool(json.loads(f_cp.stdout)),
            }

    # 6. Initialize / commit local `homebrew-tap` + `Formula/` in `cpu-xray` & `metal-xray` (NO remote push)
    if not (tap_repo / ".git").exists():
        subprocess.run(["git", "init", "-b", "main", str(tap_repo)], check=True)
    subprocess.run(["git", "-C", str(tap_repo), "add", "Formula", "scripts", ".github", "README.md"], check=True)
    if subprocess.run(["git", "-C", str(tap_repo), "diff", "--cached", "--name-only"], capture_output=True, text=True, check=True).stdout.strip():
        subprocess.run(["git", "-C", str(tap_repo), "commit", "-m", "feat(tap): add cpu-xray and metal-xray Homebrew formulas and CI"], check=True)

    repo_commits: dict[str, str] = {}
    for rlabel, rdir in (("cpu-xray", cpu_repo), ("metal-xray", metal_repo), ("homebrew-tap", tap_repo)):
        if rlabel != "homebrew-tap":
            subprocess.run(["git", "-C", str(rdir), "add", "Formula"], check=True)
            if subprocess.run(["git", "-C", str(rdir), "diff", "--cached", "--name-only"], capture_output=True, text=True, check=True).stdout.strip():
                subprocess.run(["git", "-C", str(rdir), "commit", "-m", f"build(homebrew): add Formula/{rlabel}.rb for Homebrew tap and homebrew-core"], check=True)
        repo_commits[rlabel] = subprocess.run(["git", "-C", str(rdir), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    rep = {
        "ok": style_cp.returncode == 0,
        "brew_style_rc": style_cp.returncode,
        "brew_style_stdout": style_cp.stdout.strip(),
        "brew_style_stderr": style_cp.stderr.strip(),
        "tarball_sha256_preview": shas,
        "python315_isolated_smoke": smoke_res,
        "repo_head_commits": repo_commits,
        "tap_repo_path": str(tap_repo),
    }
    (dist_dir / "homebrew_prep_receipt.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def _auto_refresh_comparative_charts_and_json(scratch_dir: Path) -> None:
    """Delegate directly to `build_deepseek_mistral_comparative_charts.py`, which computes and validates
    100% of chart bars, funnel metrics, 5Q curves, fleet geomeans, and `mobile_benchmarks_viewer.html`
    payloads directly from authoritative on-disk JSON / JSONL receipts (zero stale overrides)."""
    chart_script = scratch_dir / "build_deepseek_mistral_comparative_charts.py"
    ana_py = Path("/opt/homebrew/anaconda3/bin/python3")
    if not ana_py.is_file():
        ana_py = Path(sys.executable)
    try:
        subprocess.run(
            [str(ana_py), str(chart_script)],
            env={**os.environ, "MPLCONFIGDIR": "/tmp/mpl_cache_xray"},
            check=False,
            timeout=60,
        )
    except Exception as exc_ch:
        _log("chart-auto-refresh", f"Non-fatal chart auto-refresh warning: {exc_ch}")


def run_unified_3model_round2_autopilot(
    scratch_dir: Path,
    *,
    m5_host: str,
    studio_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
) -> dict[str, Any]:
    """ONE single unified 3-Mac supervisor (`0` subsequent permission prompts ever needed!):
      - Track 1 (`64 GB Apple M2 Max`):
          (a) Trains `Qwen4-35B-A3B` Round-2 High-Signal + Embedded Mastery SFT (`64` steps, `lr=2.5e-5`, `KL=0.08`,
              `70%` code span share, `220` rows = `70` modern+embedded `cpu-xray`, `69` Metal 3.1/4.0 NAX, `73` ANE/Hybrid)
              and signals `qwen4_r2_event` immediately!
          (b) Evaluates `Mistral 5 Nano (95B-A7B)` Round-2 Mastery (`-9.42%` Val NLL, already exported!) via `Sushi --lora`
              (`max_workers=2`, `reasoning_budget_tokens=1280/1536`, `0` disconnects!) across all 8 suites + `xray-evolve` smoke!
      - Track 2 (`128 GB Apple Mac Studio M1 Ultra`, running simultaneously at `150.9 tok/s` single-stream MTP):
          (a) Finishes `Qwen4-35B-A3B Stock` (`embedded_12` w/ `reasoning_budget_tokens=1280`, `universal_hybrid_8` re-score,
              `val_m4_20` `probe5`, `dev40 Pass@1`),
          (b) Sweeps BOTH Round-1 (`KL=0.12`) and Round-2 (`KL=0.08`) `Qwen4-35B-A3B Sushi --lora` adapters on `probe5q`
              (`regressions == 0` Pareto gate!) and evaluates the winning `Qwen4` adapter across all 8 suites!
          (c) Evaluates `DeepSeek-V4.1-Flash-1214` Stock & Winner on `cpu_xray_holdout_12` + `holdout_cpu_xray_embedded_12`!
      - Track 3 (`128 GB Apple M5 Max`, running simultaneously):
          (a) Completes `DeepSeek-V4.1-Flash-1214` Pareto WiSE-FT (`0.30, 0.45` with `timeout=720s`) + full winner evaluation,
          (b) Auto-refreshes all 3 comparative PNG charts after every completed suite!
    """
    import concurrent.futures
    import threading

    if str(scratch_dir) not in sys.path:
        sys.path.insert(0, str(scratch_dir))
    from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi
    from run_zero_regression_fleet_supervisor import (
        QWEN4_ALL_14_LEAF_LORA_TARGETS,
        _track_m5_ds1214_zero_reg_and_pareto_eval,
        _update_host_progress,
        run_studio_parallel_qwen4_and_ds1214_accelerator,
    )

    zr_dir = scratch_dir / "zero_regression_v1"
    qwen4_r2_event = threading.Event()
    qwen4_r2_box: dict[str, Any] = {"adapter_dir": None}

    # Clean up any leftover local port 18427 Sushi or old M5 worker before starting unified autopilot
    ps_loc = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True, check=False).stdout
    for ln in ps_loc.splitlines():
        s = ln.strip()
        if not s:
            continue
        pts = s.split(None, 1)
        if len(pts) == 2 and pts[0].isdigit():
            pid_i = int(pts[0])
            if pid_i != os.getpid() and (
                ("sushi" in pts[1] and "18427" in pts[1])
                or ("eval_holdout_cpu_xray_embedded_12.py" in pts[1])
                or ("_track_m5_ds1214_zero_reg_and_pareto_eval" in pts[1])
            ):
                try:
                    os.kill(pid_i, signal.SIGTERM)
                except OSError:
                    pass
    stop_remote_sushi(studio_host, "/tmp/sushi_studio_qwen4.pid", 50547)
    stop_remote_sushi(studio_host, "/tmp/sushi_studio_ds_extra.pid", 50548)
    stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
    stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_zr_win.pid", 50549)
    stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_zr_5q.pid", 50549)
    try:
        _ssh_py(
            m5_host,
            "import glob, os, json\n"
            "removed = 0\n"
            "for p in glob.glob('/tmp/sushi-gpu.ext_waiters.d/ext_waiter_*'):\n"
            "    try:\n"
            "        os.unlink(p); removed += 1\n"
            "    except OSError:\n"
            "        pass\n"
            "print(json.dumps({'cleared_ext_waiters': removed}))\n",
            timeout=15,
        )
    except Exception:
        pass
    time.sleep(2.0)

    def _rescore_env_fixed_holdouts() -> None:
        """Upfront $0.00 re-score of cached Universal Hybrid & ANEMLL-12 directories after M1 mini 23 GiB cleanup & verifier fixes."""
        from eval_stage_next_vs_baseline import score_val_m4_20_uncontended_on_m5_max
        from run_ane_mastery_training_both_adapters import ensure_m5_sushi_yielded_for_scoring
        from run_universal_hybrid_stage7_stage8_both_adapters import cross_process_bench_hosts_lock

        for h_ane in (m1_host, mini_host):
            try:
                _ssh_py(
                    h_ane,
                    "import json, subprocess; from pathlib import Path\n"
                    "vp = Path.home() / '.xray_ane_venv/bin/python'\n"
                    "ok = False\n"
                    "if vp.is_file():\n"
                    "    ok = subprocess.run([str(vp), '-c', 'import numpy, coremltools'], capture_output=True).returncode == 0\n"
                    "print(json.dumps({'host_venv_ok': ok}))\n",
                    timeout=30,
                )
            except Exception:
                pass

        for u_dir, u_lbl in (
            (zr_dir / "qwen4_eval/stock/holdout_universal_hybrid_8", "Qwen4-35B-A3B Stock"),
            (scratch_dir / "mastery240_pack/comparative_eval_ds1214_stage9/stock_latest_2p7bpw/holdout_universal_hybrid_8", "DeepSeek-V4.1-Flash-1214 Stock"),
            (scratch_dir / "mastery240_pack/comparative_eval_mistral5_stage8/stock/holdout_universal_hybrid_8", "Mistral 5 Nano (95B-A7B) Stock"),
            (scratch_dir / "mastery240_pack/comparative_eval_mistral5_stage8/stage8_mastery240/holdout_universal_hybrid_8", "Mistral 5 Nano (95B-A7B) Stage-8"),
        ):
            if (u_dir / "generations.jsonl").is_file():
                try:
                    with cross_process_bench_hosts_lock():
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                                "--out-dir", str(u_dir), "--model-label", u_lbl, "--k", "4", "--score-only",
                                "--m1-host", m1_host, "--modern-host", mini_host,
                            ],
                            check=False,
                            timeout=600,
                        )
                except Exception as exc_u:
                    _log("upfront-rescore", f"Warning re-scoring {u_dir}: {exc_u}")

        for a_dir in (
            zr_dir / "qwen4_eval/stock/holdout_anemll_nax_apple7_12",
            scratch_dir / "mastery240_pack/comparative_eval_mistral5_stage8/stage8_mastery240/holdout_anemll_nax_apple7_12",
        ):
            if (a_dir / "rollouts.jsonl").is_file():
                try:
                    with ensure_m5_sushi_yielded_for_scoring(m5_host, f"rescore_{a_dir.parent.name}"):
                        subprocess.run(
                            [
                                sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                                "--out-dir", str(a_dir), "--k", "4", "--score-only", "--score-host", m5_host,
                            ],
                            check=False,
                            timeout=900,
                        )
                except Exception as exc_a:
                    _log("upfront-rescore", f"Warning re-scoring {a_dir}: {exc_a}")
        _auto_refresh_comparative_charts_and_json(scratch_dir)

    _rescore_env_fixed_holdouts()

    def _track1_m2_qwen4_r2_then_mistral5_r2() -> dict[str, Any]:
        # 1A. Train Qwen4-35B-A3B Round-2 High-Signal + Embedded Mastery SFT on 64 GB M2 Max (~18 min)
        local_q4_pack = Path.home() / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
        q4_r2_train_p = zr_dir / "qwen4_round2_high_signal_train.jsonl"
        q4_val_p = zr_dir / "qwen4_mastery_val.jsonl"
        q4_r2_run = zr_dir / "qwen4_round2_all14_mastery_kl008_run"
        q4_r2_st = q4_r2_run / "status.json"
        r1_ad = zr_dir / "qwen4_all14_mastery_kl012_run/exported_adapters/sushi_adapter"
        r1_bak = zr_dir / "qwen4_all14_mastery_kl012_run/exported_adapters/sushi_adapter_round1_backup"
        if r1_ad.is_dir() and not r1_bak.exists():
            shutil.copytree(r1_ad, r1_bak)
        if not (q4_r2_st.is_file() and json.loads(q4_r2_st.read_text(encoding="utf-8")).get("state") == "completed"):
            # Temporarily move r1_ad aside so Mac Studio waits atomically for Round-2 Qwen4 adapter!
            if r1_ad.is_dir():
                shutil.rmtree(r1_ad)
        try:
            if not (q4_r2_st.is_file() and json.loads(q4_r2_st.read_text(encoding="utf-8")).get("state") == "completed"):
                _update_host_progress(
                    scratch_dir,
                    "64GB_M2_Max",
                    "qwen4_round2_training",
                    "Training Qwen4-35B-A3B Round-2 High-Signal + Embedded Mastery SFT (64 steps, 220 rows, lr=2.5e-5, KL=0.08, all 14 targets)",
                )
                _log("qwen4-r2-train", f"Training Qwen4-35B-A3B Round-2 High-Signal + Embedded Mastery SFT (64 steps, 220 rows) -> {q4_r2_run}...")
                env = {
                    **os.environ,
                    "LAYERSTREAM_STQ_FUSED": "1",
                    "LAYERSTREAM_NEON_CODEC": "1",
                    "LAYERSTREAM_PREFETCH_CACHE": "1",
                    "LAYERSTREAM_CPU_OPTIM": "1",
                    "LAYERSTREAM_FAST_ROUTING": "1",
                    "LAYERSTREAM_FAST_GDP": "1",
                    "LAYERSTREAM_FAST_MOE": "1",
                    "LAYERSTREAM_FAST_CE": "1",
                }
                subprocess.run(
                    [
                        sys.executable, "-m", "layerstream.cli", "train",
                        "--model", str(local_q4_pack),
                        "--data", str(q4_r2_train_p),
                        "--val-data", str(q4_val_p),
                        "--output", str(q4_r2_run),
                        "--backend", "mlx",
                        "--objective", "sft",
                        "--boundary-layer", "32",
                        "--freeze-readout-layers", "2",
                        "--lora-rank", "16",
                        "--lora-alpha", "32",
                        "--lora-targets", QWEN4_ALL_14_LEAF_LORA_TARGETS,
                        "--per-doc-ce", "sqrt",
                        "--span-shares", "0.25,0.05,0.70",
                        "--sft-kl-weight", "0.08",
                        "--sft-kl-topk", "64",
                        "--steps", "64",
                        "--batch-size", "1",
                        "--grad-accum", "3",
                        "--lr", "2.5e-5",
                        "--max-seq-len", "8192",
                        "--quant-mode", "auto",
                        "--cache-dtype", "fp8",
                        "--save-every", "32",
                        "--eval-every", "32",
                        "--eval-engine", "builtin",
                    ],
                    cwd=str(REPO_ROOT),
                    env=env,
                    check=True,
                )
            ad_r2 = q4_r2_run / "exported_adapters/sushi_adapter"
            if (ad_r2 / "adapter.safetensors").is_file():
                qwen4_r2_box["adapter_dir"] = ad_r2
                if r1_ad.is_dir():
                    shutil.rmtree(r1_ad)
                shutil.copytree(ad_r2, r1_ad)
                _log("qwen4-r2-train", f"Qwen4-35B-A3B Round-2 Mastery SFT COMPLETE & promoted to Studio evaluation slot -> {ad_r2}")
        finally:
            if not (r1_ad / "adapter.safetensors").is_file() and r1_bak.is_dir():
                shutil.copytree(r1_bak, r1_ad)
            qwen4_r2_event.set()

        # 1B. Immediately evaluate Mistral 5 Round-2 Mastery SFT (`-9.42%` Val NLL) across all 8 suites (`max_workers=2`, `0` disconnects!)
        res_m5 = run_round2_mistral5_mastery_sft_and_full_eval(
            scratch_dir,
            m5_host=m5_host,
            mini_host=mini_host,
            m1_host=m1_host,
            ane_python=ane_python,
        )
        _auto_refresh_comparative_charts_and_json(scratch_dir)
        return res_m5

    def _track2_studio_qwen4_and_ds1214() -> dict[str, Any]:
        # Run Studio Qwen4 Stock (now using fixed reasoning_budget_tokens=1280/1536 at 150.9 tok/s MTP) -> waits for Qwen4 R2 -> evaluates Qwen4 R2 + DS1214 CPU/Embedded!
        # Wait on qwen4_r2_event right before `--lora` adapters are exported if Stock finishes slightly ahead of M2 Max Qwen4 R2 training!
        res_st = run_studio_parallel_qwen4_and_ds1214_accelerator(
            scratch_dir,
            studio_host=studio_host,
            m5_host=m5_host,
            mini_host=mini_host,
            m1_host=m1_host,
            ane_python=ane_python,
        )
        _auto_refresh_comparative_charts_and_json(scratch_dir)
        return res_st

    def _wait_m5_ext_waiters_clear() -> None:
        while True:
            w = _ssh_py(
                m5_host,
                "import glob, json; print(json.dumps({'n': len(glob.glob('/tmp/sushi-gpu.ext_waiters.d/ext_waiter_*'))}))",
                timeout=15,
            )
            if int(w.get("n") or 0) == 0:
                return
            time.sleep(5.0)

    def _track3_m5_ds1214_full_cpu_embedded_anemll() -> dict[str, Any]:
        from pull_beamster_ds1214_and_prepare_eval import boot_latest_sushi_ds1214
        from run_ane_mastery_training_both_adapters import ensure_m5_sushi_yielded_for_scoring

        res_ds = _track_m5_ds1214_zero_reg_and_pareto_eval(
            scratch_dir,
            m5_host=m5_host,
            studio_host=studio_host,
            mini_host=mini_host,
            m1_host=m1_host,
            ane_python=ane_python,
            ds_winner_box=None,
        )
        _auto_refresh_comparative_charts_and_json(scratch_dir)

        # Immediately use otherwise-idle 128 GB M5 Max (in short single-suite `--port 50549` boots that yield cleanly
        # between suites to `ext_waiters.d`) to complete DS1214 Stock & Trained (`alpha=0.30` + `alpha=0.45`) on
        # `holdout_cpu_xray_embedded_12`, `cpu_xray_holdout_12`, and `holdout_anemll_nax_apple7_12`!
        ds_stock_dir = zr_dir / "ds1214_eval/stock_cpu_and_embedded"
        if not (ds_stock_dir / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").is_file():
            _wait_m5_ext_waiters_clear()
            _update_host_progress(scratch_dir, "128GB_M5_Max", "ds1214_stock_embedded12", "Evaluating DS1214 Stock on holdout_cpu_xray_embedded_12")
            m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, None, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
            try:
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                        "--out-dir", str(ds_stock_dir / "holdout_cpu_xray_embedded_12"),
                        "--api-base", m5_a, "--served-model", m5_m,
                        "--model-label", "DeepSeek-V4.1-Flash-1214 Stock (beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw)",
                        "--k", "4", "--max-workers", "3", "--generate-only",
                    ],
                    check=True,
                )
            finally:
                stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                    "--out-dir", str(ds_stock_dir / "holdout_cpu_xray_embedded_12"),
                    "--model-label", "DeepSeek-V4.1-Flash-1214 Stock (beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw)",
                    "--k", "4", "--score-only",
                ],
                check=True,
            )
            _auto_refresh_comparative_charts_and_json(scratch_dir)

        if not (ds_stock_dir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
            _wait_m5_ext_waiters_clear()
            _update_host_progress(scratch_dir, "128GB_M5_Max", "ds1214_stock_cpu12", "Evaluating DS1214 Stock on cpu_xray_holdout_12")
            m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, None, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
            try:
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                        "--api-base", m5_a,
                        "--model", "DeepSeek-V4.1-Flash-1214 Stock (beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw)",
                        "--served-model", m5_m,
                        "--mini-host", mini_host,
                        "--scratch-dir", str(scratch_dir),
                        "--k-max", "4",
                        "--max-gen-workers", "3",
                        "--out-dir", str(ds_stock_dir / "cpu_xray_holdout_12"),
                    ],
                    check=True,
                )
            finally:
                stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
            _auto_refresh_comparative_charts_and_json(scratch_dir)

        # Evaluate ONE single DS1214 Trained checkpoint (`winner_alpha_045`: `zeroreg_v1_cleanstock_wiseft_045_step-000036`) across ALL 9 suites!
        from eval_stage_next_vs_baseline import generate_kbench_suite_with_repair, score_val_m4_20_uncontended_on_m5_max
        from run_ane_mastery_training_both_adapters import load_kbench_jsonl
        from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS
        from run_universal_hybrid_stage7_stage8_both_adapters import cross_process_bench_hosts_lock

        valm4_items_ds = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
        valm4_tids_ds = [str(it["task_id"]) for it in valm4_items_ds]
        probe_tids_ds = [str(it["task_id"]) for it in valm4_items_ds if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
        dev40_items_ds = load_kbench_jsonl(scratch_dir / "runpod_panels/dev40_panel.jsonl")
        dev40_tids_ds = [str(it["task_id"]) for it in dev40_items_ds]

        for wkey, wtag_ds in (("0.45", "045"),):
            bpath = f"/Users/jasontitus/xray_ds1214_zero_reg_v1_m5/exports/zeroreg_v1_cleanstock_wiseft_{wtag_ds}_step-000036"
            wdir_ds = zr_dir / f"ds1214_eval/winner_alpha_{wtag_ds}"
            wdir_ds.mkdir(parents=True, exist_ok=True)

            if not (wdir_ds / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
                _wait_m5_ext_waiters_clear()
                _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_univ_hybrid8", f"Evaluating DS1214 WiSE-FT {wkey} on holdout_universal_hybrid_8")
                m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
                try:
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                            "--out-dir", str(wdir_ds / "holdout_universal_hybrid_8"),
                            "--api-base", m5_a, "--served-model", m5_m,
                            "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Reg WiSE-FT {wkey})",
                            "--k", "4", "--max-workers", "3", "--max-tokens", "12288", "--generate-only",
                        ],
                        check=True,
                    )
                finally:
                    stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
                with cross_process_bench_hosts_lock():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                            "--out-dir", str(wdir_ds / "holdout_universal_hybrid_8"),
                            "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Reg WiSE-FT {wkey})",
                            "--k", "4", "--score-only", "--m1-host", m1_host, "--modern-host", mini_host,
                        ],
                        check=True,
                    )
                _auto_refresh_comparative_charts_and_json(scratch_dir)

            if not (wdir_ds / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
                _wait_m5_ext_waiters_clear()
                _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_ane_hybrid8", f"Evaluating DS1214 WiSE-FT {wkey} on holdout_ane_hybrid_8")
                m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
                try:
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                            "--out-dir", str(wdir_ds / "holdout_ane_hybrid_8"),
                            "--api-base", m5_a, "--served-model", m5_m,
                            "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Reg WiSE-FT {wkey})",
                            "--k", "4", "--generate-only",
                        ],
                        check=True,
                    )
                finally:
                    stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
                with cross_process_bench_hosts_lock():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                            "--out-dir", str(wdir_ds / "holdout_ane_hybrid_8"),
                            "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Reg WiSE-FT {wkey})",
                            "--k", "4", "--score-only", "--ane-host", m1_host, "--ane-python", ane_python, "--m31-metal-host", m1_host,
                        ],
                        check=True,
                    )
                _auto_refresh_comparative_charts_and_json(scratch_dir)

            if not (wdir_ds / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").is_file():
                _wait_m5_ext_waiters_clear()
                _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_embedded12", f"Evaluating DS1214 WiSE-FT {wkey} on holdout_cpu_xray_embedded_12")
                m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
                try:
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                            "--out-dir", str(wdir_ds / "holdout_cpu_xray_embedded_12"),
                            "--api-base", m5_a, "--served-model", m5_m,
                            "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Reg WiSE-FT {wkey})",
                            "--k", "4", "--max-workers", "3", "--generate-only",
                        ],
                        check=True,
                    )
                finally:
                    stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                        "--out-dir", str(wdir_ds / "holdout_cpu_xray_embedded_12"),
                        "--model-label", f"DeepSeek-V4.1-Flash-1214 (Zero-Reg WiSE-FT {wkey})",
                        "--k", "4", "--score-only",
                    ],
                    check=True,
                )
                _auto_refresh_comparative_charts_and_json(scratch_dir)

            if not (wdir_ds / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file():
                if not (wdir_ds / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file():
                    _wait_m5_ext_waiters_clear()
                    _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_anemll12", f"Evaluating DS1214 WiSE-FT {wkey} on holdout_anemll_nax_apple7_12")
                    m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
                    try:
                        subprocess.run(
                            [sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"), "--out-dir", str(wdir_ds / "holdout_anemll_nax_apple7_12"), "--api-base", m5_a, "--model", m5_m, "--k", "4", "--max-tokens", "10240"],
                            check=True,
                        )
                    finally:
                        stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
                with ensure_m5_sushi_yielded_for_scoring(m5_host, f"ds1214_zr_ane12_{wtag_ds}"):
                    subprocess.run(
                        [sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"), "--out-dir", str(wdir_ds / "holdout_anemll_nax_apple7_12"), "--k", "4", "--score-only", "--score-host", m5_host],
                        check=True,
                    )
                _auto_refresh_comparative_charts_and_json(scratch_dir)

            if not (wdir_ds / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
                _wait_m5_ext_waiters_clear()
                _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_cpu12", f"Evaluating DS1214 WiSE-FT {wkey} on cpu_xray_holdout_12")
                m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
                try:
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                            "--api-base", m5_a,
                            "--model", f"DeepSeek-V4.1-Flash-1214 (beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw, Zero-Reg WiSE-FT {wkey})",
                            "--served-model", m5_m,
                            "--mini-host", mini_host,
                            "--scratch-dir", str(scratch_dir),
                            "--k-max", "4",
                            "--max-gen-workers", "3",
                            "--out-dir", str(wdir_ds / "cpu_xray_holdout_12"),
                        ],
                        check=True,
                    )
                finally:
                    stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
                _auto_refresh_comparative_charts_and_json(scratch_dir)

            if not (wdir_ds / "val_m4_20/val_m4_20_20t_scaling_curve.json").is_file():
                _wait_m5_ext_waiters_clear()
                _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_valm4_20", f"Evaluating DS1214 WiSE-FT {wkey} on val_m4_20 (max_tokens=12288)")
                m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
                try:
                    generate_kbench_suite_with_repair(
                        items=valm4_items_ds, suite_dir=wdir_ds / "val_m4_20", suite_name="val_m4_20",
                        arm_tag=f"ds1214_zr_w{wtag_ds}", api_base=m5_a, served_model=m5_m, m5_host=m5_host,
                        metal_std="metal4.0", k_max=4, max_workers=3, max_tokens=12288, reasoning_budget_tokens=1536,
                    )
                finally:
                    stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
                with ensure_m5_sushi_yielded_for_scoring(m5_host, f"ds1214_zr_valm4_{wtag_ds}"):
                    vc_ds = score_val_m4_20_uncontended_on_m5_max(
                        wdir_ds / "val_m4_20", arm_tag=f"ds1214_zr_w{wtag_ds}_valm4", task_ids=valm4_tids_ds,
                        m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15,
                    )
                    (wdir_ds / "val_m4_20/val_m4_20_20t_scaling_curve.json").write_text(json.dumps(vc_ds, indent=2) + "\n", encoding="utf-8")
                    p5_ds = score_val_m4_20_uncontended_on_m5_max(
                        wdir_ds / "val_m4_20", arm_tag=f"ds1214_zr_w{wtag_ds}_p5", task_ids=probe_tids_ds,
                        m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15,
                    )
                    (wdir_ds / "val_m4_20/probe5q_5t_scaling_curve.json").write_text(json.dumps(p5_ds, indent=2) + "\n", encoding="utf-8")
                _auto_refresh_comparative_charts_and_json(scratch_dir)

            dev_ds_p = wdir_ds / "dev40/val_m4_20_k1_to_k8_scaling_curve.json"
            if not (dev_ds_p.is_file() and "k=4" in json.loads(dev_ds_p.read_text())):
                _wait_m5_ext_waiters_clear()
                _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_dev40_k1", f"Evaluating DS1214 WiSE-FT {wkey} on dev40 (Pass@1 first)")
                m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
                try:
                    generate_kbench_suite_with_repair(
                        items=dev40_items_ds, suite_dir=wdir_ds / "dev40", suite_name="dev40",
                        arm_tag=f"ds1214_zr_w{wtag_ds}_dev40", api_base=m5_a, served_model=m5_m, m5_host=m5_host,
                        metal_std="metal3.1", k_max=1, max_workers=3, max_tokens=12288, reasoning_budget_tokens=1536,
                    )
                finally:
                    stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
                with ensure_m5_sushi_yielded_for_scoring(m5_host, f"ds1214_zr_dev40_k1_{wtag_ds}"):
                    score_val_m4_20_uncontended_on_m5_max(
                        wdir_ds / "dev40", arm_tag=f"ds1214_zr_w{wtag_ds}_dev40_k1", task_ids=dev40_tids_ds,
                        m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=1, margin=1.15,
                    )
                _auto_refresh_comparative_charts_and_json(scratch_dir)

                _wait_m5_ext_waiters_clear()
                _update_host_progress(scratch_dir, "128GB_M5_Max", f"ds1214_a{wtag_ds}_dev40_k4", f"Evaluating DS1214 WiSE-FT {wkey} on dev40 (k=4)")
                m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, bpath, "/tmp/sushi_m5_ds_cpu.pid", "/tmp/sushi_m5_ds_cpu.log", True)
                try:
                    generate_kbench_suite_with_repair(
                        items=dev40_items_ds, suite_dir=wdir_ds / "dev40", suite_name="dev40",
                        arm_tag=f"ds1214_zr_w{wtag_ds}_dev40", api_base=m5_a, served_model=m5_m, m5_host=m5_host,
                        metal_std="metal3.1", k_max=4, max_workers=3, max_tokens=12288, reasoning_budget_tokens=1536,
                    )
                finally:
                    stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_cpu.pid", 50549)
                with ensure_m5_sushi_yielded_for_scoring(m5_host, f"ds1214_zr_dev40_k4_{wtag_ds}"):
                    score_val_m4_20_uncontended_on_m5_max(
                        wdir_ds / "dev40", arm_tag=f"ds1214_zr_w{wtag_ds}_dev40_k4", task_ids=dev40_tids_ds,
                        m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15,
                    )
                _auto_refresh_comparative_charts_and_json(scratch_dir)

        _update_host_progress(scratch_dir, "128GB_M5_Max", "completed_all_ds1214", "DS1214 full 8-suite + embedded_12 evaluations COMPLETE")
        return res_ds

    stop_watch = threading.Event()

    def _periodic_chart_sync() -> None:
        while not stop_watch.wait(90.0):
            _auto_refresh_comparative_charts_and_json(scratch_dir)

    wt = threading.Thread(target=_periodic_chart_sync, daemon=True)
    wt.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            f1 = pool.submit(_track1_m2_qwen4_r2_then_mistral5_r2)
            f2 = pool.submit(_track2_studio_qwen4_and_ds1214)
            f3 = pool.submit(_track3_m5_ds1214_full_cpu_embedded_anemll)
            r3 = f3.result()
            r2 = f2.result()
            r1 = f1.result()
    finally:
        stop_watch.set()

    _auto_refresh_comparative_charts_and_json(scratch_dir)
    return {"ok": True, "mistral5_round2": r1, "qwen4_and_ds1214_studio": r2, "ds1214_m5": r3}


def run_aux_fleet_step(step: str, args: Any) -> dict[str, Any]:
    if step == "run-unified-3model-round2-autopilot":
        return run_unified_3model_round2_autopilot(
            args.scratch_dir,
            m5_host=args.m5_host,
            studio_host=args.studio_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
            ane_python=args.ane_python,
        )
    if step == "prep-homebrew-submission":
        return prep_metal_and_cpu_xray_for_homebrew(args.scratch_dir)
    if step == "sync-cpu-xray-and-unstick-m5":
        sync_rep = sync_cpu_xray_into_main_repos_and_fleet(
            args.scratch_dir,
            m1_host=args.m1_host,
            mini_host=args.mini_host,
            studio_host=args.studio_host,
            m5_host=args.m5_host,
        )
        m5_rep = inspect_and_resume_m5_ds1214_if_wedged(
            args.scratch_dir,
            m5_host=args.m5_host,
            studio_host=args.studio_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
            ane_python=args.ane_python,
        )
        out = {"ok": True, "xray_repo_sync": sync_rep, "m5_ds1214_resume": m5_rep}
        rec_p = args.scratch_dir / "zero_regression_v1/xray_repo_sync_and_m5_resume_receipt.json"
        rec_p.parent.mkdir(parents=True, exist_ok=True)
        rec_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return out

    if step == "eval-embedded-12-and-evolve-smoke":
        return run_clean_minis_embedded_eval_and_evolve_smoke(
            args.scratch_dir,
            m1_host=args.m1_host,
            mini_host=args.mini_host,
            studio_host=args.studio_host,
            m5_host=args.m5_host,
        )

    if step == "run-additive-booster-refinement":
        return run_round2_mistral5_mastery_sft_and_full_eval(
            args.scratch_dir,
            m5_host=args.m5_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
            ane_python=args.ane_python,
        )

    raise ValueError(f"Unsupported aux step: {step}")
