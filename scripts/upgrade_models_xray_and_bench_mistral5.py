#!/usr/bin/env python3
"""Fleet Sync, LayerStream PR #3 Merge, 3-Mac Mistral 5 Nano (95B-A7B) Throughput Benchmark,
and DeepSeek-V4.1-Flash-1214 + Mistral 5 Nano Model & metal-xray v2.1 Accuracy Upgrades (`$0.00` Local Fleet Only).

Steps (`--upgrade-and-bench-step`):
  1. `sync-fleet-and-merge`:
     - Safely backs up local edits and merges `LayerStream` PR #3 (`origin/main` `789f7c4`) into `~/experiments/layerstream`,
       preserving local additions (`pyproject.toml`, `deployment.py`, `trainer.py`, `mistral5_backend.py`, `xray_ir.py`, scripts),
       verifying `py_compile` + `pytest`, and syncing `layerstream` to `128 GB Apple M5 Max`.
     - Syncs verified `metal-xray` v2.1 (`scratch/metal_xray_ane_checkout`) into `~/experiments/metal-xray` (with backup)
       and across `8 GB M1` mini, `24 GB M4 Pro` mini, `128 GB Mac Studio M1 Ultra`, and `128 GB Apple M5 Max`.
     - Builds & installs `Sushi 2.0.0-preview3 + PR #1604` (`fix/mistral5-gdp-tg-cap`, `864ea59`) across `M5 Max` (`nax on`),
       `Mac Studio M1 Ultra` (`Apple7`), and `M2 Max` (`Apple8`) so `Mistral 5 Nano` has 0 `ThreadGroupTooLarge` GDP retries.
     - Checks SSD disk headroom (`df -Pk` / `shutil.disk_usage`) on `128 GB Mac Studio M1 Ultra` and `128 GB Apple M5 Max`
       and exact byte size of `beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi` on `64 GB Apple M2 Max`.
  2. `bench-mistral5`:
     - Copies `beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi` (`~47.6 GiB`) over local LAN `rsync` (`$0.00` cloud spend)
       to `128 GB Mac Studio M1 Ultra` and `128 GB Apple M5 Max` ONLY when `>= 20 GiB` free SSD headroom remains afterward.
     - Runs matched, uncontended `sushi bench` (`Code 4k,16k MTP ON`, `Prose 4k MTP ON`, and `Code 4k Plain --no-mtp`)
       across `128 GB Mac Studio M1 Ultra` (`100%` RAM-resident, `800 GB/s`), `128 GB Apple M5 Max` (`100%` RAM-resident,
       `546 GB/s`, `40-core NAX on`), and `64 GB Apple M2 Max` (`--weight-budget-gb 24` streamed MoE reference).
  3. `upgrade-and-eval-models`:
     - Exports clean-Stock-anchored `WiSE-FT alpha = 0.30` for `DeepSeek-V4.1-Flash-1214` (`beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw`)
       on `128 GB Apple M5 Max` (eliminating pre-2.7bpw Stage-7 donor dilution) + folds clean-Stock `WiSE-FT alpha = 0.45`
       for `Mistral 5 Nano (95B-A7B)` (`beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi`), serving 100% RAM-resident on `128 GB Mac Studio`!
     - Evaluates `Stock` vs upgraded adapters with `metal-xray` v2.1 (`repair_msl_candidate_against_baseline` +
       `build_metal4_repair_coach` + `build_ane_repair_coach` + dual-model routing `METAL_XRAY_METAL_MODEL` / `METAL_XRAY_ANE_MODEL`)
       across `val_m4_20`, `holdout_anemll_nax_apple7_12`, `holdout_ane_hybrid_8`, `holdout_universal_hybrid_8`, and live
       single-Mac `metal-xray ane-suggest` (`this-machine` & `universal`).
"""
from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _log(tag: str, msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] [{tag}] {msg}", flush=True)


def _ssh_py(host: str, py_code: str, *, stdin_text: str = "", timeout: int = 300, use_ml_venv: bool = False) -> dict[str, Any]:
    b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
    py_sel = (
        'PY=""; for c in "$HOME/experiments/inkling-adaptive-loop/.venv/bin/python" "$HOME/experiments/layerstream/.venv/bin/python" /opt/homebrew/bin/python3 python3; do '
        'if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi; done; '
        if use_ml_venv
        else 'PY=python3; '
    )
    cp = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f'{py_sel}"$PY" -c \'import base64; exec(base64.b64decode("{b64}").decode())\''],
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"_ssh_py({host}) exited {cp.returncode}:\nSTDERR:\n{cp.stderr[-1500:]}\nSTDOUT:\n{cp.stdout[-800:]}")
    lines = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1]) if lines else {}


def _find_local_mistral5_pack() -> Path:
    from prepare_and_verify_sushi_gdp_tg_pr import _find_local_mistral5_pack as _find
    p = _find()
    if p and Path(p).is_dir():
        return Path(p).resolve()
    for cand in (
        Path.home() / ".sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi",
        Path.home() / ".sushi/models/beamster--NemoChonk-Nano-95B-A7B-Preview-Sushi",
        Path.home() / ".sushi/models/NemoChonk-Nano-95B-A7B-Preview-Sushi",
    ):
        if cand.is_dir():
            return cand.resolve()
    raise FileNotFoundError("Could not locate local NemoChonk-Nano-95B-A7B-Preview-Sushi pack on M2 Max")


def merge_layerstream_pr3_and_verify(scratch_dir: Path, m5_host: str) -> dict[str, Any]:
    bak_dir = scratch_dir / "layerstream_pre_pr3_merge_backup"
    bak_dir.mkdir(parents=True, exist_ok=True)

    head_before = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    origin_main = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "origin/main"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    anc_cp = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", "origin/main", "HEAD"],
        capture_output=True, text=True,
    )
    already_merged = anc_cp.returncode == 0

    modified_tracked = [
        ln[3:].strip()
        for ln in subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout.splitlines()
        if ln and not ln.startswith("??")
    ]
    for rel in modified_tracked:
        src_f = REPO_ROOT / rel
        if src_f.is_file():
            dst_f = bak_dir / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)

    if not already_merged:
        _log("pr3-merge", f"Merging origin/main ({origin_main[:9]}) into LayerStream (HEAD={head_before[:9]})...")
        stashed = False
        if modified_tracked:
            st_cp = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "stash", "push", "-m", "pre-pr3-merge-local-edits"],
                capture_output=True, text=True, check=True,
            )
            stashed = "No local changes" not in (st_cp.stdout + st_cp.stderr)

        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "merge", "--no-edit", "origin/main"],
            capture_output=True, text=True, check=True,
        )

        if stashed:
            pop_cp = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "stash", "pop"],
                capture_output=True, text=True,
            )
            if pop_cp.returncode != 0:
                _log("pr3-merge", "Resolving stash overlap cleanly on deployment.py / trainer.py...")
                unmerged = [
                    ln[3:].strip()
                    for ln in subprocess.run(
                        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                        capture_output=True, text=True, check=True,
                    ).stdout.splitlines()
                    if ln[:2] in ("UU", "AA", "DU", "UD")
                ]
                for uf in unmerged:
                    subprocess.run(["git", "-C", str(REPO_ROOT), "checkout", "--ours", "--", uf], check=True)
                    subprocess.run(["git", "-C", str(REPO_ROOT), "reset", "HEAD", "--", uf], check=False)

                # Re-apply our 5-line `deployment.py` exit-code check if absent
                dep_p = REPO_ROOT / "src/layerstream/deployment.py"
                dep_txt = dep_p.read_text(encoding="utf-8")
                if "Runner `{binary} --help` failed with exit code" not in dep_txt:
                    anchor = '    except subprocess.TimeoutExpired as e:\n        raise ValueError("Runner help timed out") from e\n'
                    addition = (
                        '    if proc.returncode != 0:\n'
                        '        raise RuntimeError(\n'
                        '            f"Runner `{binary} --help` failed with exit code {proc.returncode}: "\n'
                        '            f"{(proc.stderr or proc.stdout).strip()[:400]}"\n'
                        '        )\n'
                    )
                    if anchor in dep_txt:
                        dep_p.write_text(dep_txt.replace(anchor, anchor + addition, 1), encoding="utf-8")

                # Re-apply our 11-line `trainer.py` warmstart copied>0 & skipped_mismatch guard if absent
                tr_p = REPO_ROOT / "src/layerstream/trainer.py"
                tr_txt = tr_p.read_text(encoding="utf-8")
                if "refusing to silently train from scratch!" not in tr_txt:
                    m_ws = re.search(
                        r"^([ \t]*)ws_audit = backend\.warmstart_weights\(self\.config\.warmstart_from\)\n\1self\._emit_event\(\"warmstart_loaded\", ws_audit\)\n",
                        tr_txt,
                        re.MULTILINE,
                    )
                    if m_ws:
                        ind = m_ws.group(1)
                        guard = (
                            f"{ind}if isinstance(ws_audit, dict):\n"
                            f"{ind}    if int(ws_audit.get(\"copied\", 0)) <= 0:\n"
                            f"{ind}        raise ValueError(\n"
                            f"{ind}            f\"Warmstart from {{self.config.warmstart_from!r}} copied 0 parameters ({{ws_audit}}); \"\n"
                            f"{ind}            \"refusing to silently train from scratch!\"\n"
                            f"{ind}        )\n"
                            f"{ind}    if ws_audit.get(\"skipped_mismatch\"):\n"
                            f"{ind}        raise ValueError(\n"
                            f"{ind}            f\"Warmstart from {{self.config.warmstart_from!r}} encountered shape mismatches: \"\n"
                            f"{ind}            f\"{{ws_audit['skipped_mismatch'][:5]}}\"\n"
                            f"{ind}        )\n"
                        )
                        tr_p.write_text(tr_txt[: m_ws.end()] + guard + tr_txt[m_ws.end() :], encoding="utf-8")

                # Re-apply non-conflicting backed-up files (`pyproject.toml`, `mistral5_backend.py`, `xray_ir.py`, scripts) if needed
                for rel in unmerged:
                    if rel not in ("src/layerstream/deployment.py", "src/layerstream/trainer.py") and (bak_dir / rel).is_file():
                        shutil.copy2(bak_dir / rel, REPO_ROOT / rel)

                subprocess.run(["git", "-C", str(REPO_ROOT), "stash", "drop"], capture_output=True, check=False)

    # Verify syntax & unit tests
    py_targets = [
        REPO_ROOT / "src/layerstream/deployment.py",
        REPO_ROOT / "src/layerstream/trainer.py",
        REPO_ROOT / "src/layerstream/backends/mistral5_backend.py",
        REPO_ROOT / "src/layerstream/xray_ir.py",
        REPO_ROOT / "scripts/eval_stage_next_vs_baseline.py",
    ]
    subprocess.run([sys.executable, "-m", "py_compile", *[str(p) for p in py_targets]], check=True)
    pt = subprocess.run(
        [
            sys.executable, "-m", "pytest", "-q",
            str(REPO_ROOT / "tests/test_xray_autopilot.py"),
            str(REPO_ROOT / "tests/test_stage_next_metal_prep.py"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )

    # Sync updated LayerStream `src/` and `scripts/` to 128 GB M5 Max
    subprocess.run(
        [
            "rsync", "-az", "--exclude", "__pycache__",
            f"{REPO_ROOT / 'src'}/", f"{m5_host}:experiments/layerstream/src/",
        ],
        check=True, timeout=120,
    )
    subprocess.run(
        [
            "rsync", "-az", "--exclude", "__pycache__",
            f"{REPO_ROOT / 'scripts'}/", f"{m5_host}:experiments/layerstream/scripts/",
        ],
        check=True, timeout=120,
    )
    head_after = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {
        "ok": True,
        "already_merged": already_merged,
        "head_before": head_before,
        "origin_main": origin_main,
        "head_after": head_after,
        "pytest_summary": pt.stdout.strip().splitlines()[-1] if pt.stdout.strip() else "ok",
    }


def deploy_metal_xray_v21_across_fleet(
    scratch_dir: Path,
    *,
    m1_host: str,
    mini_host: str,
    studio_host: str,
    m5_host: str,
) -> dict[str, Any]:
    staged = scratch_dir / "metal_xray_ane_checkout"
    main_repo = Path.home() / "experiments/metal-xray"
    bak_repo = scratch_dir / "metal_xray_repo_pre_v21_backup"
    synced_main = False

    if (main_repo / "src/metal_xray").is_dir():
        if not (bak_repo / "src/metal_xray").is_dir():
            (bak_repo / "src").mkdir(parents=True, exist_ok=True)
            shutil.copytree(main_repo / "src/metal_xray", bak_repo / "src/metal_xray")
        subprocess.run(
            [
                "rsync", "-a", "--exclude", "__pycache__",
                f"{staged / 'src/metal_xray'}/", f"{main_repo / 'src/metal_xray'}/",
            ],
            check=True,
        )
        shutil.copy2(
            staged / "tests/test_metal4_msl_repair_and_routing.py",
            main_repo / "tests/test_metal4_msl_repair_and_routing.py",
        )
        synced_main = True

    pt = subprocess.run(
        [
            sys.executable, "-m", "pytest", "-q", "-o", "addopts=",
            str((main_repo if synced_main else staged) / "tests/test_metal4_msl_repair_and_routing.py"),
        ],
        cwd=str(main_repo if synced_main else staged),
        env={**os.environ, "PYTHONPATH": str((main_repo if synced_main else staged) / "src")},
        capture_output=True,
        text=True,
        check=True,
    )

    hosts_synced: list[str] = []
    for h in (m1_host, mini_host, studio_host, m5_host):
        subprocess.run(
            [
                "rsync", "-az", "--exclude", ".git", "--exclude", ".venv*", "--exclude", "__pycache__",
                f"{staged}/", f"{h}:/tmp/metal_xray_ane_eval/",
            ],
            check=True, timeout=180,
        )
        # Also update `~/experiments/metal-xray` on remote hosts that have a checkout
        rem_upd = (
            "from pathlib import Path; import shutil, subprocess\n"
            "mr = Path.home() / 'experiments/metal-xray'\n"
            "st = Path('/tmp/metal_xray_ane_eval')\n"
            "if (mr / 'src/metal_xray').is_dir() and (st / 'src/metal_xray').is_dir():\n"
            "    subprocess.run(['rsync', '-a', '--exclude', '__pycache__', str(st / 'src/metal_xray') + '/', str(mr / 'src/metal_xray') + '/'], check=True)\n"
            "    if (st / 'tests/test_metal4_msl_repair_and_routing.py').is_file():\n"
            "        (mr / 'tests').mkdir(parents=True, exist_ok=True)\n"
            "        shutil.copy2(st / 'tests/test_metal4_msl_repair_and_routing.py', mr / 'tests/test_metal4_msl_repair_and_routing.py')\n"
            "print('{\"ok\": true}')\n"
        )
        _ssh_py(h, rem_upd, timeout=30)
        hosts_synced.append(h)

    return {
        "ok": True,
        "main_repo_updated": synced_main,
        "pytest_v21": pt.stdout.strip().splitlines()[-1] if pt.stdout.strip() else "ok",
        "hosts_synced": hosts_synced,
    }


def deploy_sushi_pr1604_across_3macs(scratch_dir: Path, *, m5_host: str, studio_host: str) -> dict[str, Any]:
    """Build & install `Sushi 2.0.0-preview3 + PR #1604` (`fix/mistral5-gdp-tg-cap`) on M5 Max, Mac Studio, and M2 Max."""
    patch_p = scratch_dir / "sushi_gdp_fix/candidate.patch"
    patch_txt = patch_p.read_text(encoding="utf-8") if patch_p.is_file() else ""
    if not patch_txt.strip():
        wt_dir = scratch_dir / "sushi_pr_worktree"
        patch_txt = subprocess.run(
            ["git", "-C", str(wt_dir), "show", "--format=", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout

    m5_build_py = r"""
import glob, json, os, plistlib, shutil, subprocess, sys
from pathlib import Path

patch_text = sys.stdin.read()
home = Path.home()
srepo = home / "experiments/sushi"
subprocess.run(["git", "-C", str(srepo), "fetch", "origin", "main"], check=True, timeout=90)
sha = subprocess.run(["git", "-C", str(srepo), "rev-parse", "--short=9", "origin/main"],
                     capture_output=True, text=True, check=True).stdout.strip()

plists = sorted(glob.glob("/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/ToolchainInfo.plist"))
tc_id = plistlib.loads(Path(plists[-1]).read_bytes())["Identifier"] if plists else ""
menv = os.environ.copy()
menv["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{home / '.local/bin'}:{menv.get('PATH', '')}"
menv["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], env=menv, capture_output=True)
if tc_id:
    menv["TOOLCHAINS"] = f"{tc_id} com.apple.dt.toolchain.XcodeDefault"

tag = f"z20261226b-{sha}-pr1604"
wt = Path(f"/tmp/sushi_build_pr1604_{sha}")
dest_m5 = home / f".local/share/sushi/v2.0.0-head-{tag}"
dest_m1u = home / f".local/share/sushi/v2.0.0-head-{tag}-apple_m1"

if not ((dest_m5 / "bin/sushi").is_file() and (dest_m1u / "bin/sushi").is_file()):
    if wt.exists():
        subprocess.run(["git", "-C", str(srepo), "worktree", "remove", "--force", str(wt)], capture_output=True)
        shutil.rmtree(wt, ignore_errors=True)
    subprocess.run(["git", "-C", str(srepo), "worktree", "prune"], capture_output=True)
    subprocess.run(["git", "-C", str(srepo), "worktree", "add", "--detach", str(wt), "origin/main"], check=True, capture_output=True)
    try:
        if (srepo / ".zig-toolchain").exists() and not (wt / ".zig-toolchain").exists():
            os.symlink(str(srepo / ".zig-toolchain"), str(wt / ".zig-toolchain"))
        if patch_text.strip():
            subprocess.run(["git", "-C", str(wt), "apply", "-"], input=patch_text, text=True, check=True, capture_output=True)
        zig_bin = str(wt / ".zig-toolchain/zig") if (wt / ".zig-toolchain/zig").is_file() else (shutil.which("zig", path=menv["PATH"]) or "/opt/homebrew/bin/zig")
        for dst, cpu_flag in ((dest_m5, "native"), (dest_m1u, "apple_m1")):
            if dst.exists():
                shutil.rmtree(dst)
            subprocess.run(
                ["nice", "-n", "15", zig_bin, "build", "-Doptimize=ReleaseFast", f"-Dcpu={cpu_flag}", f"-Dgit-sha={sha}+pr1604", "--prefix", str(dst)],
                cwd=str(wt), env=menv, check=True, capture_output=True, text=True, timeout=600,
            )
    finally:
        subprocess.run(["git", "-C", str(srepo), "worktree", "remove", "--force", str(wt)], capture_output=True)

(home / ".local/bin").mkdir(parents=True, exist_ok=True)
m5_link = home / ".local/bin/sushi"
tmp_l = home / ".local/bin/.sushi.tmp"
if tmp_l.exists() or tmp_l.is_symlink():
    tmp_l.unlink()
os.symlink(str(dest_m5 / "bin/sushi"), str(tmp_l))
os.replace(str(tmp_l), str(m5_link))

subprocess.run(["ssh", "-o", "BatchMode=yes", "__STUDIO_HOST__", f"mkdir -p '$HOME/.local/share/sushi/v2.0.0-head-{tag}' '$HOME/.local/bin'"], check=True)
subprocess.run(["rsync", "-az", "--delete", f"{dest_m1u}/", f"__STUDIO_HOST__:.local/share/sushi/v2.0.0-head-{tag}/"], check=True, timeout=90)
subprocess.run(["ssh", "-o", "BatchMode=yes", "__STUDIO_HOST__", f"codesign -s - --force '$HOME/.local/share/sushi/v2.0.0-head-{tag}/bin/sushi' >/dev/null 2>&1 || true; ln -sfn '$HOME/.local/share/sushi/v2.0.0-head-{tag}/bin/sushi' '$HOME/.local/bin/sushi'"], check=True)

m5_ver = subprocess.run([str(dest_m5 / "bin/sushi"), "--version"], capture_output=True, text=True, check=True).stdout.strip()
st_ver = subprocess.run(["ssh", "-o", "BatchMode=yes", "__STUDIO_HOST__", f"$HOME/.local/share/sushi/v2.0.0-head-{tag}/bin/sushi --version"], capture_output=True, text=True, check=True).stdout.strip()
print(json.dumps({"ok": True, "tag": tag, "m5_version": m5_ver, "studio_version": st_ver}))
""".replace("__STUDIO_HOST__", studio_host)

    _log("sushi-pr1604", "Building & installing Sushi + PR #1604 across M5 Max, Mac Studio, and M2 Max...")
    info = _ssh_py(m5_host, m5_build_py, stdin_text=patch_txt, timeout=720)
    tag = info["tag"]
    local_dest = Path.home() / f".local/share/sushi/v2.0.0-head-{tag}"
    local_dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-az", "--delete", f"{m5_host}:.local/share/sushi/v2.0.0-head-{tag}-apple_m1/", f"{local_dest}/"],
        check=True, timeout=90,
    )
    subprocess.run(["codesign", "-s", "-", "--force", str(local_dest / "bin/sushi")], capture_output=True, check=False)
    from run_mistral5_stage5_nax_ane_pipeline import atomic_set_sushi_symlink
    atomic_set_sushi_symlink((local_dest / "bin/sushi").resolve())
    info["m2_version"] = subprocess.run([str(local_dest / "bin/sushi"), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    return info


def probe_mistral5_disk_space(studio_host: str, m5_host: str) -> dict[str, Any]:
    local_pack = _find_local_mistral5_pack()
    pack_bytes = sum(f.stat().st_size for f in local_pack.rglob("*") if f.is_file())
    pack_gib = round(pack_bytes / (1024**3), 2)

    probe_py = r"""
import json, shutil, subprocess
from pathlib import Path
home = Path.home()
u = shutil.disk_usage(str(home))
existing_path = None
existing_bytes = 0
for cand in [
    home / ".sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi",
    home / ".sushi/models/beamster--NemoChonk-Nano-95B-A7B-Preview-Sushi",
    home / ".sushi/models/NemoChonk-Nano-95B-A7B-Preview-Sushi",
]:
    if cand.is_dir():
        existing_path = str(cand)
        existing_bytes = sum(f.stat().st_size for f in cand.rglob("*") if f.is_file())
        break
brand = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
mem_gib = round(int(subprocess.run(["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip() or "0") / (1024**3), 1)
sushi_models_du = subprocess.run(["du", "-sh", *([str(p) for p in sorted((home / ".sushi/models").glob("*/*")) + sorted((home / ".sushi/models").glob("*"))] if (home / ".sushi/models").is_dir() else [])], capture_output=True, text=True).stdout.strip().splitlines()[:12] if (home / ".sushi/models").is_dir() else []
print(json.dumps({
    "chip": brand,
    "ram_gib": mem_gib,
    "disk_total_gib": round(u.total / (1024**3), 2),
    "disk_free_gib": round(u.free / (1024**3), 2),
    "existing_pack_path": existing_path,
    "existing_pack_gib": round(existing_bytes / (1024**3), 2),
    "sushi_models_du": sushi_models_du,
}))
"""
    hosts_info: dict[str, Any] = {}
    for label, h in (("studio_m1_ultra", studio_host), ("m5_max", m5_host)):
        info = _ssh_py(h, probe_py, timeout=30)
        needed_gib = max(0.0, pack_gib - float(info["existing_pack_gib"]))
        free_after_gib = round(float(info["disk_free_gib"]) - needed_gib, 2)
        info["needed_additional_gib"] = round(needed_gib, 2)
        info["projected_free_after_sync_gib"] = free_after_gib
        info["has_room_for_weights"] = free_after_gib >= 20.0
        hosts_info[label] = info

    return {
        "local_m2_pack_path": str(local_pack),
        "pack_size_gib": pack_gib,
        "pack_size_bytes": pack_bytes,
        "hosts": hosts_info,
    }


def _parse_sushi_bench_dir(bench_dir: Path, report_md: Path) -> dict[str, Any]:
    bj_p = bench_dir / "bench.json"
    md_txt = report_md.read_text(encoding="utf-8", errors="replace") if report_md.is_file() else ""
    bj = json.loads(bj_p.read_text(encoding="utf-8")) if bj_p.is_file() else None
    table_lines = [ln for ln in md_txt.splitlines() if ln.strip().startswith("|") or "prefill" in ln.lower() or "decode" in ln.lower()]
    return {
        "bench_json": bj,
        "report_md_path": str(report_md),
        "report_markdown": md_txt,
        "summary_lines": table_lines[:40],
    }


def run_3mac_mistral5_nano_benchmark(
    scratch_dir: Path,
    *,
    studio_host: str,
    m5_host: str,
) -> dict[str, Any]:
    out_dir = scratch_dir / "mistral5_3mac_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_p = out_dir / "mistral5_nano_3mac_benchmark_report.json"

    disk_rep = probe_mistral5_disk_space(studio_host, m5_host)
    (out_dir / "disk_space_precheck.json").write_text(json.dumps(disk_rep, indent=2) + "\n", encoding="utf-8")
    _log("mistral5-bench", f"Disk precheck: {json.dumps(disk_rep)}")

    local_pack = Path(disk_rep["local_m2_pack_path"])
    rem_rel_dir = ".sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi"

    def _sync_to_remote(host: str, label: str) -> str | None:
        hinfo = disk_rep["hosts"][label]
        if not hinfo["has_room_for_weights"]:
            _log("mistral5-bench", f"SKIPPING {label} ({host}): free={hinfo['disk_free_gib']} GiB, projected_after={hinfo['projected_free_after_sync_gib']} GiB (< 20 GiB safety floor)")
            return None
        target_rel = rem_rel_dir
        if hinfo["existing_pack_path"] and float(hinfo["existing_pack_gib"]) >= float(disk_rep["pack_size_gib"]) - 0.5:
            _ssh_py(
                host,
                f"from pathlib import Path; import json; p=Path({hinfo['existing_pack_path']!r}); "
                "(p/'.sushi-pull.json').unlink(missing_ok=True); (p/'.pull-incomplete').unlink(missing_ok=True); print(json.dumps({'ok': True}))",
                timeout=15,
            )
            _log("mistral5-bench", f"{label} ({host}) already has full pack at {hinfo['existing_pack_path']} ({hinfo['existing_pack_gib']} GiB)")
            return str(hinfo["existing_pack_path"])
        _log("mistral5-bench", f"Syncing {local_pack.name} ({disk_rep['pack_size_gib']} GiB) over local LAN to {label} ({host})...")
        t0 = time.time()
        for attempt in range(1, 6):
            try:
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, f"mkdir -p '$HOME/{target_rel}'"],
                    check=True, timeout=30,
                )
                rc_rs = subprocess.run(
                    [
                        "rsync", "-rlptD", "--partial", "--size-only",
                        "--exclude", ".sushi-pull.json", "--exclude", ".pull-incomplete",
                        "-e", "ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=6 -o ConnectTimeout=15",
                        f"{local_pack}/", f"{host}:{target_rel}/",
                    ],
                    check=False, timeout=3600,
                ).returncode
                if rc_rs == 0:
                    _ssh_py(
                        host,
                        f"from pathlib import Path; import json; p=Path.home()/{target_rel!r}; "
                        "(p/'.sushi-pull.json').unlink(missing_ok=True); (p/'.pull-incomplete').unlink(missing_ok=True); print(json.dumps({'ok': True}))",
                        timeout=15,
                    )
                    break
                _log("mistral5-bench", f"rsync attempt {attempt}/5 to {label} ({host}) exited rc={rc_rs}; retrying in 8s from partial offset...")
            except Exception as exc:
                _log("mistral5-bench", f"rsync attempt {attempt}/5 to {label} ({host}) hit {exc}; retrying in 8s...")
            time.sleep(8.0)
        else:
            raise RuntimeError(f"rsync to {label} ({host}) failed after 5 attempts")
        _log("mistral5-bench", f"Synced {local_pack.name} to {label} ({host}) in {time.time() - t0:.1f}s!")
        return f"$HOME/{target_rel}"

    # Sync to Mac Studio and M5 Max (sequentially from M2 Max NVMe so M2 SSD reads saturate 1GbE/2.5GbE/10GbE cleanly without head thrash)
    studio_pack = _sync_to_remote(studio_host, "studio_m1_ultra")
    m5_pack = _sync_to_remote(m5_host, "m5_max")

    remote_bench_py = r"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

cfg = json.loads(sys.stdin.read())
home = Path.home()
sushi_bin = str((home / ".local/bin/sushi").resolve())
pack_dir = os.path.expandvars(cfg["pack_dir"])
extra_flags = list(cfg.get("extra_flags") or [])
work_root = Path(cfg["work_root"])
work_root.mkdir(parents=True, exist_ok=True)

# Wait briefly if any prior sushi server is shutting down so GPU is 100% uncontended
for _ in range(12):
    ps = subprocess.run(["ps", "-axo", "comm=,args="], capture_output=True, text=True).stdout
    busy = [l for l in ps.splitlines() if "sushi " in l and ("--serve" in l or " bench " in l)]
    if not busy:
        break
    time.sleep(3.0)

ver = subprocess.run([sushi_bin, "--version"], capture_output=True, text=True, check=True).stdout.strip()
arms_cfg = [
    ("code_4k_16k_mtp", ["--rungs", "4k,16k", "--tokens", "256", "--code-only"]),
    ("prose_4k_mtp", ["--rungs", "4k", "--tokens", "128", "--prose-only"]),
    ("code_4k_no_mtp", ["--rungs", "4k", "--tokens", "128", "--code-only", "--no-mtp"]),
]
results = {}
for arm_name, arm_flags in arms_cfg:
    ad = work_root / arm_name
    rep_md = work_root / f"{arm_name}.md"
    bj_p = ad / "bench.json"
    if not (bj_p.is_file() and rep_md.is_file()):
        if ad.exists():
            shutil.rmtree(ad)
        cmd = [sushi_bin, "bench", "--model", pack_dir, *arm_flags, *extra_flags, "--out", str(ad), "--report", str(rep_md)]
        t0 = time.time()
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if cp.returncode != 0 and "compiled a kernel inside it" in ((cp.stdout or "") + (cp.stderr or "")):
            shutil.rmtree(ad, ignore_errors=True)
            rep_md.unlink(missing_ok=True)
            t0 = time.time()
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        elapsed = round(time.time() - t0, 2)
        tg_hits = [ln for ln in ((cp.stdout or "") + "\n" + (cp.stderr or "")).splitlines() if "ThreadGroupTooLarge" in ln]
        gdp_tg_hits = [ln for ln in tg_hits if "gdp" in ln or "m5_" in ln or "mistral5" in ln]
        results[arm_name] = {
            "rc": cp.returncode,
            "wall_s": elapsed,
            "gdp_threadgroup_too_large_lines": len(gdp_tg_hits),
            "all_threadgroup_too_large_lines": len(tg_hits),
            "bench_json": json.loads(bj_p.read_text(encoding="utf-8")) if bj_p.is_file() else None,
            "report_markdown": rep_md.read_text(encoding="utf-8", errors="replace") if rep_md.is_file() else "",
            "stdout_tail": (cp.stdout or "")[-2500:],
            "stderr_tail": (cp.stderr or "")[-1500:],
        }
    else:
        results[arm_name] = {
            "rc": 0,
            "cached": True,
            "gdp_threadgroup_too_large_lines": 0,
            "bench_json": json.loads(bj_p.read_text(encoding="utf-8")),
            "report_markdown": rep_md.read_text(encoding="utf-8", errors="replace"),
        }

print(json.dumps({"ok": all(v.get("rc") == 0 for v in results.values()), "sushi_version": ver, "pack_dir": pack_dir, "arms": results}))
"""

    def _bench_remote(host: str, label: str, pack_p: str | None) -> dict[str, Any]:
        if not pack_p:
            return {"ok": False, "skipped_reason": "insufficient_disk_headroom", "disk": disk_rep["hosts"][label]}
        _log("mistral5-bench", f"Running uncontended `sushi bench` (Code 4k/16k MTP, Prose 4k MTP, Code 4k No-MTP) on {label} ({host})...")
        payload = json.dumps({
            "pack_dir": pack_p,
            "work_root": "/tmp/mistral5_nano_sushi_bench_v1",
            "extra_flags": ["--no-vision"],
        })
        return _ssh_py(host, remote_bench_py, stdin_text=payload, timeout=3600)

    def _bench_local_m2() -> dict[str, Any]:
        _log("mistral5-bench", "Running matched `sushi bench` (4k Code MTP + 4k Code No-MTP, --weight-budget-gb 24 streamed) on local 64 GB Apple M2 Max...")
        sushi_bin = str((Path.home() / ".local/bin/sushi").resolve())
        ver = subprocess.run([sushi_bin, "--version"], capture_output=True, text=True, check=True).stdout.strip()
        wroot = out_dir / "local_m2_max_64gb"
        wroot.mkdir(parents=True, exist_ok=True)
        arms_cfg = [
            ("code_4k_mtp_streamed24g", ["--rungs", "4k", "--tokens", "128", "--code-only", "--no-vision", "--ctx-size", "8192", "--weight-budget-gb", "24", "--prefill-chunk-max", "512"]),
            ("code_4k_no_mtp_streamed24g", ["--rungs", "4k", "--tokens", "128", "--code-only", "--no-mtp", "--no-vision", "--ctx-size", "8192", "--weight-budget-gb", "24", "--prefill-chunk-max", "512"]),
        ]
        res_m2: dict[str, Any] = {}
        for arm_name, arm_flags in arms_cfg:
            ad = wroot / arm_name
            rep_md = wroot / f"{arm_name}.md"
            bj_p = ad / "bench.json"
            if not (bj_p.is_file() and rep_md.is_file()):
                if ad.exists():
                    shutil.rmtree(ad)
                t0 = time.time()
                bcmd = [sushi_bin, "bench", "--model", str(local_pack), *arm_flags, "--out", str(ad), "--report", str(rep_md)]
                cp = subprocess.run(bcmd, capture_output=True, text=True, timeout=1800)
                if cp.returncode != 0 and "compiled a kernel inside it" in ((cp.stdout or "") + (cp.stderr or "")):
                    shutil.rmtree(ad, ignore_errors=True)
                    rep_md.unlink(missing_ok=True)
                    t0 = time.time()
                    cp = subprocess.run(bcmd, capture_output=True, text=True, timeout=1800)
                tg_hits = [ln for ln in ((cp.stdout or "") + "\n" + (cp.stderr or "")).splitlines() if "ThreadGroupTooLarge" in ln]
                gdp_tg_hits = [ln for ln in tg_hits if "gdp" in ln or "m5_" in ln or "mistral5" in ln]
                res_m2[arm_name] = {
                    "rc": cp.returncode,
                    "wall_s": round(time.time() - t0, 2),
                    "gdp_threadgroup_too_large_lines": len(gdp_tg_hits),
                    "bench_json": json.loads(bj_p.read_text(encoding="utf-8")) if bj_p.is_file() else None,
                    "report_markdown": rep_md.read_text(encoding="utf-8", errors="replace") if rep_md.is_file() else "",
                    "stdout_tail": (cp.stdout or "")[-2000:],
                    "stderr_tail": (cp.stderr or "")[-1200:],
                }
            else:
                res_m2[arm_name] = {
                    "rc": 0,
                    "cached": True,
                    "gdp_threadgroup_too_large_lines": 0,
                    "bench_json": json.loads(bj_p.read_text(encoding="utf-8")),
                    "report_markdown": rep_md.read_text(encoding="utf-8", errors="replace"),
                }
        return {"ok": all(v.get("rc") == 0 for v in res_m2.values()), "sushi_version": ver, "pack_dir": str(local_pack), "arms": res_m2}

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        fut_st = pool.submit(_bench_remote, studio_host, "studio_m1_ultra", studio_pack)
        fut_m5 = pool.submit(_bench_remote, m5_host, "m5_max", m5_pack)
        fut_m2 = pool.submit(_bench_local_m2)
        res_st = fut_st.result()
        res_m5 = fut_m5.result()
        res_m2 = fut_m2.result()

    st_ok_or_skipped = bool(res_st.get("ok") or res_st.get("skipped_reason") == "insufficient_disk_headroom")
    m5_ok_or_skipped = bool(res_m5.get("ok") or res_m5.get("skipped_reason") == "insufficient_disk_headroom")
    final_rep = {
        "ok": bool(st_ok_or_skipped and m5_ok_or_skipped and (res_st.get("ok") or res_m5.get("ok"))),
        "model": "Mistral 5 Nano (95B-A7B) (`beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi`, ~47.6 GiB ragged MXFP4 + FAST6-G1)",
        "disk_precheck": disk_rep,
        "machines": {
            "128GB_Mac_Studio_M1_Ultra": res_st,
            "128GB_Apple_M5_Max": res_m5,
            "64GB_Apple_M2_Max": res_m2,
        },
    }
    report_p.write_text(json.dumps(final_rep, indent=2) + "\n", encoding="utf-8")
    _log("mistral5-bench", f"=== 3-MAC MISTRAL 5 NANO BENCHMARK COMPLETE -> {report_p} ===")
    return final_rep


def upgrade_and_evaluate_models_with_xray_v21(
    scratch_dir: Path,
    *,
    m5_host: str,
    studio_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
) -> dict[str, Any]:
    """Export Clean-Stock-anchored WiSE-FT bundles for DeepSeek-V4.1-Flash-1214 (alpha=0.30) and
    Mistral 5 Nano (95B-A7B) (alpha=0.45), and run matched `metal-xray` v2.1 comparative evaluations."""
    sys.path.insert(0, str(scratch_dir))
    from eval_stage_next_vs_baseline import (
        apply_metal_xray_v21_repair_to_visible,
        generate_kbench_suite_with_repair,
        score_val_m4_20_uncontended_on_m5_max,
    )
    from layerstream.mistral5_fold import fold_lora_into_sushi_pack
    from pull_beamster_ds1214_and_prepare_eval import boot_latest_sushi_ds1214
    from run_ane_mastery_training_both_adapters import (
        DEFAULT_MISTRAL5_BASE_PACK,
        ensure_m5_sushi_yielded_for_scoring,
        load_kbench_jsonl,
        resolve_best_mistral_lora_safetensors,
    )
    from run_dual_mac_ds1214_s4gate_s5_pipeline import (
        dual_endpoint_kbench_generate,
        generate_holdout12_anemll,
        stop_remote_sushi,
        sync_loop_bundle_m5_to_studio,
    )
    from run_universal_hybrid_stage7_stage8_both_adapters import (
        cross_process_bench_hosts_lock,
        run_live_single_mac_ane_suggest_mode_e2e,
    )

    out_root = scratch_dir / "v21_model_upgrades_eval"
    out_root.mkdir(parents=True, exist_ok=True)
    valm4_items = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
    valm4_by_tid = {str(it["task_id"]): it for it in valm4_items}
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    h12_local = REPO_ROOT / "benchmarks/holdout_anemll_nax_apple7_12/holdout_anemll_nax_apple7_12.jsonl"

    # 1. Export Clean-Stock-anchored WiSE-FT alpha=0.30 for DeepSeek-V4.1-Flash-1214 on 128 GB M5 Max (CPU-only, ~5s)
    m5_s9_full = "/Users/jasontitus/xray_ds1214_stage9_mastery240_m5/exports/stage9_mastery240_step-000258"
    m5_clean_w30 = "/Users/jasontitus/xray_ds1214_stage9_mastery240_m5/exports/stage9_cleanstock_wiseft_030_step-000258"

    export_clean_ds_py = f"""
import hashlib, json, math, shutil, struct, sys
from pathlib import Path
import numpy as np

src = Path({m5_s9_full!r})
dst = Path({m5_clean_w30!r})
alpha = 0.30
sqrt_a = math.sqrt(alpha)

def read_st(p: Path):
    raw = p.read_bytes()
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8+hlen].decode("utf-8"))
    base = 8 + hlen
    out = {{}}
    for k, m in hdr.items():
        if k == "__metadata__":
            continue
        s, e = m["data_offsets"]
        dt = np.float32 if m["dtype"] == "F32" else np.float16
        out[k] = np.frombuffer(raw[base+s:base+e], dtype=dt).reshape(m["shape"]).astype(np.float32).copy()
    return out, hdr.get("__metadata__")

def write_st(p: Path, tensors: dict, meta=None):
    hdr = {{}}
    if meta:
        hdr["__metadata__"] = meta
    chunks = []
    off = 0
    for k in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[k], dtype=np.float32)
        b = arr.tobytes()
        hdr[k] = {{"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}}
        chunks.append(b)
        off += len(b)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    with p.open("wb") as wf:
        wf.write(struct.pack("<Q", len(hb)))
        wf.write(hb)
        for c in chunks:
            wf.write(c)

if not (dst / "loop.json").is_file():
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    lj = json.loads((dst / "loop.json").read_text(encoding="utf-8"))
    lj["lora_round"] = "sushi"

    # Scale entry gates `gs`, `gm`, `b` by `alpha` toward pure zero-gate Stock (`--zero`)
    et, emeta = read_st(dst / "entry.safetensors")
    for k in list(et.keys()):
        if k.endswith((".gs", ".gm", ".b")):
            et[k] = np.ascontiguousarray(et[k] * np.float32(alpha), dtype=np.float32)
    write_st(dst / "entry.safetensors", et, emeta)
    lj["entry_sha256"] = hashlib.sha256((dst / "entry.safetensors").read_bytes()).hexdigest()

    # Scale core & coda LoRA factors by `sqrt(alpha)` so `A_wise @ B_wise == alpha * (A_s9 @ B_s9) + 0.0 * Stock`
    for part in ("core", "coda"):
        ap = dst / part / "adapter.safetensors"
        if not ap.is_file():
            continue
        wt, wmeta = read_st(ap)
        for k in list(wt.keys()):
            if k.endswith((".lora_a", ".lora_b")):
                wt[k] = np.ascontiguousarray(wt[k] * np.float32(sqrt_a), dtype=np.float32)
            else:
                wt[k] = np.ascontiguousarray(wt[k] * np.float32(alpha), dtype=np.float32)
        write_st(ap, wt, wmeta)
        asha = hashlib.sha256(ap.read_bytes()).hexdigest()
        ac_p = dst / part / "adapter_config.json"
        if ac_p.is_file():
            ac = json.loads(ac_p.read_text(encoding="utf-8"))
            ac["adapter_sha256"] = asha
            ac_p.write_text(json.dumps(ac, indent=2) + "\\n", encoding="utf-8")
        if isinstance(lj.get("adapters"), dict) and isinstance(lj["adapters"].get(part), dict):
            lj["adapters"][part]["adapter_sha256"] = asha
    (dst / "loop.json").write_text(json.dumps(lj, indent=2) + "\\n", encoding="utf-8")

trainer = Path.home() / "experiments/mlx-stq-trainer"
for p in (str(trainer / "src"), str(trainer / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)
import loop_export_sushi as les
les.check(dst)
print(json.dumps({{"ok": True, "bundle": str(dst)}}))
"""
    _log("ds1214-upgrade", f"Exporting & verifying Clean-Stock WiSE-FT 0.30 bundle on M5 Max -> {m5_clean_w30}...")
    ds_exp_res = _ssh_py(m5_host, export_clean_ds_py, timeout=60, use_ml_venv=True)
    studio_clean_w30 = sync_loop_bundle_m5_to_studio(m5_clean_w30, "stage9_cleanstock_wiseft_030_step-000258")

    # Helper to apply `metal-xray` v2.1 MSL auto-repair onto a kbench suite folder (e.g. Stock & dual-endpoint generations)
    def _post_repair_kbench_suite_dir(suite_dir: Path) -> int:
        repaired_cnt = 0
        for sub in ("pass1", "repair_v2", "k4_extra", "k8_extra"):
            gp = suite_dir / sub / "generations.jsonl"
            if not gp.is_file():
                continue
            rows_out = []
            changed = False
            for ln in gp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                it = valm4_by_tid.get(str(r.get("task_id")))
                vis = str(r.get("visible_answer") or "")
                if it and vis:
                    new_vis, fixes = apply_metal_xray_v21_repair_to_visible(vis, it)
                    if fixes and new_vis != vis:
                        rsn = str(r.get("reasoning_text") or "")
                        r["visible_answer"] = new_vis
                        r["visible_chars"] = len(new_vis)
                        r["visible_sha256"] = hashlib.sha256(new_vis.encode("utf-8")).hexdigest()
                        r["response_sha256"] = hashlib.sha256((new_vis + "\n---\n" + rsn).encode("utf-8")).hexdigest()
                        r["auto_repaired_msl"] = fixes
                        changed = True
                        repaired_cnt += 1
                rows_out.append(json.dumps(r, sort_keys=True))
            if changed:
                gp.write_text("\n".join(rows_out) + "\n", encoding="utf-8")
                (suite_dir / sub / "scores.jsonl").unlink(missing_ok=True)
                (suite_dir / sub / "summary.json").unlink(missing_ok=True)
        return repaired_cnt

    # Copy DS1214 Stock cached val_m4_20 rollouts into a clean `ds1214_stock_xray_v21` folder to measure pure `metal-xray` v2.1 uplift on Stock too!
    ds_stock_v21_dir = out_root / "ds1214_stock_with_xray_v21/val_m4_20"
    prior_ds_stock_val = scratch_dir / "ds1214_beamster_latest_2p7bpw_eval/stock_latest_2p7bpw/val_m4_20"
    if not prior_ds_stock_val.is_dir():
        for cand_d in sorted(scratch_dir.glob("**/stock_latest_2p7bpw/val_m4_20")):
            if (cand_d / "pass1/generations.jsonl").is_file():
                prior_ds_stock_val = cand_d
                break
    ds_stock_v21_repairs = 0
    if (prior_ds_stock_val / "pass1/generations.jsonl").is_file() and not (ds_stock_v21_dir / "pass1/generations.jsonl").is_file():
        ds_stock_v21_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(prior_ds_stock_val, ds_stock_v21_dir)
        for sub in ("pass1", "repair_v2", "k4_extra"):
            # Keep k=1..4 slice for fast apples-to-apples scoring
            gp = ds_stock_v21_dir / sub / "generations.jsonl"
            if sub == "k4_extra" and not gp.is_file() and (ds_stock_v21_dir / "k8_extra/generations.jsonl").is_file():
                (ds_stock_v21_dir / "k4_extra").mkdir(parents=True, exist_ok=True)
                k4_lines = [
                    ln for ln in (ds_stock_v21_dir / "k8_extra/generations.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip() and int(json.loads(ln).get("sample_idx", 99)) < 4
                ]
                gp.write_text("\n".join(k4_lines) + "\n", encoding="utf-8")
        ds_stock_v21_repairs = _post_repair_kbench_suite_dir(ds_stock_v21_dir)

    # 2. Generate & evaluate `DS1214 Clean-Stock WiSE-FT 0.30` across `val_m4_20`, `holdout_anemll_nax_apple7_12`,
    #    `holdout_ane_hybrid_8`, `holdout_universal_hybrid_8`, and live `metal-xray` v2.1 `ane-suggest`!
    ds_w30_dir = out_root / "ds1214_cleanstock_wiseft_030"
    ds_w30_dir.mkdir(parents=True, exist_ok=True)
    need_ds_gen = not (
        (ds_w30_dir / "val_m4_20/k4_extra/generations.jsonl").is_file()
        and sum(1 for _ in (ds_w30_dir / "val_m4_20/k4_extra/generations.jsonl").open()) >= 60
        and (ds_w30_dir / "holdout_anemll_nax_apple7_12/generations.jsonl").is_file()
        and (ds_w30_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file()
        and (ds_w30_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file()
    )
    if need_ds_gen:
        _log("ds1214-upgrade", "Booting dual 128 GB Macs (Mac Studio + M5 Max) with DS1214 Clean-Stock WiSE-FT 0.30...")
        st_a, st_m = boot_latest_sushi_ds1214(studio_host, 50542, studio_clean_w30, "/tmp/sushi_studio_ds1214_w30.pid", "/tmp/sushi_studio_ds1214_w30.log", False)
        m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, m5_clean_w30, "/tmp/sushi_m5_ds1214_w30.pid", "/tmp/sushi_m5_ds1214_w30.log", True)
        eps = [
            {"name": "128GB-MacStudio-M1Ultra", "host": studio_host, "port": 50542, "api_base": st_a, "served_model": st_m, "pid_file": "/tmp/sushi_studio_ds1214_w30.pid", "is_m5": False},
            {"name": "128GB-M5Max-NAX", "host": m5_host, "port": 50549, "api_base": m5_a, "served_model": m5_m, "pid_file": "/tmp/sushi_m5_ds1214_w30.pid", "is_m5": True, "stopped_for_yield": False},
        ]
        try:
            if not (ds_w30_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                        "--out-dir", str(ds_w30_dir / "holdout_universal_hybrid_8"),
                        "--api-base", m5_a, "--served-model", m5_m,
                        "--model-label", "DeepSeek-V4.1-Flash-1214 (Clean-Stock WiSE-FT 0.30, newest 2.7bpw)",
                        "--k", "4", "--max-workers", "4", "--generate-only",
                    ],
                    check=True,
                )
                with cross_process_bench_hosts_lock():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                            "--out-dir", str(ds_w30_dir / "holdout_universal_hybrid_8"),
                            "--model-label", "DeepSeek-V4.1-Flash-1214 (Clean-Stock WiSE-FT 0.30, newest 2.7bpw)",
                            "--k", "4", "--score-only", "--m1-host", m1_host, "--modern-host", mini_host,
                        ],
                        check=True,
                    )
            if not (ds_w30_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir", str(ds_w30_dir / "holdout_ane_hybrid_8"),
                        "--api-base", m5_a, "--served-model", m5_m,
                        "--model-label", "DeepSeek-V4.1-Flash-1214 (Clean-Stock WiSE-FT 0.30, newest 2.7bpw)",
                        "--k", "4", "--generate-only",
                    ],
                    check=True,
                )
                with cross_process_bench_hosts_lock():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                            "--out-dir", str(ds_w30_dir / "holdout_ane_hybrid_8"),
                            "--model-label", "DeepSeek-V4.1-Flash-1214 (Clean-Stock WiSE-FT 0.30, newest 2.7bpw)",
                            "--k", "4", "--score-only",
                            "--ane-host", m1_host, "--ane-python", ane_python, "--m31-metal-host", m1_host,
                        ],
                        check=True,
                    )
            for pmode in ("this-machine", "universal"):
                with cross_process_bench_hosts_lock():
                    run_live_single_mac_ane_suggest_mode_e2e(
                        api_base_loopback_or_tunnel=m5_a,
                        served_model=m5_m,
                        model_label="DeepSeek-V4.1-Flash-1214 (Clean-Stock WiSE-FT 0.30, newest 2.7bpw)",
                        single_mac_host=mini_host,
                        local_xray_checkout=scratch_dir / "metal_xray_ane_checkout",
                        portability_mode=pmode,
                        out_json=ds_w30_dir / f"live_metal_xray_ane_suggest_{pmode.replace('-', '_')}_e2e.json",
                    )

            # Use `generate_kbench_suite_with_repair` (which now runs Turn-1 static compile + metal-xray v2.1 `build_metal4_repair_coach` Turn-2 repair!)
            generate_kbench_suite_with_repair(
                items=valm4_items,
                suite_dir=ds_w30_dir / "val_m4_20",
                suite_name="val_m4_20",
                arm_tag="ds1214_cleanstock_wiseft_030",
                api_base=m5_a,
                served_model=m5_m,
                m5_host=m5_host,
                metal_std="metal4.0",
                k_max=4,
                max_workers=4,
            )
            generate_holdout12_anemll(
                holdout12_jsonl=h12_local,
                out_dir=ds_w30_dir / "holdout_anemll_nax_apple7_12",
                arm_tag="ds1214_cleanstock_wiseft_030",
                endpoints=eps,
                k_max=4,
            )
        finally:
            stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds1214_w30.pid", 50549)
            stop_remote_sushi(studio_host, "/tmp/sushi_studio_ds1214_w30.pid", 50542)
            time.sleep(3.0)

    _post_repair_kbench_suite_dir(ds_w30_dir / "val_m4_20")

    # 3. Fold Clean-Stock WiSE-FT 0.45 for Mistral 5 Nano (95B-A7B) (`lora_scale = 2.0 * 0.45 = 0.90`)
    #    and serve 100% RAM-resident on 128 GB Mac Studio M1 Ultra (or local M2 Max fallback) for fast rollouts + live ANE e2e!
    m240_dir = scratch_dir / "mastery240_pack"
    m5_s8_run = m240_dir / "mistral5_stage8_cleanstock_run"
    best_m5_lora = resolve_best_mistral_lora_safetensors(m5_s8_run)
    local_m5_base = _find_local_mistral5_pack()
    m5_w45_local_dir = out_root / "mistral5_cleanstock_wiseft_045_pack/mistral5_nano_95b_a7b_xray_cleanstock_wiseft045"
    if not (m5_w45_local_dir / "params.json").is_file() and not (m5_w45_local_dir / "config.json").is_file():
        m5_w45_local_dir.parent.mkdir(parents=True, exist_ok=True)
        _log("mistral5-upgrade", f"Folding Mistral 5 Nano Clean-Stock WiSE-FT 0.45 (lora_scale=0.90) -> {m5_w45_local_dir}...")
        fold_lora_into_sushi_pack(
            base_pack_dir=local_m5_base,
            lora_weights=best_m5_lora,
            out_pack_dir=m5_w45_local_dir,
            lora_scale=0.90,
        )

    m5_eval_dir = out_root / "mistral5_cleanstock_wiseft_045"
    m5_eval_dir.mkdir(parents=True, exist_ok=True)

    # Also evaluate `metal-xray` v2.1 MSL auto-repair on Mistral 5 Stage-8's cached val_m4_20 rollouts!
    m5_s8_v21_val_dir = out_root / "mistral5_stage8_with_xray_v21/val_m4_20"
    prior_m5_s8_val = m240_dir / "comparative_eval_mistral5_stage8/stage8_mastery240/val_m4_20"
    m5_s8_v21_repairs = 0
    if (prior_m5_s8_val / "pass1/generations.jsonl").is_file() and not (m5_s8_v21_val_dir / "pass1/generations.jsonl").is_file():
        m5_s8_v21_val_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(prior_m5_s8_val, m5_s8_v21_val_dir)
        m5_s8_v21_repairs = _post_repair_kbench_suite_dir(m5_s8_v21_val_dir)

    need_m5_gen = not (
        (m5_eval_dir / "val_m4_20/k4_extra/generations.jsonl").is_file()
        and (m5_eval_dir / "live_metal_xray_ane_suggest_this_machine_e2e.json").is_file()
        and (m5_eval_dir / "live_metal_xray_ane_suggest_universal_e2e.json").is_file()
        and (m5_eval_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file()
    )
    if need_m5_gen:
        # Check if 128 GB Mac Studio or 128 GB M5 Max has the synced NemoChonk-Nano base pack so we only push ~2 GB folded suffix shards!
        rem_serve_host: str | None = None
        for cand_h in (studio_host, m5_host):
            has_b = _ssh_py(
                cand_h,
                "from pathlib import Path; import json; p=Path.home()/'.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi'; print(json.dumps({'ok': p.is_dir() and any(p.glob('*.safetensors'))}))",
                timeout=20,
            ).get("ok")
            if has_b:
                rem_serve_host = cand_h
                break
        rem_w45 = ".sushi/models/mistral5_nano_95b_a7b_xray_cleanstock_wiseft045"
        if rem_serve_host:
            _log("mistral5-upgrade", f"Creating zero-copy symlinked WiSE-FT 0.45 pack on 128 GB host ({rem_serve_host}, pushing only ~2 GB folded suffix shards!)...")
            _ssh_py(
                rem_serve_host,
                "from pathlib import Path; import os, json\n"
                "base = Path.home() / '.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi'\n"
                f"dst = Path.home() / {rem_w45!r}\n"
                "dst.mkdir(parents=True, exist_ok=True)\n"
                "for child in base.iterdir():\n"
                "    if child.name in ('.sushi-pull.json', '.pull-incomplete'): continue\n"
                "    t = dst / child.name\n"
                "    if not t.exists() and not t.is_symlink():\n"
                "        os.symlink(str(child), str(t))\n"
                "print(json.dumps({'ok': True}))\n",
                timeout=30,
            )
            real_files = [f for f in sorted(m5_w45_local_dir.iterdir()) if f.is_file() and not f.is_symlink()]
            for rf in real_files:
                _ssh_py(
                    rem_serve_host,
                    f"from pathlib import Path; import json; p=Path.home()/{rem_w45!r}/{rf.name!r}; "
                    "p.unlink() if p.is_symlink() else None; print(json.dumps({'ok': True}))",
                    timeout=15,
                )
            subprocess.run(
                ["rsync", "-ptDz", *[str(rf) for rf in real_files], f"{rem_serve_host}:{rem_w45}/"],
                check=True, timeout=600,
            )
            boot_rem_m5_py = f"""
import json, subprocess, time, urllib.request
from pathlib import Path
home = Path.home()
sbin = str((home / ".local/bin/sushi").resolve())
pdir = str(home / {rem_w45!r})
port = 50544
pid_p = Path("/tmp/sushi_rem128_mistral5_w45.pid")
log_p = Path("/tmp/sushi_rem128_mistral5_w45.log")
lf = log_p.open("w")
proc = subprocess.Popen(
    [sbin, "--serve", "--model", pdir, "--host", "0.0.0.0", "--port", str(port), "--no-vision", "--ctx-size", "32768", "--max-concurrent", "4", "--prefix-cache-disk", "off"],
    stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
)
pid_p.write_text(str(proc.pid) + "\\n")
served = Path(pdir).name
t0 = time.time()
ready = False
while time.time() - t0 < 180.0:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{{port}}/v1/models", timeout=2.0) as r:
            if r.status == 200:
                d = json.loads(r.read().decode()).get("data") or []
                if d and d[0].get("id"):
                    served = str(d[0]["id"])
                ready = True
                break
    except Exception:
        time.sleep(0.5)
if not ready:
    raise RuntimeError("128GB Mistral 5 server failed to become ready")
print(json.dumps({{"api_base": f"http://{rem_serve_host}:{{port}}/v1", "served_model": served}}))
"""
            rem_m5_srv = _ssh_py(rem_serve_host, boot_rem_m5_py, timeout=240)
            m5_api_base = rem_m5_srv["api_base"]
            m5_served = rem_m5_srv["served_model"]

            def _teardown_rem() -> None:
                stop_remote_sushi(rem_serve_host, "/tmp/sushi_rem128_mistral5_w45.pid", 50544)
                _ssh_py(
                    rem_serve_host,
                    f"from pathlib import Path; import shutil, json; shutil.rmtree(Path.home()/{rem_w45!r}, ignore_errors=True); print(json.dumps({{'ok': True}}))",
                    timeout=30,
                )

            teardown_fn = _teardown_rem
        else:
            from eval_stage_next_vs_baseline import boot_local_sushi_and_wait
            srv_proc, m5_api_base, m5_served = boot_local_sushi_and_wait(
                model_pack=m5_w45_local_dir,
                port=18426,
                log_path=m5_eval_dir / "local_m2_sushi.log",
            )
            teardown_fn = lambda: srv_proc.terminate()

        try:
            for pmode in ("this-machine", "universal"):
                with cross_process_bench_hosts_lock():
                    e2e_m5 = run_live_single_mac_ane_suggest_mode_e2e(
                        api_base_loopback_or_tunnel=m5_api_base,
                        served_model=m5_served,
                        model_label="Mistral 5 Nano (95B-A7B, Clean-Stock WiSE-FT 0.45 + metal-xray v2.1)",
                        single_mac_host=mini_host,
                        local_xray_checkout=scratch_dir / "metal_xray_ane_checkout",
                        portability_mode=pmode,
                        out_json=m5_eval_dir / f"live_metal_xray_ane_suggest_{pmode.replace('-', '_')}_e2e.json",
                    )
                    _log("mistral5-upgrade", f"Mistral 5 WiSE-FT 0.45 live ane-suggest ({pmode}): verified={e2e_m5.get('llm_verified')}")

            if not (m5_eval_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir", str(m5_eval_dir / "holdout_ane_hybrid_8"),
                        "--api-base", m5_api_base, "--served-model", m5_served,
                        "--model-label", "Mistral 5 Nano (95B-A7B, Clean-Stock WiSE-FT 0.45)",
                        "--k", "4", "--generate-only",
                    ],
                    check=True,
                )
                with cross_process_bench_hosts_lock():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                            "--out-dir", str(m5_eval_dir / "holdout_ane_hybrid_8"),
                            "--model-label", "Mistral 5 Nano (95B-A7B, Clean-Stock WiSE-FT 0.45)",
                            "--k", "4", "--score-only",
                            "--ane-host", m1_host, "--ane-python", ane_python, "--m31-metal-host", m1_host,
                        ],
                        check=True,
                    )

            generate_kbench_suite_with_repair(
                items=valm4_items,
                suite_dir=m5_eval_dir / "val_m4_20",
                suite_name="val_m4_20",
                arm_tag="mistral5_cleanstock_wiseft_045",
                api_base=m5_api_base,
                served_model=m5_served,
                m5_host=m5_host,
                metal_std="metal4.0",
                k_max=4,
                max_workers=4,
            )
        finally:
            teardown_fn()
            time.sleep(3.0)

    _post_repair_kbench_suite_dir(m5_eval_dir / "val_m4_20")

    # 4. Score all `val_m4_20` & `holdout12` suites uncontended on 128 GB Apple M5 Max!
    with ensure_m5_sushi_yielded_for_scoring(m5_host, "v21_upgrades_score"):
        ds_stock_v21_curve = (
            score_val_m4_20_uncontended_on_m5_max(
                ds_stock_v21_dir, arm_tag="ds1214_stock_xray_v21", task_ids=valm4_tids,
                m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15,
            )
            if (ds_stock_v21_dir / "pass1/generations.jsonl").is_file()
            else None
        )
        ds_w30_val_curve = score_val_m4_20_uncontended_on_m5_max(
            ds_w30_dir / "val_m4_20", arm_tag="ds1214_cleanstock_wiseft_030", task_ids=valm4_tids,
            m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15,
        )
        m5_s8_v21_val_curve = (
            score_val_m4_20_uncontended_on_m5_max(
                m5_s8_v21_val_dir, arm_tag="mistral5_s8_xray_v21", task_ids=valm4_tids,
                m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15,
            )
            if (m5_s8_v21_val_dir / "pass1/generations.jsonl").is_file()
            else None
        )
        m5_w45_val_curve = score_val_m4_20_uncontended_on_m5_max(
            m5_eval_dir / "val_m4_20", arm_tag="mistral5_cleanstock_wiseft_045", task_ids=valm4_tids,
            m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15,
        )

        # Score DS1214 WiSE-FT 0.30 holdout12
        h12_dir = ds_w30_dir / "holdout_anemll_nax_apple7_12"
        h12_rows = [json.loads(l) for l in h12_local.read_text(encoding="utf-8").splitlines() if l.strip()]
        h12_gen_map: dict[str, list[dict[str, Any]]] = {str(r["task_id"]): [] for r in h12_rows}
        for ln in (h12_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                g = json.loads(ln)
                tid = str(g["task_id"])
                if tid in h12_gen_map:
                    h12_gen_map[tid].append({
                        "sample_idx": int(g.get("sample_idx", 0)),
                        "temperature": float(g.get("temperature", 0.0)),
                        "wall_s": float(g.get("wall_s", 0.0)),
                        "finish_reason": str(g.get("finish_reason") or "stop"),
                        "content": str(g.get("visible_answer") or ""),
                        "reasoning_content": str(g.get("reasoning_text") or ""),
                    })
        (h12_dir / "rollouts.jsonl").write_text(
            "".join(
                json.dumps({"task_id": str(r["task_id"]), "domain": r["domain"], "samples": sorted(h12_gen_map[str(r["task_id"])], key=lambda x: x["sample_idx"])}) + "\n"
                for r in h12_rows
            ),
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"), "--out-dir", str(h12_dir), "--k", "4", "--score-only", "--score-host", m5_host],
            check=True,
        )

    summary = {
        "ok": True,
        "ds1214_export": ds_exp_res,
        "ds1214_stock_xray_v21_auto_repairs": ds_stock_v21_repairs,
        "ds1214_stock_with_xray_v21_val_m4_20": ds_stock_v21_curve,
        "ds1214_cleanstock_wiseft_030": {
            "val_m4_20": ds_w30_val_curve,
            "holdout_anemll_nax_apple7_12": json.loads((ds_w30_dir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").read_text(encoding="utf-8"))["scaling_curve"],
            "holdout_ane_hybrid_8": json.loads((ds_w30_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"],
            "holdout_universal_hybrid_8": json.loads((ds_w30_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"],
            "live_ane_suggest_this_machine": json.loads((ds_w30_dir / "live_metal_xray_ane_suggest_this_machine_e2e.json").read_text(encoding="utf-8")),
            "live_ane_suggest_universal": json.loads((ds_w30_dir / "live_metal_xray_ane_suggest_universal_e2e.json").read_text(encoding="utf-8")),
        },
        "mistral5_stage8_xray_v21_auto_repairs": m5_s8_v21_repairs,
        "mistral5_stage8_with_xray_v21_val_m4_20": m5_s8_v21_val_curve,
        "mistral5_cleanstock_wiseft_045": {
            "val_m4_20": m5_w45_val_curve,
            "holdout_ane_hybrid_8": json.loads((m5_eval_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"],
            "live_ane_suggest_this_machine": json.loads((m5_eval_dir / "live_metal_xray_ane_suggest_this_machine_e2e.json").read_text(encoding="utf-8")),
            "live_ane_suggest_universal": json.loads((m5_eval_dir / "live_metal_xray_ane_suggest_universal_e2e.json").read_text(encoding="utf-8")),
        },
    }
    sum_p = out_root / "v21_model_upgrades_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _log("upgrades-done", f"=== MODEL & METAL-XRAY V2.1 UPGRADES COMPLETE -> {sum_p} ===")
    return summary


def run_parallel_studio_and_minis_ds1214_w30_worker(
    scratch_dir: Path,
    *,
    m5_host: str,
    studio_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
) -> dict[str, Any]:
    """Zero-conflict parallel worker keeping `128 GB Mac Studio M1 Ultra`, `24 GB Apple M4 Pro` mini,
    and `8 GB Apple M1` mini 100% busy while `128 GB Apple M5 Max` and `64 GB Apple M2 Max` run `rapid-5q-probe`!
    Never allocates 1 byte on M5 Max GPU or M2 Max GPU."""
    sys.path.insert(0, str(scratch_dir))
    from eval_stage_next_vs_baseline import (
        apply_metal_xray_v21_repair_to_visible,
        generate_kbench_suite_with_repair,
    )
    from pull_beamster_ds1214_and_prepare_eval import boot_latest_sushi_ds1214
    from run_ane_mastery_training_both_adapters import (
        load_kbench_jsonl,
    )
    from run_dual_mac_ds1214_s4gate_s5_pipeline import (
        generate_holdout12_anemll,
        stop_remote_sushi,
        sync_loop_bundle_m5_to_studio,
    )
    from run_universal_hybrid_stage7_stage8_both_adapters import (
        cross_process_bench_hosts_lock,
        run_live_single_mac_ane_suggest_mode_e2e,
    )

    out_root = scratch_dir / "v21_model_upgrades_eval"
    ds_w30_dir = out_root / "ds1214_cleanstock_wiseft_030"
    ds_w30_dir.mkdir(parents=True, exist_ok=True)

    m5_clean_w30 = "/Users/jasontitus/xray_ds1214_stage9_mastery240_m5/exports/stage9_cleanstock_wiseft_030_step-000258"
    studio_clean_w30 = sync_loop_bundle_m5_to_studio(m5_clean_w30, "stage9_cleanstock_wiseft_030_step-000258")

    valm4_items = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
    h12_local = REPO_ROOT / "benchmarks/holdout_anemll_nax_apple7_12/holdout_anemll_nax_apple7_12.jsonl"

    _log("studio-minis-par", "Booting DS1214 Clean-Stock WiSE-FT 0.30 (MTP ON) on 128 GB Mac Studio M1 Ultra (:50542)...")
    st_a, st_m = boot_latest_sushi_ds1214(
        studio_host, 50542, studio_clean_w30,
        "/tmp/sushi_studio_ds1214_w30_par.pid",
        "/tmp/sushi_studio_ds1214_w30_par.log",
        False,
    )
    eps_studio_only = [
        {
            "name": "128GB-MacStudio-M1Ultra",
            "host": studio_host,
            "port": 50542,
            "api_base": st_a,
            "served_model": st_m,
            "pid_file": "/tmp/sushi_studio_ds1214_w30_par.pid",
            "is_m5": False,
        }
    ]
    try:
        # 1. Live `metal-xray` v2.1 `ane-suggest` (`this-machine` & `universal`) on 24 GB M4 Pro mini!
        e2e_res: dict[str, Any] = {}
        for pmode in ("this-machine", "universal"):
            out_j = ds_w30_dir / f"live_metal_xray_ane_suggest_{pmode.replace('-', '_')}_e2e.json"
            with cross_process_bench_hosts_lock():
                rep_e = run_live_single_mac_ane_suggest_mode_e2e(
                    api_base_loopback_or_tunnel=st_a,
                    served_model=st_m,
                    model_label="DeepSeek-V4.1-Flash-1214 (Clean-Stock WiSE-FT 0.30 + metal-xray v2.1, newest 2.7bpw)",
                    single_mac_host=mini_host,
                    local_xray_checkout=scratch_dir / "metal_xray_ane_checkout",
                    portability_mode=pmode,
                    out_json=out_j,
                )
            e2e_res[pmode] = {"verified": rep_e.get("llm_verified"), "speedup_x": (rep_e.get("best_verify") or {}).get("speedup_x")}
            _log("studio-minis-par", f"M4 Pro mini live ane-suggest ({pmode}): {e2e_res[pmode]}")

        # 2. `holdout_universal_hybrid_8` generated on Mac Studio & scored across 8 GB M1 mini + 24 GB M4 Pro mini!
        if not (ds_w30_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
            _log("studio-minis-par", "Generating DS1214 WiSE-FT 0.30 holdout_universal_hybrid_8 on 128 GB Mac Studio...")
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                    "--out-dir", str(ds_w30_dir / "holdout_universal_hybrid_8"),
                    "--api-base", st_a, "--served-model", st_m,
                    "--model-label", "DeepSeek-V4.1-Flash-1214 (Clean-Stock WiSE-FT 0.30, newest 2.7bpw)",
                    "--k", "4", "--max-workers", "2", "--generate-only",
                ],
                check=True,
            )
            _log("studio-minis-par", "Scoring holdout_universal_hybrid_8 across 8 GB M1 mini + 24 GB M4 Pro mini...")
            with cross_process_bench_hosts_lock():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                        "--out-dir", str(ds_w30_dir / "holdout_universal_hybrid_8"),
                        "--model-label", "DeepSeek-V4.1-Flash-1214 (Clean-Stock WiSE-FT 0.30, newest 2.7bpw)",
                        "--k", "4", "--score-only", "--m1-host", m1_host, "--modern-host", mini_host,
                    ],
                    check=True,
                )

        # 3. `holdout_ane_hybrid_8` generated on Mac Studio & scored on 8 GB M1 mini!
        if not (ds_w30_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
            _log("studio-minis-par", "Generating DS1214 WiSE-FT 0.30 holdout_ane_hybrid_8 on 128 GB Mac Studio...")
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                    "--out-dir", str(ds_w30_dir / "holdout_ane_hybrid_8"),
                    "--api-base", st_a, "--served-model", st_m,
                    "--model-label", "DeepSeek-V4.1-Flash-1214 (Clean-Stock WiSE-FT 0.30, newest 2.7bpw)",
                    "--k", "4", "--generate-only",
                ],
                check=True,
            )
            _log("studio-minis-par", "Scoring holdout_ane_hybrid_8 on 8 GB M1 mini...")
            with cross_process_bench_hosts_lock():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir", str(ds_w30_dir / "holdout_ane_hybrid_8"),
                        "--model-label", "DeepSeek-V4.1-Flash-1214 (Clean-Stock WiSE-FT 0.30, newest 2.7bpw)",
                        "--k", "4", "--score-only",
                        "--ane-host", m1_host, "--ane-python", ane_python, "--m31-metal-host", m1_host,
                    ],
                    check=True,
                )

        # 4. Pre-generate `holdout_anemll_nax_apple7_12` + full `val_m4_20` on 128 GB Mac Studio (`0` M5 Max GPU usage!)
        if not (
            (ds_w30_dir / "holdout_anemll_nax_apple7_12/generations.jsonl").is_file()
            and sum(1 for _ in (ds_w30_dir / "holdout_anemll_nax_apple7_12/generations.jsonl").open()) >= 48
        ):
            _log("studio-minis-par", "Generating DS1214 WiSE-FT 0.30 holdout_anemll_nax_apple7_12 on 128 GB Mac Studio...")
            generate_holdout12_anemll(
                holdout12_jsonl=h12_local,
                out_dir=ds_w30_dir / "holdout_anemll_nax_apple7_12",
                arm_tag="ds1214_cleanstock_wiseft_030",
                endpoints=eps_studio_only,
                k_max=4,
            )

        if not (
            (ds_w30_dir / "val_m4_20/k4_extra/generations.jsonl").is_file()
            and sum(1 for _ in (ds_w30_dir / "val_m4_20/k4_extra/generations.jsonl").open()) >= 60
        ):
            _log("studio-minis-par", "Pre-generating full 20-task val_m4_20 + metal-xray v2.1 Turn-2 repair for DS1214 WiSE-FT 0.30 on 128 GB Mac Studio...")
            generate_kbench_suite_with_repair(
                items=valm4_items,
                suite_dir=ds_w30_dir / "val_m4_20",
                suite_name="val_m4_20",
                arm_tag="ds1214_cleanstock_wiseft_030",
                api_base=st_a,
                served_model=st_m,
                m5_host=m5_host,
                metal_std="metal4.0",
                k_max=4,
                max_workers=2,
            )
    finally:
        stop_remote_sushi(studio_host, "/tmp/sushi_studio_ds1214_w30_par.pid", 50542)

    u_curve = json.loads((ds_w30_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
    a_curve = json.loads((ds_w30_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
    rep = {
        "ok": True,
        "live_ane_suggest_m4_pro_mini": e2e_res,
        "holdout_universal_hybrid_8": u_curve,
        "holdout_ane_hybrid_8": a_curve,
        "holdout12_pregenerated": (ds_w30_dir / "holdout_anemll_nax_apple7_12/generations.jsonl").is_file(),
        "val_m4_20_pregenerated": (ds_w30_dir / "val_m4_20/k4_extra/generations.jsonl").is_file(),
    }
    (ds_w30_dir / "studio_minis_parallel_receipt.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log("studio-minis-par", f"=== MAC STUDIO + M4 PRO MINI + M1 MINI PARALLEL WORK COMPLETE ===")
    return rep


def run_local_m2_mistral5_winner_eval_worker(
    scratch_dir: Path,
    *,
    m5_host: str,
    studio_host: str,
    mini_host: str,
    m1_host: str,
    ane_python: str,
) -> dict[str, Any]:
    """Keep local `64 GB Apple M2 Max` + `24 GB M4 Pro` mini + `8 GB M1` mini 100% busy evaluating
    the 5-question probe winning `Mistral 5 Nano (95B-A7B)` checkpoint (`0` M5 Max GPU load, `0` Mac Studio GPU load)!
    """
    sys.path.insert(0, str(scratch_dir))
    from eval_stage_next_vs_baseline import (
        apply_metal_xray_v21_repair_to_visible,
        boot_local_sushi_and_wait,
        generate_kbench_suite_with_repair,
    )
    from layerstream.mistral5_fold import fold_lora_into_sushi_pack
    from run_ane_mastery_training_both_adapters import (
        load_kbench_jsonl,
        resolve_best_mistral_lora_safetensors,
    )
    from run_universal_hybrid_stage7_stage8_both_adapters import (
        cross_process_bench_hosts_lock,
        run_live_single_mac_ane_suggest_mode_e2e,
    )

    # 1. Deploy Round-5 PASS-verified `metal-xray` v2.2 across all 5 Macs first (`0` GPU load).
    deploy_metal_xray_v21_across_fleet(
        scratch_dir,
        m1_host=m1_host,
        mini_host=mini_host,
        studio_host=studio_host,
        m5_host=m5_host,
    )

    # 2. Pick the winning Mistral 5 checkpoint from `rapid_5q_partial_scorecard.json` (or `rapid_5q_probe_scorecard.json`).
    ab_dir = scratch_dir / "rapid_5q_msl_ablation"
    sc_p = ab_dir / "rapid_5q_probe_scorecard.json"
    if not sc_p.is_file():
        sc_p = ab_dir / "rapid_5q_partial_scorecard.json"
    sc_data = json.loads(sc_p.read_text(encoding="utf-8")) if sc_p.is_file() else {}
    curves = sc_data.get("scaling_curves_5q") or {}

    def _rank_key(arm_key: str) -> tuple[float, float, float, float]:
        c_raw = curves.get(arm_key) or {}
        c = (c_raw.get("scaling_curve") or c_raw).get("k=4") or {}
        c1 = (c_raw.get("scaling_curve") or c_raw).get("k=1") or {}
        return (
            float(c.get("verified_fast_with_1t_repair_at_k") or 0),
            float(c1.get("verified_fast_at_k") or 0),
            float(c.get("geomean_fleet_with_1t_repair_wall_speedup_x") or 0.0),
            float(c1.get("compile_at_k") or 0),
        )

    cand_arms = [k for k in ("mistral5_trial3_round2_cleanstock_wiseft040", "mistral5_trial1_cleanstock_wiseft045") if k in curves]
    winner_arm = max(cand_arms, key=_rank_key) if cand_arms else "mistral5_trial3_round2_cleanstock_wiseft040"
    _log("m2-mistral5-winner", f"Selected Mistral 5 Nano 5-question probe winner: {winner_arm} (rank={_rank_key(winner_arm)})")

    local_m5_base = _find_local_mistral5_pack()
    if winner_arm == "mistral5_trial3_round2_cleanstock_wiseft040":
        winner_pack = ab_dir / "packs/mistral5_t3_round2_cleanstock_wiseft040"
        winner_label = "Mistral 5 Nano (95B-A7B, Round-2 Clean-Stock 32-Step WiSE-FT 0.40 + metal-xray v2.2)"
        if not ((winner_pack / "params.json").is_file() or (winner_pack / "config.json").is_file()):
            r2_lora = resolve_best_mistral_lora_safetensors(ab_dir / "mistral5_round2_cleanstock_layerstream_run")
            winner_pack.parent.mkdir(parents=True, exist_ok=True)
            fold_lora_into_sushi_pack(base_pack_dir=local_m5_base, lora_weights=r2_lora, out_pack_dir=winner_pack, lora_scale=0.80)
    else:
        winner_pack = ab_dir / "packs/mistral5_t1_cleanstock_wiseft045"
        winner_label = "Mistral 5 Nano (95B-A7B, Clean-Stock WiSE-FT 0.45 + metal-xray v2.2)"
        if not ((winner_pack / "params.json").is_file() or (winner_pack / "config.json").is_file()):
            s8_lora = resolve_best_mistral_lora_safetensors(scratch_dir / "mastery240_pack/mistral5_stage8_cleanstock_run")
            winner_pack.parent.mkdir(parents=True, exist_ok=True)
            fold_lora_into_sushi_pack(base_pack_dir=local_m5_base, lora_weights=s8_lora, out_pack_dir=winner_pack, lora_scale=0.90)

    out_root = scratch_dir / "v21_model_upgrades_eval"
    m5_eval_dir = out_root / "mistral5_winner_eval"
    m5_eval_dir.mkdir(parents=True, exist_ok=True)
    (m5_eval_dir / "selected_winner.json").write_text(
        json.dumps({"winner_arm": winner_arm, "winner_label": winner_label, "winner_pack": str(winner_pack)}, indent=2) + "\n",
        encoding="utf-8",
    )

    valm4_items = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
    api_base = "http://127.0.0.1:18426/v1"
    _log("m2-mistral5-winner", f"Booting {winner_label} locally on 64 GB Apple M2 Max (:18426)...")
    srv_proc, served_id = boot_local_sushi_and_wait(
        winner_pack,
        m5_eval_dir / "local_m2_sushi.log",
        port=18426,
        ctx_size=24576,
        max_concurrent=4,
        timeout_s=240,
    )
    try:
        # A. Live single-Mac `metal-xray` v2.2 `ane-suggest` (`this-machine` & `universal`) on 24 GB M4 Pro mini!
        e2e_res: dict[str, Any] = {}
        for pmode in ("this-machine", "universal"):
            out_j = m5_eval_dir / f"live_metal_xray_ane_suggest_{pmode.replace('-', '_')}_e2e.json"
            with cross_process_bench_hosts_lock():
                rep_e = run_live_single_mac_ane_suggest_mode_e2e(
                    api_base_loopback_or_tunnel=api_base,
                    served_model=served_id,
                    model_label=winner_label,
                    single_mac_host=mini_host,
                    local_xray_checkout=scratch_dir / "metal_xray_ane_checkout",
                    portability_mode=pmode,
                    out_json=out_j,
                )
            e2e_res[pmode] = {"verified": rep_e.get("llm_verified"), "speedup_x": (rep_e.get("best_verify") or {}).get("speedup_x")}
            _log("m2-mistral5-winner", f"Live ane-suggest ({pmode}) on M4 Pro mini: {e2e_res[pmode]}")

        # B. `holdout_ane_hybrid_8` generated on M2 Max & scored on 8 GB M1 mini!
        if not (m5_eval_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                    "--out-dir", str(m5_eval_dir / "holdout_ane_hybrid_8"),
                    "--api-base", api_base, "--served-model", served_id,
                    "--model-label", winner_label,
                    "--k", "4", "--generate-only",
                ],
                check=True,
            )
            with cross_process_bench_hosts_lock():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir", str(m5_eval_dir / "holdout_ane_hybrid_8"),
                        "--model-label", winner_label,
                        "--k", "4", "--score-only",
                        "--ane-host", m1_host, "--ane-python", ane_python, "--m31-metal-host", m1_host,
                    ],
                    check=True,
                )

        # C. `holdout_universal_hybrid_8` generated on M2 Max & scored on 8 GB M1 + 24 GB M4 Pro minis!
        if not (m5_eval_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                    "--out-dir", str(m5_eval_dir / "holdout_universal_hybrid_8"),
                    "--api-base", api_base, "--served-model", served_id,
                    "--model-label", winner_label,
                    "--k", "4", "--max-workers", "4", "--generate-only",
                ],
                check=True,
            )
            with cross_process_bench_hosts_lock():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                        "--out-dir", str(m5_eval_dir / "holdout_universal_hybrid_8"),
                        "--model-label", winner_label,
                        "--k", "4", "--score-only", "--m1-host", m1_host, "--modern-host", mini_host,
                    ],
                    check=True,
                )

        # D. `holdout_anemll_nax_apple7_12` rollouts generated on M2 Max (to be scored uncontended on M5 Max)!
        if not (m5_eval_dir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file() or sum(
            1 for _ in (m5_eval_dir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").open()
        ) < 12:
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                    "--out-dir", str(m5_eval_dir / "holdout_anemll_nax_apple7_12"),
                    "--api-base", api_base, "--model", served_id, "--k", "4", "--max-tokens", "8192",
                ],
                check=True,
            )

        # E. Full 20-task `val_m4_20` generated on M2 Max with `metal-xray` v2.2 auto-repair + CPU static check on M5 Max!
        generate_kbench_suite_with_repair(
            items=valm4_items,
            suite_dir=m5_eval_dir / "val_m4_20",
            suite_name="val_m4_20",
            arm_tag=f"mistral5_winner_{winner_arm}",
            api_base=api_base,
            served_model=served_id,
            m5_host=m5_host,
            metal_std="metal4.0",
            k_max=4,
            max_workers=4,
            max_tokens=8192,
        )
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            srv_proc.kill()
            srv_proc.wait(timeout=5)

    rep = {
        "ok": True,
        "winner_arm": winner_arm,
        "winner_label": winner_label,
        "live_ane_suggest": e2e_res,
        "holdout_ane_hybrid_8": json.loads((m5_eval_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"],
        "holdout_universal_hybrid_8": json.loads((m5_eval_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"],
        "holdout12_rollouts_ready": (m5_eval_dir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file(),
        "val_m4_20_rollouts_ready": (m5_eval_dir / "val_m4_20/k4_extra/generations.jsonl").is_file(),
    }
    (m5_eval_dir / "m2_winner_eval_receipt.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log("m2-mistral5-winner", f"=== M2 MAX MISTRAL 5 WINNER EVAL GENERATION COMPLETE -> {m5_eval_dir} ===")
    return rep


def check_latest_git_repos_across_fleet(m5_host: str) -> dict[str, Any]:
    local_stq = Path.home() / "experiments/mlx-stq-trainer"
    subprocess.run(["git", "-C", str(local_stq), "fetch", "origin", "--prune"], check=True, capture_output=True, timeout=30)
    subprocess.run(["git", "-C", str(local_stq), "merge", "--ff-only", "origin/main"], check=True, capture_output=True, timeout=30)

    def _inspect_repo(rpath: Path) -> dict[str, Any]:
        subprocess.run(["git", "-C", str(rpath), "fetch", "origin", "--prune"], check=True, capture_output=True, timeout=30)
        head = subprocess.run(["git", "-C", str(rpath), "log", "-n", "1", "--format=%h %ci %s"], check=True, capture_output=True, text=True).stdout.strip()
        orig = subprocess.run(["git", "-C", str(rpath), "log", "-n", "1", "origin/main", "--format=%h %ci %s"], check=True, capture_output=True, text=True).stdout.strip()
        missing = subprocess.run(["git", "-C", str(rpath), "log", "HEAD..origin/main", "--format=%h %ci %s"], check=True, capture_output=True, text=True).stdout.strip().splitlines()
        return {"head": head, "origin_main": orig, "behind_commits": missing}

    local_ls_info = _inspect_repo(Path.home() / "experiments/layerstream")
    local_stq_info = _inspect_repo(local_stq)

    # Run fast unit sanity check on updated local `mlx-stq-trainer`
    pt_stq = subprocess.run(
        [
            sys.executable, "-m", "pytest", "-q",
            str(local_stq / "tests/test_loop_export_sushi.py"),
            str(local_stq / "tests/test_checkpoint.py"),
        ],
        cwd=str(local_stq),
        env={**os.environ, "PYTHONPATH": f"{local_stq / 'src'}:{local_stq / 'tools'}"},
        capture_output=True,
        text=True,
        check=True,
    )

    rem_py = """
import json, os, shutil, signal, subprocess, time
from pathlib import Path

# 1. Cleanly stop any in-flight `m5-ds1214-micro12-msl` trainer quantum so it restarts on updated `3302885` mlx-stq-trainer!
ps_out = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout
stopped = []
for ln in ps_out.splitlines():
    s = ln.strip()
    if s and ("xray_ds1214_micro12_msl_m5" in s or "m5-ds1214-micro12-msl" in s) and "python" in s:
        pid = int(s.split(None, 1)[0])
        if pid != os.getpid():
            try:
                os.kill(pid, signal.SIGTERM)
                stopped.append(pid)
            except ProcessLookupError:
                pass
if stopped:
    time.sleep(2.0)

# Clear cached micro12 encode receipts so `TurnEncoder` + `loop_decontam` re-encode with `3302885` fixes (preserving any written B20 entries)
shutil.rmtree(Path("/Users/jasontitus/xray_ds1214_micro12_msl_m5/stage4_balanced_b20"), ignore_errors=True)

# 2. Fast-forward `~/experiments/mlx-stq-trainer` on M5 Max to `origin/main` (`3302885`)
stq = Path.home() / "experiments/mlx-stq-trainer"
subprocess.run(["git", "-C", str(stq), "fetch", "origin", "--prune"], check=True, capture_output=True, timeout=30)
subprocess.run(["git", "-C", str(stq), "merge", "--ff-only", "origin/main"], check=True, capture_output=True, timeout=30)

def insp(p):
    p = Path.home() / p
    head = subprocess.run(["git", "-C", str(p), "log", "-n", "1", "--format=%h %ci %s"], check=True, capture_output=True, text=True).stdout.strip()
    orig = subprocess.run(["git", "-C", str(p), "log", "-n", "1", "origin/main", "--format=%h %ci %s"], check=True, capture_output=True, text=True).stdout.strip()
    missing = subprocess.run(["git", "-C", str(p), "log", "HEAD..origin/main", "--format=%h %ci %s"], check=True, capture_output=True, text=True).stdout.strip().splitlines()
    return {"head": head, "origin_main": orig, "behind_commits": missing}

print(json.dumps({
    "stopped_old_micro12_pids": stopped,
    "m5_layerstream": insp("experiments/layerstream"),
    "m5_mlx_stq_trainer": insp("experiments/mlx-stq-trainer"),
}))
"""
    m5_info = _ssh_py(m5_host, rem_py, timeout=90)
    # Also ensure M5 Max `layerstream/src` and `layerstream/scripts` match M2 Max `789f7c4` + local additions
    subprocess.run(
        ["rsync", "-az", "--exclude", "__pycache__", f"{REPO_ROOT / 'src'}/", f"{m5_host}:experiments/layerstream/src/"],
        check=True, timeout=60,
    )
    subprocess.run(
        ["rsync", "-az", "--exclude", "__pycache__", f"{REPO_ROOT / 'scripts'}/", f"{m5_host}:experiments/layerstream/scripts/"],
        check=True, timeout=60,
    )
    return {
        "ok": True,
        "m2_layerstream": local_ls_info,
        "m2_mlx_stq_trainer": local_stq_info,
        "mlx_stq_trainer_pytest": pt_stq.stdout.strip().splitlines()[-1] if pt_stq.stdout.strip() else "ok",
        **m5_info,
    }


def run_upgrade_and_bench_step(step: str, args: Any) -> dict[str, Any]:
    if step == "check-git-repos":
        return check_latest_git_repos_across_fleet(args.m5_host)
    if step == "m2-mistral5-winner-eval":
        return run_local_m2_mistral5_winner_eval_worker(
            args.scratch_dir,
            m5_host=args.m5_host,
            studio_host=args.studio_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
            ane_python=args.ane_python,
        )
    if step == "studio-minis-ds1214-w30":
        return run_parallel_studio_and_minis_ds1214_w30_worker(
            args.scratch_dir,
            m5_host=args.m5_host,
            studio_host=args.studio_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
            ane_python=args.ane_python,
        )
    if step == "sync-fleet-and-merge":
        pr3 = merge_layerstream_pr3_and_verify(args.scratch_dir, args.m5_host)
        mx = deploy_metal_xray_v21_across_fleet(
            args.scratch_dir,
            m1_host=args.m1_host,
            mini_host=args.mini_host,
            studio_host=args.studio_host,
            m5_host=args.m5_host,
        )
        su = deploy_sushi_pr1604_across_3macs(args.scratch_dir, m5_host=args.m5_host, studio_host=args.studio_host)
        dk = probe_mistral5_disk_space(args.studio_host, args.m5_host)
        rep = {"ok": True, "layerstream_pr3_merge": pr3, "metal_xray_v21_deploy": mx, "sushi_pr1604_fleet": su, "mistral5_disk_precheck": dk}
        out_p = args.scratch_dir / "v21_model_upgrades_eval/step1_sync_fleet_and_merge.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return rep
    if step == "bench-mistral5":
        return run_3mac_mistral5_nano_benchmark(
            args.scratch_dir,
            studio_host=args.studio_host,
            m5_host=args.m5_host,
        )
    if step == "rapid-5q-probe":
        from run_rapid_4q_msl_ablation import run_rapid_5q_probe_and_micro_trials
        return run_rapid_5q_probe_and_micro_trials(
            args.scratch_dir,
            m5_host=args.m5_host,
            studio_host=args.studio_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
        )
    if step == "upgrade-and-eval-models":
        return upgrade_and_evaluate_models_with_xray_v21(
            args.scratch_dir,
            m5_host=args.m5_host,
            studio_host=args.studio_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
            ane_python=args.ane_python,
        )
    if step == "zero-regression-3models":
        from run_zero_regression_fleet_supervisor import run_full_3model_zero_regression_pipeline

        return run_full_3model_zero_regression_pipeline(
            args.scratch_dir,
            m5_host=args.m5_host,
            studio_host=args.studio_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
            ane_python=args.ane_python,
        )
    if step == "zero-regression-companion":
        from run_zero_regression_fleet_supervisor import run_m5_and_studio_companion_pipeline

        return run_m5_and_studio_companion_pipeline(
            args.scratch_dir,
            m5_host=args.m5_host,
            studio_host=args.studio_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
            ane_python=args.ane_python,
        )
    if step == "tune-qwen4-and-mistral5-m2":
        from run_zero_regression_fleet_supervisor import run_m2_qwen4_mastery_and_mistral5_zero_reg

        return run_m2_qwen4_mastery_and_mistral5_zero_reg(
            args.scratch_dir,
            m5_host=args.m5_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
            ane_python=args.ane_python,
        )
    if step == "studio-probe":
        from run_zero_regression_fleet_supervisor import probe_studio_disk_and_fleet_state

        return probe_studio_disk_and_fleet_state(
            args.scratch_dir,
            studio_host=args.studio_host,
            m5_host=args.m5_host,
        )
    if step == "studio-qwen4-parallel":
        from run_zero_regression_fleet_supervisor import run_studio_parallel_qwen4_and_ds1214_accelerator

        return run_studio_parallel_qwen4_and_ds1214_accelerator(
            args.scratch_dir,
            studio_host=args.studio_host,
            m5_host=args.m5_host,
            mini_host=args.mini_host,
            m1_host=args.m1_host,
            ane_python=args.ane_python,
        )
    if step == "deploy-generalized-sushi-lora":
        from run_zero_regression_fleet_supervisor import deploy_sushi_qwen4_lora_across_3macs

        return deploy_sushi_qwen4_lora_across_3macs(
            args.scratch_dir,
            m5_host=args.m5_host,
            studio_host=args.studio_host,
        )
    if step in (
        "sync-cpu-xray-and-unstick-m5",
        "eval-embedded-12-and-evolve-smoke",
        "run-additive-booster-refinement",
        "prep-homebrew-submission",
        "run-unified-3model-round2-autopilot",
    ):
        from sync_cpu_xray_and_drive_zero_reg_loop import run_aux_fleet_step

        return run_aux_fleet_step(step, args)
    raise ValueError(f"Unknown --upgrade-and-bench-step: {step}")
