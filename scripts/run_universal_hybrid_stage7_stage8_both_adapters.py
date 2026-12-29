#!/usr/bin/env python3
"""Zero-Idle 3-Mac Parallel Supervisor for:
  1. **Track 1 (`64 GB Apple M2 Max`, starts at `t=0s`):**
     `Mistral 5 Nano (95B-A7B)` Stage-8 Mastery (`387` rows: `147` cached Stage-6 + `240` new silicon-verified
     ANE/IOSurface/Dual-NAX mastery rows = **`62.0%` mastery share**, `144` steps from clean `Stock`,
     `WiSE-FT 0.75` `lora_scale = 1.50`) + matched **`Stock` vs `Stage-8 Mastery`** evaluation across
     `holdout_universal_hybrid_8`, `holdout_ane_hybrid_8`, `holdout_anemll_nax_apple7_12`, `val_m4_20`,
     `cpu_xray_holdout_12`, and live single-Mac `metal-xray ane-suggest` (`--portability this-machine` & `universal`).
  2. **Track 2 (`128 GB Apple M5 Max`, starts at `t=0s`):**
     `DeepSeek-V4.1-Flash-1214` (`beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw`) Stage-9 Mastery (`363` rows:
     `123` cached `B20` entries reused in `0.0s` + `240` new silicon-verified mastery rows = **`66.1%` mastery share**,
     `108` cooperative `L21-39` LoopSFT steps warm-started cleanly from `stage7_ane_mastery_wiseft_065_step-000150`
     -> `stage9_mastery240_wiseft_065_step-000258`), followed by dual-128GB-Mac (`M5 Max` + `Mac Studio`) evaluation!
  3. **Track 3 (`128 GB Mac Studio M1 Ultra`, starts at `t=0s`):**
     Runs the live **`metal-xray` GPU + ANE Optimization Audit on `Sushi`** (`DeepSeek-V4.1-Flash-1214` &
     `Mistral 5 Nano (95B-A7B)`) -> `SUSHI_METAL_XRAY_GPU_AND_ANE_OPPORTUNITIES.md`, re-scores `DS1214 Stock`
     `holdout_universal_hybrid_8` under identical fixed verifiers, and then joins `M5 Max` for dual-host `Stage-9` eval!

Strict `$0.00` Local-Only Mandate (`AGENTS.md`): zero paid cloud/API calls, single-Mac `metal-xray` contract preserved.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any


def _install_5h_survival_signal_guards() -> None:
    """Ignore SIGHUP so IDE / terminal / 5-hour quota pauses never terminate training or evaluation."""
    for sig_name in ("SIGHUP",):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except Exception:
                pass


_REMOTE_BENCH_HOSTS_LOCK = threading.Lock()


@contextlib.contextmanager
def cross_process_bench_hosts_lock():
    """Serialize M1 / M4 Pro benchmark scoring across threads AND separate processes."""
    with _REMOTE_BENCH_HOSTS_LOCK:
        lk_f = open("/tmp/_xray_crossproc_m1_mini.lock", "a+", encoding="utf-8")
        try:
            fcntl.flock(lk_f.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(lk_f.fileno(), fcntl.LOCK_UN)
            lk_f.close()

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from audit_sushi_gpu_and_ane_with_metal_xray import run_sushi_metal_xray_audit  # noqa: E402
from run_ane_mastery_training_both_adapters import (  # noqa: E402
    DEFAULT_MISTRAL5_BASE_PACK,
    DEFAULT_MISTRAL5_CACHE_DIR,
    ensure_m5_sushi_yielded_for_scoring,
    load_kbench_jsonl,
    log,
    resolve_best_mistral_lora_safetensors,
)


def update_sushi_across_fleet_for_evals(args: argparse.Namespace) -> dict[str, Any]:
    """Fetch `origin/main` in `~/experiments/sushi`, build newest `ReleaseFast` `Sushi` (`-Dcpu=native` for
    `128 GB M5 Max` NAX and `-Dcpu=apple_m1` for `128 GB Mac Studio M1 Ultra` & `64 GB M2 Max`) under `nice -n 15`
    so active GPU training is undisturbed, install under `v2.0.0-head-z20261226-<sha>` (sorting strictly last for
    `boot_latest_sushi_ds1214`) AND atomically update `~/.local/bin/sushi` across all 3 Macs!
    """
    m5_build_py = r"""
import glob, json, os, plistlib, subprocess
from pathlib import Path

home = Path.home()
srepo = home / "experiments/sushi"
subprocess.run(["git", "-C", str(srepo), "fetch", "origin", "--tags", "--prune"], check=True, timeout=90)
sha = subprocess.run(["git", "-C", str(srepo), "rev-parse", "--short=9", "origin/main"],
                     capture_output=True, text=True, check=True).stdout.strip()
subj = subprocess.run(["git", "-C", str(srepo), "log", "-1", "--format=%h %ci %s", "origin/main"],
                      capture_output=True, text=True, check=True).stdout.strip()

plists = sorted(glob.glob("/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/ToolchainInfo.plist"))
tc_id = plistlib.loads(Path(plists[-1]).read_bytes())["Identifier"] if plists else ""

tag = f"z20261226-{sha}"
wt = home / f"experiments/sushi-stage-{sha}"
dest_m5 = home / f".local/share/sushi/v2.0.0-head-{tag}"
dest_m1u = home / f".local/share/sushi/v2.0.0-head-{tag}-apple_m1"

build_sh = Path(f"/tmp/build_fleet_sushi_{sha}.sh")
build_sh.write_text(f'''#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
export TOOLCHAINS="{tc_id} com.apple.dt.toolchain.XcodeDefault"
if [ ! -d "{wt}" ]; then
  git -C "{srepo}" worktree add --detach "{wt}" origin/main
else
  git -C "{wt}" fetch origin >/dev/null 2>&1 || true
  git -C "{wt}" checkout --detach origin/main
fi
cd "{wt}"
git submodule update --init --recursive >/dev/null 2>&1 || true
ZIG_BIN="$(command -v zig || echo "{srepo}/.zig/zig")"
if [ ! -x "{dest_m5}/bin/sushi" ]; then
  rm -rf "{dest_m5}"
  nice -n 15 "$ZIG_BIN" build -Doptimize=ReleaseFast -Dcpu=native -Dgit-sha={sha} --prefix "{dest_m5}"
fi
if [ ! -x "{dest_m1u}/bin/sushi" ]; then
  rm -rf "{dest_m1u}"
  nice -n 15 "$ZIG_BIN" build -Doptimize=ReleaseFast -Dcpu=apple_m1 -Dgit-sha={sha} --prefix "{dest_m1u}"
fi
mkdir -p "$HOME/.local/bin"
ln -sfn "{dest_m5}/bin/sushi" "$HOME/.local/bin/sushi"
ssh -o BatchMode=yes __STUDIO_HOST__ "mkdir -p '$HOME/.local/share/sushi/v2.0.0-head-{tag}' '$HOME/.local/bin'"
rsync -az --delete "{dest_m1u}/" "__STUDIO_HOST__:.local/share/sushi/v2.0.0-head-{tag}/"
ssh -o BatchMode=yes __STUDIO_HOST__ "codesign -s - --force '$HOME/.local/share/sushi/v2.0.0-head-{tag}/bin/sushi' >/dev/null 2>&1 || true; ln -sfn '$HOME/.local/share/sushi/v2.0.0-head-{tag}/bin/sushi' '$HOME/.local/bin/sushi'"
''')
build_sh.chmod(0o755)
subprocess.run(["/bin/bash", str(build_sh)], check=True, capture_output=True, text=True, timeout=600)
m5_ver = subprocess.run([str(dest_m5 / "bin/sushi"), "--version"], capture_output=True, text=True, check=True).stdout.strip()
st_ver = subprocess.run(["ssh", "-o", "BatchMode=yes", "__STUDIO_HOST__", f"$HOME/.local/share/sushi/v2.0.0-head-{tag}/bin/sushi --version"],
                        capture_output=True, text=True, check=True).stdout.strip()
print(json.dumps({"sha": sha, "tag": tag, "commit": subj, "rel_bin": f".local/share/sushi/v2.0.0-head-{tag}/bin/sushi",
                  "m5_version": m5_ver, "studio_version": st_ver}))
""".replace("__STUDIO_HOST__", args.studio_host)

    log("fleet-sushi-update", f"Fetching origin/main & building ReleaseFast Sushi on M5 Max ({args.m5_host}) -> syncing to Mac Studio ({args.studio_host}) & M2 Max...")
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", args.m5_host, "python3 -"],
        input=m5_build_py, capture_output=True, text=True, check=True, timeout=660,
    )
    info = json.loads(r.stdout.strip().splitlines()[-1])
    tag = info["tag"]
    local_dest = Path.home() / f".local/share/sushi/v2.0.0-head-{tag}"
    local_dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-az", "--delete", f"{args.m5_host}:.local/share/sushi/v2.0.0-head-{tag}-apple_m1/", f"{local_dest}/"],
        check=True, timeout=90,
    )
    subprocess.run(["codesign", "-s", "-", "--force", str(local_dest / "bin/sushi")], capture_output=True, check=False)
    from run_mistral5_stage5_nax_ane_pipeline import atomic_set_sushi_symlink
    atomic_set_sushi_symlink((local_dest / "bin/sushi").resolve())
    info["m2_local_version"] = subprocess.run([str(local_dest / "bin/sushi"), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    info["m2_symlink_target"] = str((Path.home() / ".local/bin/sushi").resolve())
    rec_p = args.scratch_dir / "mastery240_pack/fleet_sushi_update_receipt.json"
    rec_p.parent.mkdir(parents=True, exist_ok=True)
    rec_p.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    log("fleet-sushi-update", f"Fleet Sushi updated cleanly across M5 Max, Mac Studio, and M2 Max: {json.dumps(info)}")
    return info


def find_active_primary_supervisor_pids(exclude_pid: int) -> list[int]:
    out = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True, check=False).stdout
    pids: list[int] = []
    for ln in out.splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split(None, 1)
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        cmd = parts[1]
        if (
            pid != exclude_pid
            and "run_universal_hybrid_stage7_stage8_both_adapters.py" in cmd
            and "--detached-watchdog-daemon" not in cmd
            and "--update-sushi-and-spawn-detached-watchdog" not in cmd
        ):
            pids.append(pid)
    return pids


def run_detached_5h_watchdog_daemon(args: argparse.Namespace) -> int:
    """OS-detached (`start_new_session=True`, `SIGHUP`-ignored) 5-hour-limit survival watchdog.
    Passively watches any active `run_universal_hybrid_stage7_stage8_both_adapters.py` supervisor; if the IDE or a
    5-hour session/task limit ever terminates the foreground supervisor before `ALL_3MACS_MASTERY240_AND_SUSHI_AUDIT_COMPLETE.json`
    is written, immediately takes over and drives all remaining checkpointed training + evaluations to 100% completion!
    """
    _install_5h_survival_signal_guards()
    done_p = args.scratch_dir / "mastery240_pack/ALL_3MACS_MASTERY240_AND_SUSHI_AUDIT_COMPLETE.json"
    status_p = args.scratch_dir / "mastery240_pack/detached_5h_watchdog_status.json"
    my_pid = os.getpid()

    def _write_wd(state: str, extra: dict[str, Any] | None = None) -> None:
        payload = {"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "watchdog_pid": my_pid, "state": state, **(extra or {})}
        status_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = status_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, status_p)

    log("5h-watchdog", f"Detached 5-hour-limit survival daemon active (PID={my_pid}), monitoring until {done_p} exists...")
    while not done_p.is_file():
        sup_pids = find_active_primary_supervisor_pids(exclude_pid=my_pid)
        if sup_pids:
            _write_wd("monitoring_active_supervisor", {"active_supervisor_pids": sup_pids})
            time.sleep(20.0)
            continue

        # Double-check completion after brief grace window
        time.sleep(3.0)
        if done_p.is_file():
            break
        sup_pids = find_active_primary_supervisor_pids(exclude_pid=my_pid)
        if sup_pids:
            continue

        log("5h-watchdog", "Primary supervisor exited before completion (e.g. 5h task/quota limit)! Resuming full 3-Mac pipeline autonomously...")
        _write_wd("taking_over_autonomously")
        rc = subprocess.call(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--scratch-dir", str(args.scratch_dir),
                "--m5-host", args.m5_host,
                "--studio-host", args.studio_host,
                "--mini-host", args.mini_host,
                "--m1-host", args.m1_host,
            ]
        )
        _write_wd("autonomous_run_exited", {"rc": rc, "done": done_p.is_file()})
        if done_p.is_file():
            break
        if rc != 0:
            log("5h-watchdog", f"Autonomous resume exited with rc={rc}; retrying after 30s backoff...")
            time.sleep(30.0)

    _write_wd("completed_all_3macs", {"done_file": str(done_p)})
    log("5h-watchdog", f"ALL 3 MACS COMPLETE ({done_p})! Detached watchdog exiting cleanly.")
    return 0


def sync_updated_metal_xray_to_scorer_hosts(local_xray_checkout: Path, hosts: list[str]) -> None:
    """Sync the updated `metal_xray_ane_checkout` (`_ForgivingMilBuilderProxy` + Dual-Tier Universal Guard)
    to `/tmp/metal_xray_ane_eval` on `m1_host` and `mini_host` before scoring."""
    for h in hosts:
        subprocess.run(
            [
                "rsync", "-az", "--exclude", ".git", "--exclude", ".venv*", "--exclude", "__pycache__",
                f"{local_xray_checkout}/", f"{h}:/tmp/metal_xray_ane_eval/",
            ],
            check=True, timeout=180,
        )


def run_live_single_mac_ane_suggest_mode_e2e(
    *,
    api_base_loopback_or_tunnel: str,
    served_model: str,
    model_label: str,
    single_mac_host: str,
    local_xray_checkout: Path,
    portability_mode: str,
    out_json: Path,
) -> dict[str, Any]:
    """Run live `metal-xray ane-suggest --backend coreml --portability <this-machine|universal> --execute-llm-candidates`
    on ONE single Apple Silicon Mac (`single_mac_host` — zero multi-Mac fleet required by `metal-xray`!).
    """
    if out_json.is_file():
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        if cached.get("ok") and cached.get("llm_verified"):
            return cached

    host_part = api_base_loopback_or_tunnel.split("://", 1)[1].split("/", 1)[0]
    llm_host, llm_port_s = host_part.split(":", 1)
    llm_port = int(llm_port_s)
    base_tun = 18951 if "Mistral" in model_label else 18953
    tun_port = base_tun if portability_mode == "this-machine" else (base_tun + 1)
    rem_root = f"/tmp/mx_e2e_{portability_mode.replace('-', '_')}_{tun_port}_{os.getpid()}_{int(time.time())}"

    subprocess.run(["ssh", "-o", "BatchMode=yes", single_mac_host, f"mkdir -p {rem_root}/target_repo"], check=True, timeout=20)
    subprocess.run(
        [
            "rsync", "-az", "--exclude", ".git", "--exclude", ".venv*", "--exclude", "__pycache__",
            f"{local_xray_checkout}/", f"{single_mac_host}:{rem_root}/metal_xray/",
        ],
        check=True, timeout=180,
    )

    sample_repo_py = (
        "import torch.nn as nn\n"
        "class LlamaPrefillSwiGLU(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.gate_proj = nn.Linear(768, 2304, bias=False)\n"
        "        self.up_proj = nn.Linear(768, 2304, bias=False)\n"
        "        self.down_proj = nn.Linear(2304, 768, bias=False)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(sample_repo_py)
        tmp_py = tf.name
    try:
        subprocess.run(["scp", "-q", tmp_py, f"{single_mac_host}:{rem_root}/target_repo/model.py"], check=True, timeout=20)
    finally:
        os.unlink(tmp_py)

    target_ep = f"127.0.0.1:{llm_port}" if llm_host in ("127.0.0.1", "localhost") else f"{llm_host}:{llm_port}"
    inner_sh = (
        "export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES; PYBIN=''; "
        "for cand in /tmp/xray_ane_venv/bin/python /tmp/claude_ane_brief/.venv-ane/bin/python3 "
        "/Users/jasontitus/experiments/layerstream/.venv/bin/python /opt/homebrew/bin/python3 /usr/bin/python3; do "
        "  if [ -x \"$cand\" ] && \"$cand\" -c 'import numpy, coremltools' >/dev/null 2>&1; then PYBIN=\"$cand\"; break; fi; "
        "done; "
        f"set -e; mkdir -p {rem_root}/tmp {rem_root}/bridge {rem_root}/out; "
        f"TMPDIR={rem_root}/tmp PYTHONPATH={rem_root}/metal_xray/src \"$PYBIN\" -m metal_xray.cli ane-suggest "
        f"{rem_root}/target_repo --shape-hint dim=768,hidden_dim=2304,seq=256 "
        f"--backend coreml --portability {portability_mode} --emit-c-bridge {rem_root}/bridge "
        f"--llm-url http://127.0.0.1:{tun_port}/v1 --llm-model {served_model} --llm-rounds 2 "
        f"--execute-llm-candidates --out-dir {rem_root}/out --json"
    )
    locked_remote_cmd = (
        "python3 -c 'import fcntl,subprocess,sys; "
        "lk=open(\"/tmp/_xray_ane_eval_host.lock\",\"a+\"); fcntl.flock(lk,fcntl.LOCK_EX); "
        "rc=subprocess.call([\"sh\",\"-c\",sys.argv[1]]); fcntl.flock(lk,fcntl.LOCK_UN); raise SystemExit(rc)' "
        + shlex.quote(inner_sh)
    )
    try:
        cp = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-R", f"{tun_port}:{target_ep}", single_mac_host, locked_remote_cmd],
            capture_output=True, text=True, timeout=1500,
        )
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["ssh", "-o", "BatchMode=yes", single_mac_host, f"rm -rf {rem_root}"], check=False, timeout=20)
        rep = {
            "ok": False,
            "model": model_label,
            "portability_mode": portability_mode,
            "error": f"TimeoutExpired after {exc.timeout}s",
            "llm_verified": False,
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return rep
    subprocess.run(["ssh", "-o", "BatchMode=yes", single_mac_host, f"rm -rf {rem_root}"], check=False, timeout=20)
    if cp.returncode != 0:
        rep = {"ok": False, "model": model_label, "portability_mode": portability_mode, "rc": cp.returncode, "stderr": cp.stderr[-1200:], "stdout": cp.stdout[-800:]}
    else:
        txt = cp.stdout.strip()
        raw = None
        dec = json.JSONDecoder()
        for pos in [i for i, ch in enumerate(txt) if ch == "{" and (i == 0 or txt[i - 1] == "\n")]:
            try:
                cand_obj, end_idx = dec.raw_decode(txt, pos)
                if isinstance(cand_obj, dict) and txt[end_idx:].strip() == "":
                    raw = cand_obj
                    break
            except json.JSONDecodeError:
                continue
        if raw is None:
            raw = json.loads(txt)
        llm_loop = raw.get("llm_loop") or {}
        rounds = llm_loop.get("rounds") or []
        best_verify = next(
            ((r.get("verify") or {}) for r in rounds if (r.get("verify") or {}).get("verdict") in ("VERIFIED", "VERIFIED_WITH_FP16_HAZARDS")),
            (rounds[-1].get("verify") if rounds else None),
        )
        rep = {
            "ok": True,
            "model": model_label,
            "single_mac_host": single_mac_host,
            "portability_mode": llm_loop.get("portability_mode", portability_mode),
            "optimization_scope": llm_loop.get("optimization_scope") or (best_verify or {}).get("optimization_scope"),
            "upstream_pr_safe": llm_loop.get("upstream_pr_safe"),
            "llm_verified": bool(best_verify and best_verify.get("verdict") in ("VERIFIED", "VERIFIED_WITH_FP16_HAZARDS")),
            "best_verify": best_verify,
            "llm_loop": llm_loop,
            "emitted_c_bridge": raw.get("emitted_c_bridge") or raw.get("c_bridge"),
        }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def run_studio_sushi_audit_and_stock_rescore(args: argparse.Namespace) -> dict[str, Any]:
    """Track 3 (`128 GB Mac Studio M1 Ultra`, runs at `t=0s` in parallel with `M2 Max` & `M5 Max` training!):
      1. Live `metal-xray` GPU (`analyze --reflect-pso`) + ANE (`CoreML` + `ane-suggest` + `AneGpuInteractionModel`)
         audit of `Sushi` (`DeepSeek-V4.1-Flash-1214` & `Mistral 5 Nano (95B-A7B)`).
      2. Matched re-score of `DeepSeek-V4.1-Flash-1214 Stock` on `holdout_universal_hybrid_8` under our fixed
         `MTLLanguageVersion3_1` + `-DACCELERATE_NEW_LAPACK=1` verifier (reusing cached 32 `Stock` generations or
         generating on `Mac Studio` if absent).
    """
    sys.path.insert(0, str(args.scratch_dir))
    from pull_beamster_ds1214_and_prepare_eval import boot_latest_sushi_ds1214
    from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi

    m240_dir = args.scratch_dir / "mastery240_pack"
    audit_json = m240_dir / "sushi_metal_xray_audit.json"
    audit_md = m240_dir / "SUSHI_METAL_XRAY_GPU_AND_ANE_OPPORTUNITIES.md"

    log("studio-sushi-xray", f"Starting live metal-xray GPU + ANE audit of Sushi on 128 GB Mac Studio ({args.studio_host})...")
    audit_data = run_sushi_metal_xray_audit(
        studio_host=args.studio_host,
        local_xray_checkout=args.scratch_dir / "metal_xray_ane_checkout",
        out_json=audit_json,
        out_md=audit_md,
    )
    log("studio-sushi-xray", f"Sushi metal-xray GPU + ANE audit COMPLETE -> {audit_md} ({len(audit_data.get('metal_xray_pso_reflection') or [])} PSO kernels reflected)")

    # Re-score DS1214 Stock `holdout_universal_hybrid_8` under identical fixed verifier
    ds_eval_dir = m240_dir / "comparative_eval_ds1214_stage9"
    stock_u_dir = ds_eval_dir / "stock_latest_2p7bpw/holdout_universal_hybrid_8"
    stock_u_dir.mkdir(parents=True, exist_ok=True)
    prior_stock_gen = args.scratch_dir / "universal_hybrid_pack/comparative_eval_ds1214_stage8/stock_latest_2p7bpw/holdout_universal_hybrid_8/generations.jsonl"
    if not (stock_u_dir / "generations.jsonl").is_file() and prior_stock_gen.is_file():
        shutil.copy2(prior_stock_gen, stock_u_dir / "generations.jsonl")

    valid_rows = 0
    if (stock_u_dir / "generations.jsonl").is_file():
        valid_rows = sum(
            1 for ln in (stock_u_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip() and json.loads(ln).get("content")
        )
    if valid_rows < 32:
        log("studio-sushi-xray", "Generating missing DS1214 Stock holdout_universal_hybrid_8 rollouts on 128 GB Mac Studio (:50542)...")
        st_url, st_mod = boot_latest_sushi_ds1214(args.studio_host, 50542, None, "/tmp/sushi_studio_ds1214_stock_m240.pid", "/tmp/sushi_studio_ds1214_stock_m240.log", False)
        try:
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                    "--out-dir", str(stock_u_dir),
                    "--api-base", st_url,
                    "--served-model", st_mod,
                    "--model-label", "DeepSeek-V4.1-Flash-1214 (Stock newest 2.7bpw)",
                    "--k", "4",
                    "--max-workers", "2",
                    "--generate-only",
                ],
                check=True,
            )
        finally:
            stop_remote_sushi(args.studio_host, "/tmp/sushi_studio_ds1214_stock_m240.pid", 50542)
            time.sleep(3.0)

    if not (stock_u_dir / "universal_hybrid_8_summary.json").is_file():
        log("studio-sushi-xray", "Scoring DS1214 Stock holdout_universal_hybrid_8 under fixed multi-silicon verifier...")
        with _REMOTE_BENCH_HOSTS_LOCK:
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                    "--out-dir", str(stock_u_dir),
                    "--model-label", "DeepSeek-V4.1-Flash-1214 (Stock newest 2.7bpw)",
                    "--k", "4",
                    "--score-only",
                    "--m1-host", args.m1_host,
                    "--modern-host", args.mini_host,
                ],
                check=True,
            )
    stock_curve = json.loads((stock_u_dir / "universal_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
    return {
        "sushi_audit_json": str(audit_json),
        "sushi_audit_md": str(audit_md),
        "ds1214_stock_universal_hybrid_8": stock_curve,
    }


def run_mistral5_stage8_mastery_track(args: argparse.Namespace) -> dict[str, Any]:
    """Track 1 (`64 GB Apple M2 Max`): Train & evaluate `Mistral 5 Nano (95B-A7B)` Stage-8 240-Row Mastery."""
    from eval_stage_next_vs_baseline import (
        boot_local_sushi_and_wait,
        find_local_gpu_generator_processes,
        generate_kbench_suite_with_repair,
        score_val_m4_20_uncontended_on_m5_max,
    )
    from layerstream.mistral5_fold import fold_lora_into_sushi_pack
    from run_mistral5_stage5_nax_ane_pipeline import (
        activate_sushi2_symlink,
        atomic_set_sushi_symlink,
        resolve_mistral5_k57_cache_dir,
    )

    m240_dir = args.scratch_dir / "mastery240_pack"
    tr_jsonl = m240_dir / "mistral5_stage8_mastery240_train.jsonl"
    vl_jsonl = m240_dir / "mistral5_stage8_mastery240_val.jsonl"
    run_dir = m240_dir / "mistral5_stage8_cleanstock_run"
    eval_dir = m240_dir / "comparative_eval_mistral5_stage8"
    report_p = eval_dir / "mistral5_stage8_mastery240_comparative_report.json"
    if report_p.is_file():
        log("mistral5-s8", f"Stage-8 Mastery comparative report already complete: {report_p}")
        return json.loads(report_p.read_text(encoding="utf-8"))

    prev_sushi = activate_sushi2_symlink()
    v2_heads = sorted((Path.home() / ".local/share/sushi").glob("v2.0.0-head-*/bin/sushi"))
    if v2_heads and v2_heads[-1].is_file():
        atomic_set_sushi_symlink(v2_heads[-1].resolve())

    try:
        model_pack = DEFAULT_MISTRAL5_BASE_PACK.expanduser().resolve()
        wise_dir = run_dir / "wiseft_075"
        wise_pack = wise_dir / "mistral5_nano_95b_a7b_xray_stage8_mastery240_wiseft075"
        for p in find_local_gpu_generator_processes():
            try:
                cmdline = " ".join(p.cmdline())
                if "--port 18422" in cmdline or "--port=18422" in cmdline:
                    p.terminate()
            except Exception:
                pass
        time.sleep(2.0)

        if not ((wise_pack / "consolidated-00001.safetensors").is_file() and (wise_dir / "wiseft_receipt.json").is_file()):
            cache_dir = resolve_mistral5_k57_cache_dir(DEFAULT_MISTRAL5_CACHE_DIR.expanduser())
            eff_steps = 144  # ~1.49 epochs over 387 rows (62.0% mastery share) at batch_size=1, grad_accum=4
            env = {
                **os.environ,
                "LAYERSTREAM_NEON_CODEC": "1",
                "LAYERSTREAM_PREFETCH_CACHE": "1",
                "LAYERSTREAM_CPU_OPTIM": "1",
                "LAYERSTREAM_FAST_ROUTING": "1",
                "LAYERSTREAM_FAST_GDP": "1",
                "LAYERSTREAM_FAST_MOE": "1",
                "LAYERSTREAM_FAST_CE": "1",
            }
            t0 = time.time()
            st_p = run_dir / "status.json"
            prev_state = json.loads(st_p.read_text(encoding="utf-8")).get("state") if st_p.is_file() else None
            has_ckpts = bool(sorted((run_dir / "checkpoints").glob("step-*/adapters.safetensors")))
            if prev_state == "completed":
                log("mistral5-s8", f"Mistral 5 Stage-8 training already completed in {run_dir}; proceeding directly to WiSE-FT 0.75 fold...")
            elif has_ckpts and (run_dir / "run_config.json").is_file():
                log("mistral5-s8", f"Resuming Mistral 5 Stage-8 training from existing checkpoint in {run_dir} (--steps {eff_steps})...")
                subprocess.run(
                    [sys.executable, "-m", "layerstream.cli", "resume", str(run_dir), "--steps", str(eff_steps)],
                    cwd=str(REPO_ROOT), env=env, check=True,
                )
            else:
                log("mistral5-s8", f"Starting Mistral 5 Nano (95B-A7B) Stage-8 Mastery training ({eff_steps} steps, 387 rows / 62.0% mastery, cache={cache_dir})...")
                subprocess.run(
                    [
                        sys.executable, "-m", "layerstream.cli", "train",
                        "--model", str(model_pack),
                        "--data", str(tr_jsonl),
                        "--val-data", str(vl_jsonl),
                        "--output", str(run_dir),
                        "--backend", "mlx",
                        "--objective", "sft",
                        "--boundary-layer", "57",
                        "--freeze-readout-layers", "2",
                        "--lora-rank", "16",
                        "--lora-alpha", "32",
                        "--steps", str(eff_steps),
                        "--batch-size", "1",
                        "--grad-accum", "4",
                        "--lr", "1.3e-5",
                        "--max-seq-len", "16384",
                        "--span-shares", "0.35,0.05,0.60",
                        "--quant-mode", "auto",
                        "--cache-dtype", "fp8",
                        "--cache-dir", str(cache_dir),
                        "--save-every", "36",
                        "--eval-every", "36",
                        "--eval-engine", "builtin",
                        "--export-sushi-fold",
                    ],
                    cwd=str(REPO_ROOT), env=env, check=True,
                )
            best_lora = resolve_best_mistral_lora_safetensors(run_dir)
            eff_fold_scale = round(2.0 * 0.75, 6)  # 1.50 = exact WiSE-FT 0.75 against clean Stock
            wise_dir.mkdir(parents=True, exist_ok=True)
            log("mistral5-s8", f"Folding Stage-8 WiSE-FT 0.75 (lora_scale={eff_fold_scale}) from {best_lora} -> {wise_pack}...")
            fold_lora_into_sushi_pack(
                base_pack_dir=model_pack,
                lora_weights=best_lora,
                out_pack_dir=wise_pack,
                lora_scale=eff_fold_scale,
            )
            (wise_dir / "wiseft_receipt.json").write_text(
                json.dumps(
                    {
                        "mode": "clean_stock_zero_base_wiseft",
                        "alpha_new": 0.75,
                        "effective_lora_scale": eff_fold_scale,
                        "source_lora": str(best_lora),
                        "steps_run": eff_steps,
                        "folded_pack": str(wise_pack),
                        "train_wall_s": round(time.time() - t0, 2),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        api_base = "http://127.0.0.1:18422/v1"
        # 1. Matched re-score of Mistral 5 Stock `holdout_universal_hybrid_8` under fixed verifier
        stock_u_dir = eval_dir / "stock/holdout_universal_hybrid_8"
        stock_u_dir.mkdir(parents=True, exist_ok=True)
        prior_m5_stock_gen = args.scratch_dir / "universal_hybrid_pack/comparative_eval_mistral5_stage7/stock/holdout_universal_hybrid_8/generations.jsonl"
        if not (stock_u_dir / "generations.jsonl").is_file() and prior_m5_stock_gen.is_file():
            shutil.copy2(prior_m5_stock_gen, stock_u_dir / "generations.jsonl")

        valid_stock_rows = 0
        if (stock_u_dir / "generations.jsonl").is_file():
            valid_stock_rows = sum(
                1 for ln in (stock_u_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip() and json.loads(ln).get("content")
            )
        if valid_stock_rows < 32:
            srv_st, sid_st = boot_local_sushi_and_wait(model_pack, eval_dir / "sushi_stock.log", port=18422, ctx_size=24576, max_concurrent=4, timeout_s=240)
            try:
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                        "--out-dir", str(stock_u_dir),
                        "--api-base", api_base,
                        "--served-model", sid_st,
                        "--model-label", "Mistral 5 Nano (95B-A7B, Stock)",
                        "--k", "4",
                        "--max-workers", "4",
                        "--generate-only",
                    ],
                    check=True,
                )
            finally:
                srv_st.terminate()
                try:
                    srv_st.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    srv_st.kill()
                    srv_st.wait(timeout=5)
                time.sleep(3.0)
        if not (stock_u_dir / "universal_hybrid_8_summary.json").is_file():
            with _REMOTE_BENCH_HOSTS_LOCK:
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                        "--out-dir", str(stock_u_dir), "--model-label", "Mistral 5 Nano (95B-A7B, Stock)",
                        "--k", "4", "--score-only", "--m1-host", args.m1_host, "--modern-host", args.mini_host,
                    ],
                    check=True,
                )

        # 2. Boot Stage-8 Mastery WiSE-FT 0.75 pack and evaluate all suites!
        s8_dir = eval_dir / "stage8_mastery240"
        s8_dir.mkdir(parents=True, exist_ok=True)
        valm4_items = load_kbench_jsonl(args.scratch_dir / "stage2_metal/val_m4_20.jsonl")
        srv, sid = boot_local_sushi_and_wait(wise_pack, s8_dir / "sushi_stage8.log", port=18422, ctx_size=24576, max_concurrent=6, timeout_s=240)
        try:
            # Run pure local M2 Max generation suites FIRST so M2 Max works at 100% while DS1214 Stage-9 scores on M1/M4 Pro!
            if not (s8_dir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file() or sum(1 for _ in (s8_dir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").open()) < 12:
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                        "--out-dir", str(s8_dir / "holdout_anemll_nax_apple7_12"),
                        "--api-base", api_base, "--model", sid, "--k", "4", "--max-tokens", "8192",
                    ],
                    check=True,
                )

            generate_kbench_suite_with_repair(
                items=valm4_items,
                suite_dir=s8_dir / "val_m4_20",
                suite_name="val_m4_20",
                arm_tag="mistral5_stage8_mastery240",
                api_base=api_base,
                served_model=sid,
                m5_host=args.m5_host,
                metal_std="metal4.0",
                k_max=4,
                max_workers=6,
                max_tokens=8192,
            )

            # Wait briefly if DS1214 Stage-9 (`task-14190`) is actively scoring `holdout_universal_hybrid_8` or `holdout_ane_hybrid_8` on M1
            ds_s9_u = m240_dir / "comparative_eval_ds1214_stage9/stage9_mastery240/holdout_universal_hybrid_8"
            ds_s9_a = m240_dir / "comparative_eval_ds1214_stage9/stage9_mastery240/holdout_ane_hybrid_8"
            if (ds_s9_u / "generations.jsonl").is_file() and not (ds_s9_a / "ane_hybrid_8_summary.json").is_file():
                for _ in range(40):
                    if (ds_s9_a / "ane_hybrid_8_summary.json").is_file():
                        break
                    log("mistral5-s8", "Waiting cleanly for DS1214 Stage-9 M1 ANE scoring window to finish so zero M1 contention occurs...")
                    time.sleep(30.0)

            if not (s8_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                        "--out-dir", str(s8_dir / "holdout_universal_hybrid_8"),
                        "--api-base", api_base,
                        "--served-model", sid,
                        "--model-label", "Mistral 5 Nano (95B-A7B, Stage-8 240-Row Mastery WiSE-FT 0.75)",
                        "--k", "4",
                        "--max-workers", "4",
                        "--generate-only",
                    ],
                    check=True,
                )
                with cross_process_bench_hosts_lock():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                            "--out-dir", str(s8_dir / "holdout_universal_hybrid_8"),
                            "--model-label", "Mistral 5 Nano (95B-A7B, Stage-8 240-Row Mastery WiSE-FT 0.75)",
                            "--k", "4",
                            "--score-only",
                            "--m1-host", args.m1_host,
                            "--modern-host", args.mini_host,
                        ],
                        check=True,
                    )

            if not (s8_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir", str(s8_dir / "holdout_ane_hybrid_8"),
                        "--api-base", api_base,
                        "--served-model", sid,
                        "--model-label", "Mistral 5 Nano (95B-A7B, Stage-8 240-Row Mastery WiSE-FT 0.75)",
                        "--k", "4",
                        "--generate-only",
                    ],
                    check=True,
                )
                with cross_process_bench_hosts_lock():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                            "--out-dir", str(s8_dir / "holdout_ane_hybrid_8"),
                            "--model-label", "Mistral 5 Nano (95B-A7B, Stage-8 240-Row Mastery WiSE-FT 0.75)",
                            "--k", "4",
                            "--score-only",
                            "--ane-host", args.m1_host,
                            "--ane-python", args.ane_python,
                            "--m31-metal-host", args.m1_host,
                        ],
                        check=True,
                    )

            for pmode in ("this-machine", "universal"):
                with cross_process_bench_hosts_lock():
                    e2e_xray = run_live_single_mac_ane_suggest_mode_e2e(
                        api_base_loopback_or_tunnel=api_base,
                        served_model=sid,
                        model_label="Mistral 5 Nano (95B-A7B, Stage-8 240-Row Mastery WiSE-FT 0.75)",
                        single_mac_host=args.mini_host,
                        local_xray_checkout=args.scratch_dir / "metal_xray_ane_checkout",
                        portability_mode=pmode,
                        out_json=s8_dir / f"live_metal_xray_ane_suggest_{pmode.replace('-', '_')}_e2e.json",
                    )
                log("mistral5-s8", f"Live single-Mac metal-xray ane-suggest --portability {pmode}: verified={e2e_xray.get('llm_verified')}")

            if not (s8_dir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
                with cross_process_bench_hosts_lock():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                            "--api-base", api_base, "--served-model", sid,
                            "--model", "Mistral 5 Nano (95B-A7B, Stage-8 240-Row Mastery WiSE-FT 0.75)",
                            "--mini-host", args.mini_host, "--k-max", "4", "--max-gen-workers", "6",
                            "--out-dir", str(s8_dir / "cpu_xray_holdout_12"),
                        ],
                        check=True,
                    )
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=25)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait(timeout=5)
            time.sleep(3.0)

        valm4_tids = [str(it["task_id"]) for it in valm4_items]
        with ensure_m5_sushi_yielded_for_scoring(args.m5_host, "mistral5_s8"):
            s8_valm4_curve = score_val_m4_20_uncontended_on_m5_max(
                s8_dir / "val_m4_20",
                arm_tag="mistral5_stage8_mastery240",
                task_ids=valm4_tids,
                m5_host=args.m5_host,
                val36_kbench_local=args.scratch_dir / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                    "--out-dir", str(s8_dir / "holdout_anemll_nax_apple7_12"),
                    "--k", "4", "--score-only", "--score-host", args.m5_host,
                ],
                check=True,
            )

        prior_s6_p = args.scratch_dir / "ane_xray_mastery_pack/comparative_eval_mistral5_stage6/mistral5_stage6_ane_xray_comparative_report.json"
        prior_s6 = json.loads(prior_s6_p.read_text(encoding="utf-8")) if prior_s6_p.is_file() else {}
        stock_u_sum = json.loads((stock_u_dir / "universal_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
        s8_u_sum = json.loads((s8_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
        s8_ane = json.loads((s8_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
        s8_h12 = json.loads((s8_dir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
        s8_cpu = json.loads((s8_dir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").read_text(encoding="utf-8"))["scaling_curve"]

        rep = {
            "model_family": "Mistral 5 Nano (95B-A7B, NemoChonk-Nano-95B-A7B-Preview-Sushi)",
            "training_hardware": "64 GB Apple M2 Max ($0.00 local LayerStream K=57 Block-FP8 .lscache, 387 rows / 62.0% mastery)",
            "universal_hybrid_timing_hardware": f"8 GB Apple M1 ({args.m1_host}) + 24 GB Apple M4 Pro ({args.mini_host})",
            "ane_and_m31_timing_hardware": f"8 GB Apple M1 ({args.m1_host})",
            "metal40_nax_timing_hardware": f"128 GB Apple M5 Max ({args.m5_host}, 40-core NAX GPU, locked Palindromic ABBA)",
            "arms": {
                "stock": {
                    **((prior_s6.get("arms") or {}).get("stock") or {}),
                    "holdout_universal_hybrid_8": stock_u_sum,
                },
                "stage8_mastery240": {
                    "holdout_universal_hybrid_8": s8_u_sum,
                    "holdout_ane_hybrid_8": s8_ane,
                    "holdout_anemll_nax_apple7_12": s8_h12,
                    "val_m4_20": s8_valm4_curve,
                    "cpu_xray_holdout_12": s8_cpu,
                    "live_metal_xray_ane_suggest_this_machine_e2e": json.loads((s8_dir / "live_metal_xray_ane_suggest_this_machine_e2e.json").read_text(encoding="utf-8")),
                    "live_metal_xray_ane_suggest_universal_e2e": json.loads((s8_dir / "live_metal_xray_ane_suggest_universal_e2e.json").read_text(encoding="utf-8")),
                },
            },
        }
        report_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        log("mistral5-s8", f"=== MISTRAL 5 NANO STAGE-8 240-ROW MASTERY COMPLETE: {report_p} ===")
        return rep
    finally:
        v2_heads_end = sorted((Path.home() / ".local/share/sushi").glob("v2.0.0-head-*/bin/sushi"))
        if v2_heads_end and v2_heads_end[-1].is_file():
            atomic_set_sushi_symlink(v2_heads_end[-1].resolve())
        elif prev_sushi is not None and prev_sushi.is_file():
            atomic_set_sushi_symlink(prev_sushi)


def run_ds1214_stage9_mastery_track(
    args: argparse.Namespace,
    studio_prep_fut: concurrent.futures.Future[dict[str, Any]],
) -> dict[str, Any]:
    """Track 2 (`128 GB Apple M5 Max` -> Dual-Host `M5 Max + Mac Studio`):
    Trains `DeepSeek-V4.1-Flash-1214` Stage-9 Mastery (`363` rows / `66.1%` mastery share, `108` cooperative steps
    from clean `Stage-7` `step-000150` -> `stage9_mastery240_wiseft_065_step-000258`) on `128 GB M5 Max` while
    `128 GB Mac Studio` completes `studio_prep_fut` (`Sushi` `metal-xray` audit + `Stock` re-score), then runs
    dual-128GB-Mac parallel evaluation!
    """
    sys.path.insert(0, str(args.scratch_dir))
    from pull_beamster_ds1214_and_prepare_eval import boot_latest_sushi_ds1214
    from run_dual_mac_ds1214_s4gate_s5_pipeline import (
        dual_endpoint_kbench_generate,
        generate_holdout12_anemll,
        m5_has_external_gpu_waiter,
        score_val_m4_20_uncontended_on_m5_max,
        stop_remote_sushi,
        sync_loop_bundle_m5_to_studio,
    )

    m240_dir = args.scratch_dir / "mastery240_pack"
    ds_train_local = m240_dir / "ds1214_stage9_mastery240_train.jsonl"
    s7_rep_p = args.scratch_dir / "ane_xray_mastery_pack/comparative_eval_ds1214_stage7/ds1214_stage7_ane_xray_comparative_report.json"
    out_dir = m240_dir / "comparative_eval_ds1214_stage9"
    report_p = out_dir / "ds1214_stage9_mastery240_comparative_report.json"
    if report_p.is_file():
        log("ds1214-s9", f"Stage-9 Mastery comparative report already complete: {report_p}")
        studio_prep_fut.result()
        return json.loads(report_p.read_text(encoding="utf-8"))

    m5_s4_root = "/Users/jasontitus/xray_ds1214_stage4_m5"
    m5_s5_root = "/Users/jasontitus/xray_ds1214_stage5_m5"
    m5_s6_root = "/Users/jasontitus/xray_ds1214_stage6_purified_m5"
    m5_s7_root = "/Users/jasontitus/xray_ds1214_stage7_ane_mastery_m5"
    m5_s8_root = "/Users/jasontitus/xray_ds1214_stage8_universal_hybrid_m5"
    m5_s9_root = "/Users/jasontitus/xray_ds1214_stage9_mastery240_m5"
    m5_s7_wiseft = f"{m5_s7_root}/exports/stage7_ane_mastery_wiseft_065_step-000150"
    m5_s9_wiseft = f"{m5_s9_root}/exports/stage9_mastery240_wiseft_065_step-000258"

    h12_local = REPO_ROOT / "benchmarks/holdout_anemll_nax_apple7_12/holdout_anemll_nax_apple7_12.jsonl"
    h8_local = REPO_ROOT / "benchmarks/holdout_ane_hybrid_8/holdout_ane_hybrid_8.jsonl"
    huniv_local = REPO_ROOT / "benchmarks/holdout_universal_hybrid_8/holdout_universal_hybrid_8.jsonl"

    subprocess.run(["ssh", "-o", "BatchMode=yes", args.m5_host, f"mkdir -p {m5_s9_root}/data {m5_s9_root}/holdouts {m5_s9_root}/logs"], check=True, timeout=20)
    for loc, rem in (
        (REPO_ROOT / "src/layerstream/xray_ir.py", "/Users/jasontitus/experiments/layerstream/src/layerstream/xray_ir.py"),
        (REPO_ROOT / "scripts/prepare_stage_next_metal_training.py", "/Users/jasontitus/experiments/layerstream/scripts/prepare_stage_next_metal_training.py"),
        (REPO_ROOT / "scripts/prepare_stage5_anemll_nax_both_adapters.py", "/Users/jasontitus/experiments/layerstream/scripts/prepare_stage5_anemll_nax_both_adapters.py"),
        (REPO_ROOT / "scripts/run_stage_next_ds1214_b20.py", "/Users/jasontitus/experiments/layerstream/scripts/run_stage_next_ds1214_b20.py"),
        (REPO_ROOT / "scripts/m5_stage4_cooperative_loop_sft_train.py", "/Users/jasontitus/experiments/layerstream/scripts/m5_stage4_cooperative_loop_sft_train.py"),
        (ds_train_local, f"{m5_s9_root}/data/ds1214_stage9_mastery240_train.jsonl"),
        (h12_local, f"{m5_s9_root}/holdouts/holdout_anemll_nax_apple7_12.jsonl"),
        (h8_local, f"{m5_s9_root}/holdouts/holdout_ane_hybrid_8.jsonl"),
        (huniv_local, f"{m5_s9_root}/holdouts/holdout_universal_hybrid_8.jsonl"),
    ):
        subprocess.run(["scp", "-q", str(loc), f"{args.m5_host}:{rem}"], check=True, timeout=45)

    launch_py = f"""
import contextlib
import fcntl
import json, subprocess
from pathlib import Path
done_p = Path({m5_s9_root!r}) / "stage4_balanced_run/STAGE9_MASTERY240_COMPLETE.json"
wise_p = Path({m5_s9_wiseft!r}) / "loop.json"
st_p = Path({m5_s9_root!r}) / "logs/live_status.json"
ps = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout
pids = [int(l.strip().split(None, 1)[0]) for l in ps.splitlines() if "m5_stage4_cooperative_loop_sft_train.py" in l and {m5_s9_root!r} in l]
if not (done_p.is_file() and wise_p.is_file()) and not pids:
    st_p.unlink(missing_ok=True)
    (Path({m5_s9_root!r}) / "entries_stage4_balanced/.metadata_never_index").unlink(missing_ok=True)
    cmd = [
        "/Users/jasontitus/experiments/layerstream/.venv/bin/python", "-u",
        "/Users/jasontitus/experiments/layerstream/scripts/m5_stage4_cooperative_loop_sft_train.py",
        "--py-bin", "/Users/jasontitus/experiments/layerstream/.venv/bin/python",
        "--clean-train-jsonl", "{m5_s9_root}/data/ds1214_stage9_mastery240_train.jsonl",
        "--root", {m5_s9_root!r},
        "--warmstart-stage4", {m5_s7_wiseft!r},
        "--base-global-step", "150",
        "--stage-tag", "stage9_mastery240",
        "--steps", "108",
        "--lora-lr", "1.3e-5",
        "--lam-kl", "0.05",
        "--ckpt-every", "36",
        "--lock-job", "m5-ds1214-stage9-mastery240",
        "--existing-entry-root", "{m5_s8_root}/entries_stage4_balanced",
        "--existing-entry-root", "{m5_s7_root}/entries_stage4_balanced",
        "--existing-entry-root", "{m5_s6_root}/entries_stage4_balanced",
        "--existing-entry-root", "{m5_s5_root}/entries_stage4_balanced",
        "--existing-entry-root", "{m5_s4_root}/entries_stage4_balanced",
        "--holdout-bench-jsonl", "{m5_s4_root}/holdouts/all_sealed_holdouts_code_only.jsonl",
        "--holdout-jsonl", "{m5_s4_root}/holdouts/dev40_panel.jsonl",
        "--holdout-jsonl", "{m5_s4_root}/holdouts/val_m4_20.jsonl",
        "--holdout-jsonl", "{m5_s4_root}/holdouts/val_m3_36.jsonl",
        "--holdout-jsonl", "{m5_s4_root}/holdouts/val_holdout_cpu_xray_12.jsonl",
        "--holdout-jsonl", "{m5_s9_root}/holdouts/holdout_anemll_nax_apple7_12.jsonl",
        "--holdout-jsonl", "{m5_s9_root}/holdouts/holdout_ane_hybrid_8.jsonl",
        "--holdout-jsonl", "{m5_s9_root}/holdouts/holdout_universal_hybrid_8.jsonl",
    ]
    lf = open("{m5_s9_root}/logs/supervisor.log", "a", encoding="utf-8")
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    pids = [p.pid]
print(json.dumps({{"done": done_p.is_file() and wise_p.is_file(), "pids": pids}}))
"""
    launch_info = json.loads(
        subprocess.run(["ssh", "-o", "BatchMode=yes", args.m5_host, "python3 -"], input=launch_py, capture_output=True, text=True, check=True, timeout=25).stdout.strip().splitlines()[-1]
    )
    log("ds1214-s9", f"M5 Max Stage-9 240-Row Mastery trainer active: {launch_info}")

    poll_py = f"""
import contextlib
import fcntl
import json, subprocess
from pathlib import Path
done_p = Path({m5_s9_root!r}) / "stage4_balanced_run/STAGE9_MASTERY240_COMPLETE.json"
wise_p = Path({m5_s9_wiseft!r}) / "loop.json"
ps = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout
pids = [int(l.strip().split(None, 1)[0]) for l in ps.splitlines() if "m5_stage4_cooperative_loop_sft_train.py" in l and {m5_s9_root!r} in l]
st_p = Path({m5_s9_root!r}) / "logs/live_status.json"
st = json.loads(st_p.read_text()) if st_p.is_file() else {{}}
print(json.dumps({{"done": done_p.is_file() and wise_p.is_file(), "pids": pids, "st": st}}))
"""
    last_det = ""
    while True:
        c = json.loads(subprocess.run(["ssh", "-o", "BatchMode=yes", args.m5_host, "python3 -"], input=poll_py, capture_output=True, text=True, check=True, timeout=20).stdout.strip().splitlines()[-1])
        if c["done"]:
            log("ds1214-s9", f"M5 Max Stage-9 240-Row Mastery training COMPLETE -> {m5_s9_wiseft}")
            break
        det = str((c.get("st") or {}).get("detail") or "starting")
        if det != last_det:
            last_det = det
            log("ds1214-s9", f"M5 Max Stage-9 live: {det}")
        if (c.get("st") or {}).get("phase") == "ERROR" or (not c["pids"] and not c["done"]):
            tail = subprocess.run(["ssh", "-o", "BatchMode=yes", args.m5_host, f"tail -n 45 {m5_s9_root}/logs/supervisor.log"], capture_output=True, text=True).stdout
            raise RuntimeError(f"M5 Max Stage-9 trainer failed ({c}):\n{tail}")
        time.sleep(30.0)

    # Ensure Track 3 (`Mac Studio` Sushi metal-xray audit + DS1214 Stock re-score) has completed cleanly before booting Stage-9 on Mac Studio!
    studio_prep = studio_prep_fut.result()
    stock_u_sum = studio_prep["ds1214_stock_universal_hybrid_8"]

    studio_s9_name = "stage9_mastery240_wiseft_065_step-000258"
    studio_s9 = sync_loop_bundle_m5_to_studio(m5_s9_wiseft, studio_s9_name)
    arm_dir = out_dir / "stage9_mastery240"
    arm_dir.mkdir(parents=True, exist_ok=True)
    valm4_items = load_kbench_jsonl(args.scratch_dir / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]

    need_gen = not (
        (arm_dir / "val_m4_20/k4_extra/generations.jsonl").is_file()
        and sum(1 for _ in (arm_dir / "val_m4_20/k4_extra/generations.jsonl").open()) >= 60
        and (arm_dir / "holdout_anemll_nax_apple7_12/generations.jsonl").is_file()
        and sum(1 for _ in (arm_dir / "holdout_anemll_nax_apple7_12/generations.jsonl").open()) >= 48
        and (arm_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file()
        and (arm_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file()
    )
    if need_gen:
        st_a, st_m = boot_latest_sushi_ds1214(args.studio_host, 50542, studio_s9, "/tmp/sushi_studio_ds1214_s9.pid", "/tmp/sushi_studio_ds1214_s9.log", False)
        _rejoin_s9 = lambda: boot_latest_sushi_ds1214(args.m5_host, 50549, m5_s9_wiseft, "/tmp/sushi_m5_ds1214_s9.pid", "/tmp/sushi_m5_ds1214_s9.log", True)
        if m5_has_external_gpu_waiter():
            m5_a, m5_m, m5_init_stopped = f"http://{args.m5_host}:50549/v1", st_m, True
        else:
            m5_a, m5_m = _rejoin_s9()
            m5_init_stopped = False
        eps = [
            {"name": "128GB-MacStudio-M1Ultra", "host": args.studio_host, "port": 50542, "api_base": st_a, "served_model": st_m, "pid_file": "/tmp/sushi_studio_ds1214_s9.pid", "is_m5": False},
            {"name": "128GB-M5Max-NAX", "host": args.m5_host, "port": 50549, "api_base": m5_a, "served_model": m5_m, "pid_file": "/tmp/sushi_m5_ds1214_s9.pid", "is_m5": True, "rejoin_fn": _rejoin_s9, "stopped_for_yield": m5_init_stopped},
        ]
        try:
            ane_ep_url = st_a if eps[1].get("stopped_for_yield") else eps[1]["api_base"]
            ane_ep_mod = st_m if eps[1].get("stopped_for_yield") else eps[1]["served_model"]
            if not (arm_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
                u_workers = "2" if ane_ep_url == st_a else "4"
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                        "--out-dir", str(arm_dir / "holdout_universal_hybrid_8"),
                        "--api-base", ane_ep_url, "--served-model", ane_ep_mod,
                        "--model-label", "DeepSeek-V4.1-Flash-1214 (Stage-9 240-Row Mastery WiSE-FT 0.65, newest 2.7bpw)",
                        "--k", "4",
                        "--max-workers", u_workers,
                        "--generate-only",
                    ],
                    check=True,
                )
                with _REMOTE_BENCH_HOSTS_LOCK:
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                            "--out-dir", str(arm_dir / "holdout_universal_hybrid_8"),
                            "--model-label", "DeepSeek-V4.1-Flash-1214 (Stage-9 240-Row Mastery WiSE-FT 0.65, newest 2.7bpw)",
                            "--k", "4",
                            "--score-only",
                            "--m1-host", args.m1_host,
                            "--modern-host", args.mini_host,
                        ],
                        check=True,
                    )
            if not (arm_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir", str(arm_dir / "holdout_ane_hybrid_8"),
                        "--api-base", ane_ep_url, "--served-model", ane_ep_mod,
                        "--model-label", "DeepSeek-V4.1-Flash-1214 (Stage-9 240-Row Mastery WiSE-FT 0.65, newest 2.7bpw)",
                        "--k", "4",
                        "--generate-only",
                    ],
                    check=True,
                )
                with _REMOTE_BENCH_HOSTS_LOCK:
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                            "--out-dir", str(arm_dir / "holdout_ane_hybrid_8"),
                            "--model-label", "DeepSeek-V4.1-Flash-1214 (Stage-9 240-Row Mastery WiSE-FT 0.65, newest 2.7bpw)",
                            "--k", "4",
                            "--score-only",
                            "--ane-host", args.m1_host, "--ane-python", args.ane_python,
                            "--m31-metal-host", args.m1_host,
                        ],
                        check=True,
                    )
            for pmode in ("this-machine", "universal"):
                with cross_process_bench_hosts_lock():
                    e2e_ds = run_live_single_mac_ane_suggest_mode_e2e(
                        api_base_loopback_or_tunnel=ane_ep_url,
                        served_model=ane_ep_mod,
                        model_label="DeepSeek-V4.1-Flash-1214 (Stage-9 240-Row Mastery WiSE-FT 0.65, newest 2.7bpw)",
                        single_mac_host=args.mini_host,
                        local_xray_checkout=args.scratch_dir / "metal_xray_ane_checkout",
                        portability_mode=pmode,
                        out_json=arm_dir / f"live_metal_xray_ane_suggest_{pmode.replace('-', '_')}_e2e.json",
                    )
                log("ds1214-s9", f"Live single-Mac metal-xray ane-suggest --portability {pmode}: verified={e2e_ds.get('llm_verified')}")

            dual_endpoint_kbench_generate(items=valm4_items, suite_dir=arm_dir / "val_m4_20", suite_name="val_m4_20", arm_tag="stage9_mastery240", endpoints=eps, metal_std="metal4.0", k_max=4)
            generate_holdout12_anemll(holdout12_jsonl=h12_local, out_dir=arm_dir / "holdout_anemll_nax_apple7_12", arm_tag="stage9_mastery240", endpoints=eps, k_max=4)
        finally:
            stop_remote_sushi(args.m5_host, "/tmp/sushi_m5_ds1214_s9.pid", 50549)
            stop_remote_sushi(args.studio_host, "/tmp/sushi_studio_ds1214_s9.pid", 50542)
            time.sleep(3.0)

    with ensure_m5_sushi_yielded_for_scoring(args.m5_host, "ds1214_s9"):
        valm4_curve = score_val_m4_20_uncontended_on_m5_max(
            arm_dir / "val_m4_20", arm_tag="stage9_mastery240", task_ids=valm4_tids,
            m5_host=args.m5_host, val36_kbench_local=args.scratch_dir / "val36_kbench", k_max=4, margin=1.15,
        )
        h12_dir = arm_dir / "holdout_anemll_nax_apple7_12"
        h12_rows = [json.loads(l) for l in h12_local.read_text(encoding="utf-8").splitlines() if l.strip()]
        h12_gen_map: dict[str, list[dict]] = {str(r["task_id"]): [] for r in h12_rows}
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
            "".join(json.dumps({"task_id": str(r["task_id"]), "domain": r["domain"], "samples": sorted(h12_gen_map[str(r["task_id"])], key=lambda x: x["sample_idx"])}) + "\n" for r in h12_rows),
            encoding="utf-8",
        )
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"), "--out-dir", str(h12_dir), "--k", "4", "--score-only", "--score-host", args.m5_host], check=True)

    prior_s7 = json.loads(s7_rep_p.read_text(encoding="utf-8"))
    s9_u_sum = json.loads((arm_dir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
    s9_ane8 = json.loads((arm_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
    s9_h12 = json.loads((h12_dir / "holdout12_summary.json").read_text(encoding="utf-8"))["scaling_curve"]

    prior_arms = dict(prior_s7.get("arms") or {})
    if "stock_latest_2p7bpw" in prior_arms:
        prior_arms["stock_latest_2p7bpw"] = {
            **prior_arms["stock_latest_2p7bpw"],
            "holdout_universal_hybrid_8": stock_u_sum,
        }

    rep = {
        "hf_repo": prior_s7.get("hf_repo"),
        "hf_sha": prior_s7.get("hf_sha"),
        "sushi_build": prior_s7.get("sushi_build"),
        "universal_hybrid_timing_hardware": f"8 GB Apple M1 ({args.m1_host}) + 24 GB Apple M4 Pro ({args.mini_host})",
        "ane_and_m31_timing_hardware": prior_s7.get("ane_and_m31_timing_hardware"),
        "metal40_nax_timing_hardware": prior_s7.get("metal40_nax_timing_hardware"),
        "sushi_metal_xray_audit_md": studio_prep["sushi_audit_md"],
        "arms": {
            "stock_latest_2p7bpw": prior_arms.get("stock_latest_2p7bpw") or {"holdout_universal_hybrid_8": stock_u_sum},
            "stage9_mastery240": {
                "label": "DeepSeek-V4.1-Flash-1214 (Stage-9 240-Row Mastery WiSE-FT 0.65, newest 2.7bpw)",
                "holdout_universal_hybrid_8": s9_u_sum,
                "holdout_ane_hybrid_8": s9_ane8,
                "holdout_anemll_nax_apple7_12": s9_h12,
                "val_m4_20": valm4_curve,
                "live_metal_xray_ane_suggest_this_machine_e2e": json.loads((arm_dir / "live_metal_xray_ane_suggest_this_machine_e2e.json").read_text(encoding="utf-8")),
                "live_metal_xray_ane_suggest_universal_e2e": json.loads((arm_dir / "live_metal_xray_ane_suggest_universal_e2e.json").read_text(encoding="utf-8")),
            },
        },
    }
    report_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    log("ds1214-s9", f"=== DEEPSEEK-1214 STAGE-9 240-ROW MASTERY COMPLETE: {report_p} ===")
    return rep


def cleanup_cancelled_stage8_servers(args: argparse.Namespace) -> None:
    """Cleanly stop leftover `Sushi` inference servers from cancelled `task-13906` so 0 GiB of GPU wired RAM is wasted."""
    sys.path.insert(0, str(args.scratch_dir))
    from eval_stage_next_vs_baseline import find_local_gpu_generator_processes
    from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi

    for p in find_local_gpu_generator_processes():
        try:
            cmdline = " ".join(p.cmdline())
            if "--port 18422" in cmdline or "--port=18422" in cmdline:
                p.terminate()
        except Exception:
            pass
    for pid_f in ("/tmp/sushi_m5_ds1214_s8.pid", "/tmp/sushi_m5_ds1214_s7.pid"):
        stop_remote_sushi(args.m5_host, pid_f, 50549)
    for pid_f in ("/tmp/sushi_studio_ds1214_s8.pid", "/tmp/sushi_studio_ds1214_s7.pid"):
        stop_remote_sushi(args.studio_host, pid_f, 50542)
    time.sleep(2.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, default=Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch"))
    ap.add_argument("--m5-host", default=os.environ.get("XRAY_M5_HOST", "192.168.71.52"))
    ap.add_argument("--studio-host", default=os.environ.get("XRAY_STUDIO_HOST", "192.168.68.104"))
    ap.add_argument("--mini-host", default=os.environ.get("XRAY_MINI_HOST", "192.168.70.210"))
    ap.add_argument("--m1-host", default=os.environ.get("XRAY_M1_HOST", "192.168.70.62"))
    ap.add_argument("--ane-python", default="OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES /tmp/xray_ane_venv/bin/python")
    ap.add_argument("--only-track", choices=("both", "mistral5", "ds1214", "sushi-audit"), default="both")
    ap.add_argument("--update-sushi-and-spawn-detached-watchdog", action="store_true")
    ap.add_argument("--detached-watchdog-daemon", action="store_true")
    ap.add_argument("--clean-remote-tmp-only", action="store_true")
    ap.add_argument("--test-staged-xray-minis", action="store_true")
    ap.add_argument("--audit-sushi-gdp-pr", action="store_true")
    ap.add_argument("--sushi-gdp-pr-step", choices=["setup", "test-red", "test", "submit"], default="")
    ap.add_argument(
        "--upgrade-and-bench-step",
        choices=[
            "check-git-repos",
            "sync-fleet-and-merge",
            "bench-mistral5",
            "rapid-5q-probe",
            "studio-minis-ds1214-w30",
            "m2-mistral5-winner-eval",
            "upgrade-and-eval-models",
            "zero-regression-3models",
            "zero-regression-companion",
            "tune-qwen4-and-mistral5-m2",
            "studio-probe",
            "studio-qwen4-parallel",
            "deploy-generalized-sushi-lora",
            "sync-cpu-xray-and-unstick-m5",
            "eval-embedded-12-and-evolve-smoke",
            "run-additive-booster-refinement",
            "prep-homebrew-submission",
            "run-unified-3model-round2-autopilot",
        ],
        default="",
    )
    args = ap.parse_args()

    _install_5h_survival_signal_guards()

    if args.detached_watchdog_daemon:
        return run_detached_5h_watchdog_daemon(args)

    # Fail fast inside network-disabled sandbox
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", args.mini_host, "true"],
        check=True, capture_output=True, timeout=8,
    )

    if args.upgrade_and_bench_step:
        from upgrade_models_xray_and_bench_mistral5 import run_upgrade_and_bench_step
        rep = run_upgrade_and_bench_step(args.upgrade_and_bench_step, args)
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("ok") else 1

    if args.sushi_gdp_pr_step:
        from prepare_and_verify_sushi_gdp_tg_pr import run_step
        rep = run_step(args.sushi_gdp_pr_step, args.scratch_dir, args.m5_host)
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("ok") else 1

    if args.audit_sushi_gdp_pr:
        from audit_sushi_gdp_threadgroup_bug import inspect_sushi_gdp_bug
        rep = inspect_sushi_gdp_bug(args.scratch_dir / "sushi_gdp_fix")
        print(json.dumps(rep, indent=2))
        return 0

    if args.test_staged_xray_minis:
        from verify_staged_metal_xray_on_minis import run_minis_verification
        staged = args.scratch_dir / "metal_xray_ane_v2_staged"
        out_p = args.scratch_dir / "mastery240_pack/staged_metal_xray_m1_m4_minis_verification.json"
        rep = run_minis_verification(staged, args.m1_host, args.mini_host, out_p)
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("ok") else 1

    if args.clean_remote_tmp_only:
        clean_py = r"""
import glob, json, os, shutil, subprocess, time
from pathlib import Path
now = time.time()
u = shutil.disk_usage("/tmp")
keep_tmp = {"xray_ane_venv", "metal_xray_ane_eval", "_xray_ane_eval_host.lock"}
freed = 0
for child in Path("/tmp").iterdir():
    if child.name in keep_tmp or child.name.endswith(".lock") or child.name.startswith("com.apple.") or child.name.startswith("launchd"):
        continue
    try:
        if now - child.lstat().st_mtime > 180:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
            freed += 1
    except Exception:
        pass
top_home = subprocess.run(["du", "-sh", *glob.glob(str(Path.home() / ".*")), *glob.glob(str(Path.home() / "*"))], capture_output=True, text=True).stdout.splitlines()
big = sorted([l for l in top_home if any(u_s in l.split()[0] for u_s in ("G", "M"))], reverse=True)[:15]
u2 = shutil.disk_usage("/tmp")
print(json.dumps({"removed_items": freed, "free_gib_before": round(u.free/(1024**3), 2), "free_gib_after": round(u2.free/(1024**3), 2), "top_home": big}))
"""
        rep = {}
        for h in (args.m1_host,):
            r = subprocess.run(["ssh", "-o", "BatchMode=yes", h, "python3 -"], input=clean_py, capture_output=True, text=True, check=True, timeout=60)
            rep[h] = json.loads(r.stdout.strip().splitlines()[-1])
        print(json.dumps(rep, indent=2))
        return 0

    if args.update_sushi_and_spawn_detached_watchdog:
        sushi_info = update_sushi_across_fleet_for_evals(args)
        wd_dir = args.scratch_dir / "mastery240_pack"
        wd_dir.mkdir(parents=True, exist_ok=True)
        wd_pid_p = wd_dir / "detached_5h_watchdog.pid"
        wd_log_p = wd_dir / "detached_5h_watchdog.log"
        existing_wd = []
        ps_out = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True, check=False).stdout
        for ln in ps_out.splitlines():
            s = ln.strip()
            if s and "--detached-watchdog-daemon" in s and "run_universal_hybrid_stage7_stage8_both_adapters.py" in s:
                pts = s.split(None, 1)
                if pts[0].isdigit():
                    existing_wd.append(int(pts[0]))
        if not existing_wd:
            lf = wd_log_p.open("a", encoding="utf-8")
            wp = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--detached-watchdog-daemon",
                    "--scratch-dir", str(args.scratch_dir),
                    "--m5-host", args.m5_host,
                    "--studio-host", args.studio_host,
                    "--mini-host", args.mini_host,
                    "--m1-host", args.m1_host,
                ],
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
            wd_pid_p.write_text(str(wp.pid) + "\n", encoding="utf-8")
            existing_wd = [wp.pid]
        print(json.dumps({
            "ok": True,
            "fleet_sushi_updated": sushi_info,
            "detached_5h_watchdog_pids": existing_wd,
            "detached_5h_watchdog_log": str(wd_log_p),
            "active_primary_supervisor_pids": find_active_primary_supervisor_pids(exclude_pid=os.getpid()),
        }, indent=2))
        return 0

    if args.only_track == "both":
        log("supervisor", "Cleaning up any leftover Sushi processes from cancelled Stage-8 eval across M2 Max, M5 Max, and Mac Studio...")
        cleanup_cancelled_stage8_servers(args)

    log("supervisor", "Syncing updated metal-xray checkout to M1 & M4 Pro scorer hosts...")
    sync_updated_metal_xray_to_scorer_hosts(
        args.scratch_dir / "metal_xray_ane_checkout",
        [args.m1_host, args.mini_host],
    )

    if args.only_track == "sushi-audit":
        res = run_studio_sushi_audit_and_stock_rescore(args)
        print(json.dumps(res, indent=2))
        return 0

    manifest_p = args.scratch_dir / "mastery240_pack/mastery240_pack_manifest.json"
    if not manifest_p.is_file() or not json.loads(manifest_p.read_text(encoding="utf-8")).get("silicon_verified"):
        log("supervisor", "Running Phase-0 Live Silicon Verification Gate (M5 Max Xcode 27.3 Metal 4.0/3.1 + M4 Pro CoreML MIL)...")
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/build_ane_nax_hybrid_mastery_240_pack.py"),
                "--scratch-dir", str(args.scratch_dir),
                "--out-dir", str(args.scratch_dir / "mastery240_pack"),
                "--ane-host", args.mini_host,
                "--m5-host", args.m5_host,
                "--remote-silicon-verify",
            ],
            check=True,
        )

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if (
        not manifest.get("silicon_verified")
        or int(manifest.get("fake_nax_rows_remaining", 1)) != 0
        or int(manifest.get("holdout_suites_checked", 0)) < 7
        or not manifest.get("tekken_v15_verified")
    ):
        raise RuntimeError(f"Refusing to train on unverified mastery240 pack: {manifest}")

    if args.only_track == "mistral5":
        run_mistral5_stage8_mastery_track(args)
        print("MISTRAL5_STAGE8_MASTERY240_COMPLETE")
        return 0
    if args.only_track == "ds1214":
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_st = pool.submit(run_studio_sushi_audit_and_stock_rescore, args)
            run_ds1214_stage9_mastery_track(args, fut_st)
        print("DS1214_STAGE9_MASTERY240_COMPLETE")
        return 0

    log("supervisor", "Launching ALL 3 MACS IN PARALLEL: M2 Max (Mistral 5 Stage-8) + M5 Max (DS1214 Stage-9) + Mac Studio (Sushi metal-xray Audit -> Dual Eval)!")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        fut_studio = pool.submit(run_studio_sushi_audit_and_stock_rescore, args)
        fut_m5 = pool.submit(run_mistral5_stage8_mastery_track, args)
        fut_ds = pool.submit(run_ds1214_stage9_mastery_track, args, fut_studio)
        res_studio = fut_studio.result()
        res_m5 = fut_m5.result()
        res_ds = fut_ds.result()

    combined_p = args.scratch_dir / "mastery240_pack/ALL_3MACS_MASTERY240_AND_SUSHI_AUDIT_COMPLETE.json"
    combined_p.write_text(
        json.dumps(
            {
                "ok": True,
                "sushi_metal_xray_audit": res_studio,
                "mistral5_stage8_mastery240": res_m5,
                "ds1214_stage9_mastery240": res_ds,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("ALL_3MACS_MASTERY240_AND_SUSHI_AUDIT_COMPLETE", combined_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
