#!/usr/bin/env python3
"""CPU-Only Cooperative M5 Max Supervisor for `DeepSeek-V4.1-Flash-1214` Stage-4 (`L21-39` LoopSFT).

NOTE ON FILENAME (`*loop_sft_train.py`):
  `run_queued_eigen_swa_ab.py` on M5 Max treats `"loop_sft_train.py" in cmd` as an active training marker.
  Keeping this supervisor alive on CPU (0 B Metal memory) ensures `eigen_swa_ab` stays parked across brief
  lock-handoff windows when we yield `/tmp/sushi-gpu.lock.d` to `m5-stagenext-val-m4-20`, while immediately
  unblocking `eigen_swa_ab` once Stage-4 finishes and exits!
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gpu_lock_coop import (  # noqa: E402
    EXIT_COOPERATIVE_YIELD,
    assert_not_mac_studio,
    make_ignore_substrings,
    wait_until_external_gpu_scorers_finish,
)
from run_stage_next_ds1214_b20 import write_live_status  # noqa: E402

_ACTIVE_QUANTUM_PROC: subprocess.Popen[Any] | None = None


def _install_supervisor_signal_forwarding() -> None:
    """Forward `SIGTERM`/`SIGINT` to the separate-PGID `with_gpu_lock.sh` child (`MEDIUM-3` fix) so its
    `cleanup()` trap always tears down MLX children and releases `/tmp/sushi-gpu.lock.d` before exit.
    """
    def _handler(signum: int, _frame: Any) -> None:
        child = _ACTIVE_QUANTUM_PROC
        if child is not None and child.poll() is None:
            try:
                child.terminate()
                child.wait(timeout=10.0)
            except Exception:
                try:
                    child.kill()
                except Exception:
                    pass
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


def stop_leftover_factory_sushi_only() -> list[int]:
    """Stop leftover overnight `xray_m41_factory` `Sushi` (`--port 50543` / `/tmp/sushi_m5_xray_t1_factory.pid`)
    on M5 Max so 103 GiB of idle wired RAM is freed before acquiring `with_gpu_lock.sh`.
    """
    my_uid = os.getuid()
    pids: set[int] = set()
    pid_f = Path("/tmp/sushi_m5_xray_t1_factory.pid")
    if pid_f.is_file():
        try:
            pids.add(int(pid_f.read_text(encoding="utf-8").strip()))
        except Exception:
            pass
    ps_out = subprocess.run(["ps", "-axo", "pid=,uid=,comm=,args="], capture_output=True, text=True, check=False).stdout
    for ln in ps_out.splitlines():
        pts = ln.split(None, 3)
        if len(pts) >= 4 and pts[1].isdigit() and int(pts[1]) == my_uid:
            exe = Path(pts[2]).name
            cmd_args = pts[3]
            if exe in ("sushi", "sushi-d8") and "--serve" in cmd_args and ("--port 50543" in cmd_args or "xray_m41_factory" in cmd_args):
                pids.add(int(pts[0]))
    stopped: list[int] = []
    for pid in sorted(pids):
        try:
            os.kill(pid, signal.SIGTERM)
            stopped.append(pid)
        except ProcessLookupError:
            pass
    if stopped:
        for _ in range(25):
            alive = []
            for pid in stopped:
                try:
                    os.kill(pid, 0)
                    alive.append(pid)
                except ProcessLookupError:
                    pass
            if not alive:
                break
            time.sleep(1.0)
        else:
            for pid in alive:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            time.sleep(3.0)
    pid_f.unlink(missing_ok=True)
    return stopped


def run_cooperative_gpu_phase(
    *,
    phase: str,
    with_gpu_lock_sh: Path,
    lock_job: str,
    inner_cmd: list[str],
    status_path: Path,
    max_quanta: int = 128,
) -> int:
    """Run `phase` (`precache` or `train`) in cooperative `with_gpu_lock.sh` quanta, yielding cleanly on `rc == 75`."""
    global _ACTIVE_QUANTUM_PROC
    ignore_subs = make_ignore_substrings(lock_job)
    attempt = 0
    while attempt < max_quanta:
        wait_until_external_gpu_scorers_finish(
            ignore_substrings=ignore_subs,
            poll_seconds=5.0,
            log_fn=lambda m: print(m, flush=True),
        )
        full_cmd = [
            str(with_gpu_lock_sh),
            lock_job,
            "--attempt",
            str(attempt),
            "--",
            *inner_cmd,
            "--phase",
            phase,
            "--yield-on-gpu-waiter",
            "--own-lock-job",
            lock_job,
        ]
        print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] [supervisor] Launching `{phase}` quantum #{attempt} under `{lock_job}`...", flush=True)
        proc = subprocess.Popen(full_cmd)
        _ACTIVE_QUANTUM_PROC = proc
        try:
            rc = proc.wait()
        finally:
            _ACTIVE_QUANTUM_PROC = None

        if rc == 0:
            return attempt + 1
        if rc == EXIT_COOPERATIVE_YIELD:
            attempt += 1
            write_live_status(
                status_path,
                f"{phase.upper()}_WAITING_FOR_SCORER",
                f"Quantum #{attempt - 1} yielded GPU lock cleanly (rc=75); waiting for `val_m4_20` / external scorer to claim and finish...",
                {"phase": phase, "quanta_run": attempt},
            )
            # Courtesy 4s sleep so `gpu-lock.sh` waiter (`POLL=5s`) claims `/tmp/sushi-gpu.lock.d` before we re-check
            time.sleep(4.0)
            wait_until_external_gpu_scorers_finish(
                ignore_substrings=ignore_subs,
                poll_seconds=5.0,
                log_fn=lambda m: print(m, flush=True),
            )
            continue
        raise RuntimeError(f"Cooperative `{phase}` quantum #{attempt} failed with exit code {rc}")
    raise RuntimeError(f"Exceeded max_quanta={max_quanta} in phase `{phase}`")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clean-train-jsonl", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("/Users/jasontitus/xray_ds1214_stage4_m5"))
    ap.add_argument("--trainer-root", type=Path, default=Path("~/experiments/mlx-stq-trainer"))
    ap.add_argument("--view-dir", type=Path, default=Path("~/experiments/layerstream/local_loop_1214/view_1214"))
    ap.add_argument("--pack-dir", type=Path, default=Path("~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw"))
    ap.add_argument("--qmm-cache-dir", type=Path, default=Path("~/experiments/layerstream/local_loop_1214/qmm_cache_h128_b2"))
    ap.add_argument("--py-bin", type=Path, default=Path("~/experiments/inkling-adaptive-loop/.venv/bin/python"))
    ap.add_argument("--with-gpu-lock", type=Path, default=Path("~/experiments/mlx-stq-trainer/tools/with_gpu_lock.sh"))
    ap.add_argument("--warmstart-s1-48", type=Path, default=None)
    ap.add_argument("--warmstart-stage4", type=Path, default=None)
    ap.add_argument("--base-global-step", type=int, default=48)
    ap.add_argument("--stage-tag", default="stage4")
    ap.add_argument("--holdout-bench-jsonl", type=Path, default=None)
    ap.add_argument("--holdout-jsonl", type=Path, action="append", default=None)
    ap.add_argument("--existing-entry-root", type=Path, action="append", default=None)
    ap.add_argument("--ret-source-jsonl", type=Path, default=Path("~/experiments/layerstream/local_loop_1214/make_loop_win_v2/multi_angle_corpus/rows.full_v41_recipe.clean.jsonl"))
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--rows-per-step", type=int, default=6)
    ap.add_argument("--lora-lr", type=float, default=1.5e-5)
    ap.add_argument("--lam-kl", type=float, default=0.06)
    ap.add_argument("--kl-on-all", action="store_true")
    ap.add_argument("--kl-stride", type=int, default=64)
    ap.add_argument("--ret-frac", type=float, default=0.15)
    ap.add_argument("--from-clean-stock", action="store_true")
    ap.add_argument("--clean-stock-wiseft-alphas", default="")
    ap.add_argument("--ckpt-every", type=int, default=8)
    ap.add_argument("--start-floor-gb", type=float, default=35.0)
    ap.add_argument("--stop-floor-gb", type=float, default=18.0)
    ap.add_argument("--lock-job", default="m5-ds1214-stage4")
    ap.add_argument("--preflight-only", action="store_true", help="Run CPU encode + 4-suite decontam + asset preflight only (no GPU lock)")
    args = ap.parse_args()

    assert_not_mac_studio(allow_studio=False)
    _install_supervisor_signal_forwarding()

    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / ".metadata_never_index").touch()
    status_path = root / "logs/live_status.json"

    sup_lock_p = root / "supervisor.lock"
    sup_lk = sup_lock_p.open("a+", encoding="utf-8")
    try:
        fcntl.flock(sup_lk.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"Another supervisor instance is already holding {sup_lock_p}; exiting 0.", flush=True)
        return 0

    try:
        # CRITICAL: Do NOT call `.resolve()` on `.venv/bin/python` — dereferencing the symlink bypasses `pyvenv.cfg`!
        py_bin = Path(os.path.abspath(args.py_bin.expanduser()))
        with_gpu_lock = args.with_gpu_lock.expanduser().resolve()
        if not with_gpu_lock.is_file():
            raise FileNotFoundError(f"Missing with_gpu_lock.sh: {with_gpu_lock}")

        base_inner: list[str] = [
            str(py_bin),
            str(SCRIPT_DIR / "run_stage_next_ds1214_b20.py"),
            "--clean-train-jsonl",
            str(args.clean_train_jsonl.expanduser().resolve()),
            "--root",
            str(root),
            "--trainer-root",
            str(args.trainer_root.expanduser().resolve()),
            "--view-dir",
            str(args.view_dir.expanduser().resolve()),
            "--pack-dir",
            str(args.pack_dir.expanduser().resolve()),
            "--qmm-cache-dir",
            str(args.qmm_cache_dir.expanduser().resolve()),
            "--py-bin",
            str(py_bin),
            "--ret-source-jsonl",
            str(args.ret_source_jsonl.expanduser().resolve()),
            "--steps",
            str(args.steps),
            "--rows-per-step",
            str(args.rows_per_step),
            "--lora-lr",
            str(args.lora_lr),
            "--lam-kl",
            str(args.lam_kl),
            "--ckpt-every",
            str(args.ckpt_every),
            "--start-floor-gb",
            str(args.start_floor_gb),
            "--stop-floor-gb",
            str(args.stop_floor_gb),
        ]
        if args.warmstart_s1_48 is not None:
            base_inner.extend(["--warmstart-s1-48", str(args.warmstart_s1_48.expanduser().resolve())])
        if args.warmstart_stage4 is not None:
            base_inner.extend(["--warmstart-stage4", str(args.warmstart_stage4.expanduser().resolve())])
        if args.base_global_step != 48:
            base_inner.extend(["--base-global-step", str(args.base_global_step)])
        if args.stage_tag != "stage4":
            base_inner.extend(["--stage-tag", str(args.stage_tag)])
        if args.holdout_bench_jsonl is not None:
            base_inner.extend(["--holdout-bench-jsonl", str(args.holdout_bench_jsonl.expanduser().resolve())])
        if args.holdout_jsonl:
            for hp in args.holdout_jsonl:
                base_inner.extend(["--holdout-jsonl", str(Path(hp).expanduser().resolve())])
        if args.existing_entry_root:
            for er in args.existing_entry_root:
                base_inner.extend(["--existing-entry-root", str(Path(er).expanduser().resolve())])
        if args.from_clean_stock:
            base_inner.append("--from-clean-stock")
        if args.kl_on_all:
            base_inner.append("--kl-on-all")
        if args.kl_stride != 64:
            base_inner.extend(["--kl-stride", str(args.kl_stride)])
        if abs(float(args.ret_frac) - 0.15) > 1e-9:
            base_inner.extend(["--ret-frac", str(args.ret_frac)])
        if args.clean_stock_wiseft_alphas:
            base_inner.extend(["--clean-stock-wiseft-alphas", str(args.clean_stock_wiseft_alphas)])

        # 1. CPU-only Encode + 4-suite Decontamination + Sidecars (runs concurrently even while GPU is busy!)
        subprocess.run([*base_inner, "--phase", "encode"], check=True)
        if args.preflight_only:
            write_live_status(status_path, "PREFLIGHT_OK", "CPU encode + 4-suite decontamination preflight passed.")
            return 0

        # 2. Stop idle leftover factory Sushi (only while no external scorer holds the GPU lock)
        wait_until_external_gpu_scorers_finish(
            ignore_substrings=make_ignore_substrings(args.lock_job),
            poll_seconds=5.0,
            log_fn=lambda m: print(m, flush=True),
        )
        stopped_pids = stop_leftover_factory_sushi_only()
        if stopped_pids:
            write_live_status(status_path, "FREED_IDLE_SUSHI", f"Stopped idle overnight factory Sushi PIDs {stopped_pids} on M5 Max.")

        # 3. Cooperative GPU Phase B: L0-20 B20 Pre-Cache
        b20_quanta = run_cooperative_gpu_phase(
            phase="precache",
            with_gpu_lock_sh=with_gpu_lock,
            lock_job=args.lock_job,
            inner_cmd=base_inner,
            status_path=status_path,
        )

        # 4. Cooperative GPU Phase C: L21-39 Resumable LoopSFT Training + WiSE-FT 0.65 Export
        train_quanta = run_cooperative_gpu_phase(
            phase="train",
            with_gpu_lock_sh=with_gpu_lock,
            lock_job=args.lock_job,
            inner_cmd=base_inner,
            status_path=status_path,
        )
        eff_base = (
            0
            if args.from_clean_stock
            else (112 if (args.warmstart_stage4 is not None and args.base_global_step == 48) else args.base_global_step)
        )
        eff_tag = "stage5" if (args.warmstart_stage4 is not None and args.stage_tag == "stage4") else args.stage_tag
        print(
            json.dumps({
                "status": "ALL_DONE",
                "b20_quanta": b20_quanta,
                "train_quanta": train_quanta,
                "export": str(root / f"exports/{eff_tag}_wiseft_065_step-{eff_base + args.steps:06d}"),
            }),
            flush=True,
        )
        return 0
    except Exception as exc:
        write_live_status(
            status_path,
            "ERROR",
            str(exc),
            {"traceback": traceback.format_exc()},
        )
        raise
    finally:
        fcntl.flock(sup_lk.fileno(), fcntl.LOCK_UN)
        sup_lk.close()


if __name__ == "__main__":
    raise SystemExit(main())
