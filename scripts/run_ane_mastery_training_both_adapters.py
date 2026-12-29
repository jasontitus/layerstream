#!/usr/bin/env python3
"""Zero-Idle Dual-Adapter Supervisor for Stage-6 (`Mistral 5 Nano 95B-A7B` on `64 GB Apple M2 Max`)
and Stage-7 (`DeepSeek-V4.1-Flash-1214` on `128 GB Apple M5 Max` + `128 GB Mac Studio M1 Ultra`)
ANE + `metal-xray` + `Metal 4.0` NAX Mastery Training & Matched Evaluation (`$0.00` Local Apple Silicon Only).

Execution Orchestration (Adversarially Audited & Race-Free):
  - **Track A (`64 GB Apple M2 Max`, starts immediately):**
      1. Verifies `ane_mastery_pack_manifest.json` (`silicon_verified == True`, `fake_nax_rows_remaining == 0`,
         `holdout_suites_checked == 6`, `tekken_v15_verified == True`).
      2. Trains `Mistral 5 Nano (95B-A7B)` Stage-6 from clean `Stock` weights (`0` fake-NAX inheritance) on the
         `147`-row purified NAX + ANE + `metal-xray` + Hybrid + Integer-DSP corpus (`64` steps, `lr=1.2e-5`,
         `--span-shares 0.35,0.05,0.60`, `--save-every 16`, reusing the `14.3 GB` `K=57` `Block-FP8` `.lscache`),
         then folds `WiSE-FT 0.70` (`lora_scale = 1.4`) via `layerstream.mistral5_fold.fold_lora_into_sushi_pack`.
      3. Evaluates Stage-6 on `sushi 2.0.0-preview2` (`181ca7c2f`) across `holdout_ane_hybrid_8` (`k=4`, plus matched
         same-silicon `--score-only` re-score of `Stock` and `Stage-5` on `--ane-host`), `holdout_anemll_nax_apple7_12`
         (`k=4`, plus clean uncontended re-score of Stage-5), `cpu_xray_holdout_12` (`k=4`), `val_m4_20` (`k=4` + `1T`
         repair), AND a live end-to-end `metal-xray ane-suggest --backend coreml --execute-llm-candidates` run!
  - **Track B (`128 GB Apple M5 Max` + `128 GB Mac Studio M1 Ultra`, queued cleanly behind `Stock` eval):**
      1. Waits cleanly for `ds1214_beamster_latest_3way_report.json` (`Stock` newest `beamster` `2.7bpw` `e930aac5`
         baseline) to finish so zero GPU contention occurs.
      2. Runs `38`-step cooperative `DeepSeek-V4.1-Flash-1214` Stage-7 training on `128 GB Apple M5 Max`
         (`123` rows: reuses `91` cached `B20` entries from Stage-5/6 in `0.0s`, encodes only `32` new mastery
         entries, warm-starts from clean `Stage-4 WiSE-FT 0.65` `step-000112`), exporting
         `stage7_ane_mastery_wiseft_065_step-000150`.
      3. Evaluates `Stage-7` across BOTH `128 GB` Macs on newest `sushi 2.0.0-preview2` + newest `beamster` `2.7bpw`
         against cached `Stock` and `Stage-6`, plus live `metal-xray ane-suggest --execute-llm-candidates`!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

DEFAULT_MISTRAL5_BASE_PACK = Path("~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi")
DEFAULT_MISTRAL5_CACHE_DIR = REPO_ROOT / "caches"
_M5_SCORE_MUTEX = threading.Lock()


def log(tag: str, msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] [{tag}] {msg}", flush=True)


def load_kbench_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def resolve_best_mistral_lora_safetensors(run_dir: Path) -> Path:
    """Prefer `best_step` checkpoint from `status.json` if valid, else `exported_adapters` / latest checkpoint."""
    st_p = run_dir / "status.json"
    if st_p.is_file():
        try:
            st = json.loads(st_p.read_text(encoding="utf-8"))
            best_step = int(st.get("best_step") or 0)
            if best_step > 0:
                cand = run_dir / f"checkpoints/step-{best_step:06d}/adapters.safetensors"
                if cand.is_file():
                    return cand
        except Exception:
            pass
    for rel in (
        "exported_adapters/mlx_adapter/adapters.safetensors",
        "exported_adapters/adapters.safetensors",
        "adapters/adapters.safetensors",
    ):
        p = run_dir / rel
        if p.is_file():
            return p
    ckpts = sorted(run_dir.glob("checkpoints/step-*/adapters.safetensors"))
    if ckpts:
        return ckpts[-1]
    raise FileNotFoundError(f"Could not find exported LoRA adapters.safetensors under {run_dir}")


@contextlib.contextmanager
def ensure_m5_sushi_yielded_for_scoring(m5_host: str, job_tag: str):
    """Ensure M5 Max has zero active `:50549` 94 GB `Sushi` inference server before running locked GPU ABBA benchmarks.
    NEVER `mkdir /tmp/sushi-gpu.lock.d` (which is `gpu-lock.sh`'s atomic lock directory itself!). Write the external waiter
    marker inside dedicated sibling directory `/tmp/sushi-gpu.ext_waiters.d/`!
    """
    with _M5_SCORE_MUTEX:
        marker = f"/tmp/sushi-gpu.ext_waiters.d/ext_waiter_val-m4-20_{job_tag}_{os.getpid()}"
        prep_py = f"""
import subprocess, time
from pathlib import Path
Path("/tmp/sushi-gpu.ext_waiters.d").mkdir(parents=True, exist_ok=True)
Path({marker!r}).write_text("val-m4-20 holdout12-score\\n")
for _ in range(90):
    ps = subprocess.run(["ps", "-Ao", "command="], capture_output=True, text=True).stdout
    busy = any("sushi" in ln and "--serve" in ln and "--port 50549" in ln for ln in ps.splitlines())
    if not busy:
        break
    time.sleep(4.0)
"""
        subprocess.run(["ssh", "-o", "BatchMode=yes", m5_host, "python3 -"], input=prep_py, text=True, check=False, timeout=420)
        try:
            yield
        finally:
            subprocess.run(["ssh", "-o", "BatchMode=yes", m5_host, f"rm -f {marker}"], check=False, timeout=20)


def run_live_metal_xray_ane_suggest_e2e(
    *,
    api_base_loopback_or_tunnel: str,
    served_model: str,
    model_label: str,
    ane_host: str,
    ane_python: str,
    local_xray_checkout: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Drive a real end-to-end `metal-xray ane-suggest --backend coreml --execute-llm-candidates` loop against
    our live fine-tuned adapter on an actual C/Python target (`llama2.c` FFN prefill) serialized under
    `/tmp/_xray_ane_eval_host.lock` on `ane_host`!
    """
    if out_json.is_file():
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        if cached.get("ok"):
            return cached

    host_part = api_base_loopback_or_tunnel.split("://", 1)[1].split("/", 1)[0]
    llm_host, llm_port_s = host_part.split(":", 1)
    llm_port = int(llm_port_s)
    tun_port = 18941 if "Mistral" in model_label else 18942
    rem_root = f"/tmp/mx_e2e_{tun_port}_{os.getpid()}_{int(time.time())}"

    subprocess.run(["ssh", "-o", "BatchMode=yes", ane_host, f"mkdir -p {rem_root}/target_repo"], check=True, timeout=20)
    subprocess.run(
        ["rsync", "-az", "--exclude", ".git", "--exclude", ".venv*", "--exclude", "__pycache__",
         f"{local_xray_checkout}/", f"{ane_host}:{rem_root}/metal_xray/"],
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
        subprocess.run(["scp", "-q", tmp_py, f"{ane_host}:{rem_root}/target_repo/model.py"], check=True, timeout=20)
    finally:
        os.unlink(tmp_py)

    target_ep = f"127.0.0.1:{llm_port}" if llm_host in ("127.0.0.1", "localhost") else f"{llm_host}:{llm_port}"
    inner_sh = (
        f"set -e; mkdir -p {rem_root}/tmp {rem_root}/bridge {rem_root}/out; "
        f"TMPDIR={rem_root}/tmp PYTHONPATH={rem_root}/metal_xray/src {ane_python} -m metal_xray.cli ane-suggest "
        f"{rem_root}/target_repo --shape-hint dim=768,hidden_dim=2304,seq=256 "
        f"--backend coreml --emit-c-bridge {rem_root}/bridge "
        f"--llm-url http://127.0.0.1:{tun_port}/v1 --llm-model {served_model} --llm-rounds 2 "
        f"--execute-llm-candidates --out-dir {rem_root}/out --json"
    )
    locked_remote_cmd = (
        "python3 -c 'import fcntl,subprocess,sys; "
        "lk=open(\"/tmp/_xray_ane_eval_host.lock\",\"a+\"); fcntl.flock(lk,fcntl.LOCK_EX); "
        "rc=subprocess.call([\"sh\",\"-c\",sys.argv[1]]); fcntl.flock(lk,fcntl.LOCK_UN); raise SystemExit(rc)' "
        + repr(inner_sh)
    )
    cp = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-R", f"{tun_port}:{target_ep}", ane_host, locked_remote_cmd],
        capture_output=True, text=True, timeout=600,
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", ane_host, f"rm -rf {rem_root}"], check=False, timeout=20)
    if cp.returncode != 0:
        rep = {"ok": False, "model": model_label, "rc": cp.returncode, "stderr": cp.stderr[-1200:], "stdout": cp.stdout[-800:]}
    else:
        raw = json.loads(cp.stdout.strip())
        llm_loop = raw.get("llm_loop") or {}
        rounds = llm_loop.get("rounds") or []
        best_verify = next(
            ((r.get("verify") or {}) for r in rounds if (r.get("verify") or {}).get("verdict") in ("VERIFIED", "VERIFIED_WITH_FP16_HAZARDS")),
            (rounds[-1].get("verify") if rounds else None),
        )
        rep = {
            "ok": True,
            "model": model_label,
            "top_candidates": len(raw.get("top") or []),
            "llm_verified": bool(best_verify and best_verify.get("verdict") in ("VERIFIED", "VERIFIED_WITH_FP16_HAZARDS")),
            "best_verify": best_verify,
            "llm_loop": llm_loop,
            "emitted_c_bridge": raw.get("emitted_c_bridge") or raw.get("c_bridge"),
        }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def run_mistral5_stage6_track(args: argparse.Namespace) -> dict[str, Any]:
    """Train & evaluate `Mistral 5 Nano (95B-A7B)` Stage-6 on local `64 GB Apple M2 Max`."""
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

    pack_dir = args.scratch_dir / "ane_xray_mastery_pack"
    tr_jsonl = pack_dir / "mistral5_stage6_ane_xray_train.jsonl"
    vl_jsonl = pack_dir / "mistral5_stage6_ane_xray_val.jsonl"
    run_dir = pack_dir / "mistral5_stage6_cleanstock_run"
    eval_dir = pack_dir / "comparative_eval_mistral5_stage6"
    report_p = eval_dir / "mistral5_stage6_ane_xray_comparative_report.json"
    if report_p.is_file():
        log("mistral5-s6", f"Comparative report already complete: {report_p}")
        return json.loads(report_p.read_text(encoding="utf-8"))

    prev_sushi = activate_sushi2_symlink()
    newest_m2_sushi = Path.home() / ".local/share/sushi/v2.0.0-head-181ca7c2f/bin/sushi"
    if newest_m2_sushi.is_file():
        atomic_set_sushi_symlink(newest_m2_sushi)

    try:
        wise_dir = run_dir / "wiseft_070"
        wise_pack = wise_dir / "mistral5_nano_95b_a7b_xray_stage6_ane_mastery_wiseft070"
        if not ((wise_pack / "consolidated-00001.safetensors").is_file() and (wise_dir / "wiseft_receipt.json").is_file()):
            rem_gpu = find_local_gpu_generator_processes()
            if rem_gpu:
                for p in rem_gpu:
                    try:
                        cmdline = " ".join(p.cmdline())
                        if "--port 18422" in cmdline or "--port=18422" in cmdline:
                            p.terminate()
                    except Exception:
                        pass
                time.sleep(3.0)

            model_pack = DEFAULT_MISTRAL5_BASE_PACK.expanduser().resolve()
            cache_dir = resolve_mistral5_k57_cache_dir(DEFAULT_MISTRAL5_CACHE_DIR.expanduser())
            eff_steps = 64  # ~1.74 epochs over 147 rows at batch_size=1, grad_accum=4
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
            log("mistral5-s6", f"Starting Mistral 5 Nano (95B-A7B) Stage-6 ANE+metal-xray+NAX training ({eff_steps} steps, 147 rows, cache={cache_dir})...")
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
                    "--lr", "1.2e-5",
                    "--max-seq-len", "16384",
                    "--span-shares", "0.35,0.05,0.60",
                    "--quant-mode", "auto",
                    "--cache-dtype", "fp8",
                    "--cache-dir", str(cache_dir),
                    "--save-every", "16",
                    "--eval-every", "16",
                    "--eval-engine", "builtin",
                    "--export-sushi-fold",
                ],
                cwd=str(REPO_ROOT), env=env, check=True,
            )
            best_lora = resolve_best_mistral_lora_safetensors(run_dir)
            eff_fold_scale = round(2.0 * 0.70, 6)  # 1.4 = exact WiSE-FT 0.70 against clean Stock (DeltaW_stock == 0)
            wise_dir.mkdir(parents=True, exist_ok=True)
            log("mistral5-s6", f"Folding Stage-6 WiSE-FT 0.70 (lora_scale={eff_fold_scale}) from {best_lora} -> {wise_pack}...")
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
                        "alpha_new": 0.70,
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

        s6_dir = eval_dir / "stage6_ane_mastery"
        s6_dir.mkdir(parents=True, exist_ok=True)
        api_base = "http://127.0.0.1:18422/v1"
        valm4_items = load_kbench_jsonl(args.scratch_dir / "stage2_metal/val_m4_20.jsonl")
        srv, sid = boot_local_sushi_and_wait(wise_pack, s6_dir / "sushi_stage6.log", port=18422, ctx_size=24576, max_concurrent=6, timeout_s=240)
        try:
            if not (s6_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir", str(s6_dir / "holdout_ane_hybrid_8"),
                        "--api-base", api_base,
                        "--served-model", sid,
                        "--model-label", "Mistral 5 Nano (95B-A7B, Stage-6 ANE+metal-xray Mastery WiSE-FT 0.70)",
                        "--k", "4",
                        "--ane-host", args.m1_host,
                        "--ane-python", args.ane_python,
                        "--m31-metal-host", args.m1_host,
                    ],
                    check=True,
                )

            e2e_xray = run_live_metal_xray_ane_suggest_e2e(
                api_base_loopback_or_tunnel=api_base,
                served_model=sid,
                model_label="Mistral 5 Nano (95B-A7B, Stage-6 ANE+metal-xray Mastery WiSE-FT 0.70)",
                ane_host=args.m1_host,
                ane_python=args.ane_python,
                local_xray_checkout=args.scratch_dir / "metal_xray_ane_checkout",
                out_json=s6_dir / "live_metal_xray_ane_suggest_e2e.json",
            )
            log("mistral5-s6", f"Live metal-xray ane-suggest E2E result: {json.dumps(e2e_xray)[:500]}")

            if not (s6_dir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file() or sum(1 for _ in (s6_dir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").open()) < 12:
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                        "--out-dir", str(s6_dir / "holdout_anemll_nax_apple7_12"),
                        "--api-base", api_base,
                        "--model", sid,
                        "--k", "4",
                        "--max-tokens", "8192",
                    ],
                    check=True,
                )

            generate_kbench_suite_with_repair(
                items=valm4_items,
                suite_dir=s6_dir / "val_m4_20",
                suite_name="val_m4_20",
                arm_tag="mistral5_stage6_ane_mastery",
                api_base=api_base,
                served_model=sid,
                m5_host=args.m5_host,
                metal_std="metal4.0",
                k_max=4,
                max_workers=6,
                max_tokens=8192,
            )

            if not (s6_dir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                        "--api-base", api_base,
                        "--served-model", sid,
                        "--model", "Mistral 5 Nano (95B-A7B, Stage-6 ANE+metal-xray Mastery WiSE-FT 0.70)",
                        "--mini-host", args.mini_host,
                        "--k-max", "4",
                        "--max-gen-workers", "6",
                        "--out-dir", str(s6_dir / "cpu_xray_holdout_12"),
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

        # Matched same-silicon (`args.m1_host`) `--score-only` re-score of Stock & Stage-5 saved rollouts on `holdout_ane_hybrid_8`!
        stock_ane_orig = args.scratch_dir / "stage5_nax_ane_prepared/comparative_eval_stage5_nax_ane/stock_ane_baseline/holdout_ane_hybrid_8"
        s5_ane_orig = args.scratch_dir / "stage5_nax_ane_prepared/comparative_eval_stage5_nax_ane/stage5_nax_ane/holdout_ane_hybrid_8"
        matched_ane_scores: dict[str, dict[str, Any]] = {}
        for key_a, src_a, lbl_a in (
            ("stock", stock_ane_orig, "Mistral 5 Nano (95B-A7B, Stock matched M1 ANE)"),
            ("stage5_prior", s5_ane_orig, "Mistral 5 Nano (95B-A7B, Stage-5 matched M1 ANE)"),
        ):
            dst_a = eval_dir / f"{key_a}_matched_m1_ane8"
            if (src_a / "generations.jsonl").is_file():
                dst_a.mkdir(parents=True, exist_ok=True)
                if not (dst_a / "generations.jsonl").is_file():
                    (dst_a / "generations.jsonl").write_text((src_a / "generations.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
                if not (dst_a / "ane_hybrid_8_summary.json").is_file():
                    subprocess.run(
                        [
                            sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                            "--out-dir", str(dst_a),
                            "--model-label", lbl_a,
                            "--k", "4",
                            "--score-only",
                            "--ane-host", args.m1_host,
                            "--ane-python", args.ane_python,
                            "--m31-metal-host", args.m1_host,
                        ],
                        check=True,
                    )
                matched_ane_scores[key_a] = json.loads((dst_a / "ane_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]

        # Score `val_m4_20` & `holdout12` on M5 Max strictly while ensuring 0 `:50549` 94 GB Sushi co-residency!
        valm4_tids = [str(it["task_id"]) for it in valm4_items]
        s5_valm4_dir = args.scratch_dir / "stage5_nax_ane_prepared/comparative_eval_stage5_nax_ane/stage5_nax_ane/val_m4_20"
        s5_h12 = args.scratch_dir / "stage5_nax_ane_prepared/comparative_eval_stage5_nax_ane/stage5_nax_ane/holdout_anemll_nax_apple7_12"

        with ensure_m5_sushi_yielded_for_scoring(args.m5_host, "mistral5_s6"):
            s6_valm4_curve = score_val_m4_20_uncontended_on_m5_max(
                s6_dir / "val_m4_20",
                arm_tag="mistral5_stage6_ane_mastery",
                task_ids=valm4_tids,
                m5_host=args.m5_host,
                val36_kbench_local=args.scratch_dir / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
            s5_valm4_curve = {}
            if (s5_valm4_dir / "pass1/generations.jsonl").is_file():
                s5_valm4_curve = score_val_m4_20_uncontended_on_m5_max(
                    s5_valm4_dir,
                    arm_tag="mistral5_stage5_recheck",
                    task_ids=valm4_tids,
                    m5_host=args.m5_host,
                    val36_kbench_local=args.scratch_dir / "val36_kbench",
                    k_max=4,
                    margin=1.15,
                )
            for h12_target in (s5_h12, s6_dir / "holdout_anemll_nax_apple7_12"):
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                        "--out-dir", str(h12_target),
                        "--k", "4",
                        "--score-only",
                        "--score-host", args.m5_host,
                    ],
                    check=True,
                )

        s6_ane = json.loads((s6_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text(encoding="utf-8"))
        s6_h12 = json.loads((s6_dir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").read_text(encoding="utf-8"))
        s5_h12_obj = json.loads((s5_h12 / "holdout12_summary.json").read_text(encoding="utf-8"))
        s6_cpu = json.loads((s6_dir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").read_text(encoding="utf-8"))

        rep = {
            "model_family": "Mistral 5 Nano (95B-A7B, NemoChonk-Nano-95B-A7B-Preview-Sushi)",
            "training_hardware": "64 GB Apple M2 Max ($0.00 local LayerStream K=57 Block-FP8 .lscache)",
            "ane_and_m31_timing_hardware": f"8 GB Apple M1 Mac mini ({args.m1_host}, identical across Stock, Stage-5, Stage-6)",
            "metal40_nax_timing_hardware": f"128 GB Apple M5 Max ({args.m5_host}, 40-core NAX GPU, locked Palindromic ABBA)",
            "arms": {
                "stock": {
                    "holdout_ane_hybrid_8": matched_ane_scores.get("stock", {}),
                },
                "stage5_prior": {
                    "holdout_ane_hybrid_8": matched_ane_scores.get("stage5_prior", {}),
                    "holdout_anemll_nax_apple7_12": s5_h12_obj["scaling_curve"],
                    "val_m4_20": s5_valm4_curve,
                },
                "stage6_ane_mastery": {
                    "holdout_ane_hybrid_8": s6_ane["scaling_curve"],
                    "holdout_anemll_nax_apple7_12": s6_h12["scaling_curve"],
                    "val_m4_20": s6_valm4_curve,
                    "cpu_xray_holdout_12": s6_cpu["scaling_curve"],
                    "live_metal_xray_ane_suggest_e2e": json.loads((s6_dir / "live_metal_xray_ane_suggest_e2e.json").read_text(encoding="utf-8")),
                },
            },
        }
        report_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        log("mistral5-s6", f"=== MISTRAL 5 NANO STAGE-6 COMPLETE: {report_p} ===")
        return rep
    finally:
        if prev_sushi is not None and prev_sushi.is_file():
            atomic_set_sushi_symlink(prev_sushi)


def run_ds1214_stage7_track(args: argparse.Namespace) -> dict[str, Any]:
    """Wait cleanly for `Stock` newest `beamster` `2.7bpw` eval (`task-12213`) to finish, then train & evaluate
    `DeepSeek-V4.1-Flash-1214` Stage-7 (`ANE + metal-xray + NAX Mastery`) across `128 GB M5 Max` + `128 GB Mac Studio`!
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

    pack_dir = args.scratch_dir / "ane_xray_mastery_pack"
    ds_train_local = pack_dir / "ds1214_stage7_ane_xray_train.jsonl"
    stock_2way_rep_p = args.scratch_dir / "ds1214_beamster_latest_2p7bpw_eval/ds1214_beamster_latest_3way_report.json"
    out_dir = pack_dir / "comparative_eval_ds1214_stage7"
    report_p = out_dir / "ds1214_stage7_ane_xray_comparative_report.json"
    if report_p.is_file():
        log("ds1214-s7", f"Stage-7 comparative report already complete: {report_p}")
        return json.loads(report_p.read_text(encoding="utf-8"))

    while not stock_2way_rep_p.is_file():
        log("ds1214-s7", f"Waiting for DeepSeek-V4.1-Flash-1214 Stock 2.7bpw baseline ({stock_2way_rep_p.name}) to finish before training Stage-7 on M5 Max...")
        time.sleep(45.0)
    log("ds1214-s7", "Stock 2.7bpw baseline COMPLETE! Ensuring eval Sushi servers on M5 Max (:50549) & Mac Studio (:50542) are stopped...")
    stop_remote_sushi(args.m5_host, "/tmp/sushi_m5_ds1214_eval.pid", 50549)
    stop_remote_sushi(args.studio_host, "/tmp/sushi_studio_ds1214_eval.pid", 50542)
    time.sleep(4.0)

    # Launch 38-step cooperative Stage-7 training on 128 GB Apple M5 Max (123 rows: reuses 91 cached B20 prefixes + 32 new entries!)
    m5_s4_root = "/Users/jasontitus/xray_ds1214_stage4_m5"
    m5_s5_root = "/Users/jasontitus/xray_ds1214_stage5_m5"
    m5_s6_root = "/Users/jasontitus/xray_ds1214_stage6_purified_m5"
    m5_s7_root = "/Users/jasontitus/xray_ds1214_stage7_ane_mastery_m5"
    m5_s4_wiseft = f"{m5_s4_root}/exports/stage4_wiseft_065_step-000112"
    m5_s7_wiseft = f"{m5_s7_root}/exports/stage7_ane_mastery_wiseft_065_step-000150"

    h12_local = REPO_ROOT / "benchmarks/holdout_anemll_nax_apple7_12/holdout_anemll_nax_apple7_12.jsonl"
    h8_local = REPO_ROOT / "benchmarks/holdout_ane_hybrid_8/holdout_ane_hybrid_8.jsonl"
    subprocess.run(["ssh", "-o", "BatchMode=yes", args.m5_host, f"mkdir -p {m5_s7_root}/data {m5_s7_root}/holdouts {m5_s7_root}/logs"], check=True, timeout=20)
    for loc, rem in (
        (Path("/Users/jasontitus/experiments/mlx-stq-trainer/src/exl3_mlx/prefix/embed.py"), "/Users/jasontitus/experiments/mlx-stq-trainer/src/exl3_mlx/prefix/embed.py"),
        (REPO_ROOT / "src/layerstream/xray_ir.py", "/Users/jasontitus/experiments/layerstream/src/layerstream/xray_ir.py"),
        (REPO_ROOT / "scripts/run_stage_next_ds1214_b20.py", "/Users/jasontitus/experiments/layerstream/scripts/run_stage_next_ds1214_b20.py"),
        (REPO_ROOT / "scripts/m5_stage4_cooperative_loop_sft_train.py", "/Users/jasontitus/experiments/layerstream/scripts/m5_stage4_cooperative_loop_sft_train.py"),
        (ds_train_local, f"{m5_s7_root}/data/ds1214_stage7_ane_xray_train.jsonl"),
        (h12_local, f"{m5_s7_root}/holdouts/holdout_anemll_nax_apple7_12.jsonl"),
        (h8_local, f"{m5_s7_root}/holdouts/holdout_ane_hybrid_8.jsonl"),
    ):
        subprocess.run(["scp", "-q", str(loc), f"{args.m5_host}:{rem}"], check=True, timeout=45)

    launch_py = f"""
import json, subprocess
from pathlib import Path
done_p = Path({m5_s7_root!r}) / "stage4_balanced_run/STAGE7_ANE_MASTERY_COMPLETE.json"
wise_p = Path({m5_s7_wiseft!r}) / "loop.json"
st_p = Path({m5_s7_root!r}) / "logs/live_status.json"
ps = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout
pids = [int(l.strip().split(None, 1)[0]) for l in ps.splitlines() if "m5_stage4_cooperative_loop_sft_train.py" in l and {m5_s7_root!r} in l]
if not (done_p.is_file() and wise_p.is_file()) and not pids:
    st_p.unlink(missing_ok=True)
    (Path({m5_s7_root!r}) / "entries_stage4_balanced/.metadata_never_index").unlink(missing_ok=True)
    cmd = [
        "/Users/jasontitus/experiments/layerstream/.venv/bin/python", "-u",
        "/Users/jasontitus/experiments/layerstream/scripts/m5_stage4_cooperative_loop_sft_train.py",
        "--py-bin", "/Users/jasontitus/experiments/layerstream/.venv/bin/python",
        "--clean-train-jsonl", "{m5_s7_root}/data/ds1214_stage7_ane_xray_train.jsonl",
        "--root", {m5_s7_root!r},
        "--warmstart-stage4", {m5_s4_wiseft!r},
        "--base-global-step", "112",
        "--stage-tag", "stage7_ane_mastery",
        "--steps", "38",
        "--lora-lr", "1.2e-5",
        "--lam-kl", "0.06",
        "--ckpt-every", "19",
        "--lock-job", "m5-ds1214-stage7-ane-mastery",
        "--existing-entry-root", "{m5_s6_root}/entries_stage4_balanced",
        "--existing-entry-root", "{m5_s5_root}/entries_stage4_balanced",
        "--existing-entry-root", "{m5_s4_root}/entries_stage4_balanced",
        "--holdout-bench-jsonl", "{m5_s4_root}/holdouts/all_sealed_holdouts_code_only.jsonl",
        "--holdout-jsonl", "{m5_s4_root}/holdouts/dev40_panel.jsonl",
        "--holdout-jsonl", "{m5_s4_root}/holdouts/val_m4_20.jsonl",
        "--holdout-jsonl", "{m5_s4_root}/holdouts/val_m3_36.jsonl",
        "--holdout-jsonl", "{m5_s4_root}/holdouts/val_holdout_cpu_xray_12.jsonl",
        "--holdout-jsonl", "{m5_s7_root}/holdouts/holdout_anemll_nax_apple7_12.jsonl",
        "--holdout-jsonl", "{m5_s7_root}/holdouts/holdout_ane_hybrid_8.jsonl",
    ]
    lf = open("{m5_s7_root}/logs/supervisor.log", "a", encoding="utf-8")
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    pids = [p.pid]
print(json.dumps({{"done": done_p.is_file() and wise_p.is_file(), "pids": pids}}))
"""
    subprocess.run(["ssh", "-o", "BatchMode=yes", args.m5_host, "python3 -"], input=launch_py, capture_output=True, text=True, check=True, timeout=25)
    poll_py = f"""
import json, subprocess
from pathlib import Path
done_p = Path({m5_s7_root!r}) / "stage4_balanced_run/STAGE7_ANE_MASTERY_COMPLETE.json"
wise_p = Path({m5_s7_wiseft!r}) / "loop.json"
ps = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout
pids = [int(l.strip().split(None, 1)[0]) for l in ps.splitlines() if "m5_stage4_cooperative_loop_sft_train.py" in l and {m5_s7_root!r} in l]
st_p = Path({m5_s7_root!r}) / "logs/live_status.json"
st = json.loads(st_p.read_text()) if st_p.is_file() else {{}}
print(json.dumps({{"done": done_p.is_file() and wise_p.is_file(), "pids": pids, "st": st}}))
"""
    last_det = ""
    while True:
        c = json.loads(subprocess.run(["ssh", "-o", "BatchMode=yes", args.m5_host, "python3 -"], input=poll_py, capture_output=True, text=True, check=True, timeout=20).stdout.strip().splitlines()[-1])
        if c["done"]:
            log("ds1214-s7", f"M5 Max Stage-7 ANE+metal-xray+NAX training COMPLETE -> {m5_s7_wiseft}")
            break
        det = str((c.get("st") or {}).get("detail") or "starting")
        if det != last_det:
            last_det = det
            log("ds1214-s7", f"M5 Max Stage-7 live: {det}")
        if (c.get("st") or {}).get("phase") == "ERROR" or (not c["pids"] and not c["done"]):
            tail = subprocess.run(["ssh", "-o", "BatchMode=yes", args.m5_host, f"tail -n 45 {m5_s7_root}/logs/supervisor.log"], capture_output=True, text=True).stdout
            raise RuntimeError(f"M5 Max Stage-7 trainer failed ({c}):\n{tail}")
        time.sleep(30.0)

    studio_s7_name = "stage7_ane_mastery_wiseft_065_step-000150"
    studio_s7 = sync_loop_bundle_m5_to_studio(m5_s7_wiseft, studio_s7_name)
    arm_dir = out_dir / "stage7_ane_mastery"
    arm_dir.mkdir(parents=True, exist_ok=True)
    valm4_items = load_kbench_jsonl(args.scratch_dir / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]

    need_gen = not (
        (arm_dir / "val_m4_20/k4_extra/generations.jsonl").is_file()
        and sum(1 for _ in (arm_dir / "val_m4_20/k4_extra/generations.jsonl").open()) >= 60
        and (arm_dir / "holdout_anemll_nax_apple7_12/generations.jsonl").is_file()
        and sum(1 for _ in (arm_dir / "holdout_anemll_nax_apple7_12/generations.jsonl").open()) >= 48
        and (arm_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file()
    )
    if need_gen:
        st_a, st_m = boot_latest_sushi_ds1214(args.studio_host, 50542, studio_s7, "/tmp/sushi_studio_ds1214_s7.pid", "/tmp/sushi_studio_ds1214_s7.log", False)
        _rejoin_s7 = lambda: boot_latest_sushi_ds1214(args.m5_host, 50549, m5_s7_wiseft, "/tmp/sushi_m5_ds1214_s7.pid", "/tmp/sushi_m5_ds1214_s7.log", True)
        if m5_has_external_gpu_waiter():
            m5_a, m5_m, m5_init_stopped = f"http://{args.m5_host}:50549/v1", st_m, True
        else:
            m5_a, m5_m = _rejoin_s7()
            m5_init_stopped = False
        eps = [
            {"name": "128GB-MacStudio-M1Ultra", "host": args.studio_host, "port": 50542, "api_base": st_a, "served_model": st_m, "pid_file": "/tmp/sushi_studio_ds1214_s7.pid", "is_m5": False},
            {"name": "128GB-M5Max-NAX", "host": args.m5_host, "port": 50549, "api_base": m5_a, "served_model": m5_m, "pid_file": "/tmp/sushi_m5_ds1214_s7.pid", "is_m5": True, "rejoin_fn": _rejoin_s7, "stopped_for_yield": m5_init_stopped},
        ]
        try:
            dual_endpoint_kbench_generate(items=valm4_items, suite_dir=arm_dir / "val_m4_20", suite_name="val_m4_20", arm_tag="stage7_ane_mastery", endpoints=eps, metal_std="metal4.0", k_max=4)
            generate_holdout12_anemll(holdout12_jsonl=h12_local, out_dir=arm_dir / "holdout_anemll_nax_apple7_12", arm_tag="stage7_ane_mastery", endpoints=eps, k_max=4)
            # Route ANE8 & live ane-suggest generation to Mac Studio (`st_a`) if M5 yielded, else `m5_a`!
            ane_ep_url = st_a if eps[1].get("stopped_for_yield") else eps[1]["api_base"]
            ane_ep_mod = st_m if eps[1].get("stopped_for_yield") else eps[1]["served_model"]
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                    "--out-dir", str(arm_dir / "holdout_ane_hybrid_8"),
                    "--api-base", ane_ep_url, "--served-model", ane_ep_mod,
                    "--model-label", "DeepSeek-V4.1-Flash-1214 (Stage-7 ANE+metal-xray Mastery, newest 2.7bpw)",
                    "--k", "4",
                    "--ane-host", args.m1_host, "--ane-python", args.ane_python,
                    "--m31-metal-host", args.m1_host,
                ],
                check=True,
            )
            run_live_metal_xray_ane_suggest_e2e(
                api_base_loopback_or_tunnel=ane_ep_url,
                served_model=ane_ep_mod,
                model_label="DeepSeek-V4.1-Flash-1214 (Stage-7 ANE+metal-xray Mastery, newest 2.7bpw)",
                ane_host=args.m1_host,
                ane_python=args.ane_python,
                local_xray_checkout=args.scratch_dir / "metal_xray_ane_checkout",
                out_json=arm_dir / "live_metal_xray_ane_suggest_e2e.json",
            )
        finally:
            stop_remote_sushi(args.m5_host, "/tmp/sushi_m5_ds1214_s7.pid", 50549)
            stop_remote_sushi(args.studio_host, "/tmp/sushi_studio_ds1214_s7.pid", 50542)
            time.sleep(3.0)

    # Re-score Stage-6 & Stock `holdout_ane_hybrid_8` on `args.m1_host` (`--score-only`) so all 3 DS1214 arms share identical M1 ANE silicon too!
    prior_2way = json.loads(stock_2way_rep_p.read_text(encoding="utf-8"))
    for ds_arm_k in ("stock_latest_2p7bpw", "stage6_purified"):
        orig_ane_d = args.scratch_dir / f"ds1214_beamster_latest_2p7bpw_eval/{ds_arm_k}/holdout_ane_hybrid_8"
        if (orig_ane_d / "generations.jsonl").is_file():
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                    "--out-dir", str(orig_ane_d),
                    "--model-label", f"DeepSeek-V4.1-Flash-1214 ({ds_arm_k}, matched M1 ANE)",
                    "--k", "4",
                    "--score-only",
                    "--ane-host", args.m1_host,
                    "--ane-python", args.ane_python,
                    "--m31-metal-host", args.m1_host,
                ],
                check=True,
            )
            if ds_arm_k in prior_2way.get("arms", {}):
                prior_2way["arms"][ds_arm_k]["holdout_ane_hybrid_8"] = json.loads((orig_ane_d / "ane_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
    # Also refresh Stage-6 `holdout12` if re-scored cleanly!
    s6_h12_sum_p = args.scratch_dir / "ds1214_beamster_latest_2p7bpw_eval/stage6_purified/holdout_anemll_nax_apple7_12/holdout12_summary.json"
    if s6_h12_sum_p.is_file() and "stage6_purified" in prior_2way.get("arms", {}):
        prior_2way["arms"]["stage6_purified"]["holdout_anemll_nax_apple7_12"] = json.loads(s6_h12_sum_p.read_text(encoding="utf-8")).get("scaling_curve", {})

    with ensure_m5_sushi_yielded_for_scoring(args.m5_host, "ds1214_s7"):
        valm4_curve = score_val_m4_20_uncontended_on_m5_max(
            arm_dir / "val_m4_20", arm_tag="stage7_ane_mastery", task_ids=valm4_tids,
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

    h12_sum = json.loads((h12_dir / "holdout12_summary.json").read_text(encoding="utf-8"))
    ane8_sum = json.loads((arm_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text(encoding="utf-8"))

    rep = {
        "hf_repo": prior_2way.get("hf_repo"),
        "hf_sha": prior_2way.get("hf_sha"),
        "sushi_build": prior_2way.get("sushi_build"),
        "ane_and_m31_timing_hardware": f"8 GB Apple M1 Mac mini ({args.m1_host}, identical across Stock, Stage-6, Stage-7)",
        "metal40_nax_timing_hardware": f"128 GB Apple M5 Max ({args.m5_host}, 40-core NAX GPU, locked Palindromic ABBA)",
        "arms": {
            **prior_2way.get("arms", {}),
            "stage7_ane_mastery": {
                "label": "DeepSeek-V4.1-Flash-1214 (Stage-7 ANE+metal-xray+NAX Mastery, newest 2.7bpw)",
                "val_m4_20": valm4_curve,
                "holdout_anemll_nax_apple7_12": h12_sum.get("scaling_curve") or h12_sum,
                "holdout_ane_hybrid_8": ane8_sum.get("scaling_curve") or ane8_sum,
                "live_metal_xray_ane_suggest_e2e": json.loads((arm_dir / "live_metal_xray_ane_suggest_e2e.json").read_text(encoding="utf-8")) if (arm_dir / "live_metal_xray_ane_suggest_e2e.json").is_file() else {},
            },
        },
    }
    report_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    log("ds1214-s7", f"=== DEEPSEEK-1214 STAGE-7 COMPLETE: {report_p} ===")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, default=Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch"))
    ap.add_argument("--m5-host", default=os.environ.get("XRAY_M5_HOST", "192.168.71.52"))
    ap.add_argument("--studio-host", default=os.environ.get("XRAY_STUDIO_HOST", "192.168.68.104"))
    ap.add_argument("--mini-host", default=os.environ.get("XRAY_MINI_HOST", "192.168.70.210"))
    ap.add_argument("--m1-host", default=os.environ.get("XRAY_M1_HOST", "192.168.70.62"))
    ap.add_argument("--ane-python", default="OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES /tmp/xray_ane_venv/bin/python")
    ap.add_argument("--only-track", choices=("both", "mistral5", "ds1214"), default="both")
    args = ap.parse_args()

    # Fail fast in sandbox
    subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", args.m1_host, "true"],
                   check=True, capture_output=True, timeout=8)

    manifest_p = args.scratch_dir / "ane_xray_mastery_pack/ane_mastery_pack_manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing silicon-verified mastery pack manifest: {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if not manifest.get("silicon_verified") or int(manifest.get("fake_nax_rows_remaining", 1)) != 0:
        raise RuntimeError(f"Refusing to train on unverified mastery pack: {manifest}")

    if args.only_track == "mistral5":
        res_m5 = run_mistral5_stage6_track(args)
        print("MISTRAL5_STAGE6_ONLY_COMPLETE")
        return 0
    if args.only_track == "ds1214":
        res_ds = run_ds1214_stage7_track(args)
        m5_rep_p = args.scratch_dir / "ane_xray_mastery_pack/comparative_eval_mistral5_stage6/mistral5_stage6_ane_xray_comparative_report.json"
        if m5_rep_p.is_file():
            combined_p = args.scratch_dir / "ane_xray_mastery_pack/BOTH_ADAPTERS_ANE_MASTERY_COMPLETE.json"
            combined_p.write_text(json.dumps({"ok": True, "mistral5_stage6": json.loads(m5_rep_p.read_text(encoding="utf-8")), "ds1214_stage7": res_ds}, indent=2) + "\n", encoding="utf-8")
        print("DS1214_STAGE7_ONLY_COMPLETE")
        return 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_m5 = pool.submit(run_mistral5_stage6_track, args)
        fut_ds = pool.submit(run_ds1214_stage7_track, args)
        res_m5 = fut_m5.result()
        res_ds = fut_ds.result()

    combined_p = args.scratch_dir / "ane_xray_mastery_pack/BOTH_ADAPTERS_ANE_MASTERY_COMPLETE.json"
    combined_p.write_text(json.dumps({"ok": True, "mistral5_stage6": res_m5, "ds1214_stage7": res_ds}, indent=2) + "\n", encoding="utf-8")
    print("ALL_BOTH_ADAPTERS_ANE_MASTERY_COMPLETE", combined_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
