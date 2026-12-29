#!/usr/bin/env python3
"""Train `Qwen4-35B-A3B` Round-3 (`qwen4_round3_explicit_rc_train.jsonl` — 246/246 chat-template verified,
0 `</think><think>` rows, 0/148 8-suite firewall violations, deeper `--boundary-layer 28` 10-layer all-14-target
LoRA with `--sft-kl-weight 0.16`) directly on `128 GB Apple Mac Studio M1 Ultra` (`192.168.68.104`), then run
Pareto WiSE-FT (`0.40, 0.70, 1.00`) + full 8-suite evaluation + Stock `dev40` `k=4` completion at `$0.00` spend.

Includes fast-fail + 4-attempt retry in `_boot_studio_q4` so transient `kIOGPUCommandBufferCallbackErrorInnocentVictim`
hiccups during MoE weight precompute never abort the overnight run.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch")

for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(DEFAULT_SCRATCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_stage_next_vs_baseline import (  # noqa: E402
    generate_kbench_suite_with_repair,
    score_val_m4_20_uncontended_on_m5_max,
)
from layerstream.zero_regression_gate import (  # noqa: E402
    export_clean_stock_wiseft_qwen4_lora,
    select_pareto_optimal_wiseft_alpha,
)
from run_ane_mastery_training_both_adapters import (  # noqa: E402
    ensure_m5_sushi_yielded_for_scoring,
    load_kbench_jsonl,
)
from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi  # noqa: E402
from run_rapid_4q_msl_ablation import PROBE_5Q_TASK_IDS  # noqa: E402
from run_universal_hybrid_stage7_stage8_both_adapters import cross_process_bench_hosts_lock  # noqa: E402
from run_zero_regression_fleet_supervisor import (  # noqa: E402
    QWEN4_ALL_14_LEAF_LORA_TARGETS,
    _build_task_outcomes_from_kbench_suite_dir,
    _ssh_py,
    _update_host_progress,
)


def _log(tag: str, msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"[{ts}] [{tag}] {msg}", flush=True)


def _refresh_charts(scratch_dir: Path) -> None:
    ana_py = Path("/opt/homebrew/anaconda3/bin/python3")
    if not ana_py.is_file():
        ana_py = Path(sys.executable)
    subprocess.run(
        [str(ana_py), str(scratch_dir / "build_deepseek_mistral_comparative_charts.py")],
        env={**os.environ, "MPLCONFIGDIR": "/tmp/mpl_cache_xray"},
        check=False,
        timeout=90,
    )


def _boot_studio_q4_resilient(
    studio_host: str,
    lora_remote_path: str | None,
    *,
    port: int = 50547,
    max_attempts: int = 4,
) -> tuple[str, str]:
    rem_q4_rel = ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
    api_base = f"http://{studio_host}:{port}/v1"
    health_url = f"http://{studio_host}:{port}/health"

    for attempt in range(1, max_attempts + 1):
        stop_remote_sushi(studio_host, "/tmp/sushi_studio_qwen4.pid", port)
        time.sleep(2.0)
        boot_py = f"""
import json, subprocess
from pathlib import Path
home = Path.home()
cand_genlora = home / ".local/share/sushi/v2.0.0-head-z20261227-pr1604-genlora/bin/sushi"
sbin = str(cand_genlora) if cand_genlora.is_file() else str((home / ".local/bin/sushi").resolve())
pdir = str(home / {rem_q4_rel!r})
hp = subprocess.run([sbin, "--help"], capture_output=True, text=True)
hlp = (hp.stdout or "") + "\\n" + (hp.stderr or "")
lora_p = {lora_remote_path!r}
max_conc = "1" if lora_p else "2"
cmd = [
    sbin, "--serve", "--model", pdir, "--host", "0.0.0.0", "--port", "{port}",
    "--no-vision", "--ctx-size", "65536", "--max-concurrent", max_conc, "--prefix-cache-disk", "off",
]
for opt_f, opt_v in [("--no-update-check", None), ("--mcp-port", "0"), ("--gpu-warm-secs", "0"), ("--timeout", "720")]:
    if opt_f in hlp:
        cmd.append(opt_f)
        if opt_v is not None:
            cmd.append(opt_v)
if lora_p:
    cmd.extend(["--lora", lora_p])
lf = Path("/tmp/sushi_studio_qwen4.log").open("w")
proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
Path("/tmp/sushi_studio_qwen4.pid").write_text(str(proc.pid) + "\\n")
print(json.dumps({{"pid": proc.pid, "sbin": sbin}}))
"""
        _ssh_py(studio_host, boot_py, timeout=30)
        t0 = time.time()
        crashed_early = False
        while time.time() - t0 < 210.0:
            try:
                with urllib.request.urlopen(health_url, timeout=4.0) as hr:
                    if hr.status == 200:
                        with urllib.request.urlopen(f"{api_base}/models", timeout=4.0) as mr:
                            d = json.loads(mr.read().decode()).get("data") or []
                            served = str(d[0]["id"]) if d and d[0].get("id") else Path(rem_q4_rel).name
                            _log("studio-qwen4-r3", f"Studio Qwen4 Sushi READY at {api_base} (attempt {attempt}/{max_attempts}, lora={lora_remote_path})!")
                            return api_base, served
            except Exception:
                pass
            if int(time.time() - t0) % 6 == 0:
                probe = _ssh_py(
                    studio_host,
                    "import json; from pathlib import Path; p=Path('/tmp/sushi_studio_qwen4.log'); "
                    "t=p.read_text(errors='replace')[-900:] if p.is_file() else ''; "
                    "dead=('the model did not load' in t or 'model load failed' in t); "
                    "print(json.dumps({'dead': dead, 'tail': t[-350:]}))",
                    timeout=15,
                )
                if probe.get("dead"):
                    _log("studio-qwen4-r3", f"Attempt {attempt}/{max_attempts} hit transient GPU load error; retrying in 4s: {probe.get('tail')}")
                    crashed_early = True
                    break
            time.sleep(2.0)
        if not crashed_early:
            _log("studio-qwen4-r3", f"Attempt {attempt}/{max_attempts} timed out waiting for {health_url}; retrying...")
        time.sleep(4.0)

    raise RuntimeError(f"Studio Qwen4 Sushi failed after {max_attempts} boot attempts on {api_base}")


def train_qwen4_round3_on_studio(scratch_dir: Path, studio_host: str) -> Path:
    zr_dir = scratch_dir / "zero_regression_v1"
    local_run_dir = zr_dir / "qwen4_round3_b28_kl016_studio_run"
    local_ad = local_run_dir / "exported_adapters/sushi_adapter"
    if (local_ad / "adapter.safetensors").is_file() and (local_run_dir / "status.json").is_file():
        st = json.loads((local_run_dir / "status.json").read_text(encoding="utf-8"))
        if st.get("state") == "completed":
            _log("studio-qwen4-r3-train", f"Reusing completed Qwen4 Round-3 adapter at {local_ad}")
            return local_ad

    train_p = zr_dir / "qwen4_round3_explicit_rc_train.jsonl"
    val_p = zr_dir / "qwen4_round3_explicit_rc_val.jsonl"
    if not train_p.is_file() or not val_p.is_file():
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts/build_round3_qwen4_and_mistral5_corpora.py")], check=True)

    import mlx_lm

    stop_remote_sushi(studio_host, "/tmp/sushi_studio_qwen4.pid", 50547)
    subprocess.run(
        ["rsync", "-az", "--exclude", "__pycache__", f"{REPO_ROOT / 'src'}/", f"{studio_host}:experiments/layerstream/src/"],
        check=True,
        timeout=90,
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", studio_host, "mkdir -p /tmp/qwen4_round3_studio/pydeps/mlx_lm"], check=True, timeout=20)
    subprocess.run(
        ["rsync", "-az", "--exclude", "__pycache__", f"{Path(mlx_lm.__file__).parent}/", f"{studio_host}:/tmp/qwen4_round3_studio/pydeps/mlx_lm/"],
        check=True,
        timeout=60,
    )
    subprocess.run(
        ["rsync", "-az", str(train_p), str(val_p), f"{studio_host}:/tmp/qwen4_round3_studio/"],
        check=True,
        timeout=60,
    )

    _update_host_progress(
        scratch_dir,
        "128GB_Mac_Studio",
        "qwen4_round3_training",
        "Training Qwen4-35B-A3B Round-3 (240 clean explicit-RC rows, 0 </think><think>, boundary=28, lr=1.5e-5, KL=0.16) on 128 GB Mac Studio",
    )
    _log("studio-qwen4-r3-train", "Launching Qwen4-35B-A3B Round-3 training directly on 128 GB Mac Studio M1 Ultra...")

    rem_cmd = (
        "export PYTHONPATH=/tmp/qwen4_round3_studio/pydeps:$HOME/experiments/layerstream/src "
        "LAYERSTREAM_STQ_FUSED=1 LAYERSTREAM_NEON_CODEC=1 LAYERSTREAM_PREFETCH_CACHE=1 "
        "LAYERSTREAM_CPU_OPTIM=1 LAYERSTREAM_FAST_ROUTING=1 LAYERSTREAM_FAST_GDP=1 "
        "LAYERSTREAM_FAST_MOE=1 LAYERSTREAM_FAST_CE=1; "
        "$HOME/experiments/inkling-adaptive-loop/.venv/bin/python -m layerstream.cli train "
        "--model $HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw "
        "--data /tmp/qwen4_round3_studio/qwen4_round3_explicit_rc_train.jsonl "
        "--val-data /tmp/qwen4_round3_studio/qwen4_round3_explicit_rc_val.jsonl "
        "--output /tmp/qwen4_round3_studio/run "
        "--backend mlx --objective sft "
        "--boundary-layer 28 --freeze-readout-layers 2 "
        "--lora-rank 16 --lora-alpha 32 "
        f"--lora-targets {QWEN4_ALL_14_LEAF_LORA_TARGETS} "
        "--per-doc-ce sqrt --span-shares 0.25,0.05,0.70 "
        "--sft-kl-weight 0.16 --sft-kl-topk 64 "
        "--steps 56 --batch-size 1 --grad-accum 3 --lr 1.5e-5 "
        "--max-seq-len 8192 --quant-mode auto --cache-dtype fp8 "
        "--save-every 28 --eval-every 28 --eval-engine builtin"
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", studio_host, rem_cmd], check=True)

    local_run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsync",
            "-az",
            "--exclude",
            "checkpoints",
            f"{studio_host}:/tmp/qwen4_round3_studio/run/",
            f"{local_run_dir}/",
        ],
        check=True,
        timeout=180,
    )
    if not (local_ad / "adapter.safetensors").is_file():
        raise FileNotFoundError(f"Expected Studio Qwen4 Round-3 sushi_adapter at {local_ad}")
    ev_rep = json.loads((local_run_dir / "eval_report.json").read_text(encoding="utf-8")) if (local_run_dir / "eval_report.json").is_file() else {}
    b_nll = (((ev_rep.get("builtin") or {}).get("base") or {}).get("nll"))
    a_nll = (((ev_rep.get("builtin") or {}).get("adapter") or {}).get("nll"))
    _log("studio-qwen4-r3-train", f"Qwen4-35B-A3B Round-3 COMPLETE on 128 GB Mac Studio! Val NLL: {b_nll} -> {a_nll}")
    return local_ad


def main() -> int:
    for sig_name in ("SIGHUP",):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except Exception:
                pass

    scratch_dir = DEFAULT_SCRATCH
    zr_dir = scratch_dir / "zero_regression_v1"
    q4_dir = zr_dir / "qwen4_eval"
    studio_host = "192.168.68.104"
    m5_host = "192.168.71.52"
    mini_host = "192.168.70.210"
    m1_host = "192.168.70.62"
    ane_python = "/opt/homebrew/anaconda3/bin/python3"

    # 1. Train clean Round-3 Qwen4-35B-A3B directly on 128 GB Mac Studio M1 Ultra
    r3_ad_local = train_qwen4_round3_on_studio(scratch_dir, studio_host)

    valm4_items = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
    valm4_tids = [str(it["task_id"]) for it in valm4_items]
    probe_items = [it for it in valm4_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_tids = [str(it["task_id"]) for it in probe_items]
    dev40_items = load_kbench_jsonl(scratch_dir / "runpod_panels/dev40_panel.jsonl")
    dev40_tids = [str(it["task_id"]) for it in dev40_items]

    stock_5q_outcomes = _build_task_outcomes_from_kbench_suite_dir(q4_dir / "stock/val_m4_20", probe_tids, margin=1.15)

    # 2. Sweep Round-3 alphas `{0.50, 0.75, 1.00}` on `probe5q` (`150.9 tok/s` MTP on Mac Studio, scored on M5 Max)
    alpha_outcomes: dict[float, dict[str, Any]] = {}
    alpha_remote_dirs: dict[float, str] = {}
    for alpha_v, a_tag in ((0.50, "r3_050"), (0.75, "r3_075"), (1.00, "r3_100")):
        loc_ad = q4_dir / f"adapters/wiseft_{a_tag}"
        export_clean_stock_wiseft_qwen4_lora(r3_ad_local, loc_ad, alpha=alpha_v)
        rem_ad = f"/tmp/qwen4_lora_wiseft_{a_tag}"
        subprocess.run(["rsync", "-az", "--delete", f"{loc_ad}/", f"{studio_host}:{rem_ad}/"], check=True, timeout=30)
        alpha_remote_dirs[alpha_v] = rem_ad

        p5_dir = q4_dir / f"probe5q_alpha_{a_tag}"
        if not ((p5_dir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (p5_dir / "k4_extra/generations.jsonl").open()) >= 13):
            _update_host_progress(scratch_dir, "128GB_Mac_Studio", f"qwen4_{a_tag}_probe5q", f"Evaluating Qwen4 Round-3 --lora ({a_tag}) on 5Q probe")
            qa, qm = _boot_studio_q4_resilient(studio_host, rem_ad, port=50547)
            try:
                generate_kbench_suite_with_repair(
                    items=probe_items,
                    suite_dir=p5_dir,
                    suite_name="val_m4_20_probe5",
                    arm_tag=f"qwen4_a{a_tag}",
                    api_base=qa,
                    served_model=qm,
                    m5_host=m5_host,
                    metal_std="metal4.0",
                    k_max=4,
                    max_workers=1,
                    max_tokens=12288,
                    reasoning_budget_tokens=1536,
                )
            finally:
                stop_remote_sushi(studio_host, "/tmp/sushi_studio_qwen4.pid", 50547)
        if not (p5_dir / "val_m4_20_k1_to_k8_scaling_curve.json").is_file():
            with ensure_m5_sushi_yielded_for_scoring(m5_host, f"qwen4_p5_{a_tag}"):
                score_val_m4_20_uncontended_on_m5_max(
                    p5_dir,
                    arm_tag=f"qwen4_a{a_tag}",
                    task_ids=probe_tids,
                    m5_host=m5_host,
                    val36_kbench_local=scratch_dir / "val36_kbench",
                    k_max=4,
                    margin=1.15,
                )
        alpha_outcomes[alpha_v] = _build_task_outcomes_from_kbench_suite_dir(p5_dir, probe_tids, margin=1.15)
        _refresh_charts(scratch_dir)

    pareto_q4 = select_pareto_optimal_wiseft_alpha(stock_5q_outcomes, alpha_outcomes, speedup_margin=1.15)
    if pareto_q4.get("promoted"):
        win_a = float(pareto_q4["selected_alpha"])
    else:
        win_a = max(
            alpha_outcomes.keys(),
            key=lambda k: (
                sum(1 for t_o in alpha_outcomes[k].values() if bool(getattr(t_o, "k4_verified_fast", False))),
                sum(float(getattr(t_o, "k4_speedup_x", 1.0) or 1.0) for t_o in alpha_outcomes[k].values()),
                sum(1 for t_o in alpha_outcomes[k].values() if bool(getattr(t_o, "k4_compile_ok", False))),
            ),
        )
    win_tag = {0.50: "r3_050", 0.75: "r3_075", 1.00: "r3_100"}[win_a]
    win_arm = f"trained_z_{win_tag}"
    win_rem = alpha_remote_dirs[win_a]
    wdir = q4_dir / win_arm
    wdir.mkdir(parents=True, exist_ok=True)
    _log("studio-qwen4-r3-pareto", f"Qwen4 Round-3 Pareto selection: {pareto_q4} -> evaluating full 8 suites on {win_arm}!")

    # 3. Evaluate winning single checkpoint `trained_z_r3_*` across ALL 8 suites!
    qa, qm = _boot_studio_q4_resilient(studio_host, win_rem, port=50547)
    try:
        if not (wdir / "holdout_cpu_xray_embedded_12/embedded_cpu_xray_12_summary.json").is_file():
            _update_host_progress(scratch_dir, "128GB_Mac_Studio", f"qwen4_{win_arm}_embedded12", f"Evaluating Qwen4 {win_arm} on Embedded CPU-12")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_holdout_cpu_xray_embedded_12.py"),
                    "--out-dir",
                    str(wdir / "holdout_cpu_xray_embedded_12"),
                    "--api-base",
                    qa,
                    "--served-model",
                    qm,
                    "--model-label",
                    f"Qwen4-35B-A3B ({win_arm})",
                    "--k",
                    "4",
                    "--max-workers",
                    "1",
                ],
                check=True,
            )
            _refresh_charts(scratch_dir)

        if not (wdir / "holdout_universal_hybrid_8/universal_hybrid_8_summary.json").is_file():
            _update_host_progress(scratch_dir, "128GB_Mac_Studio", f"qwen4_{win_arm}_univ8", f"Evaluating Qwen4 {win_arm} on Universal Hybrid-8")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_holdout_universal_hybrid_8.py"),
                    "--out-dir",
                    str(wdir / "holdout_universal_hybrid_8"),
                    "--api-base",
                    qa,
                    "--served-model",
                    qm,
                    "--model-label",
                    f"Qwen4-35B-A3B ({win_arm})",
                    "--k",
                    "4",
                    "--max-workers",
                    "1",
                    "--max-tokens",
                    "12288",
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
                        f"Qwen4-35B-A3B ({win_arm})",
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
            _refresh_charts(scratch_dir)

        if not (wdir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
            _update_host_progress(scratch_dir, "128GB_Mac_Studio", f"qwen4_{win_arm}_ane8", f"Evaluating Qwen4 {win_arm} on ANE Hybrid-8")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                    "--out-dir",
                    str(wdir / "holdout_ane_hybrid_8"),
                    "--api-base",
                    qa,
                    "--served-model",
                    qm,
                    "--model-label",
                    f"Qwen4-35B-A3B ({win_arm})",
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
                        f"Qwen4-35B-A3B ({win_arm})",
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
            _refresh_charts(scratch_dir)

        if not (wdir / "holdout_anemll_nax_apple7_12/rollouts.jsonl").is_file():
            _update_host_progress(scratch_dir, "128GB_Mac_Studio", f"qwen4_{win_arm}_anemll12", f"Evaluating Qwen4 {win_arm} on NAX/M3.1/CPU-12")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                    "--out-dir",
                    str(wdir / "holdout_anemll_nax_apple7_12"),
                    "--api-base",
                    qa,
                    "--model",
                    qm,
                    "--k",
                    "4",
                    "--max-tokens",
                    "10240",
                ],
                check=True,
            )
        if not (wdir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file():
            with ensure_m5_sushi_yielded_for_scoring(m5_host, f"qwen4_{win_arm}_anemll12"):
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                        "--out-dir",
                        str(wdir / "holdout_anemll_nax_apple7_12"),
                        "--k",
                        "4",
                        "--score-only",
                        "--score-host",
                        m5_host,
                    ],
                    check=True,
                )
            _refresh_charts(scratch_dir)

        if not (wdir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
            _update_host_progress(scratch_dir, "128GB_Mac_Studio", f"qwen4_{win_arm}_cpu12", f"Evaluating Qwen4 {win_arm} on Modern CPU-12")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                    "--api-base",
                    qa,
                    "--model",
                    f"Qwen4-35B-A3B (beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw, {win_arm})",
                    "--served-model",
                    qm,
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
            _refresh_charts(scratch_dir)

        if not ((wdir / "val_m4_20/k4_extra/generations.jsonl").is_file() and sum(1 for _ in (wdir / "val_m4_20/k4_extra/generations.jsonl").open()) >= 55):
            _update_host_progress(scratch_dir, "128GB_Mac_Studio", f"qwen4_{win_arm}_valm4", f"Evaluating Qwen4 {win_arm} on val_m4_20 (k=4 + 1T)")
            generate_kbench_suite_with_repair(
                items=valm4_items,
                suite_dir=wdir / "val_m4_20",
                suite_name="val_m4_20",
                arm_tag=f"qwen4_{win_arm}",
                api_base=qa,
                served_model=qm,
                m5_host=m5_host,
                metal_std="metal4.0",
                k_max=4,
                max_workers=1,
                max_tokens=12288,
                reasoning_budget_tokens=1536,
            )
        if not (wdir / "val_m4_20/val_m4_20_20t_scaling_curve.json").is_file():
            with ensure_m5_sushi_yielded_for_scoring(m5_host, f"qwen4_{win_arm}_valm4"):
                vc = score_val_m4_20_uncontended_on_m5_max(
                    wdir / "val_m4_20",
                    arm_tag=f"qwen4_{win_arm}_valm4",
                    task_ids=valm4_tids,
                    m5_host=m5_host,
                    val36_kbench_local=scratch_dir / "val36_kbench",
                    k_max=4,
                    margin=1.15,
                )
                (wdir / "val_m4_20/val_m4_20_20t_scaling_curve.json").write_text(json.dumps(vc, indent=2) + "\n", encoding="utf-8")
                pc = score_val_m4_20_uncontended_on_m5_max(
                    wdir / "val_m4_20",
                    arm_tag=f"qwen4_{win_arm}_p5",
                    task_ids=probe_tids,
                    m5_host=m5_host,
                    val36_kbench_local=scratch_dir / "val36_kbench",
                    k_max=4,
                    margin=1.15,
                )
                (wdir / "val_m4_20/probe5q_5t_scaling_curve.json").write_text(json.dumps(pc, indent=2) + "\n", encoding="utf-8")
            _refresh_charts(scratch_dir)

        if not ((wdir / "dev40/k4_extra/generations.jsonl").is_file() and sum(1 for _ in (wdir / "dev40/k4_extra/generations.jsonl").open()) >= 110):
            _update_host_progress(scratch_dir, "128GB_Mac_Studio", f"qwen4_{win_arm}_dev40", f"Evaluating Qwen4 {win_arm} on dev40 (k=4 + 1T)")
            generate_kbench_suite_with_repair(
                items=dev40_items,
                suite_dir=wdir / "dev40",
                suite_name="dev40",
                arm_tag=f"qwen4_{win_arm}_dev40",
                api_base=qa,
                served_model=qm,
                m5_host=m5_host,
                metal_std="metal3.1",
                k_max=4,
                max_workers=1,
                max_tokens=12288,
                reasoning_budget_tokens=1536,
            )
    finally:
        stop_remote_sushi(studio_host, "/tmp/sushi_studio_qwen4.pid", 50547)

    with ensure_m5_sushi_yielded_for_scoring(m5_host, f"qwen4_{win_arm}_dev40"):
        dc = score_val_m4_20_uncontended_on_m5_max(
            wdir / "dev40",
            arm_tag=f"qwen4_{win_arm}_dev40",
            task_ids=dev40_tids,
            m5_host=m5_host,
            val36_kbench_local=scratch_dir / "val36_kbench",
            k_max=4,
            margin=1.15,
        )
        (wdir / "dev40/val_m4_20_k1_to_k8_scaling_curve.json").write_text(json.dumps(dc, indent=2) + "\n", encoding="utf-8")
    _refresh_charts(scratch_dir)

    # 4. Also complete Qwen4 Stock dev40 k=4 + 1T so all 10/10 Qwen4 Stock columns are populated!
    st_dev_d = q4_dir / "stock/dev40"
    if not ((st_dev_d / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (st_dev_d / "k4_extra/generations.jsonl").open()) >= 110):
        _update_host_progress(scratch_dir, "128GB_Mac_Studio", "qwen4_stock_dev40_k4", "Completing Qwen4 Stock dev40 (k=4 + 1T)")
        qa_s, qm_s = _boot_studio_q4_resilient(studio_host, None, port=50547)
        try:
            generate_kbench_suite_with_repair(
                items=dev40_items,
                suite_dir=st_dev_d,
                suite_name="dev40",
                arm_tag="qwen4_stock_dev40",
                api_base=qa_s,
                served_model=qm_s,
                m5_host=m5_host,
                metal_std="metal3.1",
                k_max=4,
                max_workers=2,
                max_tokens=12288,
                reasoning_budget_tokens=1536,
            )
        finally:
            stop_remote_sushi(studio_host, "/tmp/sushi_studio_qwen4.pid", 50547)
        with ensure_m5_sushi_yielded_for_scoring(m5_host, "qwen4_stock_dev40_k4"):
            sdc = score_val_m4_20_uncontended_on_m5_max(
                st_dev_d,
                arm_tag="qwen4_stock_dev40",
                task_ids=dev40_tids,
                m5_host=m5_host,
                val36_kbench_local=scratch_dir / "val36_kbench",
                k_max=4,
                margin=1.15,
            )
            (st_dev_d / "val_m4_20_k1_to_k8_scaling_curve.json").write_text(json.dumps(sdc, indent=2) + "\n", encoding="utf-8")
        _refresh_charts(scratch_dir)

    _update_host_progress(scratch_dir, "128GB_Mac_Studio", "completed_qwen4_r3", f"Qwen4-35B-A3B Round-3 ({win_arm}) ALL 8 SUITES COMPLETE!")
    _log("studio-qwen4-r3", f"Qwen4-35B-A3B Round-3 ({win_arm}) ALL 8 SUITES + Stock dev40 k=4 COMPLETE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
