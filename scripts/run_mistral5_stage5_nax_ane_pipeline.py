#!/usr/bin/env python3
"""Guarded Stage-5 NAX + ANE Training, Pure-NumPy F32 SVD WiSE-FT Export, and Multi-Suite
Comparative Evaluation Sequencer for `Mistral 5 Nano (95B-A7B)` on `64 GB Apple M2 Max` (`$0.00` Local Only).

Lifecycle:
  1. Waits until `stock_baseline/val_m4_20/k8_extra/generations.jsonl` reaches all 140/140 rows (so zero
     in-flight Stock `val_m4_20` work is lost), then cleanly pauses any local `eval_stage_next_vs_baseline.py`
     / `Sushi` server BEFORE `stock_baseline/dev40` finishes its ~7.7-hour `k=12` rollout pass (recording whether
     `stock_baseline/dev40` still needs to resume afterward in `finally:`).
  2. Records the prior `~/.local/bin/sushi` target and atomically upgrades `~/.local/bin/sushi` to
     `Sushi 2.0.0-preview1` for Stage-5 harvest & evaluation (restoring `v1.11.2` in `finally:` for any resumed
     `stock_baseline/dev40` run so `Stock vs Stage-Next` `dev40` stays 100% engine-matched).
  3. Optionally runs multi-Mac `k=8` + `1T` hardware-verified ANE + Hybrid `GPU+ANE` + `Metal 4.0` NAX trace
     harvest (`generate_ane_nax_fleet_traces.py`) and rebuilds the 6-suite-decontaminated dataset with dynamic
     proportional replay scaling (`>= 56.5%` replay share) and auto-scaled training steps (`~1.67` epochs).
  4. Runs `LayerStream` `K=57` `Block-FP8` `.lscache` Stage-5 SFT on `mistral5_stage5_nax_ane_train.jsonl`,
     warm-starting from `Mistral 5 Nano Stage-Next WiSE-FT 0.70` (`L57..69`, 130 LoRA tensors) and reusing the
     14.3 GB `<slug>_K57_fp8_stagenext` cache (`0.0s` prefix stream on all purified replay rows).
  5. Computes zero-GPU pure-NumPy `F32` SVD `WiSE-FT` (`alpha_new = 0.70` Stage-5 + `0.30` Stage-Next) and folds
     into `mistral5_nano_95b_a7b_xray_stage5_nax_ane_wiseft070` (`lora_scale = 2.0`).
  6. Evaluates `Mistral 5 Nano (95B-A7B, Stage-5 NAX+ANE WiSE-FT 0.70)` (`max_tokens = 8192`, `reasoning_budget_tokens = 2048`):
     - `val_m4_20` (`20` `Metal 4.0` NAX tasks, `k = 1..8`, scored uncontended on `128 GB Apple M5 Max` under
       `with_gpu_lock.sh`), reporting BOTH Protocol A (`strict_s0_1t_repair`) AND Protocol B (`xray_k8_compiler_and_32kb_tg_repair`,
       using real file copies so `rsync -az` scores all `k=1..8` rollouts!), PLUS `Stock` `val_m4_20`!
     - `holdout_ane_hybrid_8` (`8` sealed ANE / Hybrid `GPU+ANE` / Anti-Trap tasks, `k = 1..4`, `Stage-Next` vs `Stage-5`).
     - `holdout_anemll_nax_apple7_12` (`12` NAX + `Apple7` + CPU tasks, `k = 1..4`, scored on Apple Silicon).
     - `cpu_xray_holdout_12` (`12` 5-language CPU tasks, `k = 1..8`) non-regression check.
  7. In `finally:`, restores `~/.local/bin/sushi` and automatically resumes `eval_stage_next_vs_baseline.py`
     (strictly pinned to `Sushi v1.11.2`) if `stock_baseline/dev40` has remaining uncached rows.

Zero paid cloud calls (`$0.00` local only), zero hardcoded personal LAN IPs or `/Users/` paths in committed defaults.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_mistral5_stage5_nax_ane_pack import strip_cpp_comments  # noqa: E402
from eval_cpu_xray_holdout12_k8 import sanitize_turn1_assistant_draft  # noqa: E402
from eval_stage_next_vs_baseline import (  # noqa: E402
    batch_static_compile_on_m5_cpu,
    build_msl_compiler_hints,
    call_sushi_kbench_single,
    generate_kbench_suite_with_repair,
    parse_metal_and_dispatch_blocks,
    score_val_m4_20_uncontended_on_m5_max,
    write_holdout_sentinel,
)
from prepare_stage5_anemll_nax_both_adapters import assert_local_endpoint_only  # noqa: E402
from run_stage_next_mistral5_and_ds1214 import (  # noqa: E402
    boot_local_sushi_and_wait,
    find_local_gpu_generator_processes,
    interpolate_lora_safetensors_wiseft,
    resolve_lora_safetensors_file,
    resolve_mistral5_k57_cache_dir,
)

TG_STMT_RE = re.compile(r"\bthreadgroup\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^;{}]+);")
CONSTEXPR_STMT_RE = re.compile(
    r"\b(?:static\s+)?constexpr\s+(?:uint32_t|int32_t|uint16_t|int16_t|uint|int|size_t|ushort|short|ulong|long)\s+([^;{}]+);"
)
TYPE_BYTES: dict[str, int] = {
    "char": 1, "uchar": 1, "int8_t": 1, "uint8_t": 1, "bool": 1,
    "half": 2, "bfloat": 2, "short": 2, "ushort": 2, "int16_t": 2, "uint16_t": 2,
    "char2": 2, "uchar2": 2,
    "float": 4, "int": 4, "uint": 4, "int32_t": 4, "uint32_t": 4,
    "half2": 4, "bfloat2": 4, "char4": 4, "uchar4": 4, "short2": 4, "ushort2": 4,
    "half4": 8, "bfloat4": 8, "float2": 8, "int2": 8, "uint2": 8, "long": 8, "ulong": 8,
    "float4": 16, "int4": 16, "uint4": 16, "half8": 16,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] [m5-stage5-nax-ane] {msg}", flush=True)


def estimate_static_tg_bytes(metal_code: str, const_map: dict[str, int] | None = None) -> int:
    """Static threadgroup SRAM byte estimator supporting multi-declarator `threadgroup` & arithmetic `constexpr`."""
    clean = strip_cpp_comments(metal_code or "")
    consts: dict[str, int] = dict(const_map or {})

    def _eval_int_expr(expr: str) -> int | None:
        s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", expr.strip())
        for k, v in consts.items():
            s = re.sub(rf"\b{re.escape(k)}\b", str(v), s)
        s = re.sub(r"(?<![/])/(?![/])", "//", s)
        if not re.fullmatch(r"[0-9+\-*/%()<>\s]+", s):
            return None
        try:
            val = int(eval(s, {"__builtins__": {}}, {}))
            return val if val >= 0 else None
        except Exception:
            return None

    for m in re.finditer(r"#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^\n]+)", clean):
        ev = _eval_int_expr(m.group(2))
        if ev is not None:
            consts[m.group(1)] = ev

    for m in CONSTEXPR_STMT_RE.finditer(clean):
        for decl in m.group(1).split(","):
            if "=" not in decl:
                continue
            lhs, rhs = decl.split("=", 1)
            nm_m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", lhs.strip())
            if nm_m:
                ev = _eval_int_expr(rhs)
                if ev is not None:
                    consts[nm_m.group(1)] = ev

    total = 0
    for m in TG_STMT_RE.finditer(clean):
        btype = m.group(1)
        eb = TYPE_BYTES.get(btype)
        if eb is None:
            continue
        decl_list = m.group(2)
        for decl in decl_list.split(","):
            if "*" in decl.split("[")[0]:
                continue  # pointer alias such as `threadgroup half* stg = ...`
            dims = re.findall(r"\[\s*([^\]\n]+)\s*\]", decl)
            if not dims:
                continue
            elems = 1
            ok = True
            for dm in dims:
                dv = _eval_int_expr(dm)
                if dv is None or dv <= 0:
                    ok = False
                    break
                elems *= dv
            if ok:
                total += eb * elems
    return total


def wait_for_stock_valm4_and_pause_comparative_eval(comp_dir: Path, *, poll_s: float = 15.0) -> bool:
    """Wait until `stock_baseline/val_m4_20/k8_extra/generations.jsonl` has >=140 rows, then cleanly pause local eval/Sushi."""
    k8_p = comp_dir / "stock_baseline/val_m4_20/k8_extra/generations.jsonl"
    dev40_curve_p = comp_dir / "stock_baseline/dev40/dev40_k1_to_k12_scaling_curve.json"

    while True:
        eval_procs = []
        for p in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmd = " ".join(p.info.get("cmdline") or [])
                if "eval_stage_next_vs_baseline.py" in cmd or "resume_m2_comparative_eval_and_activate_sushi2.sh" in cmd:
                    eval_procs.append(p)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        n_k8 = sum(1 for ln in k8_p.read_text(encoding="utf-8").splitlines() if ln.strip()) if k8_p.is_file() else 0
        if not eval_procs:
            log(f"No active comparative-eval wrapper running (stock val_m4_20 k8_extra rows={n_k8}).")
            break
        if n_k8 >= 140:
            log(f"Stock `val_m4_20` k8_extra reached {n_k8}/140 rows! Pausing comparative-eval while preserving cached `dev40` rows...")
            for p in sorted(eval_procs, key=lambda x: x.pid):
                try:
                    p.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(eval_procs, timeout=20.0)
            for p in alive:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            break
        log(f"Waiting for `stock_baseline/val_m4_20` k8_extra to finish ({n_k8}/140 rows cached)...")
        time.sleep(poll_s)

    gpu_procs = find_local_gpu_generator_processes()
    if gpu_procs:
        log(f"Stopping remaining local Sushi/GPU PIDs {[p.pid for p in gpu_procs]}...")
        for p in gpu_procs:
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(gpu_procs, timeout=25.0)
        for p in alive:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
        time.sleep(4.0)

    return not dev40_curve_p.is_file()


def resolve_sushi_v111_binary() -> Path:
    sushi_root = Path.home() / ".local/share/sushi"
    candidates: list[Path] = []
    if sushi_root.is_dir():
        for d in sorted(sushi_root.glob("v1.11.2*"), reverse=True):
            candidates.extend([d / "bin/sushi", d / "sushi"])
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c.resolve()
    raise FileNotFoundError(f"Required Sushi v1.11.2 binary not found under {sushi_root}/v1.11.2*")


def atomic_set_sushi_symlink(target: Path) -> None:
    link_p = Path.home() / ".local/bin/sushi"
    link_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = link_p.parent / f".sushi.tmp.{os.getpid()}"
    if tmp_p.exists() or tmp_p.is_symlink():
        tmp_p.unlink()
    tmp_p.symlink_to(target)
    tmp_p.replace(link_p)
    log(f"Set {link_p} -> {target}")


def activate_sushi2_symlink() -> Path | None:
    link_p = Path.home() / ".local/bin/sushi"
    prev_target = link_p.resolve() if link_p.exists() else None
    sushi_root = Path.home() / ".local/share/sushi"
    v2_cands = sorted(sushi_root.glob("v2.0.0*/bin/sushi"), reverse=True) if sushi_root.is_dir() else []
    if v2_cands and v2_cands[0].is_file():
        atomic_set_sushi_symlink(v2_cands[0].resolve())
    return prev_target


def compute_auto_steps(train_jsonl: Path, requested_steps: int) -> int:
    if requested_steps > 0:
        return requested_steps
    n_rows = sum(1 for ln in train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
    # Target ~1.67 epochs at effective batch = 4 (`batch_size=1, grad_accum=4`), bounded to [48, 72]
    return min(72, max(48, int(round(1.67 * n_rows / 4.0))))


def run_stage5_training_and_wiseft(args: argparse.Namespace) -> Path:
    wise_pack = args.run_dir / "wiseft_070/mistral5_nano_95b_a7b_xray_stage5_nax_ane_wiseft070"
    if (wise_pack / "consolidated-00001.safetensors").is_file() and (args.run_dir / "wiseft_070/wiseft_receipt.json").is_file():
        log(f"Stage-5 WiSE-FT folded pack already exists at {wise_pack}; skipping training.")
        return wise_pack

    model_pack = args.mistral5_base_pack.expanduser().resolve()
    donor_lora = None if args.init_from_clean_stock else resolve_lora_safetensors_file(args.stage_next_lora)
    cache_dir = resolve_mistral5_k57_cache_dir(args.mistral5_cache_dir.expanduser())
    eff_steps = compute_auto_steps(args.train_jsonl, args.steps)

    rem_gpu = find_local_gpu_generator_processes()
    if rem_gpu:
        raise RuntimeError(f"Refusing to start MLX training while local GPU server PIDs exist: {[p.pid for p in rem_gpu]}")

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
    train_cmd = [
        sys.executable,
        "-m",
        "layerstream.cli",
        "train",
        "--model",
        str(model_pack),
        "--data",
        str(args.train_jsonl),
        "--val-data",
        str(args.val_jsonl),
        "--output",
        str(args.run_dir),
        "--backend",
        "mlx",
        "--objective",
        "sft",
        "--boundary-layer",
        "57",
        "--freeze-readout-layers",
        "2",
        "--lora-rank",
        "16",
        "--lora-alpha",
        "32",
        *(["--warmstart-from", str(donor_lora)] if donor_lora is not None else []),
        "--steps",
        str(eff_steps),
        "--batch-size",
        "1",
        "--grad-accum",
        "4",
        "--lr",
        str(args.lr),
        "--max-seq-len",
        "16384",
        "--span-shares",
        "0.35,0.05,0.60",
        "--cache-dir",
        str(cache_dir),
        "--cache-dtype",
        "fp8",
        "--save-every",
        "16",
        "--eval-every",
        "16",
        "--eval-engine",
        "builtin",
        "--export-sushi-fold",
    ]
    t0 = time.time()
    log(f"Starting Mistral 5 Nano (95B-A7B) Stage-5 NAX+ANE training ({eff_steps} steps, lr={args.lr}, cache={cache_dir})...")
    subprocess.run(train_cmd, env=env, cwd=str(REPO_ROOT), check=True)

    new_lora = resolve_lora_safetensors_file(args.run_dir / "exported_adapters")
    from layerstream.mistral5_fold import fold_lora_into_sushi_pack

    if donor_lora is None:
        # WiSE-FT interpolation against clean Stock (`DeltaW_stock = 0`) scales `DeltaW_stage5` by exact `wiseft_alpha`!
        wise_st = new_lora
        eff_fold_scale = round(2.0 * float(args.wiseft_alpha), 6)
        wise_rep: dict[str, Any] = {
            "mode": "clean_stock_zero_base_wiseft",
            "alpha_new": args.wiseft_alpha,
            "effective_lora_scale": eff_fold_scale,
            "source_lora": str(new_lora),
        }
    else:
        wise_st = args.run_dir / "wiseft_070/adapters.safetensors"
        eff_fold_scale = 2.0
        wise_rep = interpolate_lora_safetensors_wiseft(
            base_ckpt_safetensors=donor_lora,
            new_ckpt_safetensors=new_lora,
            out_safetensors=wise_st,
            alpha_new=args.wiseft_alpha,
        )

    (args.run_dir / "wiseft_070").mkdir(parents=True, exist_ok=True)
    fold_lora_into_sushi_pack(
        base_pack_dir=model_pack,
        lora_weights=wise_st,
        out_pack_dir=wise_pack,
        lora_scale=eff_fold_scale,
    )
    (args.run_dir / "wiseft_070/wiseft_receipt.json").write_text(
        json.dumps(
            {**wise_rep, "steps_run": eff_steps, "donor_lora": str(donor_lora) if donor_lora else "CLEAN_STOCK_ZERO_LORA", "folded_pack": str(wise_pack), "train_wall_s": round(time.time() - t0, 2)},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"Exported & folded Stage-5 WiSE-FT ({args.wiseft_alpha}) pack -> {wise_pack}")
    return wise_pack


def generate_k8_xray_repaired_extra(
    *,
    items: list[dict[str, Any]],
    suite_dir: Path,
    api_base: str,
    served_model: str,
    m5_host: str,
    max_workers: int = 6,
    max_tokens: int = 8192,
) -> tuple[Path, Path]:
    """Protocol B (`metal-xray optimize --k 8 --turns 2` parity):
      1. Checks `pass1` (`sample 0`) for `> 32,768 B` static threadgroup SRAM when not already in `repair_v2`,
         emitting `repair_v2_xray/generations.jsonl`.
      2. Runs M5 CPU compile + static `32,768 B` TG SRAM audit across `k8_extra` (`samples 1..7`) and issues
         1-turn repair ONLY for failing candidates (`k8_extra_xray_repaired/generations.jsonl`)."""
    item_by_tid = {str(it["task_id"]): it for it in items}

    # 1. Also check sample 0 (`pass1`) for >32,768 B static threadgroup SRAM (`xcrun metal -c` passes >32 KiB!)
    p1_gen_p = suite_dir / "pass1/generations.jsonl"
    rv2_gen_p = suite_dir / "repair_v2/generations.jsonl"
    rv2_xray_dir = suite_dir / "repair_v2_xray"
    rv2_xray_dir.mkdir(parents=True, exist_ok=True)
    write_holdout_sentinel(rv2_xray_dir, "val_m4_20_s0_xray_repair")
    rv2_xray_p = rv2_xray_dir / "generations.jsonl"

    rv2_map: dict[tuple[str, int], dict[str, Any]] = {}
    for src_rp in (rv2_gen_p, rv2_xray_p):
        if src_rp.is_file():
            for ln in src_rp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    o = json.loads(ln)
                    if not o.get("generation_infra_error"):
                        rv2_map[(str(o["task_id"]), int(o.get("sample_idx", 0)))] = o

    if p1_gen_p.is_file():
        p1_rows = [json.loads(l) for l in p1_gen_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        s0_jobs = []
        for r0 in p1_rows:
            tid = str(r0["task_id"])
            if (tid, 0) in rv2_map:
                continue
            try:
                c0, _ = parse_metal_and_dispatch_blocks(r0.get("visible_answer") or "")
                tg_b0 = estimate_static_tg_bytes(c0)
            except Exception:
                tg_b0 = 0
            if tg_b0 > 32768:
                err0 = f'Error Domain=AGXMetalG17X Code=3 "Threadgroup memory size ({tg_b0}) exceeds the maximum threadgroup memory allowed (32768)"'
                hints0 = "- Reduce static `threadgroup` arrays strictly below `32,768` bytes (`32 KiB` hard cap) using `half` sub-tiles and register accumulators.\n" + build_msl_compiler_hints(err0, is_metal4=True)
                fup0 = (
                    "Your Metal kernel failed static `metal4.0` verification with:\n\n"
                    f"```text\n{err0}\n```\n\n"
                    f"MSL Compiler Notes:\n{hints0}\n\n"
                    "Fix ALL compilation/formatting errors while keeping the kernel numerically exact across non-multiple edge shapes and fast. "
                    "Return ONE fenced `metal` block with the COMPLETE kernel file and ONE fenced `json` block with the dispatch."
                )
                it0 = item_by_tid[tid]
                s0_jobs.append((it0, 0, list(it0["prompt_messages"]) + [{"role": "assistant", "content": sanitize_turn1_assistant_draft(str(r0.get("visible_answer") or ""))}, {"role": "user", "content": fup0}]))
        for it0, s_i0, m_r0 in s0_jobs:
            rec0 = call_sushi_kbench_single(
                api_base=api_base,
                served_model=served_model,
                label="stage5-val_m4_20-s0-tg-repair",
                item=it0,
                messages=m_r0,
                sample_idx=s_i0,
                temperature=0.0,
                max_tokens=max_tokens,
                reasoning_budget_tokens=2048,
            )
            if not rec0.get("generation_infra_error"):
                rv2_map[(str(rec0["task_id"]), 0)] = rec0
    rv2_xray_p.write_text("".join(json.dumps(rv2_map[k], sort_keys=True) + "\n" for k in sorted(rv2_map)), encoding="utf-8")

    # 2. Repair failing `k8_extra` (`samples 1..7`)
    ex_gen_p = suite_dir / "k8_extra/generations.jsonl"
    rep_dir = suite_dir / "k8_extra_xray_repaired"
    rep_dir.mkdir(parents=True, exist_ok=True)
    write_holdout_sentinel(rep_dir, "val_m4_20_k8_xray_repair")
    out_p = rep_dir / "generations.jsonl"

    ex_rows = [json.loads(l) for l in ex_gen_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    probe_cands = [
        {"task_id": f"{r['task_id']}__s{r['sample_idx']}", "visible_answer": r.get("visible_answer") or ""}
        for r in ex_rows
    ]
    verdicts = batch_static_compile_on_m5_cpu(m5_host, probe_cands, metal_std="metal4.0")

    for r in ex_rows:
        key = f"{r['task_id']}__s{r['sample_idx']}"
        v = verdicts.get(key, {})
        if v.get("status") == "compile_ok":
            try:
                code, _ = parse_metal_and_dispatch_blocks(r.get("visible_answer") or "")
                tg_b = estimate_static_tg_bytes(code)
                if tg_b > 32768:
                    verdicts[key] = {
                        "status": "compile_error",
                        "error": f'Error Domain=AGXMetalG17X Code=3 "Threadgroup memory size ({tg_b}) exceeds the maximum threadgroup memory allowed (32768)"',
                    }
            except Exception:
                pass

    cached: dict[tuple[str, int], dict[str, Any]] = {}
    if out_p.is_file():
        for ln in out_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if not obj.get("generation_infra_error"):
                    cached[(obj["task_id"], int(obj["sample_idx"]))] = obj

    jobs = []
    for r in ex_rows:
        tid = str(r["task_id"])
        s_idx = int(r["sample_idx"])
        if (tid, s_idx) in cached:
            continue
        key = f"{tid}__s{s_idx}"
        sv = verdicts.get(key, {})
        if sv.get("status") in ("compile_error", "parse_error"):
            err_txt = str(sv.get("error") or "Missing fenced blocks")
            hints = build_msl_compiler_hints(err_txt, is_metal4=True)
            if "32768" in err_txt:
                hints = "- Reduce static `threadgroup` arrays strictly below `32,768` bytes (`32 KiB` hard cap) using `half` sub-tiles and register accumulators.\n" + hints
            followup = (
                "Your Metal kernel failed static `metal4.0` verification with:\n\n"
                f"```text\n{err_txt}\n```\n\n"
                f"MSL Compiler Notes:\n{hints}\n\n"
                "Fix ALL compilation/formatting errors while keeping the kernel numerically exact across non-multiple edge shapes and fast. "
                "Return ONE fenced `metal` block with the COMPLETE kernel file and ONE fenced `json` block with the dispatch."
            )
            it = item_by_tid[tid]
            safe_d = sanitize_turn1_assistant_draft(str(r.get("visible_answer") or ""))
            msgs_rep = list(it["prompt_messages"]) + [
                {"role": "assistant", "content": safe_d},
                {"role": "user", "content": followup},
            ]
            jobs.append((it, s_idx, msgs_rep))
        else:
            cached[(tid, s_idx)] = r

    log(f"[stage5:val_m4_20] Protocol-B X-Ray k8 repair: {len(jobs)} failing extra rollouts to repair")
    if jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(jobs)))) as pool:
            futs = [
                pool.submit(
                    call_sushi_kbench_single,
                    api_base=api_base,
                    served_model=served_model,
                    label="stage5-val_m4_20-k8-xray-repair",
                    item=it,
                    messages=m_rep,
                    sample_idx=s_idx,
                    temperature=0.1,
                    max_tokens=max_tokens,
                    reasoning_budget_tokens=2048,
                )
                for (it, s_idx, m_rep) in jobs
            ]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                if not rec.get("generation_infra_error"):
                    cached[(rec["task_id"], int(rec["sample_idx"]))] = rec

    out_p.write_text("".join(json.dumps(cached[k], sort_keys=True) + "\n" for k in sorted(cached)), encoding="utf-8")
    return rv2_xray_p, out_p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--eval-out-dir", type=Path, required=True)
    ap.add_argument("--stage-next-lora", type=Path, required=True)
    ap.add_argument("--stage-next-pack", type=Path, required=True)
    ap.add_argument("--mistral5-base-pack", type=Path, default=Path("~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi"))
    ap.add_argument("--mistral5-cache-dir", type=Path, default=Path("~/experiments/nemochonk-xray-eval/caches"))
    ap.add_argument("--steps", type=int, default=0, help="0 = auto-scale (~1.67 epochs in [48, 72])")
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--wiseft-alpha", type=float, default=0.70)
    ap.add_argument("--m5-host", default="")
    ap.add_argument("--mini-host", default="")
    ap.add_argument("--ane-host", default="")
    ap.add_argument("--ane-python", default="python3")
    ap.add_argument("--m1-host", default="")
    ap.add_argument("--port", type=int, default=18422)
    ap.add_argument("--run-onpolicy-ane-nax-harvest", action="store_true", help="Run k=8+1T multi-Mac ANE+NAX trace harvest before Stage-5 training")
    ap.add_argument("--init-from-clean-stock", action="store_true", help="Harvest & train Stage-5 directly from clean Stock Mistral 5 Nano (avoiding Stage-Next fake-NAX LoRA poisoning)")
    ap.add_argument("--harvest-k", type=int, default=8)
    ap.add_argument("--extra-harvest-api-base", action="append", default=None, help="Additional warm local/LAN Sushi /v1 endpoints for parallel harvest")
    ap.add_argument("--replay-stage-next-jsonl", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    api_base = f"http://127.0.0.1:{args.port}/v1"
    assert_local_endpoint_only(api_base)

    comp_dir = args.scratch_dir / "stage_next_prep/comparative_eval_stagenext_vs_stock"
    valm4_p = args.scratch_dir / "stage2_metal/val_m4_20.jsonl"
    val36_kb = args.scratch_dir / "val36_kbench"
    valm4_items = [json.loads(l) for l in valm4_p.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.dry_run:
        donor = resolve_lora_safetensors_file(args.stage_next_lora)
        cache_d = resolve_mistral5_k57_cache_dir(args.mistral5_cache_dir.expanduser())
        v111_chk = resolve_sushi_v111_binary()
        tg_chk1 = estimate_static_tg_bytes("constexpr uint D = 256u;\nthreadgroup float sQ[32][D];\nthreadgroup float sK[32][256];")
        assert tg_chk1 == 65536, f"Expected 65536, got {tg_chk1}"
        tg_chk2 = estimate_static_tg_bytes(
            "constexpr int BM = 64, BN = 64, BK = 16;\nconstexpr short LD = BK + 4;\n"
            "threadgroup bfloat ws[2][BM * LD], xs[2][32 * LD];\nthreadgroup bfloat* ptr = ws[0];"
        )
        assert tg_chk2 == (2 * 64 * 20 + 2 * 32 * 20) * 2, f"Expected 7680, got {tg_chk2}"
        print(json.dumps({
            "dry_run_ok": True,
            "donor_lora": str(donor),
            "resolved_k57_cache": str(cache_d),
            "resolved_sushi_v111": str(v111_chk),
            "train_rows": sum(1 for _ in args.train_jsonl.open()),
            "auto_steps": compute_auto_steps(args.train_jsonl, args.steps),
            "val_rows": sum(1 for _ in args.val_jsonl.open()),
            "val_m4_20_tasks": len(valm4_items),
            "static_tg_estimator_checks": [tg_chk1, tg_chk2],
        }, indent=2))
        return 0

    write_holdout_sentinel(args.eval_out_dir, "mistral5_stage5_nax_ane_comparative")
    need_resume_stock_dev40 = wait_for_stock_valm4_and_pause_comparative_eval(comp_dir)
    prev_sushi_target: Path | None = None

    try:
        prev_sushi_target = activate_sushi2_symlink()

        # Optional Phase 0: On-Policy Multi-Mac `k=8` + `1T` Hardware-Verified ANE & Metal 4.0 NAX Trace Harvest!
        harvest_dir = args.run_dir.parent / "onpolicy_ane_nax_harvest"
        harvest_jsonl = harvest_dir / "onpolicy_ane_nax_verified_traces.jsonl"
        if args.run_onpolicy_ane_nax_harvest and not harvest_jsonl.is_file():
            harv_pack = (
                args.mistral5_base_pack.expanduser().resolve()
                if args.init_from_clean_stock
                else args.stage_next_pack.expanduser().resolve()
            )
            log(f"Booting {'Stock' if args.init_from_clean_stock else 'Stage-Next'} Mistral 5 Nano (`Sushi 2.0.0-preview1`) for k={args.harvest_k} ANE+NAX trace harvest...")
            srv_h, _ = boot_local_sushi_and_wait(
                harv_pack,
                harvest_dir / "sushi_harvest.log",
                port=args.port,
                ctx_size=24576,
                max_concurrent=6,
                timeout_s=240,
            )
            try:
                harv_cmd = [
                    sys.executable,
                    str(REPO_ROOT / "scripts/generate_ane_nax_fleet_traces.py"),
                    "--api-base",
                    api_base,
                    "--out-dir",
                    str(harvest_dir),
                    "--k",
                    str(args.harvest_k),
                    "--ane-host",
                    args.ane_host,
                    "--ane-python",
                    args.ane_python,
                    "--m1-host",
                    args.m1_host,
                    "--m40-metal-host",
                    args.m5_host,
                ]
                for ex_url in (args.extra_harvest_api_base or []):
                    try:
                        assert_local_endpoint_only(ex_url)
                        harv_cmd.extend(["--api-base", ex_url])
                    except Exception:
                        pass
                subprocess.run(harv_cmd, check=True)
            finally:
                srv_h.terminate()
                try:
                    srv_h.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    srv_h.kill()
                    srv_h.wait(timeout=5)
                time.sleep(4.0)

            replay_src = args.replay_stage_next_jsonl or (args.scratch_dir / "stage_next_prep/prepared_datasets/mistral5_stage_next_train.jsonl")
            log("Rebuilding purified 6-suite-decontaminated Stage-5 NAX+ANE dataset with newly harvested on-policy traces...")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/build_mistral5_stage5_nax_ane_pack.py"),
                    "--replay-stage-next-jsonl",
                    str(replay_src),
                    "--historical-holdout-dir",
                    str(args.scratch_dir),
                    "--out-dir",
                    str(args.train_jsonl.parent),
                    "--extra-fresh-jsonl",
                    str(harvest_jsonl),
                ],
                check=True,
            )

        wise_pack = run_stage5_training_and_wiseft(args)

        # 1. Boot Stage-5 folded pack ONCE and generate all held-out evaluation suites (`max_tokens=8192`)!
        s5_arm_dir = args.eval_out_dir / "stage5_nax_ane"
        s5_arm_dir.mkdir(parents=True, exist_ok=True)
        srv, served_id = boot_local_sushi_and_wait(
            wise_pack,
            s5_arm_dir / "sushi_stage5.log",
            port=args.port,
            ctx_size=24576,
            max_concurrent=6,
            timeout_s=240,
        )
        try:
            generate_kbench_suite_with_repair(
                items=valm4_items,
                suite_dir=s5_arm_dir / "val_m4_20",
                suite_name="val_m4_20",
                arm_tag="stage5_nax_ane",
                api_base=api_base,
                served_model=served_id,
                m5_host=args.m5_host,
                metal_std="metal4.0",
                k_max=8,
                max_workers=6,
                max_tokens=8192,
            )
            generate_k8_xray_repaired_extra(
                items=valm4_items,
                suite_dir=s5_arm_dir / "val_m4_20",
                api_base=api_base,
                served_model=served_id,
                m5_host=args.m5_host,
                max_workers=6,
                max_tokens=8192,
            )

            if not (s5_arm_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").is_file():
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir",
                        str(s5_arm_dir / "holdout_ane_hybrid_8"),
                        "--api-base",
                        api_base,
                        "--served-model",
                        served_id,
                        "--model-label",
                        "Mistral 5 Nano (95B-A7B, Stage-5 NAX+ANE WiSE-FT 0.70)",
                        "--k",
                        "4",
                        "--ane-host",
                        args.ane_host,
                        "--ane-python",
                        args.ane_python,
                        "--m31-metal-host",
                        args.m1_host,
                    ],
                    check=True,
                )

            if not (s5_arm_dir / "holdout_anemll_nax_apple7_12/holdout12_summary.json").is_file():
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_holdout_anemll_nax_apple7_12.py"),
                        "--out-dir",
                        str(s5_arm_dir / "holdout_anemll_nax_apple7_12"),
                        "--api-base",
                        api_base,
                        "--model",
                        served_id,
                        "--k",
                        "4",
                        "--max-tokens",
                        "8192",
                        *(["--score-host", args.mini_host] if args.mini_host else []),
                    ],
                    check=True,
                )

            if not (s5_arm_dir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").is_file():
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                        "--api-base",
                        api_base,
                        "--served-model",
                        served_id,
                        "--model",
                        "Mistral 5 Nano (95B-A7B, Stage-5 NAX+ANE WiSE-FT 0.70)",
                        "--mini-host",
                        args.mini_host,
                        "--k-max",
                        "8",
                        "--max-gen-workers",
                        "6",
                        "--out-dir",
                        str(s5_arm_dir / "cpu_xray_holdout_12"),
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
            time.sleep(4.0)

        # 2. Run `Stock` (and/or `Stage-Next`) baseline on `holdout_ane_hybrid_8` (`k=4`) for direct head-to-head ANE delta!
        snext_ane_dir = args.eval_out_dir / ("stock_ane_baseline/holdout_ane_hybrid_8" if args.init_from_clean_stock else "stage_next_ane_baseline/holdout_ane_hybrid_8")
        base_ane_pack = args.mistral5_base_pack.expanduser().resolve() if args.init_from_clean_stock else args.stage_next_pack.expanduser().resolve()
        base_ane_lbl = "Mistral 5 Nano (95B-A7B, Stock NemoChonk-Nano-95B-A7B-Preview-Sushi)" if args.init_from_clean_stock else "Mistral 5 Nano (95B-A7B, Stage-Next WiSE-FT 0.70)"
        if not (snext_ane_dir / "ane_hybrid_8_summary.json").is_file():
            srv_sn, sid_sn = boot_local_sushi_and_wait(
                base_ane_pack,
                snext_ane_dir.parent / "sushi_baseline_ane.log",
                port=args.port,
                ctx_size=24576,
                max_concurrent=6,
                timeout_s=240,
            )
            try:
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/eval_holdout_ane_hybrid_8.py"),
                        "--out-dir",
                        str(snext_ane_dir),
                        "--api-base",
                        api_base,
                        "--served-model",
                        sid_sn,
                        "--model-label",
                        base_ane_lbl,
                        "--k",
                        "4",
                        "--ane-host",
                        args.ane_host,
                        "--ane-python",
                        args.ane_python,
                        "--m31-metal-host",
                        args.m1_host,
                    ],
                    check=True,
                )
            finally:
                srv_sn.terminate()
                try:
                    srv_sn.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    srv_sn.kill()
                    srv_sn.wait(timeout=5)
                time.sleep(4.0)

        # 3. Score `val_m4_20` on 128 GB Apple M5 Max under `with_gpu_lock.sh`!
        tids_m4 = [str(it["task_id"]) for it in valm4_items]
        stock_valm4_curve = score_val_m4_20_uncontended_on_m5_max(
            comp_dir / "stock_baseline/val_m4_20",
            arm_tag="stock_baseline",
            task_ids=tids_m4,
            m5_host=args.m5_host,
            val36_kbench_local=val36_kb,
            k_max=8,
            margin=1.15,
        )
        s5_strict_curve = score_val_m4_20_uncontended_on_m5_max(
            s5_arm_dir / "val_m4_20",
            arm_tag="stage5_strict",
            task_ids=tids_m4,
            m5_host=args.m5_host,
            val36_kbench_local=val36_kb,
            k_max=8,
            margin=1.15,
        )

        # Score Protocol B using REAL file copies (NEVER symlinks — `rsync -az` sends symlinks verbatim, breaking remote M5 paths!)
        proto_b_dir = s5_arm_dir / "val_m4_20_protocol_b_xray_k8"
        for sub in ("pass1", "repair_v2", "k8_extra"):
            dst_sub = proto_b_dir / sub
            if dst_sub.is_symlink():
                dst_sub.unlink()
            dst_sub.mkdir(parents=True, exist_ok=True)
        shutil.copytree(s5_arm_dir / "val_m4_20/pass1", proto_b_dir / "pass1", symlinks=False, dirs_exist_ok=True)
        rv2_xray_gen = s5_arm_dir / "val_m4_20/repair_v2_xray/generations.jsonl"
        rv2_orig_gen = s5_arm_dir / "val_m4_20/repair_v2/generations.jsonl"
        if rv2_xray_gen.is_file() and rv2_xray_gen.stat().st_size > 0:
            shutil.copy2(rv2_xray_gen, proto_b_dir / "repair_v2/generations.jsonl")
        elif rv2_orig_gen.is_file():
            shutil.copytree(s5_arm_dir / "val_m4_20/repair_v2", proto_b_dir / "repair_v2", symlinks=False, dirs_exist_ok=True)
        rep_gen_src = s5_arm_dir / "val_m4_20/k8_extra_xray_repaired/generations.jsonl"
        rep_gen_dst = proto_b_dir / "k8_extra/generations.jsonl"
        if rep_gen_dst.is_symlink():
            rep_gen_dst.unlink()
        shutil.copy2(rep_gen_src, rep_gen_dst)

        s5_xray_k8_curve = score_val_m4_20_uncontended_on_m5_max(
            proto_b_dir,
            arm_tag="stage5_xray_k8_repair",
            task_ids=tids_m4,
            m5_host=args.m5_host,
            val36_kbench_local=val36_kb,
            k_max=8,
            margin=1.15,
        )

        snext_valm4 = json.loads((comp_dir / "stage_next/val_m4_20/val_m4_20_k1_to_k8_scaling_curve.json").read_text(encoding="utf-8"))
        s5_ane8 = json.loads((s5_arm_dir / "holdout_ane_hybrid_8/ane_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
        sn_ane8 = json.loads((snext_ane_dir / "ane_hybrid_8_summary.json").read_text(encoding="utf-8"))["scaling_curve"]
        s5_cpu12 = json.loads((s5_arm_dir / "cpu_xray_holdout_12/cpu12_k1_to_k8_scaling_curve.json").read_text(encoding="utf-8"))["scaling_curve"]
        h12_sum_p = s5_arm_dir / "holdout_anemll_nax_apple7_12/holdout12_summary.json"
        s5_h12 = json.loads(h12_sum_p.read_text(encoding="utf-8"))["scaling_curve"] if h12_sum_p.is_file() else {}

        final_report = {
            "schema": "xray.mistral5_stage5_nax_ane_report.v1",
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "model_stage5": "Mistral 5 Nano (95B-A7B, Stage-5 NAX+ANE WiSE-FT 0.70)",
            "model_stage_next": "Mistral 5 Nano (95B-A7B, Stage-Next WiSE-FT 0.70)",
            "model_stock": "Mistral 5 Nano (95B-A7B, Stock NemoChonk-Nano-95B-A7B-Preview-Sushi)",
            "val_m4_20_3way": {
                "timing_hardware": "128 GB Apple M5 Max (40-core NAX GPU, Xcode 27.3, locked Palindromic ABBA)",
                "stock_strict": stock_valm4_curve,
                "stage_next_strict": snext_valm4,
                "stage5_protocol_a_strict_apples_to_apples": s5_strict_curve,
                "stage5_protocol_b_xray_k8_compiler_tg_repair": s5_xray_k8_curve,
            },
            "holdout_ane_hybrid_8_2way": {
                "ane_hardware": args.ane_host,
                "metal_hardware": args.m1_host,
                "stage_next": sn_ane8,
                "stage5_nax_ane": s5_ane8,
            },
            "holdout_anemll_nax_apple7_12_stage5": s5_h12,
            "cpu_xray_holdout_12_stage5": s5_cpu12,
        }
        rep_out = args.eval_out_dir / "mistral5_stage5_nax_ane_comparative_report.json"
        rep_out.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
        log(f"COMPLETE! Wrote full 3-way NAX + ANE report -> {rep_out}")
    finally:
        if prev_sushi_target is not None and prev_sushi_target.is_file():
            atomic_set_sushi_symlink(prev_sushi_target)
        if need_resume_stock_dev40:
            v111_bin = resolve_sushi_v111_binary()
            atomic_set_sushi_symlink(v111_bin)
            resume_env = {**os.environ, "LAYERSTREAM_SUSHI_BIN": str(v111_bin)}
            resume_log = args.scratch_dir / "stage_next_prep/resumed_stock_dev40_after_s5.log"
            log(f"Resuming background `stock_baseline/dev40` completion pinned to {v111_bin} -> {resume_log}")
            with resume_log.open("a", encoding="utf-8") as rlf:
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(REPO_ROOT / "scripts/eval_stage_next_vs_baseline.py"),
                        "--stage-next-pack",
                        str(args.stage_next_pack.expanduser().resolve()),
                        "--stock-pack",
                        str(args.mistral5_base_pack.expanduser().resolve()),
                        "--mini-host",
                        args.mini_host,
                        "--m5-host",
                        args.m5_host,
                        "--out-dir",
                        str(comp_dir),
                    ],
                    env=resume_env,
                    stdout=rlf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
