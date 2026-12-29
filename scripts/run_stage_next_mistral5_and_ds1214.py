#!/usr/bin/env python3
"""Guarded Stage-Next Metal 3.1 + Metal 4.0 (MPP) + Metal 4.1 (M5 NAX) + CPU-XRay Training,
Zero-GPU Pure-NumPy F32 SVD WiSE-FT LoRA Interpolation, & Export Driver (`$0.00` Local Only).

Hardened against all 14 adversarial review findings:
  - Resolves `mlx_adapter/adapters.safetensors` inside `exported_adapters/` and hard-asserts donor & output existence.
  - Passes `--freeze-readout-layers 2 --batch-size 1 --grad-accum 4` matching `Mistral 5 Nano Step-210`'s exact
    130-tensor `L57..69` architecture and `~24.4 GiB` peak unified memory profile.
  - Auto-selects the existing `<slug>_K57_fp8_<sha10>` `.lscache` directory inside `caches/` for instant prefix cache hits.
  - Writes sorted `F32` (`float32`) safetensors in `interpolate_lora_safetensors_wiseft` using pure NumPy (`0 B` Metal GPU
    allocation; works in headless tests, CPU pods, and alongside live GPU workloads) and asserts `len(prefixes) > 0`.
  - Calls `fold_lora_into_sushi_pack(base_pack_dir=..., lora_weights=..., out_pack_dir=..., lora_scale=2.0)` with exact signatures.
  - Uses safe `psutil` argv matching (`sushi serve`, `sushi --serve`, `mlx-serve`, `generate_metal4_41_traces.py`),
    excluding `os.getpid()` and ancestor processes, and waits cleanly with `psutil.wait_procs`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_SCRATCH = Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch")
DEFAULT_LIVE_FACTORIES = (
    DEFAULT_SCRATCH / "m2_mistral5_xray_metal4_41_factory",
    DEFAULT_SCRATCH / "m5_local_xray_t1_metal4_41_factory",
)
DEFAULT_HOLDOUTS = (
    DEFAULT_SCRATCH / "runpod_panels/dev40_panel.jsonl",
    DEFAULT_SCRATCH / "stage2_metal/val_m4_20.jsonl",
    DEFAULT_SCRATCH / "stage2_metal/val_m3_36.jsonl",
    DEFAULT_SCRATCH / "stage2_metal/val_holdout_cpu_xray_12.jsonl",
)


def find_local_gpu_generator_processes() -> list[Any]:
    """Return `psutil.Process` handles for active local `sushi`/`mlx-serve` servers or `generate_metal4_41_traces.py`."""
    import psutil

    me = psutil.Process(os.getpid())
    excluded_pids = {me.pid} | {p.pid for p in me.parents()}
    my_uid = os.getuid()
    matched: list[Any] = []

    for proc in psutil.process_iter(["pid", "uids", "cmdline"]):
        try:
            info = proc.info
            if info["pid"] in excluded_pids:
                continue
            uids = info.get("uids")
            if uids is not None and uids.real != my_uid:
                continue
            cmd = info.get("cmdline") or []
            if not cmd:
                continue
            exe_name = Path(cmd[0]).name
            if exe_name in ("sushi", "sushi-d8", "mlx-serve") and any(
                a in ("serve", "--serve", "--model") for a in cmd[1:]
            ):
                matched.append(proc)
            elif any(Path(a).name == "generate_metal4_41_traces.py" for a in cmd[1:]):
                matched.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return matched


def resolve_lora_safetensors_file(path: Path) -> Path:
    """Resolve an exact `.safetensors` LoRA file from a direct path, checkpoint dir, or `exported_adapters/` parent."""
    p = path.expanduser().resolve()
    if p.is_file():
        return p
    for rel in (
        "mlx_adapter/adapters.safetensors",
        "trainable.safetensors",
        "adapters.safetensors",
        "adapter.safetensors",
        "sushi_adapter/adapter.safetensors",
        "core/adapter.safetensors",
    ):
        cand = p / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate LoRA .safetensors inside {p}")


def _read_safetensors_f32_pure_numpy(path: Path) -> dict[str, np.ndarray]:
    """Read `F32` / `BF16` / `F16` 2D safetensors into `float32` NumPy arrays with ZERO Metal GPU allocation."""
    from layerstream.shards import bf16_u16_to_f32, read_safetensors_header

    dtype_map = {
        "F32": np.float32,
        "F16": np.float16,
        "BF16": np.uint16,
        "F64": np.float64,
    }
    hdr, base_off = read_safetensors_header(path)
    raw_bytes = path.read_bytes()
    out: dict[str, np.ndarray] = {}
    for key, meta in hdr.items():
        if key == "__metadata__":
            continue
        dt_str = str(meta["dtype"])
        if dt_str not in dtype_map:
            raise ValueError(f"Unsupported safetensors dtype {dt_str!r} for {key!r} in {path}")
        shape = tuple(int(x) for x in meta["shape"])
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        arr = np.frombuffer(raw_bytes[base_off + off0 : base_off + off1], dtype=dtype_map[dt_str]).reshape(shape)
        out[key] = bf16_u16_to_f32(arr).copy() if dt_str == "BF16" else arr.astype(np.float32, copy=True)
    return out


def _write_safetensors_f32_pure_numpy(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write sorted `F32` (`float32`) safetensors file matching `stqtrain.export_adapter` & `layerstream.verify`."""
    header: dict[str, Any] = {}
    payloads: list[bytes] = []
    offset = 0
    for key in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[key], dtype="<f4")
        raw = arr.tobytes()
        header[key] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payloads.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_suffix(".safetensors.tmp")
    with tmp_p.open("wb") as wf:
        wf.write(struct.pack("<Q", len(hdr_bytes)))
        wf.write(hdr_bytes)
        for chunk in payloads:
            wf.write(chunk)
    tmp_p.replace(path)


def interpolate_lora_safetensors_wiseft(
    *,
    base_ckpt_safetensors: Path,
    new_ckpt_safetensors: Path,
    out_safetensors: Path,
    alpha_new: float = 0.70,
) -> dict[str, Any]:
    """Compute exact SVD rank-`r` WiSE-FT LoRA delta interpolation in `F32` (`0 B` Metal GPU allocation).

    Projects `Delta_mix = alpha_new * (A_new @ B_new) + (1 - alpha_new) * (A_base @ B_base)` back to rank `r`
    in float64 SVD and stores `F32` (`float32`) `.lora_a` `[in, r]` and `.lora_b` `[r, out]`.
    """
    if not (0.0 < alpha_new < 1.0):
        raise ValueError(f"alpha_new must be in (0, 1), got {alpha_new}")

    w_base = _read_safetensors_f32_pure_numpy(base_ckpt_safetensors)
    w_new = _read_safetensors_f32_pure_numpy(new_ckpt_safetensors)
    if set(w_base.keys()) != set(w_new.keys()):
        diff_a = sorted(set(w_base.keys()) - set(w_new.keys()))[:5]
        diff_b = sorted(set(w_new.keys()) - set(w_base.keys()))[:5]
        raise ValueError(f"WiSE-FT LoRA key mismatch! base_only={diff_a}, new_only={diff_b}")

    prefixes = sorted({k[: -len(".lora_a")] for k in w_new if k.endswith(".lora_a")})
    if not prefixes:
        raise ValueError(
            f"No `.lora_a` / `.lora_b` pairs found in {new_ckpt_safetensors}; refusing unsafe linear factor average!"
        )

    merged_f32: dict[str, np.ndarray] = {}
    rel_errors: list[float] = []

    for pfx in prefixes:
        ka, kb = f"{pfx}.lora_a", f"{pfx}.lora_b"
        a0, b0 = w_base[ka], w_base[kb]  # [in, r], [r, out]
        a1, b1 = w_new[ka], w_new[kb]
        rank = int(a1.shape[1])
        delta_in_out = float(alpha_new) * (a1.astype(np.float64) @ b1.astype(np.float64)) + float(1.0 - alpha_new) * (
            a0.astype(np.float64) @ b0.astype(np.float64)
        )
        u, s, vt = np.linalg.svd(delta_in_out, full_matrices=False)
        u_r = u[:, :rank]
        s_r = np.sqrt(np.maximum(s[:rank], 0.0))
        vt_r = vt[:rank, :]
        a_wise = np.ascontiguousarray(u_r * s_r[None, :], dtype=np.float32)
        b_wise = np.ascontiguousarray(s_r[:, None] * vt_r, dtype=np.float32)

        approx = a_wise.astype(np.float64) @ b_wise.astype(np.float64)
        denom = max(float(np.linalg.norm(delta_in_out)), 1e-12)
        rel_errors.append(float(np.linalg.norm(delta_in_out - approx)) / denom)

        merged_f32[ka] = a_wise
        merged_f32[kb] = b_wise

    handled = {f"{p}.lora_a" for p in prefixes} | {f"{p}.lora_b" for p in prefixes}
    for k in sorted(set(w_new.keys()) - handled):
        merged_f32[k] = np.ascontiguousarray(
            float(alpha_new) * w_new[k] + float(1.0 - alpha_new) * w_base[k],
            dtype=np.float32,
        )

    _write_safetensors_f32_pure_numpy(out_safetensors, merged_f32)
    return {
        "alpha_new": alpha_new,
        "dtype": "F32",
        "lora_pairs_projected": len(prefixes),
        "max_svd_rel_truncation_err": round(max(rel_errors, default=0.0), 6),
        "median_svd_rel_truncation_err": round(sorted(rel_errors)[len(rel_errors) // 2], 6) if rel_errors else 0.0,
        "out_safetensors": str(out_safetensors),
    }


def resolve_mistral5_k57_cache_dir(cache_root_or_dir: Path) -> Path:
    """Resolve existing `<slug>_K57_fp8_<sha10>` `.lscache` subfolder across `nemochonk-xray-eval` roots."""
    p = cache_root_or_dir.expanduser().resolve()
    if (p / "index.json").is_file() or (p / "binding.json").is_file():
        return p
    search_roots = [
        p,
        Path("/Users/jasontitus/experiments/nemochonk-xray-eval/runs/mistral5_nano_xray_m2max_v1/caches"),
        Path("/Users/jasontitus/experiments/nemochonk-xray-eval/runs/mistral5_nano_xray_m2max_v1"),
        Path("/Users/jasontitus/experiments/nemochonk-xray-eval"),
    ]
    for sr in search_roots:
        if sr.is_dir():
            matches = [
                d
                for d in sorted(sr.rglob("*K57*fp8*"))
                if d.is_dir() and ((d / "index.json").is_file() or (d / "binding.json").is_file())
            ]
            if matches:
                return matches[-1]
    return p / "NemoChonk-Nano-95B-A7B-Preview-Sushi_K57_fp8_stagenext"


def resolve_local_sushi_binary(*, share_root_override: Path | None = None) -> Path:
    import re as _re

    env_bin = Path(os.environ["LAYERSTREAM_SUSHI_BIN"]).expanduser() if os.environ.get("LAYERSTREAM_SUSHI_BIN") else None
    if env_bin is not None and env_bin.is_file():
        return env_bin.resolve()
    if share_root_override is None:
        bin_link = Path("~/.local/bin/sushi").expanduser()
        if bin_link.is_file():
            return bin_link.resolve()
    share_root = share_root_override if share_root_override is not None else Path("~/.local/share/sushi").expanduser()
    if share_root.is_dir():
        version_cands: list[tuple[tuple[int, ...], int, int, Path]] = []
        for d in share_root.glob("v*"):
            if not d.is_dir() or d.name.endswith(".previous"):
                continue
            m = _re.match(r"^v(\d+(?:\.\d+)*)(?:-(.+))?$", d.name)
            if not m:
                continue
            sb = (d / "bin/sushi") if (d / "bin/sushi").is_file() else (d / "sushi")
            if not sb.is_file():
                continue
            ver_tuple = tuple(int(x) for x in m.group(1).split("."))
            has_suffix = 1 if m.group(2) else 0
            version_cands.append((ver_tuple, has_suffix, d.stat().st_mtime_ns, sb))
        if version_cands:
            version_cands.sort(key=lambda it: (it[0], it[1], it[2]), reverse=True)
            return version_cands[0][3].resolve()
    from layerstream import deployment

    exe = deployment.executable("sushi")
    if exe:
        return Path(exe)
    raise FileNotFoundError("Could not locate local `sushi` binary")


def probe_sushi_served_models(api_base: str, timeout_s: float = 3.0) -> list[str]:
    import urllib.request

    url = api_base.rstrip("/") + "/models"
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        if resp.status != 200:
            return []
        payload = json.loads(resp.read().decode("utf-8"))
    return [str(m.get("id")) for m in (payload.get("data") or []) if m.get("id")]


def build_isolated_sushi_serve_argv(
    sushi_bin: Path,
    pack_dir: Path,
    *,
    port: int = 18422,
    ctx_size: int = 16384,
    max_concurrent: int = 6,
) -> list[str]:
    """Build verified `Sushi 1.11.x` isolated text-only serve command (`--serve`, `--no-vision`, `--prefix-cache-disk off`)."""
    from layerstream import deployment

    avail = deployment.flags(str(sushi_bin))
    if "--serve" not in avail:
        raise RuntimeError(f"Sushi binary `{sushi_bin}` is missing required `--serve` flag (avail={sorted(avail)[:10]})")
    argv = [str(sushi_bin), "--serve"]
    if "--no-vision" in avail:
        argv.append("--no-vision")
    if "--prefix-cache-disk" in avail:
        argv += ["--prefix-cache-disk", "off"]
    if "--no-update-check" in avail:
        argv.append("--no-update-check")
    if "--mcp-port" in avail:
        argv += ["--mcp-port", "0"]
    if "--log-file" in avail:
        argv += ["--log-file", "off"]
    argv += ["--model", str(pack_dir), "--host", "127.0.0.1", "--port", str(port), "--ctx-size", str(ctx_size)]
    if "--max-concurrent" in avail:
        argv += ["--max-concurrent", str(max_concurrent)]
    if "--no-mtp" in avail:
        argv.append("--no-mtp")
    return argv


def boot_local_sushi_and_wait(
    pack_dir: Path,
    log_path: Path,
    *,
    port: int = 18422,
    ctx_size: int = 24576,
    max_concurrent: int = 6,
    timeout_s: int = 240,
) -> tuple[subprocess.Popen[Any], str]:
    existing_gpu = find_local_gpu_generator_processes()
    if existing_gpu:
        raise RuntimeError(
            f"Refusing to boot Sushi while local GPU server/harvester PIDs are active: {[p.pid for p in existing_gpu]}"
        )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port 127.0.0.1:{port} is already bound before booting Sushi on {pack_dir}!")

    sushi_bin = resolve_local_sushi_binary()
    argv = build_isolated_sushi_serve_argv(
        sushi_bin,
        pack_dir,
        port=port,
        ctx_size=ctx_size,
        max_concurrent=max_concurrent,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        srv = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT)

    api_base = f"http://127.0.0.1:{port}/v1"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if srv.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"Sushi server exited early (code={srv.returncode}):\n{tail}")
        try:
            models = probe_sushi_served_models(api_base, timeout_s=3.0)
            if models:
                time.sleep(0.5)
                if srv.poll() is None:
                    return srv, models[0]
        except Exception:
            pass
        time.sleep(2.0)

    srv.terminate()
    try:
        srv.wait(timeout=15)
    except subprocess.TimeoutExpired:
        srv.kill()
        srv.wait(timeout=5)
    raise RuntimeError(f"Sushi server on {pack_dir} failed to become ready on `/v1/models` within {timeout_s}s")


def wait_for_overnight_metal_harvest() -> None:
    """Wait passively (0 GPU, 0 tokens, 60s poll) until local `generate_metal4_41_traces.py` workers finish."""
    import psutil

    while True:
        active_harvesters = [
            p
            for p in find_local_gpu_generator_processes()
            if any(Path(a).name == "generate_metal4_41_traces.py" for a in (p.info.get("cmdline") or [])[1:])
        ]
        if not active_harvesters:
            print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] All overnight Metal 4.0/4.1 k=12 harvest workers completed!", flush=True)
            return
        pids = [p.pid for p in active_harvesters]
        print(
            f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] Waiting for overnight Metal 4.0/4.1 k=12 harvest PIDs {pids} to finish...",
            flush=True,
        )
        time.sleep(60.0)


def run_cpp20_rust_k8_microharvest(args: argparse.Namespace, holdouts: list[Path]) -> Path:
    """Run the ~25-min 16-task (`10 C++20` + `6 Safe Rust`) `k=8` micro-harvest on warm local Sushi scored on M4 Pro Mini."""
    cpu_out = args.work_dir / "cpp20_rust_k8_microharvest"
    temp_srv: subprocess.Popen[Any] | None = None
    served_id = args.local_sushi_model_id

    if not args.dry_run:
        try:
            live_models = probe_sushi_served_models(args.local_sushi_api_base, timeout_s=5.0)
        except Exception:
            live_models = []
        if live_models:
            served_id = live_models[0]
        else:
            step210_folded = Path(
                "/Users/jasontitus/experiments/nemochonk-xray-eval/runs/mistral5_nano_xray_m2max_v1/exported_adapters/sushi_folded_pack"
            )
            boot_pack = step210_folded if step210_folded.is_dir() else Path(args.mistral5_base_pack).expanduser().resolve()
            print(f"[INFO] Local Sushi was offline after overnight harvest; booting `{boot_pack}` for C++20/Rust micro-harvest...", flush=True)
            temp_srv, served_id = boot_local_sushi_and_wait(
                boot_pack,
                cpu_out / "microharvest_sushi_recovery.log",
                port=18422,
            )

    try:
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts/generate_cpp20_rust_cpu_traces.py"),
            "--api-base",
            args.local_sushi_api_base,
            "--model",
            served_id,
            "--mini-host",
            args.mini_host,
            "--out-dir",
            str(cpu_out),
        ]
        for ho in holdouts:
            if ho.is_file() and ho.suffix == ".jsonl":
                cmd.extend(["--holdout-jsonl", str(ho)])
        if args.dry_run:
            cmd.append("--dry-run")
        subprocess.run(cmd, check=True)
    finally:
        if temp_srv is not None:
            temp_srv.terminate()
            try:
                temp_srv.wait(timeout=20)
            except subprocess.TimeoutExpired:
                temp_srv.kill()
                temp_srv.wait(timeout=5)
    return cpu_out / "cpu_cpp20_rust_verified_sft.jsonl"


def run_dataset_prep(
    args: argparse.Namespace,
    live_dirs: list[Path],
    holdouts: list[Path],
    extra_cpu_files: list[Path],
) -> Path:
    prep_out = args.work_dir / "prepared_datasets"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/prepare_stage_next_metal_training.py"),
        "--hf-stage-dir",
        str(args.hf_stage_dir),
        "--out-dir",
        str(prep_out),
        "--tekken-path",
        str(args.tekken_path),
        "--repair-hf-stage-dir",
        "--verify-xcrun-compile",
    ]
    if args.m5_compile_gate_host.strip():
        cmd.extend(["--m5-compile-gate-host", args.m5_compile_gate_host.strip()])
    for lf in live_dirs:
        cmd.extend(["--live-factory-dir", str(lf)])
    for ec in extra_cpu_files:
        if ec.is_file():
            cmd.extend(["--extra-cpu-sft-jsonl", str(ec)])
    for ho in holdouts:
        if ho.is_file() and ho.suffix == ".jsonl":
            cmd.extend(["--holdout-jsonl", str(ho)])
    subprocess.run(cmd, check=True)
    return prep_out


def launch_mistral5_stage_next(args: argparse.Namespace, prep_out: Path) -> int:
    model_pack = Path(args.mistral5_base_pack).expanduser().resolve()
    base_lora_st = resolve_lora_safetensors_file(Path(args.mistral5_warmstart))
    run_out = (args.work_dir / "mistral5_stage_next_run").resolve()
    cache_dir = resolve_mistral5_k57_cache_dir(Path(args.mistral5_cache_dir))

    if not model_pack.is_dir():
        raise FileNotFoundError(f"Mistral 5 base Sushi pack not found: {model_pack}")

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

    # Exact parity with Step-210 architecture: `--boundary-layer 57 --freeze-readout-layers 2` (130 LoRA tensors on L57..69)
    # and `--batch-size 1 --grad-accum 4` (4 microbatches/step, ~24.4 GiB peak RAM, 0.0 GiB swap on 64 GB M2 Max)!
    train_cmd = [
        sys.executable,
        "-m",
        "layerstream.cli",
        "train",
        "--model",
        str(model_pack),
        "--data",
        str(prep_out / "mistral5_stage_next_train.jsonl"),
        "--val-data",
        str(prep_out / "mistral5_stage_next_val.jsonl"),
        "--output",
        str(run_out),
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
        "--warmstart-from",
        str(base_lora_st),
        "--steps",
        str(args.mistral5_steps),
        "--batch-size",
        "1",
        "--grad-accum",
        "4",
        "--lr",
        str(args.mistral5_lr),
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

    if args.dry_run:
        print("[DRY-RUN] Verified Mistral 5 Stage-Next command, resolved Step-210 LoRA file & K57 .lscache:")
        print(f"  warmstart_lora: {base_lora_st}")
        print(f"  resolved_cache: {cache_dir} (exists={cache_dir.exists()})")
        print("  cmd: " + " ".join(train_cmd))
        return 0

    t0 = time.time()
    import psutil

    rem_gpu = find_local_gpu_generator_processes()
    if rem_gpu:
        raise RuntimeError(
            f"Refusing to launch Mistral 5 MLX training while local GPU server(s) remain active: {[p.pid for p in rem_gpu]}"
        )
    for _ in range(10):
        if psutil.virtual_memory().available >= 28 * (1024 ** 3):
            break
        time.sleep(2.0)
    print(
        f"[PRE-TRAIN MEMORY] Available unified RAM: {psutil.virtual_memory().available / (1024 ** 3):.2f} GiB",
        flush=True,
    )
    subprocess.run(train_cmd, env=env, cwd=str(REPO_ROOT), check=True)

    new_lora_st = resolve_lora_safetensors_file(run_out / "exported_adapters")
    from layerstream.mistral5_fold import fold_lora_into_sushi_pack

    wise_st = run_out / "wiseft_070" / "adapters.safetensors"
    wise_report = interpolate_lora_safetensors_wiseft(
        base_ckpt_safetensors=base_lora_st,
        new_ckpt_safetensors=new_lora_st,
        out_safetensors=wise_st,
        alpha_new=0.70,
    )
    wise_pack = run_out / "wiseft_070" / "mistral5_nano_95b_a7b_xray_stagenext_wiseft070"
    fold_lora_into_sushi_pack(
        base_pack_dir=model_pack,
        lora_weights=wise_st,
        out_pack_dir=wise_pack,
        lora_scale=2.0,
    )
    legacy_alias = run_out / "wiseft_070" / "sushi_folded_pack"
    if not legacy_alias.exists():
        legacy_alias.symlink_to(wise_pack.name)
    (run_out / "wiseft_070" / "wiseft_receipt.json").write_text(
        json.dumps({**wise_report, "folded_pack": str(wise_pack), "wall_s": round(time.time() - t0, 2)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(wise_report, indent=2))
    return 0


def main() -> int:
    venv_py = REPO_ROOT / ".venv/bin/python"
    if venv_py.is_file() and (
        sys.version_info < (3, 11) or Path(sys.executable).resolve() != venv_py.resolve()
    ):
        os.execv(str(venv_py), [str(venv_py), *sys.argv])

    # Preflight core LayerStream imports upfront so an overnight wait never fails 8 hours later on a Python env mismatch
    import layerstream.deployment  # noqa: F401
    import layerstream.mistral5_fold  # noqa: F401
    import layerstream.mistral5_tekken  # noqa: F401

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", choices=("prep-only", "mistral5", "ds1214", "all"), default="prep-only")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_SCRATCH / "stage_next_prep")
    ap.add_argument("--hf-stage-dir", type=Path, default=DEFAULT_SCRATCH / "hf_xray_traces_dataset")
    ap.add_argument("--live-factory-dir", type=Path, action="append", default=None)
    ap.add_argument("--holdout-jsonl", type=Path, action="append", default=None)
    ap.add_argument(
        "--tekken-path",
        type=Path,
        default=Path("~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi/tekken.json"),
    )
    ap.add_argument(
        "--mistral5-base-pack",
        type=Path,
        default=Path("~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi"),
    )
    ap.add_argument(
        "--mistral5-warmstart",
        type=Path,
        default=Path("/Users/jasontitus/experiments/nemochonk-xray-eval/runs/mistral5_nano_xray_m2max_v1/exported_adapters/mlx_adapter/adapters.safetensors"),
    )
    ap.add_argument(
        "--mistral5-cache-dir",
        type=Path,
        default=Path("/Users/jasontitus/experiments/nemochonk-xray-eval/caches"),
    )
    ap.add_argument("--mistral5-steps", type=int, default=64)
    ap.add_argument("--mistral5-lr", type=float, default=4.5e-5)
    ap.add_argument("--ds1214-root", type=Path, default=Path("/Users/jasontitus/xray-1214-t1"))
    ap.add_argument("--ds1214-steps", type=int, default=64)
    ap.add_argument("--ds1214-lr", type=float, default=1.5e-5)
    ap.add_argument("--m5-compile-gate-host", default="192.168.71.52", help="M5 Max Xcode 27.3 host for 100% CPU Metal compile gate")
    ap.add_argument("--mini-host", default="192.168.70.210", help="Idle Apple M4 Pro Mini host for locked CPU canary + ABBA scoring")
    ap.add_argument("--local-sushi-api-base", default="http://127.0.0.1:18422/v1")
    ap.add_argument("--local-sushi-model-id", default="sushi_folded_pack")
    ap.add_argument("--wait-for-metal-harvest", action="store_true", help="Wait for active generate_metal4_41_traces.py PIDs to finish first")
    ap.add_argument("--run-cpp-rust-microharvest", action="store_true", help="Run 16-task C++20 + Safe Rust k=8 burst on warm Sushi before training")
    ap.add_argument("--eval-cpu12-k8-after-train", action="store_true", help="Boot Stage-Next folded pack and run k=1..8 cpu_xray_holdout_12 eval")
    ap.add_argument(
        "--eval-baseline-and-stagenext",
        action="store_true",
        help="Run matched Stock Baseline vs. Stage-Next Adapter across ALL 3 held-out suites (cpu_xray_holdout_12, val_m4_20, kbench dev40)",
    )
    ap.add_argument("--stop-local-sushi", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    live_dirs = [Path(p) for p in (args.live_factory_dir if args.live_factory_dir is not None else DEFAULT_LIVE_FACTORIES)]
    holdouts = [Path(p) for p in (args.holdout_jsonl if args.holdout_jsonl is not None else DEFAULT_HOLDOUTS)]

    args.work_dir = args.work_dir.expanduser().resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    if args.wait_for_metal_harvest and not args.dry_run:
        wait_for_overnight_metal_harvest()

    extra_cpu_files: list[Path] = []
    existing_micro = args.work_dir / "cpp20_rust_k8_microharvest/cpu_cpp20_rust_verified_sft.jsonl"
    if args.run_cpp_rust_microharvest:
        extra_cpu_files.append(run_cpp20_rust_k8_microharvest(args, holdouts))
    elif existing_micro.is_file():
        extra_cpu_files.append(existing_micro)

    if args.target != "prep-only" and not args.dry_run:
        import psutil

        active_procs = find_local_gpu_generator_processes()
        if active_procs and not args.stop_local_sushi:
            desc = [f"PID {p.pid}: {' '.join((p.info.get('cmdline') or [])[:4])}" for p in active_procs]
            raise SystemExit(
                "BLOCKED TO PREVENT UNIFIED-MEMORY OOM: Active local `sushi` / `mlx-serve` / `generate_metal4_41_traces.py` "
                "processes are still running:\n  " + "\n  ".join(desc) + "\n"
                "Wait for the overnight k=12 harvest to complete or pass `--stop-local-sushi` when ready to train."
            )
        if active_procs and args.stop_local_sushi:
            for p in active_procs:
                try:
                    p.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(active_procs, timeout=20.0)
            for p in alive:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(alive, timeout=5.0)

    prep_out = run_dataset_prep(args, live_dirs, holdouts, extra_cpu_files)
    if args.target in ("mistral5", "all"):
        rc = launch_mistral5_stage_next(args, prep_out)
        if rc != 0:
            return rc
        if args.eval_baseline_and_stagenext:
            comp_out = args.work_dir / "comparative_eval_stagenext_vs_stock"
            wise_pack = args.work_dir / "mistral5_stage_next_run/wiseft_070/mistral5_nano_95b_a7b_xray_stagenext_wiseft070"
            comp_cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts/eval_stage_next_vs_baseline.py"),
                "--stage-next-pack",
                str(wise_pack),
                "--stock-pack",
                str(Path(args.mistral5_base_pack).expanduser().resolve()),
                "--mini-host",
                args.mini_host,
                "--m5-host",
                args.m5_compile_gate_host.strip() or "192.168.71.52",
                "--out-dir",
                str(comp_out),
            ]
            if args.dry_run:
                comp_cmd.append("--dry-run")
            subprocess.run(comp_cmd, check=True)
        elif args.eval_cpu12_k8_after_train:
            eval_out = args.work_dir / "eval_cpu12_k8_mistral5_stagenext"
            eval_cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts/eval_cpu_xray_holdout12_k8.py"),
                "--model",
                "Mistral 5 Nano (95B-A7B, Stage-Next WiSE-FT 0.70)",
                "--mini-host",
                args.mini_host,
                "--out-dir",
                str(eval_out),
            ]
            if args.dry_run:
                eval_cmd.append("--dry-run")
                subprocess.run(eval_cmd, check=True)
            else:
                wise_pack = args.work_dir / "mistral5_stage_next_run/wiseft_070/mistral5_nano_95b_a7b_xray_stagenext_wiseft070"
                srv, served_id = boot_local_sushi_and_wait(
                    wise_pack,
                    eval_out / "sushi_eval.log",
                    port=18422,
                    ctx_size=16384,
                    max_concurrent=6,
                    timeout_s=240,
                )
                try:
                    subprocess.run(
                        [*eval_cmd, "--api-base", "http://127.0.0.1:18422/v1", "--served-model", served_id],
                        check=True,
                    )
                finally:
                    srv.terminate()
                    try:
                        srv.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        srv.kill()
                        srv.wait(timeout=5)
    if args.target in ("ds1214", "all"):
        ds_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts/run_stage_next_ds1214_b20.py"),
            "--clean-train-jsonl",
            str(prep_out / "ds1214_stage_next_train.jsonl"),
            "--root",
            str(args.ds1214_root),
            "--steps",
            str(args.ds1214_steps),
            "--lora-lr",
            str(args.ds1214_lr),
        ]
        for ho in holdouts:
            if ho.is_file() and ho.suffix == ".jsonl":
                ds_cmd.extend(["--holdout-jsonl", str(ho)])
        if args.dry_run:
            ds_cmd.append("--encode-only")
            print("[DRY-RUN] Verified DeepSeek-V4.1-Flash-1214 Stage-4 command:")
            print("  " + " ".join(ds_cmd))
        else:
            subprocess.run(ds_cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
