"""Hardware detection (Apple UMA, Linux CUDA, Docker cgroups) & Auto-Boundary Memory Planner."""

from __future__ import annotations

import math
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import psutil

from .config import CACHE_BYTES_PER_ELEM, QUANT_EFFECTIVE_BPW, ModelSpec, resolve_model_spec


@dataclass
class HardwareProfile:
    """Detected host, accelerator, container cgroup, and storage capabilities."""

    os_name: str
    arch: str
    accelerator: str            # 'metal' | 'cuda' | 'mps' | 'cpu'
    device_name: str
    unified_memory: bool
    accelerator_total_gb: float
    accelerator_free_gb: float
    host_ram_total_gb: float
    host_ram_usable_gb: float   # Respects Linux /sys/fs/cgroup/memory.max!
    cgroup_limit_gb: float | None
    disk_free_gb: float
    gpu_count: int = 1
    gpu_util_pct: float | None = None
    gpu_power_watts: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_cgroup_memory_limit_bytes() -> int | None:
    """Detect Docker/RunPod/Kubernetes container RAM caps ignored by `free -g`."""
    candidates = (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    )
    for c in candidates:
        p = Path(c)
        if not p.is_file():
            continue
        try:
            raw = p.read_text().strip()
            if not raw or raw == "max":
                continue
            val = int(raw)
            # Ignore unconstrained 64-bit sentinel limits (> 64 TiB)
            if 0 < val < (1 << 46):
                return val
        except (OSError, ValueError):
            continue
    return None


def read_cgroup_memory_used_bytes() -> int | None:
    """Read container-local memory usage (excluding reclaimable `inactive_file` page cache when reported)."""
    pairs = (
        ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat"),
        ("/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.stat"),
    )
    for cur_path, stat_path in pairs:
        cp = Path(cur_path)
        if not cp.is_file():
            continue
        try:
            cur_val = int(cp.read_text().strip())
        except (OSError, ValueError):
            continue
        if cur_val < 0:
            continue
        reclaimable = 0
        sp = Path(stat_path)
        if sp.is_file():
            try:
                kv: dict[str, int] = {}
                for line in sp.read_text().splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[1].isdigit():
                        kv[parts[0]] = int(parts[1])
                reclaimable = kv.get("total_inactive_file", kv.get("inactive_file", 0))
            except OSError:
                reclaimable = 0
        return max(0, cur_val - reclaimable)
    return None


@lru_cache(maxsize=1)
def _apple_chip_name() -> str:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.5,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return "Apple Silicon"


def _cuda_runtime_usable() -> bool:
    """Verify an actual Python GPU runtime (`torch.cuda` or `mlx.core.cuda`) can use the NVIDIA device."""
    import os as _os

    vis = _os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis.strip() in ("", "-1", "none", "NoDevFiles"):
        return False
    checked_any = False
    try:
        import torch

        checked_any = True
        if torch.cuda.is_available():
            return True
    except Exception:
        pass
    try:
        import mlx.core as mx

        checked_any = True
        cuda_mod = getattr(mx, "cuda", None)
        if cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)) and cuda_mod.is_available():
            return True
    except Exception:
        pass
    # If neither torch nor mlx is installed in a minimal planner environment, fall back to nvidia-smi visibility.
    return not checked_any


def _probe_nvidia_smi() -> dict[str, Any] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return None
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        parts = [p.strip() for p in lines[0].split(",")]
        name = parts[0]
        total_mb = float(parts[1])
        free_mb = float(parts[2])
        util = float(parts[3]) if len(parts) > 3 and parts[3] not in ("N/A", "[N/A]") else None
        watts = float(parts[4]) if len(parts) > 4 and parts[4] not in ("N/A", "[N/A]") else None
        return {
            "name": name,
            "count": len(lines),
            "total_gb": round(total_mb / 1024.0, 2),
            "free_gb": round(free_mb / 1024.0, 2),
            "util": util,
            "watts": watts,
        }
    except Exception:
        return None


def detect_hardware(target_path: str | Path = ".") -> HardwareProfile:
    """Detect physical or containerized compute, memory, and disk limits."""
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    vm = psutil.virtual_memory()
    host_total_gb = vm.total / (1024**3)
    host_avail_gb = vm.available / (1024**3)

    cgroup_bytes = read_cgroup_memory_limit_bytes()
    cgroup_gb = (cgroup_bytes / (1024**3)) if cgroup_bytes is not None else None
    if cgroup_gb is not None and cgroup_gb < host_total_gb:
        cg_used_b = read_cgroup_memory_used_bytes()
        if cg_used_b is not None:
            used_est_gb = max(0.0, cg_used_b / (1024**3))
            usable_ram_gb = max(1.0, min(host_avail_gb, cgroup_gb - used_est_gb))
        else:
            used_est_gb = max(0.0, (vm.total - vm.available) / (1024**3))
            usable_ram_gb = max(1.0, min(host_avail_gb, cgroup_gb - min(used_est_gb, cgroup_gb * 0.5)))
        effective_host_total = cgroup_gb
    else:
        usable_ram_gb = host_avail_gb
        effective_host_total = host_total_gb

    check_dir = Path(target_path).expanduser()
    while not check_dir.exists() and check_dir.parent != check_dir:
        check_dir = check_dir.parent
    disk_free_gb = shutil.disk_usage(check_dir).free / (1024**3)

    # 1. Check NVIDIA CUDA (requires usable torch.cuda or mlx.cuda runtime when installed)
    if _cuda_runtime_usable():
        smi = _probe_nvidia_smi()
        if smi is not None:
            return HardwareProfile(
                os_name=sys_name,
                arch=arch,
                accelerator="cuda",
                device_name=smi["name"],
                unified_memory=False,
                accelerator_total_gb=smi["total_gb"],
                accelerator_free_gb=smi["free_gb"],
                host_ram_total_gb=round(effective_host_total, 2),
                host_ram_usable_gb=round(usable_ram_gb, 2),
                cgroup_limit_gb=round(cgroup_gb, 2) if cgroup_gb else None,
                disk_free_gb=round(disk_free_gb, 2),
                gpu_count=smi["count"],
                gpu_util_pct=smi["util"],
                gpu_power_watts=smi["watts"],
            )

        try:
            import torch

            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info(0)
                return HardwareProfile(
                    os_name=sys_name,
                    arch=arch,
                    accelerator="cuda",
                    device_name=torch.cuda.get_device_name(0),
                    unified_memory=False,
                    accelerator_total_gb=round(total_b / (1024**3), 2),
                    accelerator_free_gb=round(free_b / (1024**3), 2),
                    host_ram_total_gb=round(effective_host_total, 2),
                    host_ram_usable_gb=round(usable_ram_gb, 2),
                    cgroup_limit_gb=round(cgroup_gb, 2) if cgroup_gb else None,
                    disk_free_gb=round(disk_free_gb, 2),
                    gpu_count=torch.cuda.device_count(),
                )
        except Exception:
            pass

    # 2. Apple Silicon Unified Memory (MLX Metal / PyTorch MPS)
    if sys_name == "darwin" and arch in ("arm64", "aarch64"):
        chip = _apple_chip_name()
        return HardwareProfile(
            os_name=sys_name,
            arch=arch,
            accelerator="metal",
            device_name=chip,
            unified_memory=True,
            accelerator_total_gb=round(effective_host_total, 2),
            accelerator_free_gb=round(usable_ram_gb, 2),
            host_ram_total_gb=round(effective_host_total, 2),
            host_ram_usable_gb=round(usable_ram_gb, 2),
            cgroup_limit_gb=None,
            disk_free_gb=round(disk_free_gb, 2),
            gpu_count=1,
        )

    # 3. CPU fallback
    return HardwareProfile(
        os_name=sys_name,
        arch=arch,
        accelerator="cpu",
        device_name=platform.processor() or "CPU",
        unified_memory=True,
        accelerator_total_gb=round(effective_host_total, 2),
        accelerator_free_gb=round(usable_ram_gb, 2),
        host_ram_total_gb=round(effective_host_total, 2),
        host_ram_usable_gb=round(usable_ram_gb, 2),
        cgroup_limit_gb=round(cgroup_gb, 2) if cgroup_gb else None,
        disk_free_gb=round(disk_free_gb, 2),
        gpu_count=1,
    )


@dataclass
class FitPlan:
    """Computed memory, boundary-layer, quantization, and disk-cache plan."""

    model_id: str
    model_type: str
    total_params_b: float
    num_layers: int
    recommended_backend: str
    quant_mode: str
    effective_bpw: float

    # Layer partition
    boundary_layer: int          # Layers 0 .. boundary_layer-1 are frozen & pre-cached
    trainable_layers: int        # Layers boundary_layer .. num_layers-1
    pinned_suffix_layers: int    # Resident in VRAM/UMA simultaneously
    streamed_suffix_layers: int  # Streamed per step from L2 host/NVMe when suffix > budget
    freeze_readout_layers: int

    # Memory projections (GiB)
    machine_budget_gb: float
    system_reserve_gb: float
    usable_compute_gb: float
    full_model_bf16_gb: float
    full_model_quant_gb: float
    precache_peak_gb: float      # Phase 1 peak (1 layer at a time!)
    suffix_weights_gb: float
    head_and_lora_gb: float
    activation_workspace_gb: float
    stem_ram_cache_gb: float
    training_peak_gb: float      # Phase 2 total peak
    fits_in_memory: bool
    two_tier_streaming: bool

    # Space-efficiency projections (GiB)
    cache_dtype: str
    est_dataset_tokens: int
    cache_disk_gb: float
    bf16_uncompressed_cache_gb: float
    cache_compression_ratio: float
    purged_prefix_shards_gb: float

    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_training_fit(
    model: str | ModelSpec,
    *,
    hardware: HardwareProfile | None = None,
    backend: str = "auto",
    target_memory_gb: float | None = None,
    reserve_memory_gb: float | None = None,
    boundary_layer: int | None = None,
    quant_mode: str = "auto",
    rco_target_bpw: float = 2.25,
    cache_dtype: str = "fp8",
    objective: str = "sft",
    lora_rank: int = 16,
    freeze_readout_layers: int | None = None,
    train_full_suffix: bool = False,
    max_seq_len: int = 4096,
    batch_size: int = 1,
    stem_ram_cache_gb: float | None = None,
    est_num_examples: int = 1000,
    avg_tokens_per_example: int = 1024,
    purge_prefix_shards: bool = False,
) -> FitPlan:
    """Estimate resource demand. Model compatibility is checked separately in preflight."""
    spec = resolve_model_spec(model) if isinstance(model, str) else model
    hw = hardware or detect_hardware()

    budget_gb = float(target_memory_gb if target_memory_gb is not None else hw.accelerator_total_gb)
    if not math.isfinite(budget_gb) or budget_gb <= 0:
        raise ValueError("Choose a positive finite memory budget")
    if min(max_seq_len, batch_size, est_num_examples, avg_tokens_per_example) < 1:
        raise ValueError("Sequence length, batch size and data size must be positive")
    if spec.num_layers < 1 or spec.boundary_width < 1:
        raise ValueError("Expected positive layer count and hidden size")
    if lora_rank < 0 or not 0 < rco_target_bpw <= 16:
        raise ValueError("Check the LoRA rank and quantization target")
    if reserve_memory_gb is not None:
        reserve_gb = float(reserve_memory_gb)
        if not math.isfinite(reserve_gb) or reserve_gb < 0:
            raise ValueError("Choose a finite nonnegative memory reserve")
    elif hw.unified_memory:
        # macOS Unified Memory needs OS/WindowServer/Metal allocator reserve (12-20% clamped to 6..24 GB)
        reserve_gb = round(min(24.0, max(4.0, budget_gb * 0.16)), 2)
    else:
        # Dedicated CUDA GPU VRAM only needs ~2-4 GB driver/context reserve
        reserve_gb = round(min(6.0, max(1.5, budget_gb * 0.06)), 2)

    usable_gb = max(0.0, budget_gb - reserve_gb)
    rec_backend = "mlx" if hw.accelerator == "metal" else "torch"
    notes: list[str] = []
    qwen = spec.model_type.startswith("qwen4")
    ink = spec.model_type.startswith("inkling2")
    ink_small = spec.model_type in ("inkling2", "inkling2_text")
    m5 = spec.model_type == "mistral5"
    deep_stq = spec.model_type.startswith("deepseek_v41") and spec.native_quant in ("stq_175", "stq_270")
    deep_fp4 = (
        spec.model_type.startswith("deepseek_v41")
        and spec.native_quant == "mxfp4" and spec.min_safe_boundary == 39
    )
    deep = deep_stq or deep_fp4
    native = ink or qwen or deep
    if native:
        if reserve_memory_gb is None:
            reserve_gb = round(min(24.0, max(4.0, budget_gb * 0.16)), 2)
            usable_gb = max(0.0, budget_gb - reserve_gb)
        rec_backend = "mlx"
        notes.append("Estimated allocation only. Measure a training step with representative rows. "
                     "The MLX budget excludes host buffers and file cache.")
    elif m5:
        rec_backend = "mlx"

    if spec.model_type.startswith("deepseek_v41") and (not deep or objective != "sft"):
        notes.append("Size estimate only. Training requires a compatible local Sushi STQ pack for layer-39 text SFT.")
    if backend != "auto":
        rec_backend = backend
    # 1. Estimate quantized storage using binary GiB consistently.
    full_bf16_gb = spec.total_params_b * 1e9 * 2 / 2**30
    chosen_quant = "bf16" if (train_full_suffix and quant_mode == "auto") else quant_mode
    if chosen_quant == "auto":
        if spec.native_quant in QUANT_EFFECTIVE_BPW:
            # If the model is a 500B+ MoE in MXFP4 (7.2 GB/layer) on a <=80 GB machine, recommend GSQ-RCO or STQ-1.75
            if not deep_fp4 and spec.native_quant == "mxfp4" and spec.total_params_b >= 200 and budget_gb <= 80:
                chosen_quant = "gsq_rco"
                notes.append(
                    f"Size estimate assumes GSQ-RCO ({rco_target_bpw:.2f} bpw). "
                    "The requested pack may require a different loader."
                )
            else:
                chosen_quant = spec.native_quant
        elif full_bf16_gb <= usable_gb * 0.55:
            chosen_quant = "bf16"
        elif (full_bf16_gb * 4.5 / 16.0) <= usable_gb * 1.4:
            chosen_quant = "nf4" if rec_backend == "torch" else "mxfp4"
        else:
            chosen_quant = "gsq_rco"
            notes.append(
                f"Model BF16 size ({full_bf16_gb:.1f} GB) >> {budget_gb:.0f} GB device memory: "
                f"auto-selected GSQ-RCO ({rco_target_bpw:.2f} bpw mixed-precision) + frozen-prefix pre-caching."
            )

    bpw = rco_target_bpw if chosen_quant == "gsq_rco" else QUANT_EFFECTIVE_BPW[chosen_quant]
    layer_gb = spec.layer_bytes(bpw) / (1024**3)
    head_gb = spec.head_and_norm_bytes(bpw) / (1024**3)
    full_quant_gb = round(layer_gb * spec.num_layers + head_gb, 2)

    # 2. Estimate activation + chunked-CE + LoRA/Adam workspace
    # Chunked Cross-Entropy keeps vocab logit memory under ~0.12 GB even for 256k vocab!
    seq_tokens = batch_size * max_seq_len
    per_layer_ckpt_act_gb = (seq_tokens * spec.boundary_width * 2.0) / (1024**3)  # BF16 boundary checkpoints
    depth_mult = 2.0 if objective in ("looped_sft", "dpo") else 1.0
    base_workspace_gb = max(0.35, head_gb + 0.25 + (seq_tokens * spec.hidden_size * 12.0) / (1024**3))

    # 3. Choose boundary layer K (0..K-1 frozen & pre-cached, K..N-1 active suffix)
    n_layers = spec.num_layers
    min_k = min(spec.min_safe_boundary, max(0, n_layers - 1))
    full_suffix_opt_per_layer_gb = (spec.params_per_layer * 12.0) / (1024**3) if train_full_suffix else 0.0
    if boundary_layer is not None:
        k = max(0, min(n_layers - 1, int(boundary_layer)))
        if k < spec.min_safe_boundary:
            notes.append(
                f"Warning: boundary_layer={k} is below model's shared-KV boundary ({spec.min_safe_boundary})."
            )
    else:
        if objective == "looped_sft":
            # Looped-depth needs prelude + core + coda (typically top 45-50% of layers, e.g. K=20 on 40-layer DS-V4.1)
            k = max(min_k, n_layers // 2)
        else:
            # Find the deepest suffix span (up to top 50% of model, minimum 2-4 layers) that fits resident in usable_gb * 0.78
            target_resident_gb = usable_gb * 0.78 - base_workspace_gb
            per_layer_cost = layer_gb + full_suffix_opt_per_layer_gb + per_layer_ckpt_act_gb * depth_mult
            max_fit_layers = max(1, int(target_resident_gb / max(1e-4, per_layer_cost)))
            desired_suffix = min(max(4, n_layers // 4), max(2, n_layers - min_k))
            if max_fit_layers >= desired_suffix:
                chosen_suffix = min(max_fit_layers, max(desired_suffix, n_layers // 3), n_layers - min_k)
            else:
                # Tight budget (e.g. 552B model on 64 GB): adapt top 6-8 layers (or stream if user wants more)
                chosen_suffix = max(min(4, n_layers - min_k), min(8, max_fit_layers))
            k = max(min_k, n_layers - chosen_suffix)

    if native and objective == "sft" and boundary_layer is None:
        if ink:
            k = spec.min_safe_boundary
        elif deep or budget_gb <= 12 or seq_tokens > 512 or spec.model_type.startswith("qwen4_exp"):
            k = n_layers - 1
        else:
            k = max(min_k, n_layers - 2)
    if ink_small:
        notes.append("Inkling 2 Small requires K=47. Nine residual streams cross the boundary.")
        if spec.native_quant == "nvfp4":
            # The final eight layers store MXFP8 experts, not the pack average.
            # One byte per value and one scale byte per 32 values.
            expert_params = 3 * spec.num_experts * spec.hidden_size * spec.expert_intermediate_size
            layer_gb = (expert_params * (33 / 32) + 2 * max(0, spec.params_per_layer - expert_params)) / 2**30
            head_gb = spec.head_and_norm_bytes(16) / 2**30
            notes.append("Final MXFP8 experts may require additional host memory while loading.")
    elif ink:
        notes.append("Inkling 2 Mini requires K=18. Four streams cross the native loop boundary.")
    if deep:
        cache_dtype = "bf16"
        if deep_fp4:
            notes.append("Size estimate only. Publisher FP8/FP4 and oQ4e cannot use the STQ training engine.")
        notes.append("Local Flash pack and exl3_mlx required. K=39 only. Cache estimate excludes KV and index state.")
    if qwen and chosen_quant == "fp8" and objective == "sft":
        layer_gb = spec.layer_bytes(16) / 2**30
        head_gb = spec.head_and_norm_bytes(16) / 2**30
        notes.append("Published FP8 experts expand one projection at a time to resident BF16.")
    if freeze_readout_layers is not None:
        if isinstance(freeze_readout_layers, bool) or int(freeze_readout_layers) < 0:
            raise ValueError("freeze_readout_layers must be a nonnegative integer")
        freeze_tail = int(freeze_readout_layers) if int(freeze_readout_layers) > 0 else (
            spec.recommended_freeze_tail if objective == "looped_sft" else 0
        )
    else:
        freeze_tail = spec.recommended_freeze_tail if objective == "looped_sft" else 0
    trainable_layers = n_layers - k
    adapted_layers = max(0, trainable_layers - freeze_tail)
    if train_full_suffix:
        # Full-suffix parameter training holds FP32/BF16 gradients + FP32 AdamW (m, v) for every suffix weight!
        lora_and_adam_gb = (adapted_layers * spec.params_per_layer * 12.0) / (1024**3)
    else:
        lora_params_per_layer = 12 * spec.hidden_size * lora_rank
        lora_and_adam_gb = (adapted_layers * lora_params_per_layer * 16.0) / (1024**3)  # FP32 master + m + v + grad
    if objective == "looped_sft":
        entry_rank = max(32, lora_rank * 4) if lora_rank > 0 else 128
        entry_params = 3 * spec.boundary_width * entry_rank + 2 * spec.boundary_width
        lora_and_adam_gb += (entry_params * 16.0) / (1024**3)
    act_workspace_gb = round(
        0.25 + (seq_tokens * spec.hidden_size * 8.0) / (1024**3) + trainable_layers * per_layer_ckpt_act_gb * depth_mult,
        2,
    )
    if native and objective == "sft":
        # Traced temporaries and routed gathers dominate the short-context MLX measurements.
        if chosen_quant == "stq_4":
            act_workspace_gb = max(act_workspace_gb, 3.0 + max(0, seq_tokens - 96) * .013 +
                                   (trainable_layers - 1) * 2.8)
        elif qwen:
            act_workspace_gb += 1.5 + seq_tokens * .003 * trainable_layers
        elif ink:
            act_workspace_gb += 3.5 + seq_tokens * .003
        elif deep:
            act_workspace_gb += 6 + seq_tokens * .006
    head_and_lora_gb = round(head_gb + lora_and_adam_gb, 2)

    # 4. MLX keeps the complete suffix resident. Only Torch streams it.
    available_for_weights = max(layer_gb, usable_gb - head_and_lora_gb - act_workspace_gb)
    max_pinnable = max(1, int(available_for_weights / max(1e-4, layer_gb)))
    if max_pinnable >= trainable_layers or rec_backend == "mlx" or (native and objective == "sft"):
        pinned_layers = trainable_layers
        streamed_layers = 0
        two_tier = False
    else:
        pinned_layers = max_pinnable
        streamed_layers = trainable_layers - pinned_layers
        two_tier = True
        notes.append(
            f"Two-tier suffix pinning active: {pinned_layers}/{trainable_layers} suffix layers pinned in fast "
            f"GPU/UMA memory, {streamed_layers} streamed per step to stay within {usable_gb:.1f} GB limit."
        )

    resident_weights_gb = round(pinned_layers * layer_gb, 2)
    suffix_total_weights_gb = round(trainable_layers * layer_gb, 2)

    # 5. Safe L1 StemHostCache sizing (0 if tight, up to 15% of spare RAM)
    active_before_cache = resident_weights_gb + head_and_lora_gb + act_workspace_gb
    if hw.unified_memory:
        spare_ram = max(0.0, usable_gb - active_before_cache)
        stem_ram_gb = round(min(32.0, spare_ram * 0.45), 2) if spare_ram > 3.0 else 0.0
        training_peak_gb = round(active_before_cache + stem_ram_gb, 2)
    else:
        # Discrete GPU: StemHostCache lives in Host/cgroup RAM, not GPU VRAM!
        spare_host = max(0.0, hw.host_ram_usable_gb - 12.0 - streamed_layers * layer_gb)
        stem_ram_gb = round(min(64.0, spare_host * 0.35), 2) if spare_host > 4.0 else 0.0
        training_peak_gb = round(active_before_cache, 2)

    if native and objective == "sft":
        stem_ram_gb = 0.0
        training_peak_gb = round(active_before_cache, 2)

    # Optional host cache may be disabled or capped by the user. Do not
    # reject a worker just because the auto-sized cache would fill free RAM.
    if stem_ram_cache_gb is not None:
        if not math.isfinite(stem_ram_cache_gb) or stem_ram_cache_gb < 0:
            raise ValueError("RAM cache size must be nonnegative")
        stem_ram_gb = stem_ram_cache_gb
    elif hw.unified_memory:
        stem_ram_gb = min(stem_ram_gb, round(max(0, hw.accelerator_free_gb - active_before_cache - 1), 2))
    if hw.unified_memory:
        training_peak_gb = round(active_before_cache + stem_ram_gb, 2)

    # Phase 1 Pre-cache streams strictly 1 frozen layer at a time!
    precache_peak_gb = round(
        max(layer_gb, head_gb) + (seq_tokens * spec.boundary_width * 4.0) / (1024**3) + 0.5,
        2,
    )
    if native and objective == "sft":
        staging = 3.6 if chosen_quant == "stq_4" else (2.5 if qwen else 5.0)
        precache_peak_gb = max(precache_peak_gb, round(layer_gb + staging + seq_tokens * .001, 2))
        if chosen_quant == "stq_4":
            precache_peak_gb = max(3.65, round(3.5 + seq_tokens * .004, 2))
    if spec.offload_lookup_gb > 0:
        notes.append(
            f"Offloaded lookup tables ({spec.offload_lookup_gb:.1f} GB Engram/PLE) stream via read-only NVMe mmap "
            f"with demand-paged rows."
        )

    # 6. Disk cache & prefix shard eviction savings
    est_tokens = est_num_examples * min(max_seq_len, avg_tokens_per_example)
    elem_bytes = CACHE_BYTES_PER_ELEM[cache_dtype]
    cache_disk_gb = round((est_tokens * spec.boundary_width * elem_bytes) / (1024**3), 3)
    bf16_cache_gb = round((est_tokens * spec.boundary_width * 2.0) / (1024**3), 3)
    comp_ratio = round(2.0 / elem_bytes, 2)
    purged_gb = round(k * layer_gb, 2) if purge_prefix_shards else 0.0
    if purge_prefix_shards and purged_gb > 0:
        notes.append(
            f"Prefix shard eviction (--purge-prefix-shards) frees ~{purged_gb:.1f} GB of frozen layer weights "
            f"after boundary-{k} pre-caching completes."
        )

    fits = training_peak_gb <= usable_gb and precache_peak_gb <= usable_gb
    if objective == "sft" and ((ink and k != spec.min_safe_boundary) or (deep and k != 39)):
        fits = False

    return FitPlan(
        model_id=spec.model_id,
        model_type=spec.model_type,
        total_params_b=spec.total_params_b,
        num_layers=n_layers,
        recommended_backend=rec_backend,
        quant_mode=chosen_quant,
        effective_bpw=round(bpw, 2),
        boundary_layer=k,
        trainable_layers=trainable_layers,
        pinned_suffix_layers=pinned_layers,
        streamed_suffix_layers=streamed_layers,
        freeze_readout_layers=freeze_tail,
        machine_budget_gb=round(budget_gb, 2),
        system_reserve_gb=round(reserve_gb, 2),
        usable_compute_gb=round(usable_gb, 2),
        full_model_bf16_gb=round(full_bf16_gb, 2),
        full_model_quant_gb=full_quant_gb,
        precache_peak_gb=precache_peak_gb,
        suffix_weights_gb=suffix_total_weights_gb,
        head_and_lora_gb=head_and_lora_gb,
        activation_workspace_gb=act_workspace_gb,
        stem_ram_cache_gb=stem_ram_gb,
        training_peak_gb=training_peak_gb,
        fits_in_memory=fits,
        two_tier_streaming=two_tier,
        cache_dtype=cache_dtype,
        est_dataset_tokens=est_tokens,
        cache_disk_gb=cache_disk_gb,
        bf16_uncompressed_cache_gb=bf16_cache_gb,
        cache_compression_ratio=comp_ratio,
        purged_prefix_shards_gb=purged_gb,
        notes=notes,
    )
