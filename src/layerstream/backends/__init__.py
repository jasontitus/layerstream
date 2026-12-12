"""Backend discovery and instantiation across Apple Silicon (MLX) and Linux/CUDA (PyTorch)."""

from __future__ import annotations

import platform
import subprocess
import sys

from .base import StreamingBackend


def _mlx_runtime_usable() -> bool:
    """Probe MLX availability in a tiny subprocess so headless/sandboxed environments without Metal IOKit never abort."""
    if platform.system().lower() != "darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        return False
    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import mlx.core as mx; x = mx.array([1.0]); mx.eval(x)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        return proc.returncode == 0
    except Exception:
        return False


def resolve_backend_name(requested: str = "auto") -> str:
    if requested in ("mlx", "torch"):
        return requested
    if _mlx_runtime_usable():
        return "mlx"
    return "torch"


def create_backend(
    requested: str,
    model_path_or_id: str,
    *,
    evict_page_cache: bool = True,
    local_cache_dir: str | None = None,
    target_memory_gb: float | None = None,
    reserve_memory_gb: float | None = None,
) -> StreamingBackend:
    chosen = resolve_backend_name(requested)
    if chosen == "mlx":
        from .mlx_backend import MLXStreamingBackend

        return MLXStreamingBackend(
            model_path_or_id,
            evict_page_cache=evict_page_cache,
            local_cache_dir=local_cache_dir,
            target_memory_gb=target_memory_gb,
            reserve_memory_gb=reserve_memory_gb,
        )
    from .torch_backend import TorchStreamingBackend

    return TorchStreamingBackend(
        model_path_or_id,
        evict_page_cache=evict_page_cache,
        local_cache_dir=local_cache_dir,
        target_memory_gb=target_memory_gb,
        reserve_memory_gb=reserve_memory_gb,
    )
