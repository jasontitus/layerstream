"""Backend discovery and instantiation across Apple Silicon (MLX) and Linux/CUDA (PyTorch)."""

from __future__ import annotations

import platform
import subprocess
import sys

from .base import StreamingBackend


def _apple_silicon() -> bool:
    return platform.system().lower() == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def _mlx_runtime_usable() -> bool:
    """Probe for an MLX GPU runtime (Metal on Apple Silicon, CUDA on Linux) in a tiny subprocess.

    The subprocess keeps headless/sandboxed environments without Metal IOKit from aborting. On
    Linux a CPU-only MLX build does not count: the probe requires `mx.cuda.is_available()`.
    """
    if _apple_silicon():
        probe, timeout = "import mlx.core as mx; x = mx.array([1.0]); mx.eval(x)", 5.0
    elif platform.system().lower() == "linux":
        # CUDA context creation takes a few seconds on first use.
        probe = "import mlx.core as mx; assert mx.cuda.is_available(); mx.eval(mx.array([1.0]))"
        timeout = 60.0
    else:
        return False
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
        return proc.returncode == 0
    except Exception:
        return False


def resolve_backend_name(requested: str = "auto") -> str:
    """Explicit choices pass through. `auto` picks MLX on Apple Silicon only; Linux keeps PyTorch
    as its default even with MLX CUDA installed (`--backend mlx` selects it)."""
    if requested in ("mlx", "torch"):
        return requested
    if _apple_silicon() and _mlx_runtime_usable():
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
        from ..config import resolve_model_spec

        if resolve_model_spec(model_path_or_id).model_type == "mistral5":
            from .mistral5_backend import Mistral5StreamingBackend

            return Mistral5StreamingBackend(
                model_path_or_id,
                evict_page_cache=evict_page_cache,
                local_cache_dir=local_cache_dir,
                target_memory_gb=target_memory_gb,
                reserve_memory_gb=reserve_memory_gb,
            )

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
