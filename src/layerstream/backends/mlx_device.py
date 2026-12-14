"""Keep MLX arrays built from host buffers in device memory on MLX CUDA.

MLX CUDA backs ``mx.array(numpy_array)`` with managed memory that the CPU touched first. Under
WSL2, which has no managed-memory page migration, every GPU kernel then reads such an array
across PCIe. On an RTX 3090 an Inkling 2 Mini ``q_proj`` over 3,584 tokens takes 75 ms with
its checkpoint weight and 1.5 ms with a device-written copy, and the NVFP4 expert pass takes
7.3 s instead of 0.25 s. A copy produced by a GPU kernel is device-resident and bitwise equal.

Metal (unified memory) and CPU arrays are returned unchanged. Set ``LAYERSTREAM_DEVICE_COPY=0``
to disable the copy on CUDA.
"""

from __future__ import annotations

import os
from typing import Any

_ENABLED: bool | None = None


def on_mlx_cuda() -> bool:
    """True when MLX runs on a CUDA GPU (not Metal, not CPU)."""
    try:
        import mlx.core as mx
    except ImportError:
        return False
    cuda = getattr(mx, "cuda", None)
    return bool(
        cuda is not None
        and cuda.is_available()
        and not mx.metal.is_available()
        and mx.default_device() == mx.gpu
    )


def device_copy_enabled() -> bool:
    global _ENABLED
    if _ENABLED is None:
        disabled = os.environ.get("LAYERSTREAM_DEVICE_COPY", "1").strip().lower() in ("0", "false", "no", "off")
        _ENABLED = not disabled and on_mlx_cuda()
    return _ENABLED


def to_device(array: Any) -> Any:
    """Return a device-resident copy of an MLX array on CUDA; otherwise the array itself."""
    if not device_copy_enabled():
        return array
    import mlx.core as mx

    # `where` with a scalar condition writes a fresh output from a GPU kernel for any dtype,
    # including packed uint32 quantized weights, without changing a single bit.
    return mx.where(mx.array(True), array, array)
