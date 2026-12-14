"""Memory-mapped publisher expert views for Inkling 2 Small's multi-GiB matrices."""

from __future__ import annotations

import math

import numpy as np


def _map(streamer, key, *, scale=False):
    path = streamer.ensure_shard(streamer.weight_map[key])
    header, base = streamer._get_header(path)
    tensor = header[key]
    if scale:
        if tensor["dtype"] != "F32":
            raise ValueError(f"Invalid Inkling expert outer scale {key}")
        dtype = np.float32
    else:
        # The bytes are already in MLX's quantized layout, including E4M3 scales.
        if tensor["dtype"] not in ("F8_E4M3", "U8"):
            raise ValueError(f"Unsupported Inkling expert packing {key}")
        dtype = np.uint8
    start, end = tensor["data_offsets"]
    shape = tuple(tensor["shape"])
    if (
        not 0 <= start < end <= path.stat().st_size - base
        or end - start != math.prod(shape) * np.dtype(dtype).itemsize
    ):
        raise ValueError(f"Invalid Inkling expert size {key}")
    return np.memmap(path, mode="r", offset=base + start, shape=shape, dtype=dtype)


def projections(streamer, index):
    """Yield the same rows as MLX-VLM's gate/up split without a fused MLX allocation.

    A fused W13 is 7.59 GiB near the end of Small. Keep the source file-backed
    and materialize only one output projection per copy into MLX.
    """
    base = f"model.llm.layers.{index}.mlp.experts."
    for name, operators in (
        ("w13_weight", ("gate_proj", "up_proj")),
        ("w2_weight", ("down_proj",)),
    ):
        key = base + name
        for suffix, field in (("", "weight"), ("_scale", "scales")):
            array = _map(streamer, key + suffix)
            if array.ndim != 3 or array.shape[1] % len(operators):
                raise ValueError(f"Invalid Inkling expert shape {key}")
            if field == "weight":
                array = array.view(np.uint32)
            for j, op in enumerate(operators):
                yield f"mlp.switch_mlp.{op}.{field}", array[:, j :: len(operators), :]
        if key + "_amax" in streamer.weight_map:
            scale = _map(streamer, key + "_amax", scale=True) / _map(
                streamer, key + "_outer_scale_denominator", scale=True
            )
            for op in operators:
                yield f"mlp.switch_mlp.{op}.weight_scale_2", scale
