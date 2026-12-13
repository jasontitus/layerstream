"""Read global BF16 or FP8 n-gram row IDs without mapping the full table into GPU memory."""

from pathlib import Path

import numpy as np

from ..shards import (
    bf16_u16_to_f32,
    decode_fp8_to_f32,
    f32_to_bf16_u16,
    read_safetensors_header,
)


class ShardedNgrams:
    def __init__(self, directory: Path, weight_map, prefix, head_dim, expected_rows):
        keys = [k for k in weight_map if k.startswith(prefix)]
        self.parts = []
        self.scale = None
        scale = prefix.removesuffix("shard_") + "weight_scale"
        if scale in weight_map:
            file = directory / weight_map[scale]
            header, base = read_safetensors_header(file)
            info = header[scale]
            if info["dtype"] != "BF16" or info["shape"] != [1]:
                raise ValueError("Expected scalar BF16 n-gram scale")
            bits = np.fromfile(file, dtype="<u2", offset=base + info["data_offsets"][0], count=1)
            self.scale = bf16_u16_to_f32(bits)
            if bits.size != 1 or not 0 < self.scale[0] < np.inf:
                raise ValueError("Invalid n-gram scale")
        dtype = np.dtype("<u2" if self.scale is None else "u1")
        storage = "BF16" if self.scale is None else "F8_E4M3"
        headers = {}
        for i in range(len(keys)):
            name = f"{prefix}{i}.weight"
            if name not in weight_map:
                raise ValueError(f"Missing n-gram partition {name}")
            file = directory / weight_map[name]
            if file not in headers:
                headers[file] = read_safetensors_header(file)
            header, base = headers[file]
            tensor = header[name]
            start, end = tensor["data_offsets"]
            rows, width = tensor["shape"]
            if (
                tensor["dtype"] != storage
                or width != head_dim
                or rows <= 0
                or end - start != rows * width * dtype.itemsize
                or start < 0
                or base + end > file.stat().st_size
            ):
                raise ValueError(f"Invalid n-gram partition {name}")
            self.parts.append(
                np.memmap(file, dtype=dtype, mode="r", offset=base + start, shape=(rows, width))
            )
        self.ends = np.cumsum([len(part) for part in self.parts])
        if not self.parts or self.ends[-1] < expected_rows:
            raise ValueError("Incomplete sharded n-gram table")

    def gather(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        flat = ids.ravel()
        if np.any(flat < 0) or np.any(flat >= self.ends[-1]):
            raise IndexError("Global n-gram ID out of range")
        shards = np.searchsorted(self.ends, flat, side="right")
        out = np.empty((flat.size, self.parts[0].shape[1]), dtype=self.parts[0].dtype)
        for i in np.unique(shards):
            mask = shards == i
            out[mask] = self.parts[i][flat[mask] - (self.ends[i - 1] if i else 0)]
        if self.scale is not None:
            out = f32_to_bf16_u16(decode_fp8_to_f32(out, scale=self.scale))
        return out.reshape(*ids.shape, out.shape[-1])

    def lookup_global_ids(self, ids):
        import mlx.core as mx

        return mx.array(self.gather(np.array(ids))).view(mx.bfloat16)
