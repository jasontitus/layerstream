"""Tensor-only snapshots of a single MLX decoder layer's prompt cache.

Use mx.save_safetensors(path, flatten(cache)), then restore(blank, mx.load(path)).
Model, layer, and prompt identity must be checked by the caller.
"""

from __future__ import annotations

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache

from .models.qwen4_moe_mlx import QSACache

_VERSION = 1
_FLOATS = (mx.float16, mx.bfloat16, mx.float32)
Cache = KVCache | QSACache | ArraysCache


def _schema(cache: Cache) -> tuple[int, list[str]]:
    # Header = version, type, token count, RoPE start, ratio, presence bits.
    # The destination cache determines the number of slots, never a file value.
    if type(cache) is ArraysCache:
        return 1, [f"slot{i}" for i in range(len(cache.cache))] + ["left_padding", "lengths"]
    if type(cache) is KVCache:
        return 2, ["keys", "values"]
    if type(cache) is QSACache:
        return 3, ["keys", "values", "raw_keys", "pooled"]
    raise TypeError(f"Unsupported MLX cache type {type(cache).__name__}")


def _validate(cache: Cache, meta: list[int], data: dict[str, mx.array]) -> None:
    kind, names = _schema(cache)
    version, tag, n, pos, ratio, *flags = meta
    if (version, tag) != (_VERSION, kind) or any(flag not in (0, 1) for flag in flags):
        raise ValueError("Invalid cache snapshot version, type or flags")
    expected = {name for name, flag in zip(names, flags, strict=True) if flag}
    if set(data) != expected or any(
        not isinstance(x, mx.array) or x.ndim == 0 or not x.size for x in data.values()
    ):
        raise ValueError("Missing, unexpected or invalid cache tensors")
    if len({x.shape[0] for x in data.values()}) > 1:
        raise ValueError("Inconsistent cache batch sizes")
    if isinstance(cache, ArraysCache):
        if (n, pos, ratio) != (0, 0, 0):
            raise ValueError("Unexpected recurrent cache offsets")
        for name in ("lengths", "left_padding"):
            if name in data and (
                data[name].ndim != 1 or data[name].dtype not in (mx.int32, mx.int64)
            ):
                raise ValueError(f"Invalid {name} vector")
        return

    qsa = isinstance(cache, QSACache)
    if n < 0 or pos < 0 or n + pos >= 2**31 or (not qsa and pos):
        raise ValueError("Invalid KV cache position")
    if ratio != (cache.ratio if qsa else 0):
        raise ValueError("Incompatible QSA compression ratio")
    if not n:
        if data:
            raise ValueError("Expected empty KV cache")
        return
    k, v = data.get("keys"), data.get("values")
    if (
        k is None
        or v is None
        or k.ndim != 4
        or v.ndim != 4
        or k.shape[:3] != v.shape[:3]
        or k.shape[2] != n
        or any(x.dtype not in _FLOATS for x in data.values())
    ):
        raise ValueError("Invalid KV cache tensors")
    if qsa:
        # Indexer-free attention also uses QSACache, with no raw or pooled keys.
        raw, pooled = data.get("raw_keys"), data.get("pooled")
        blocks = 0 if raw is None else n // ratio
        if raw is not None and (raw.ndim != 3 or raw.shape[1] != n):
            raise ValueError("Invalid raw indexer keys")
        if (pooled is not None) != bool(blocks) or (
            blocks and pooled.shape != (k.shape[0], blocks, raw.shape[2])
        ):
            raise ValueError("Invalid pooled indexer keys")


def flatten(cache: Cache) -> dict[str, mx.array]:
    """Produce a standalone, lossless snapshot without spare cache capacity."""
    kind, names = _schema(cache)
    n = pos = ratio = 0
    if isinstance(cache, ArraysCache):
        arrays = [*cache.cache, cache.left_padding, cache.lengths]
    else:
        qsa = isinstance(cache, QSACache)
        kv = cache.kv if qsa else cache
        n = int(kv.offset)
        if n and (kv.keys is None or kv.values is None):
            raise ValueError("Incomplete KV cache")
        arrays = [kv.keys[:, :, :n], kv.values[:, :, :n]] if n else [None, None]
        if qsa:
            pos, ratio = cache.pos_offset, cache.ratio
            raw = cache.raw_keys[:, :n] if cache.raw_keys is not None and n else None
            blocks = n // ratio if raw is not None else 0
            if blocks > cache.pooled_len or (blocks and cache.pooled is None):
                raise ValueError("Incomplete pooled indexer keys")
            arrays.extend([raw, cache.pooled[:, :blocks] if blocks else None])
    data = {key: x for key, x in zip(names, arrays, strict=True) if x is not None}
    meta = [_VERSION, kind, n, pos, ratio, *(int(x is not None) for x in arrays)]
    _validate(cache, meta, data)
    # Separate MLX array handles keep subsequent item assignments out of the snapshot.
    result = {key: mx.array(mx.contiguous(x)) for key, x in data.items()}
    result["meta"] = mx.array(meta, dtype=mx.int32)
    return result


def restore(cache: Cache, tensors: dict[str, mx.array]) -> Cache:
    """Validate and populate a fresh cache, returning the same object."""
    _, names = _schema(cache)
    data = dict(tensors)
    header = data.pop("meta", None)
    if (
        not isinstance(header, mx.array)
        or header.dtype != mx.int32
        or header.shape != (5 + len(names),)
    ):
        raise ValueError("Invalid cache snapshot header or slot count")
    meta = header.tolist()
    _validate(cache, meta, data)
    data = {key: mx.array(x) for key, x in data.items()}
    if isinstance(cache, ArraysCache):
        cache.cache = [data.get(name) for name in names[:-2]]
        cache.left_padding = data.get("left_padding")
        cache.lengths = data.get("lengths")
    else:
        kv = cache.kv if isinstance(cache, QSACache) else cache
        # A trimmed buffer forces growth on the first append. KVCache and
        # QSACache both allocate their own capacity from the incoming length.
        kv.keys, kv.values, kv.offset = data.get("keys"), data.get("values"), meta[2]
        if isinstance(cache, QSACache):
            cache.pos_offset = meta[3]
            cache.raw_keys = data.get("raw_keys")
            cache.pooled = data.get("pooled")
            cache.pooled_len = 0 if cache.pooled is None else cache.pooled.shape[1]
            cache.pooled_f32_t = None  # rebuilt lazily from the exact pooled representation
    return cache
