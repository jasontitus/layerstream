"""Space-efficient Packed Boundary Activation Cache (`.lscache`) + L1 `StemHostCache`.

Replaces thousands of uncompressed BF16 per-row files (`~45 KB/tok`) with:
- Unpadded variable-length storage (zero bytes wasted on pad tokens, supporting 2D `[S, D]` and 3D `[S, HC, D]`).
- Single-file append-only `mmap`-able binary pack shards (`pack_0000.bin`, ...).
- Selectable quantization modes with overflow-proof `BF16` (`±3.4e38`) block scales/zeros:
  * `fp8`: Group-32 Block-Scaled 8-bit (`int8` + `bf16` block scale = `1.0625 bytes/elem`, ~1.88x smaller than BF16).
  * `int4`: Group-32 Block-Scaled 4-bit (`uint8` packed nibbles + `bf16` scale & zero = `0.625 bytes/elem`, 3.2x smaller).
  * `bf16`: Bit-exact IEEE BF16 (`uint16` bit patterns = `2.0 bytes/elem`, `0.000e+00` drift).
- Cryptographic SHA-256 `binding.json` + strict `cache_dtype` verification so model/boundary/precision mismatches fail closed.
- Cgroup- and Unified-Memory-safe `BF16` L1 `StemHostCache` LRU (`2 B/elem`, 2x denser than `float32`, `0`-ULP L1-hit/miss parity).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import shutil
import tempfile
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from .cpu_accel import (
    is_neon_codec_enabled,
    neon_bf16_u16_to_f32,
    neon_dequantize_to_bf16_u16,
    neon_quantize_activation_block,
)
from .shards import _numpy_bf16_u16_to_f32, _numpy_f32_to_bf16_u16, bf16_u16_to_f32, f32_to_bf16_u16

CACHE_FORMAT_VERSION = "layerstream-packed-boundary-v1"


@dataclass
class _CacheLockState:
    cond: threading.Condition
    fd: int | None = None
    mode: str | None = None  # "ex" | "sh" | None
    owner_tid: int | None = None
    refcount: int = 0
    producer_claimed: bool = False


_CACHE_LOCKS_GUARD = threading.Lock()
_CACHE_LOCKS: dict[str, _CacheLockState] = {}


def _get_lock_state(key: str) -> _CacheLockState:
    with _CACHE_LOCKS_GUARD:
        st = _CACHE_LOCKS.get(key)
        if st is None:
            st = _CacheLockState(cond=threading.Condition(threading.Lock()))
            _CACHE_LOCKS[key] = st
        return st


@contextmanager
def acquire_cache_lock(
    directory: str | Path,
    *,
    exclusive: bool,
    blocking: bool = False,
    producer_scope: bool = False,
):
    """Re-entrant cross-thread and cross-process (`flock`) reader/writer lock on `<cache_dir>/.writer.lock`."""
    import fcntl

    cdir = Path(directory)
    if cdir.is_symlink():
        raise ValueError("Refusing a symlinked boundary cache directory")
    resolved_dir = cdir.expanduser().resolve()
    if exclusive:
        resolved_dir.mkdir(parents=True, exist_ok=True)
    lock_file = resolved_dir / ".writer.lock"
    if lock_file.is_symlink():
        raise ValueError("Refusing a symlinked boundary cache lock")

    st = _get_lock_state(str(resolved_dir))
    tid = threading.get_ident()
    acquired = False
    claimed_producer_here = False
    busy_msg = f"Another cache producer is using {resolved_dir}"

    with st.cond:
        while True:
            if st.refcount == 0:
                flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(str(lock_file), flags, 0o600)
                op = (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | (0 if blocking else fcntl.LOCK_NB)
                try:
                    fcntl.flock(fd, op)
                except BlockingIOError as exc:
                    os.close(fd)
                    raise RuntimeError(busy_msg) from exc
                except Exception:
                    os.close(fd)
                    raise
                st.fd = fd
                st.mode = "ex" if exclusive else "sh"
                st.owner_tid = tid if exclusive else None
                st.refcount = 1
                if exclusive and producer_scope:
                    st.producer_claimed = True
                    claimed_producer_here = True
                acquired = True
                break

            if st.mode == "ex" and st.owner_tid == tid:
                if exclusive and producer_scope and st.producer_claimed:
                    raise RuntimeError(busy_msg)
                st.refcount += 1
                if exclusive and producer_scope and not st.producer_claimed:
                    st.producer_claimed = True
                    claimed_producer_here = True
                acquired = True
                break

            if not exclusive and st.mode == "sh":
                st.refcount += 1
                acquired = True
                break

            if exclusive and st.mode == "sh":
                raise PermissionError("Cannot write to a read-only boundary cache (require_cache=True).")

            if not blocking:
                raise RuntimeError(busy_msg)
            st.cond.wait()

    try:
        yield
    finally:
        if acquired:
            with st.cond:
                if claimed_producer_here:
                    st.producer_claimed = False
                st.refcount -= 1
                if st.refcount == 0:
                    fd_to_close = st.fd
                    st.fd = None
                    st.mode = None
                    st.owner_tid = None
                    st.producer_claimed = False
                    if fd_to_close is not None:
                        try:
                            fcntl.flock(fd_to_close, fcntl.LOCK_UN)
                        finally:
                            os.close(fd_to_close)
                    st.cond.notify_all()


def default_shared_cache_dir(
    workspace_dir: str | Path,
    model_name: str,
    model_sha256: str,
    boundary_layer: int,
    cache_dtype: str,
) -> Path:
    """Compute a deterministic shared workspace `.lscache` directory for zero-rework multi-round training.

    For local model paths, incorporates the resolved path into the short folder digest so two distinct
    local checkpoints sharing the same basename (`.../a/model` vs `.../b/model`) never collide onto one
    shared cache directory, while preserving stability across shard purges on the same model directory.
    """
    raw_slug = Path(model_name).name or model_name
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw_slug).strip("-")[:40] or "model"
    cand_path = Path(model_name).expanduser()
    if cand_path.is_absolute() or cand_path.exists():
        disambig = hashlib.sha256(f"{model_sha256}:{cand_path.resolve()}".encode()).hexdigest()[:10]
    else:
        disambig = model_sha256[:10]
    folder = f"{slug}_K{int(boundary_layer)}_{cache_dtype}_{disambig}"
    return Path(workspace_dir).expanduser().resolve() / "caches" / folder


def quantize_activation_block(
    hidden_f32: np.ndarray,
    mode: str = "fp8",
    group_size: int = 32,
) -> tuple[bytes, dict[str, Any]]:
    """Pack a `[seq_len, ...]` (`>=2D`) float32 boundary state into compact overflow-proof bytes."""
    if is_neon_codec_enabled():
        fast = neon_quantize_activation_block(hidden_f32, mode=mode, group_size=group_size)
        if fast is not None:
            return fast

    arr = np.asarray(hidden_f32, dtype=np.float32)
    if arr.ndim < 2:
        raise ValueError(f"Boundary hidden state must be >=2D [seq_len, ...], got {arr.shape}")
    shape = [int(d) for d in arr.shape]

    if mode == "bf16":
        u16 = np.ascontiguousarray(_numpy_f32_to_bf16_u16(arr))
        payload = u16.tobytes()
        return payload, {"mode": "bf16", "shape": shape, "group_size": 0, "pad": 0}

    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    flat = np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=3.0e38, neginf=-3.0e38)
    pad = (-len(flat)) % group_size
    if pad:
        flat = np.pad(flat, (0, pad))
    groups = flat.reshape(-1, group_size)  # [G, gs]
    num_groups = groups.shape[0]

    if mode == "fp8":
        # Symmetric high-dynamic-range Group-32 Block-8 with BF16 scale (immune to >65,504 FP16 overflow!)
        absmax = np.max(np.abs(groups), axis=1, keepdims=True)
        scale_u16 = _numpy_f32_to_bf16_u16(np.maximum(absmax / 127.0, 1e-12))  # [G, 1] uint16 BF16
        scale_f32 = np.maximum(_numpy_bf16_u16_to_f32(scale_u16), 1e-12)
        q_i8 = np.clip(np.rint(groups / scale_f32), -127, 127).astype(np.int8)
        payload = np.ascontiguousarray(scale_u16.squeeze(-1)).tobytes() + q_i8.tobytes()
        return payload, {
            "mode": "fp8",
            "scale_dtype": "bf16",
            "shape": shape,
            "group_size": group_size,
            "num_groups": int(num_groups),
            "pad": int(pad),
        }

    if mode == "int4":
        # Asymmetric Group-32 4-bit (2 nibbles per uint8 + BF16 scale & zero, immune to >65,504 FP16 overflow!)
        if group_size % 2 != 0:
            raise ValueError("int4 group_size must be even")
        g_min = groups.min(axis=1, keepdims=True)
        g_max = groups.max(axis=1, keepdims=True)
        with np.errstate(over="ignore", invalid="ignore"):
            scale_u16 = _numpy_f32_to_bf16_u16(np.maximum((g_max - g_min) / 15.0, 1e-12))
            zero_u16 = _numpy_f32_to_bf16_u16(g_min)
            scale_f32 = np.maximum(_numpy_bf16_u16_to_f32(scale_u16), 1e-12)
            zero_f32 = _numpy_bf16_u16_to_f32(zero_u16)
            raw_q = np.rint((groups - zero_f32) / scale_f32)
        raw_q = np.where(np.isnan(raw_q), 0.0, raw_q)
        q_u8 = np.clip(raw_q, 0, 15).astype(np.uint8)
        packed = (q_u8[:, 0::2] & 0x0F) | ((q_u8[:, 1::2] & 0x0F) << 4)
        payload = (
            np.ascontiguousarray(scale_u16.squeeze(-1)).tobytes()
            + np.ascontiguousarray(zero_u16.squeeze(-1)).tobytes()
            + packed.tobytes()
        )
        return payload, {
            "mode": "int4",
            "scale_dtype": "bf16",
            "shape": shape,
            "group_size": group_size,
            "num_groups": int(num_groups),
            "pad": int(pad),
        }

    raise ValueError(f"Unknown boundary cache mode: {mode!r}")


def _decode_scales_slice(buf: memoryview, scale_dtype: str) -> np.ndarray:
    if scale_dtype == "bf16":
        return _numpy_bf16_u16_to_f32(np.frombuffer(buf, dtype=np.uint16))[:, None]
    return np.frombuffer(buf, dtype=np.float16).astype(np.float32)[:, None]


def dequantize_activation_block(raw_bytes: bytes | memoryview, meta: dict[str, Any]) -> np.ndarray:
    """Unpack compact boundary state bytes back to `[seq_len, ...]` float32."""
    mode = meta["mode"]
    shape = tuple(int(d) for d in meta["shape"])
    total_elems = int(math.prod(shape))

    if mode == "bf16":
        u16 = np.frombuffer(raw_bytes, dtype=np.uint16, count=total_elems)
        return bf16_u16_to_f32(u16).reshape(shape)

    gs = int(meta["group_size"])
    num_groups = int(meta["num_groups"])
    sc_dt = str(meta.get("scale_dtype", "fp16"))
    mv = memoryview(raw_bytes)

    if mode == "fp8":
        scale_bytes = num_groups * 2
        scales = _decode_scales_slice(mv[:scale_bytes], sc_dt)
        q_i8 = np.frombuffer(mv[scale_bytes : scale_bytes + num_groups * gs], dtype=np.int8).reshape(
            num_groups, gs
        )
        rec = (q_i8.astype(np.float32) * scales).reshape(-1)[:total_elems]
        return rec.reshape(shape)

    if mode == "int4":
        scale_bytes = num_groups * 2
        scales = _decode_scales_slice(mv[:scale_bytes], sc_dt)
        zeros = _decode_scales_slice(mv[scale_bytes : 2 * scale_bytes], sc_dt)
        packed_len = num_groups * (gs // 2)
        packed = np.frombuffer(mv[2 * scale_bytes : 2 * scale_bytes + packed_len], dtype=np.uint8).reshape(
            num_groups, gs // 2
        )
        q = np.empty((num_groups, gs), dtype=np.float32)
        q[:, 0::2] = (packed & 0x0F).astype(np.float32)
        q[:, 1::2] = ((packed >> 4) & 0x0F).astype(np.float32)
        rec = (zeros + scales * q).reshape(-1)[:total_elems]
        return rec.reshape(shape)

    raise ValueError(f"Unknown boundary cache mode: {mode!r}")


class StemHostCache:
    """Cgroup/UMA-safe L1 Host-RAM LRU cache storing compact 2-byte `BF16` (`uint16`) boundary states."""

    def __init__(self, max_gb: float):
        self.max_bytes = max(0, int(float(max_gb) * (1024**3)))
        self.used_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._store: OrderedDict[str, np.ndarray] = OrderedDict()  # uint16 BF16 arrays

    def get_u16(self, key: str) -> np.ndarray | None:
        arr = self._store.get(key)
        if arr is None:
            self.misses += 1
            return None
        self.hits += 1
        self._store.move_to_end(key)
        return arr

    def get(self, key: str) -> np.ndarray | None:
        u16 = self.get_u16(key)
        return bf16_u16_to_f32(u16) if u16 is not None else None

    def put_u16(self, key: str, u16_arr: np.ndarray, *, copy: bool = True) -> None:
        if self.max_bytes <= 0:
            return
        if copy or u16_arr.dtype != np.uint16 or not u16_arr.flags.c_contiguous or u16_arr.base is not None:
            u16 = np.array(u16_arr, dtype=np.uint16, copy=True, order="C")
        else:
            u16 = u16_arr
        u16.setflags(write=False)
        nbytes = int(u16.nbytes)
        if nbytes > self.max_bytes:
            return
        if key in self._store:
            old = self._store.pop(key)
            self.used_bytes -= int(old.nbytes)
        while self._store and (self.used_bytes + nbytes > self.max_bytes):
            _, evicted = self._store.popitem(last=False)
            self.used_bytes -= int(evicted.nbytes)
            self.evictions += 1
        self._store[key] = u16
        self.used_bytes += nbytes

    def put(self, key: str, arr_f32: np.ndarray) -> None:
        if self.max_bytes <= 0:
            return
        self.put_u16(key, f32_to_bf16_u16(arr_f32), copy=False)

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "max_gb": round(self.max_bytes / (1024**3), 3),
            "used_gb": round(self.used_bytes / (1024**3), 3),
            "entries": len(self._store),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
            "evictions": self.evictions,
        }


@dataclass
class CacheEntryMeta:
    key: str
    pack_file: str
    offset: int
    length: int
    sha256: str
    quant_meta: dict[str, Any]
    ref_logprob: float | None = None  # Legacy metadata without a label mask. Never used for DPO.


def token_row_key(input_ids: list[int] | np.ndarray) -> str:
    arr = np.asarray(input_ids, dtype="<i4").reshape(-1)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _close_memmap(mm: np.memmap | None) -> None:
    if mm is None:
        return
    raw_mm = getattr(mm, "_mmap", None)
    if raw_mm is not None:
        try:
            raw_mm.close()
        except (BufferError, ValueError, OSError):
            pass


class PackedBoundaryCache:
    """Content-addressed, single-file mmap packed activation store with quota enforcement."""

    def __init__(
        self,
        cache_dir: str | Path,
        binding: dict[str, Any],
        *,
        cache_dtype: str = "fp8",
        group_size: int = 32,
        disk_quota_gb: float = 256.0,
        pack_shard_max_mb: int = 512,
        stem_ram_cache_gb: float = 0.0,
        ref_binding: dict[str, Any] | None = None,
    ):
        self.dir = Path(cache_dir).expanduser().resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cache_dtype = cache_dtype
        self.group_size = group_size
        self.quota_bytes = int(float(disk_quota_gb) * (1024**3))
        self.pack_max_bytes = max(1 << 20, int(pack_shard_max_mb) * (1024**2))
        self.l1_cache = StemHostCache(stem_ram_cache_gb)
        self._io_lock = threading.RLock()

        self.binding = json.loads(json.dumps(binding, sort_keys=True))
        self.binding_path = self.dir / "binding.json"
        self.index_path = self.dir / "index.json"

        expected_record = {"format": CACHE_FORMAT_VERSION, "binding": self.binding}
        if self.binding_path.is_file():
            existing = json.loads(self.binding_path.read_text())
            if existing != expected_record:
                raise ValueError(
                    f"Boundary cache at {self.dir} belongs to a different model/boundary binding! "
                    f"Use a fresh cache directory or run `layerstream cache purge`."
                )
        else:
            with acquire_cache_lock(self.dir, exclusive=True, blocking=True):
                if self.binding_path.is_file():
                    existing = json.loads(self.binding_path.read_text())
                    if existing != expected_record:
                        raise ValueError(
                            f"Boundary cache at {self.dir} belongs to a different model/boundary binding! "
                            f"Use a fresh cache directory or run `layerstream cache purge`."
                        )
                else:
                    self._atomic_write_json(self.binding_path, expected_record)

        self.entries: dict[str, CacheEntryMeta] = {}
        self.total_bytes = 0
        self.generation_bytes = sum(f.stat().st_size for f in (self.dir / "generation-v1").glob("*.bin"))
        self._active_pack_idx = 0
        self._mmaps: dict[str, np.memmap] = {}
        self._append_fh: io.BufferedWriter | None = None
        self._append_pack_name: str | None = None
        self._append_pack_size: int = 0
        self._index_stat_sig: tuple[int, int] | None = None
        self._verified_keys: set[tuple[str, str, int, int, str]] = set()

        # Run-local DPO scores + optional suffix-bound persistent DPO reference logprobs.
        self._run_refs: dict[tuple[str, str], float] = {}
        self._bound_refs: dict[str, dict[str, float]] = {}
        self._bound_refs_dirty = False
        self._ref_binding_key: str | None = None
        if ref_binding is not None:
            self.bind_reference_context(ref_binding)

        self._load_index_if_changed(initial=True)

    def bind_reference_context(self, ref_binding: dict[str, Any]) -> str:
        """Bind exact suffix/quant/chunk context so labeled DPO reference logprobs can persist safely across trials."""
        canonical = json.dumps(ref_binding, sort_keys=True, separators=(",", ":"))
        self._ref_binding_key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return self._ref_binding_key

    def _validate_index_dtype(self, raw_idx: dict[str, Any]) -> None:
        recorded_dtype = raw_idx.get("cache_dtype")
        if recorded_dtype != self.cache_dtype:
            raise ValueError(
                f"Boundary cache at {self.dir} stores cache_dtype={recorded_dtype!r}, "
                f"cannot open or mix with cache_dtype={self.cache_dtype!r}. "
                f"Use a matching --cache-dtype or a fresh --cache-dir."
            )

    def _load_index_if_changed(self, *, initial: bool = False) -> None:
        if not self.index_path.is_file():
            return
        st = self.index_path.stat()
        sig = (st.st_mtime_ns, st.st_size)
        if not initial and self._index_stat_sig == sig:
            return
        raw_idx = json.loads(self.index_path.read_text(encoding="utf-8"))
        self._validate_index_dtype(raw_idx)

        disk_entries = raw_idx.get("entries", {})
        for k, v in disk_entries.items():
            if k not in self.entries:
                meta = CacheEntryMeta(**v)
                self.entries[k] = meta
                self.total_bytes += meta.length
        self._active_pack_idx = max(self._active_pack_idx, int(raw_idx.get("active_pack_idx", 0)))

        raw_bound = raw_idx.get("bound_ref_logprobs")
        if isinstance(raw_bound, dict):
            for bkey, bmap in raw_bound.items():
                if isinstance(bkey, str) and isinstance(bmap, dict):
                    dst = self._bound_refs.setdefault(bkey, {})
                    for rk, rv in bmap.items():
                        if rk not in dst and isinstance(rv, (int, float)) and math.isfinite(rv):
                            dst[rk] = float(rv)
        self._index_stat_sig = sig

    def _close_append_handle(self) -> None:
        if self._append_fh is not None:
            try:
                self._append_fh.flush()
            finally:
                try:
                    self._append_fh.close()
                finally:
                    self._append_fh = None
                    self._append_pack_name = None
                    self._append_pack_size = 0

    def _evict_mmap(self, pack_name: str) -> None:
        mm = self._mmaps.pop(pack_name, None)
        _close_memmap(mm)

    def close(self) -> None:
        """Flush any buffered pack writes and release all open `mmap` file descriptors."""
        with self._io_lock:
            self._close_append_handle()
            for name in list(self._mmaps.keys()):
                self._evict_mmap(name)

    def __enter__(self) -> PackedBoundaryCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @staticmethod
    def _atomic_write_json(path: Path, data: Any) -> None:
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _write_index_locked(self) -> None:
        self._close_append_handle()
        self._load_index_if_changed()
        payload: dict[str, Any] = {
            "format": CACHE_FORMAT_VERSION,
            "cache_dtype": self.cache_dtype,
            "total_bytes": self.total_bytes,
            "num_entries": len(self.entries),
            "active_pack_idx": self._active_pack_idx,
            "entries": {k: asdict(v) for k, v in self.entries.items()},
        }
        non_empty_refs = {bk: bv for bk, bv in self._bound_refs.items() if bv}
        if non_empty_refs:
            payload["bound_ref_logprobs"] = non_empty_refs
        self._atomic_write_json(self.index_path, payload)
        st = self.index_path.stat()
        self._index_stat_sig = (st.st_mtime_ns, st.st_size)
        self._bound_refs_dirty = False

    def flush_index(self) -> None:
        with self._io_lock, acquire_cache_lock(self.dir, exclusive=True, blocking=True):
            self._write_index_locked()

    def flush_ref_logprobs(self, *, blocking: bool = True) -> bool:
        """Persist suffix-bound DPO reference logprobs into `index.json` when a reference context is bound."""
        with self._io_lock:
            if self._ref_binding_key is None or not self._bound_refs_dirty:
                return False
            try:
                with acquire_cache_lock(self.dir, exclusive=True, blocking=blocking):
                    self._write_index_locked()
                return True
            except (RuntimeError, PermissionError, OSError):
                if blocking:
                    raise
                return False

    def has(self, key: str) -> bool:
        with self._io_lock:
            return key in self.entries

    def put(
        self,
        key: str,
        hidden_state: np.ndarray,
        *,
        ref_logprob: float | None = None,
        flush: bool = False,
    ) -> CacheEntryMeta:
        """Quantize and append a boundary activation tensor to the active pack shard."""
        with self._io_lock:
            if key in self.entries:
                existing = self.entries[key]
                if ref_logprob is not None and existing.ref_logprob != ref_logprob:
                    existing.ref_logprob = float(ref_logprob)
                    if flush:
                        self.flush_index()
                return existing

        raw_bytes, qmeta = quantize_activation_block(
            hidden_state, mode=self.cache_dtype, group_size=self.group_size
        )
        nbytes = len(raw_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()

        with self._io_lock, acquire_cache_lock(self.dir, exclusive=True, blocking=True):
            self._load_index_if_changed()
            if key in self.entries:
                existing = self.entries[key]
                if ref_logprob is not None and existing.ref_logprob != ref_logprob:
                    existing.ref_logprob = float(ref_logprob)
                    if flush:
                        self._write_index_locked()
                return existing
            if self.total_bytes + self.generation_bytes + nbytes > self.quota_bytes:
                raise RuntimeError(
                    f"Boundary cache disk quota exceeded ({(self.total_bytes + self.generation_bytes + nbytes) / (1024**3):.2f} GB > "
                    f"{self.quota_bytes / (1024**3):.2f} GB). Increase disk_quota_gb or use int4/fp8."
                )

            pack_name = f"pack_{self._active_pack_idx:04d}.bin"
            pack_path = self.dir / pack_name
            if self._append_fh is not None and self._append_pack_name == pack_name:
                cur_size = self._append_pack_size
            else:
                self._close_append_handle()
                cur_size = pack_path.stat().st_size if pack_path.is_file() else 0

            if cur_size > 0 and (cur_size + nbytes > self.pack_max_bytes):
                self._close_append_handle()
                self._active_pack_idx += 1
                pack_name = f"pack_{self._active_pack_idx:04d}.bin"
                pack_path = self.dir / pack_name
                cur_size = pack_path.stat().st_size if pack_path.is_file() else 0

            self._evict_mmap(pack_name)
            if self._append_fh is None or self._append_pack_name != pack_name:
                self._append_fh = pack_path.open("ab")
                self._append_pack_name = pack_name
                self._append_pack_size = self._append_fh.tell()

            offset = self._append_pack_size
            self._append_fh.write(raw_bytes)
            self._append_pack_size += nbytes
            if flush:
                self._close_append_handle()

            entry = CacheEntryMeta(
                key=key,
                pack_file=pack_name,
                offset=offset,
                length=nbytes,
                sha256=digest,
                quant_meta=qmeta,
                ref_logprob=float(ref_logprob) if ref_logprob is not None else None,
            )
            self.entries[key] = entry
            self.total_bytes += nbytes
            if flush:
                self._write_index_locked()
            return entry

    def _read_raw_slice(self, key: str, *, verify_checksum: bool = False) -> tuple[memoryview, CacheEntryMeta]:
        with self._io_lock:
            meta = self.entries.get(key)
            if meta is None:
                raise KeyError(f"Missing boundary cache key {key[:16]}... in {self.dir}")
            if self._append_pack_name == meta.pack_file:
                self._close_append_handle()
            mm = self._mmaps.get(meta.pack_file)
            if mm is None:
                pack_path = self.dir / meta.pack_file
                if not pack_path.is_file():
                    raise FileNotFoundError(f"Missing boundary pack file {pack_path}")
                mm = np.memmap(pack_path, dtype=np.uint8, mode="r")
                self._mmaps[meta.pack_file] = mm
            if meta.offset < 0 or meta.length < 0 or (meta.offset + meta.length > len(mm)):
                raise RuntimeError(
                    f"Truncated boundary cache pack {meta.pack_file} for key {key[:16]}: "
                    f"slice [{meta.offset}, {meta.offset + meta.length}) exceeds size {len(mm)}"
                )
            raw_slice = memoryview(mm[meta.offset : meta.offset + meta.length])
            sig = (key, meta.pack_file, meta.offset, meta.length, meta.sha256)
            already_verified = sig in self._verified_keys
        if verify_checksum and not already_verified:
            obs = hashlib.sha256(raw_slice).hexdigest()
            if obs != meta.sha256:
                raise RuntimeError(f"Corrupted boundary cache entry {key[:16]}: sha256 mismatch")
            with self._io_lock:
                self._verified_keys.add(sig)
        return raw_slice, meta

    def verify_entry(self, key: str) -> CacheEntryMeta:
        """Verify pack bounds, `cache_dtype` match, and raw SHA-256 without dequantizing or polluting `StemHostCache`."""
        _, meta = self._read_raw_slice(key, verify_checksum=True)
        entry_mode = meta.quant_meta.get("mode")
        if entry_mode != self.cache_dtype:
            raise ValueError(
                f"Boundary cache entry {key[:16]} has mode={entry_mode!r}, expected {self.cache_dtype!r}"
            )
        return meta

    def get_bf16_u16(self, key: str, *, verify_checksum: bool = False) -> np.ndarray:
        """Read boundary activation directly as compact 2-byte `uint16` BF16 bit-patterns (`0` float32 retention)."""
        if not verify_checksum:
            with self._io_lock:
                hit = self.l1_cache.get_u16(key)
            if hit is not None:
                return hit
        raw_slice, meta = self._read_raw_slice(key, verify_checksum=verify_checksum)
        if meta.quant_meta["mode"] == "bf16":
            shape = tuple(int(d) for d in meta.quant_meta["shape"])
            need_bytes = int(math.prod(shape)) * 2
            if raw_slice.nbytes < need_bytes:
                raise RuntimeError(f"Truncated bf16 cache payload for {key[:16]}: {raw_slice.nbytes} < {need_bytes}")
            u16 = np.frombuffer(raw_slice, dtype=np.uint16, count=int(math.prod(shape))).reshape(shape).copy()
        elif is_neon_codec_enabled():
            u16 = neon_dequantize_to_bf16_u16(raw_slice, meta.quant_meta)
        else:
            u16 = f32_to_bf16_u16(dequantize_activation_block(raw_slice, meta.quant_meta))
        with self._io_lock:
            self.l1_cache.put_u16(key, u16, copy=False)
        return u16

    def get(self, key: str, *, verify_checksum: bool = False) -> np.ndarray:
        """Read and dequantize a boundary activation `[seq_len, ...]` float32 with `0`-ULP L1-hit/miss determinism."""
        u16 = self.get_bf16_u16(key, verify_checksum=verify_checksum)
        if u16.size >= 512 and is_neon_codec_enabled():
            return neon_bf16_u16_to_f32(u16)
        return _numpy_bf16_u16_to_f32(u16)

    def get_ref_logprob(self, key: str, *, labels: list[int] | None = None) -> float | None:
        """Look up this run's (or suffix-bound persisted) DPO score, or legacy metadata when labels are omitted."""
        with self._io_lock:
            if labels is not None:
                lkey = token_row_key(labels)
                hit = self._run_refs.get((key, lkey))
                if hit is not None:
                    return hit
                if self._ref_binding_key is not None:
                    bmap = self._bound_refs.get(self._ref_binding_key)
                    if bmap is not None:
                        persisted = bmap.get(f"{key}:{lkey}")
                        if persisted is not None:
                            self._run_refs[(key, lkey)] = persisted
                            return persisted
                return None
            meta = self.entries.get(key)
            return meta.ref_logprob if meta is not None else None

    def set_ref_logprob(self, key: str, value: float, *, labels: list[int] | None = None) -> None:
        """Record labeled DPO reference score in memory (and mark for persistence only if a suffix context is bound)."""
        with self._io_lock:
            if key not in self.entries:
                raise KeyError(key)
            fval = float(value)
            if labels is not None:
                lkey = token_row_key(labels)
                self._run_refs[key, lkey] = fval
                if self._ref_binding_key is not None:
                    bmap = self._bound_refs.setdefault(self._ref_binding_key, {})
                    ck = f"{key}:{lkey}"
                    if bmap.get(ck) != fval:
                        bmap[ck] = fval
                        self._bound_refs_dirty = True
                return
            self.entries[key].ref_logprob = fval

    def summary(self) -> dict[str, Any]:
        with self._io_lock:
            total_tokens = sum(int(m.quant_meta["shape"][0]) for m in self.entries.values())
            width = next(
                (int(math.prod(m.quant_meta["shape"][1:])) for m in self.entries.values()),
                0,
            )
            bf16_equiv = total_tokens * width * 2
            disk_bytes = self.total_bytes + self.generation_bytes
            return {
                "cache_dir": str(self.dir),
                "cache_dtype": self.cache_dtype,
                "num_entries": len(self.entries),
                "total_tokens": total_tokens,
                "generation_bytes": self.generation_bytes,
                "disk_bytes": disk_bytes,
                "disk_mb": round(disk_bytes / (1024**2), 2),
                "disk_gb": round(disk_bytes / (1024**3), 4),
                "bf16_equivalent_gb": round(bf16_equiv / (1024**3), 4),
                "compression_ratio": round(bf16_equiv / max(1, self.total_bytes), 2) if bf16_equiv else 1.0,
                "stem_l1_cache": self.l1_cache.stats(),
                "binding": self.binding,
            }


def _auto_pingpong_ram_limit_bytes() -> int:
    try:
        ram_gb = psutil.virtual_memory().total / (1024**3)
    except Exception:
        ram_gb = 32.0
    if ram_gb <= 36.0:
        return 256 << 20   # 256 MiB cap on 24/32 GB MacBooks
    if ram_gb <= 80.0:
        return 512 << 20   # 512 MiB cap on 64 GB machines
    return 2 << 30         # 2 GiB on >=96 GB machines


class LayerPingPongBuffer:
    """RAM-bounded BF16 (`2 B/elem`) + fast flat-binary disk-spill double buffer for layer-major prefix streaming."""

    def __init__(self, work_dir: str | Path, in_memory_max_bytes: int | None = None):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.in_memory_max_bytes = (
            _auto_pingpong_ram_limit_bytes() if in_memory_max_bytes is None else int(in_memory_max_bytes)
        )
        self._ram: dict[str, np.ndarray] = {}  # Stored in 2-byte uint16 BF16!
        self._shapes: dict[str, tuple[int, ...]] = {}
        self._disk_mode = False
        self._total_bytes = 0

    def write_u16(self, key: str, u16_arr: np.ndarray) -> None:
        u16 = np.ascontiguousarray(u16_arr, dtype=np.uint16)
        self._shapes[key] = tuple(int(d) for d in u16.shape)
        if not self._disk_mode and (self._total_bytes + u16.nbytes <= self.in_memory_max_bytes):
            old = self._ram.get(key)
            if old is not None:
                self._total_bytes -= old.nbytes
            self._ram[key] = u16
            self._total_bytes += u16.nbytes
            return
        if not self._disk_mode:
            self._disk_mode = True
            for k_mem, v_mem in list(self._ram.items()):
                self._save_u16(k_mem, v_mem)
            self._ram.clear()
            self._total_bytes = 0
        self._save_u16(key, u16)

    def write(self, key: str, arr: np.ndarray) -> None:
        u16 = arr if arr.dtype == np.uint16 else np.ascontiguousarray(f32_to_bf16_u16(arr))
        self.write_u16(key, u16)

    def _bin_path(self, key: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", key)
        if safe != key:
            safe = f"{safe[:48]}_{hashlib.sha256(key.encode()).hexdigest()[:16]}"
        return self.work_dir / f"{safe}.u16.bin"

    def _save_u16(self, key: str, u16: np.ndarray) -> None:
        self._shapes[key] = tuple(int(d) for d in u16.shape)
        self._bin_path(key).write_bytes(np.ascontiguousarray(u16, dtype=np.uint16).tobytes())

    def read_u16(self, key: str) -> np.ndarray:
        if not self._disk_mode and key in self._ram:
            return self._ram[key]
        shape = self._shapes[key]
        raw = self._bin_path(key).read_bytes()
        expected = int(math.prod(shape)) * 2
        if len(raw) != expected:
            raise RuntimeError(f"Corrupted ping-pong spill for {key!r}: {len(raw)} != {expected}")
        return np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()

    def read(self, key: str) -> np.ndarray:
        return bf16_u16_to_f32(self.read_u16(key))

    def cleanup(self) -> None:
        self._ram.clear()
        self._shapes.clear()
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)


def discover_caches(root_dir: str | Path) -> list[dict[str, Any]]:
    """Scan a workspace/runs directory for all `.lscache` / `binding.json` boundary caches."""
    root = Path(root_dir).expanduser()
    if not root.exists():
        return []
    found: list[dict[str, Any]] = []
    for bp in sorted(root.rglob("binding.json")):
        try:
            bdata = json.loads(bp.read_text())
            if bdata.get("format") != CACHE_FORMAT_VERSION:
                continue
            cdir = bp.parent
            idx_file = cdir / "index.json"
            idx_data = json.loads(idx_file.read_text()) if idx_file.is_file() else {}
            generation_bytes = sum(f.stat().st_size for f in (cdir / "generation-v1").glob("*.bin"))
            disk_b = sum(f.stat().st_size for f in cdir.glob("pack_*.bin")) + generation_bytes
            found.append(
                {
                    "cache_dir": str(cdir),
                    "cache_dtype": idx_data.get("cache_dtype", "unknown"),
                    "num_entries": idx_data.get("num_entries", 0),
                    "disk_bytes": disk_b,
                    "generation_bytes": generation_bytes,
                    "disk_mb": round(disk_b / (1024**2), 2),
                    "disk_gb": round(disk_b / (1024**3), 4),
                    "binding": bdata.get("binding", {}),
                }
            )
        except Exception:
            continue
    return found


def purge_cache_dir(cache_dir: str | Path) -> dict[str, Any]:
    """Safely verify and delete a LayerStream boundary cache directory."""
    cdir = Path(cache_dir).expanduser().resolve()
    bp = cdir / "binding.json"
    if not bp.is_file():
        raise ValueError(f"Refusing to delete {cdir}: missing LayerStream binding.json")
    bdata = json.loads(bp.read_text())
    if bdata.get("format") != CACHE_FORMAT_VERSION:
        raise ValueError(f"Refusing to delete {cdir}: unrecognized binding format")
    freed = sum(f.stat().st_size for f in cdir.rglob("*") if f.is_file())
    shutil.rmtree(cdir)
    return {"purged_dir": str(cdir), "freed_bytes": freed, "freed_gb": round(freed / (1024**3), 4)}
