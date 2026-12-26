"""Cross-Platform Zero-GPU CPU Acceleration Bridge (NEON/AVX2 `.lscache` Codec, C MoE Router, SME2/AMX LoRA `dW`)."""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import warnings
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC_C = _HERE / "cpu_accel.c"
_DEFAULT_BUILD_DIR = _HERE / "_build"
_BUILD_LOCK = threading.RLock()
_LIB_CACHE: ctypes.CDLL | None = None
_LIB_FAILED = False


def _resolve_writable_build_dir() -> Path:
    try:
        _DEFAULT_BUILD_DIR.mkdir(parents=True, exist_ok=True)
        if os.access(_DEFAULT_BUILD_DIR, os.W_OK):
            return _DEFAULT_BUILD_DIR
    except OSError:
        pass
    fallback = Path(tempfile.gettempdir()) / f"layerstream_cpu_accel_{os.getuid()}"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _linux_has_avx2() -> bool:
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    try:
        txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        return "avx2" in txt
    except OSError:
        return False


def compile_cpu_accel(*, force: bool = False) -> Path | None:
    """Atomically compile `cpu_accel.c` into an arch+content-hashed shared library on macOS or Linux."""
    if sys.platform not in ("darwin", "linux"):
        return None
    arch = platform.machine() or "generic"
    is_darwin = sys.platform == "darwin"
    ext = "dylib" if is_darwin else "so"
    avx2_tag = "_avx2" if (not is_darwin and _linux_has_avx2()) else ""
    src_bytes = _SRC_C.read_bytes()
    sha12 = hashlib.sha256(src_bytes + avx2_tag.encode()).hexdigest()[:12]
    build_dir = _resolve_writable_build_dir()
    target = build_dir / f"libcpu_accel_{sys.platform}_{arch}{avx2_tag}_{sha12}.{ext}"
    if target.is_file() and not force:
        return target

    with _BUILD_LOCK:
        if target.is_file() and not force:
            return target
        tmp = build_dir / f".libcpu_accel_{sys.platform}_{arch}_{sha12}.{os.getpid()}.{threading.get_ident()}.tmp.{ext}"
        if is_darwin:
            cmd = [
                "clang",
                "-arch",
                arch,
                "-O3",
                "-dynamiclib",
                "-std=c11",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-framework",
                "Accelerate",
                str(_SRC_C),
                "-o",
                str(tmp),
            ]
        else:
            cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
            if not cc:
                return None
            cmd = [
                cc,
                "-O3",
                "-shared",
                "-fPIC",
                "-std=c11",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-pthread",
                "-Wall",
                "-Wextra",
                *(["-mavx2"] if avx2_tag else []),
                str(_SRC_C),
                "-lm",
                "-o",
                str(tmp),
            ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(tmp, target)
            for old in build_dir.glob(f"libcpu_accel_{sys.platform}_{arch}*.{ext}"):
                if old != target:
                    try:
                        old.unlink()
                    except OSError:
                        pass
        finally:
            tmp.unlink(missing_ok=True)
    return target


def _get_lib() -> ctypes.CDLL | None:
    global _LIB_CACHE, _LIB_FAILED
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    if _LIB_FAILED or sys.platform not in ("darwin", "linux"):
        return None
    with _BUILD_LOCK:
        if _LIB_CACHE is not None:
            return _LIB_CACHE
        if _LIB_FAILED:
            return None
        try:
            shlib = compile_cpu_accel()
            if shlib is None:
                _LIB_FAILED = True
                return None
            lib = ctypes.CDLL(str(shlib))
        except (OSError, subprocess.SubprocessError) as exc:
            _LIB_FAILED = True
            warnings.warn(
                f"layerstream.cpu_accel native compile unavailable ({exc}); falling back to NumPy",
                RuntimeWarning,
                stacklevel=2,
            )
            return None

        u16_p = ctypes.POINTER(ctypes.c_uint16)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        f32_p = ctypes.POINTER(ctypes.c_float)

        lib.ls_host_memory_probe.argtypes = [u64_p, u64_p]
        lib.ls_host_memory_probe.restype = ctypes.c_int

        lib.ls_f32_to_bf16_u16.argtypes = [f32_p, u16_p, ctypes.c_size_t]
        lib.ls_f32_to_bf16_u16.restype = ctypes.c_int

        lib.ls_bf16_u16_to_f32.argtypes = [u16_p, f32_p, ctypes.c_size_t]
        lib.ls_bf16_u16_to_f32.restype = ctypes.c_int

        lib.ls_quant_fp8_from_f32.argtypes = [
            f32_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            u16_p,
            i8_p,
        ]
        lib.ls_quant_fp8_from_f32.restype = ctypes.c_int

        lib.ls_quant_int4_from_f32.argtypes = [
            f32_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            u16_p,
            u16_p,
            u8_p,
        ]
        lib.ls_quant_int4_from_f32.restype = ctypes.c_int

        lib.ls_dequant_fp8_to_bf16.argtypes = [
            u8_p,
            ctypes.c_int,
            i8_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            u16_p,
        ]
        lib.ls_dequant_fp8_to_bf16.restype = ctypes.c_int

        lib.ls_dequant_int4_to_bf16.argtypes = [
            u8_p,
            u8_p,
            ctypes.c_int,
            u8_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            u16_p,
        ]
        lib.ls_dequant_int4_to_bf16.restype = ctypes.c_int

        lib.ls_moe_counting_sort_prep_i32.argtypes = [
            i32_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            u32_p,
            u32_p,
            u32_p,
            u32_p,
            u8_p,
        ]
        lib.ls_moe_counting_sort_prep_i32.restype = ctypes.c_int

        lib.ls_moe_expert_slots_i32.argtypes = [
            i32_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            i32_p,
            i32_p,
            i32_p,
        ]
        lib.ls_moe_expert_slots_i32.restype = ctypes.c_int

        lib.ls_pagecache_warm_file.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.ls_pagecache_warm_file.restype = ctypes.c_int

        lib.ls_cblas_lora_dw_accum.argtypes = [
            f32_p,
            f32_p,
            f32_p,
            f32_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            f32_p,
            f32_p,
        ]
        lib.ls_cblas_lora_dw_accum.restype = ctypes.c_int

        _LIB_CACHE = lib
        return lib


def fast_host_memory_gb() -> tuple[float, float] | None:
    """Zero-subprocess `< 15 us` host VM probe returning `(available_gb, compressor_gb)`."""
    lib = _get_lib()
    if lib is None:
        return None
    avail = ctypes.c_uint64(0)
    comp = ctypes.c_uint64(0)
    rc = lib.ls_host_memory_probe(ctypes.byref(avail), ctypes.byref(comp))
    if rc != 0:
        return None
    gib = float(1024**3)
    return float(avail.value) / gib, float(comp.value) / gib


def is_neon_codec_enabled() -> bool:
    """Enabled by default (`1`) on macOS & Linux; set `LAYERSTREAM_NEON_CODEC=0` to force pure NumPy."""
    raw = os.environ.get("LAYERSTREAM_NEON_CODEC", "1").strip().lower()
    return raw not in ("0", "false", "no", "off") and (_get_lib() is not None)


def neon_f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    lib = _get_lib()
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    out = np.empty(f32.shape, dtype=np.uint16)
    if f32.size == 0:
        return out
    if lib is None:
        from ..shards import _numpy_f32_to_bf16_u16

        return _numpy_f32_to_bf16_u16(f32)
    rc = lib.ls_f32_to_bf16_u16(
        f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        f32.size,
    )
    if rc != 0:
        raise RuntimeError(f"ls_f32_to_bf16_u16 failed with rc={rc}")
    return out


def neon_bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    lib = _get_lib()
    src = np.ascontiguousarray(u16, dtype=np.uint16)
    out = np.empty(src.shape, dtype=np.float32)
    if src.size == 0:
        return out
    if lib is None:
        from ..shards import _numpy_bf16_u16_to_f32

        return _numpy_bf16_u16_to_f32(src)
    rc = lib.ls_bf16_u16_to_f32(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        src.size,
    )
    if rc != 0:
        raise RuntimeError(f"ls_bf16_u16_to_f32 failed with rc={rc}")
    return out


def neon_quantize_activation_block(
    hidden_f32: np.ndarray,
    mode: str = "fp8",
    group_size: int = 32,
) -> tuple[bytes, dict[str, Any]] | None:
    """Single-pass C11+SIMD `.lscache` quantizer (`0`-bit-diff identical to `quantize_activation_block`)."""
    lib = _get_lib()
    if lib is None:
        return None
    f32 = np.ascontiguousarray(hidden_f32, dtype=np.float32)
    if f32.ndim < 2:
        raise ValueError(f"Boundary hidden state must be >=2D [seq_len, ...], got {f32.shape}")
    shape = [int(d) for d in f32.shape]
    total_elems = int(f32.size)

    if mode == "bf16":
        out_u16 = np.empty(total_elems, dtype=np.uint16)
        if total_elems > 0:
            rc = lib.ls_f32_to_bf16_u16(
                f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                total_elems,
            )
            if rc != 0:
                raise RuntimeError(f"ls_f32_to_bf16_u16 failed with rc={rc}")
        return out_u16.tobytes(), {"mode": "bf16", "shape": shape, "group_size": 0, "pad": 0}

    gs = int(group_size)
    if gs <= 0:
        raise ValueError(f"group_size must be positive, got {gs}")
    pad = (-total_elems) % gs
    num_groups = (total_elems + pad) // gs

    if mode == "fp8":
        scale_bytes = num_groups * 2
        q_bytes = num_groups * gs
        buf = np.empty(scale_bytes + q_bytes, dtype=np.uint8)
        if total_elems > 0:
            scales_view = buf[:scale_bytes].view(np.uint16)
            q_view = buf[scale_bytes:].view(np.int8)
            rc = lib.ls_quant_fp8_from_f32(
                f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                total_elems,
                num_groups,
                gs,
                scales_view.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                q_view.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            )
            if rc != 0:
                raise RuntimeError(f"ls_quant_fp8_from_f32 failed with rc={rc}")
        return buf.tobytes(), {
            "mode": "fp8",
            "scale_dtype": "bf16",
            "shape": shape,
            "group_size": gs,
            "num_groups": int(num_groups),
            "pad": int(pad),
        }

    if mode == "int4":
        if gs % 2 != 0:
            raise ValueError("int4 group_size must be even")
        scale_bytes = num_groups * 2
        packed_bytes = num_groups * (gs // 2)
        buf = np.empty(2 * scale_bytes + packed_bytes, dtype=np.uint8)
        if total_elems > 0:
            scales_view = buf[:scale_bytes].view(np.uint16)
            zeros_view = buf[scale_bytes : 2 * scale_bytes].view(np.uint16)
            packed_view = buf[2 * scale_bytes :]
            rc = lib.ls_quant_int4_from_f32(
                f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                total_elems,
                num_groups,
                gs,
                scales_view.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                zeros_view.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                packed_view.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            if rc != 0:
                raise RuntimeError(f"ls_quant_int4_from_f32 failed with rc={rc}")
        return buf.tobytes(), {
            "mode": "int4",
            "scale_dtype": "bf16",
            "shape": shape,
            "group_size": gs,
            "num_groups": int(num_groups),
            "pad": int(pad),
        }

    raise ValueError(f"Unknown boundary cache mode: {mode!r}")


def neon_dequantize_to_bf16_u16(raw_bytes: bytes | memoryview, meta: dict[str, Any]) -> np.ndarray:
    """Directly unpack `.lscache` `bf16` / `fp8` / `int4` bytes into `uint16` BF16 (Fixes CRITICAL-3 & LOW-1)."""
    mode = meta["mode"]
    shape = tuple(int(d) for d in meta["shape"])
    if any(d < 0 for d in shape):
        raise ValueError(f"Invalid negative dimension in shape {shape}")
    total_elems = int(math.prod(shape))
    mv = memoryview(raw_bytes).cast("B")

    if mode == "bf16":
        if mv.nbytes < total_elems * 2:
            raise ValueError(f"Truncated bf16 cache payload: {mv.nbytes} < {total_elems * 2}")
        if total_elems == 0:
            return np.empty(shape, dtype=np.uint16)
        raw_u8 = np.frombuffer(mv, dtype=np.uint8, count=total_elems * 2).copy()
        return raw_u8.view(np.uint16).reshape(shape)

    if total_elems == 0:
        return np.empty(shape, dtype=np.uint16)

    gs = int(meta["group_size"])
    num_groups = int(meta["num_groups"])
    if gs <= 0 or num_groups <= 0 or num_groups * gs < total_elems:
        raise ValueError(
            f"Invalid boundary cache group geometry: num_groups={num_groups}, group_size={gs}, total_elems={total_elems}"
        )

    lib = _get_lib()
    if lib is None:
        from ..quant_cache import dequantize_activation_block
        from ..shards import _numpy_f32_to_bf16_u16

        return _numpy_f32_to_bf16_u16(dequantize_activation_block(mv, meta))

    sc_is_bf16 = 1 if str(meta.get("scale_dtype", "fp16")) == "bf16" else 0
    scale_bytes = num_groups * 2
    out = np.empty(total_elems, dtype=np.uint16)

    if mode == "fp8":
        need = scale_bytes + num_groups * gs
        if mv.nbytes < need:
            raise ValueError(f"Truncated fp8 cache payload: {mv.nbytes} < {need}")
        scales_u8 = np.frombuffer(mv[:scale_bytes], dtype=np.uint8)
        q_arr = np.frombuffer(mv[scale_bytes:need], dtype=np.int8)
        rc = lib.ls_dequant_fp8_to_bf16(
            scales_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sc_is_bf16,
            q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            num_groups,
            gs,
            total_elems,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != 0:
            raise RuntimeError(f"ls_dequant_fp8_to_bf16 failed with rc={rc}")
        return out.reshape(shape)

    if mode == "int4":
        if gs % 2 != 0:
            raise ValueError(f"int4 group_size must be even, got {gs}")
        packed_len = num_groups * (gs // 2)
        need = 2 * scale_bytes + packed_len
        if mv.nbytes < need:
            raise ValueError(f"Truncated int4 cache payload: {mv.nbytes} < {need}")
        scales_u8 = np.frombuffer(mv[:scale_bytes], dtype=np.uint8)
        zeros_u8 = np.frombuffer(mv[scale_bytes : 2 * scale_bytes], dtype=np.uint8)
        packed_arr = np.frombuffer(mv[2 * scale_bytes : need], dtype=np.uint8)
        rc = lib.ls_dequant_int4_to_bf16(
            scales_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            zeros_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sc_is_bf16,
            packed_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            num_groups,
            gs,
            total_elems,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != 0:
            raise RuntimeError(f"ls_dequant_int4_to_bf16 failed with rc={rc}")
        return out.reshape(shape)

    raise ValueError(f"Unknown boundary cache mode: {mode!r}")


class BoundaryCachePrefetcher:
    """RAM-bounded 1-slot background lookahead unpacker for `PackedBoundaryCache.get_bf16_u16`."""

    def __init__(self, cache: Any, keys: Iterable[str]):
        self._cache = cache
        self._keys = list(keys)
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="ls-neon-prefetch")
            if len(self._keys) > 1
            else None
        )
        self._idx = 0
        self._inflight: tuple[int, str, Future[np.ndarray]] | None = None
        if self._pool is not None and self._keys:
            self._submit(0)

    def _submit(self, idx: int) -> None:
        if self._pool is not None and 0 <= idx < len(self._keys):
            key = self._keys[idx]
            self._inflight = (idx, key, self._pool.submit(self._cache.get_bf16_u16, key))

    def next_u16(self, expected_key: str) -> np.ndarray:
        cur = self._idx
        self._idx += 1
        out: np.ndarray | None = None
        if self._inflight is not None:
            f_idx, f_key, fut = self._inflight
            self._inflight = None
            if f_idx == cur and f_key == expected_key:
                out = fut.result()
            else:
                try:
                    fut.result()
                except Exception:
                    pass
        if self._pool is not None and self._idx < len(self._keys):
            self._submit(self._idx)
        if out is None:
            out = self._cache.get_bf16_u16(expected_key)
        return out

    def close(self) -> None:
        if self._inflight is not None:
            _, _, fut = self._inflight
            self._inflight = None
            fut.cancel()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def __enter__(self) -> BoundaryCachePrefetcher:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _check_i32_router_array(idx_np: np.ndarray) -> np.ndarray:
    raw = np.asarray(idx_np)
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D [len, k_top] router indices, got {raw.shape}")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"Expected integer router indices, got {raw.dtype}")
    if raw.size > 0 and raw.dtype != np.int32:
        if int(raw.min()) < -0x80000000 or int(raw.max()) > 0x7FFFFFFF:
            raise ValueError("Router index exceeds int32 range")
    return np.ascontiguousarray(raw, dtype=np.int32)


def moe_counting_sort_prep_np(
    idx_np: np.ndarray, n_exp: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """O(N + E) C counting-sort producing `(sorted_e, tok_of, order, inv_order, valid_bool)`."""
    n_exp_i = int(n_exp)
    if n_exp_i <= 0 or n_exp_i > 0x7FFFFFFF:
        raise ValueError(f"Invalid n_exp={n_exp_i}")
    arr = _check_i32_router_array(idx_np)
    c_len, k_top = int(arr.shape[0]), int(arr.shape[1])
    if k_top <= 0:
        raise ValueError(f"Expected k_top > 0, got {k_top}")
    total = c_len * k_top
    if total > 0xFFFFFFFF:
        raise ValueError(f"Total routed slots {total} exceeds uint32 limit")
    sorted_e = np.empty(total, dtype=np.uint32)
    tok_of = np.empty(total, dtype=np.uint32)
    order = np.empty(total, dtype=np.uint32)
    inv_order = np.empty(total, dtype=np.uint32)
    valid_u8 = np.empty((c_len, k_top), dtype=np.uint8)
    if total == 0:
        return sorted_e, tok_of, order, inv_order, valid_u8.view(np.bool_)

    lib = _get_lib()
    if lib is None:
        valid = arr >= 0
        if np.any(arr >= n_exp_i):
            raise ValueError(f"Router index >= n_exp ({n_exp_i})")
        flat_e = np.where(valid, arr, 0).astype(np.uint32).reshape(-1)
        ord_i = np.argsort(flat_e, kind="stable").astype(np.uint32)
        inv_i = np.empty_like(ord_i)
        inv_i[ord_i] = np.arange(total, dtype=np.uint32)
        return flat_e[ord_i], (ord_i // np.uint32(k_top)), ord_i, inv_i, valid

    rc = lib.ls_moe_counting_sort_prep_i32(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        c_len,
        k_top,
        n_exp_i,
        sorted_e.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        tok_of.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        order.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        inv_order.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        valid_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    if rc != 0:
        raise ValueError(f"ls_moe_counting_sort_prep_i32 failed with rc={rc} (n_exp={n_exp_i})")
    return sorted_e, tok_of, order, inv_order, valid_u8.view(np.bool_)


def moe_expert_slots_np(idx_np: np.ndarray, n_exp: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """O(N + E) C counting-sort replacement for `exl3_mlx.block.expert_slots(idx_np, n_exp)`."""
    n_exp_i = int(n_exp)
    if n_exp_i <= 0 or n_exp_i > 0x7FFFFFFF:
        raise ValueError(f"Invalid n_exp={n_exp_i}")
    arr = _check_i32_router_array(idx_np)
    s_len, k_top = int(arr.shape[0]), int(arr.shape[1])
    total = s_len * k_top
    if total > 0x7FFFFFFF:
        raise ValueError(f"Total routed slots {total} exceeds int32 limit")
    lib = _get_lib()
    if lib is None or total == 0:
        if total > 0 and np.any(arr >= n_exp_i):
            raise ValueError(f"Router index >= n_exp ({n_exp_i})")
        t, j = np.nonzero(arr >= 0)
        e = arr[t, j]
        order = np.lexsort((t, e))
        e, t, j = e[order], t[order], j[order]
        b = np.searchsorted(e, np.arange(n_exp_i + 1))
        return [(t[b[k] : b[k + 1]], j[b[k] : b[k + 1]]) for k in range(n_exp_i)]

    toks = np.empty(total, dtype=np.int32)
    slots = np.empty(total, dtype=np.int32)
    offsets = np.empty(n_exp_i + 1, dtype=np.int32)
    rc = lib.ls_moe_expert_slots_i32(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        s_len,
        k_top,
        n_exp_i,
        toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        slots.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise ValueError(f"ls_moe_expert_slots_i32 failed with rc={rc} (n_exp={n_exp_i})")
    return [(toks[offsets[k] : offsets[k + 1]], slots[offsets[k] : offsets[k + 1]]) for k in range(n_exp_i)]


def warm_file_pagecache(path: str | Path, max_bytes: int = 0) -> int:
    """Warm clean file pages into OS Page Cache / Unified Buffer Cache (`0 B` wired VRAM)."""
    p = os.fsencode(os.fspath(path))
    lib = _get_lib()
    if lib is None:
        if not Path(path).is_file():
            return -3
        with open(path, "rb") as f:
            rem = max_bytes if max_bytes > 0 else (1 << 60)
            while rem > 0:
                buf = f.read(min(1 << 20, rem))
                if not buf:
                    break
                rem -= len(buf)
        return 0
    return int(lib.ls_pagecache_warm_file(p, max(0, int(max_bytes))))


def cblas_lora_dw_accum_np(
    x_f32: np.ndarray,
    z_f32: np.ndarray,
    dy_f32: np.ndarray,
    dy_b_f32: np.ndarray,
    scale: float,
    da_acc: np.ndarray,
    db_acc: np.ndarray,
) -> None:
    """Accumulate FP32 LoRA `(dA, dB)` outer products (Fixes CRITICAL-2)."""
    if x_f32.ndim != 2 or z_f32.ndim != 2 or dy_f32.ndim != 2 or dy_b_f32.ndim != 2:
        raise ValueError("LoRA dW inputs must all be 2D arrays")
    if da_acc.ndim != 2 or db_acc.ndim != 2:
        raise ValueError("LoRA dW accumulators must be 2D arrays")
    for name, acc in (("da_acc", da_acc), ("db_acc", db_acc)):
        if acc.dtype != np.float32 or not acc.flags.c_contiguous or not acc.flags.writeable:
            raise ValueError(f"{name} must be a writeable C-contiguous float32 ndarray")
    if np.shares_memory(da_acc, db_acc):
        raise ValueError("da_acc and db_acc must not alias memory")

    c_len = int(x_f32.shape[0])
    d_in = int(x_f32.shape[1])
    rank = int(z_f32.shape[1])
    d_out = int(dy_f32.shape[1])
    if z_f32.shape != (c_len, rank) or dy_f32.shape != (c_len, d_out) or dy_b_f32.shape != (c_len, rank):
        raise ValueError(
            f"LoRA dW shape mismatch: x={x_f32.shape}, z={z_f32.shape}, dy={dy_f32.shape}, dy_b={dy_b_f32.shape}"
        )
    if da_acc.shape != (d_in, rank) or db_acc.shape != (rank, d_out):
        raise ValueError("Accumulator shape mismatch: da={da_acc.shape}, db={db_acc.shape}")
    if max(c_len, d_in, d_out, rank) > 0x7FFFFFFF:
        raise ValueError("LoRA dW dimensions exceed int32 BLAS limit")
    if not math.isfinite(float(scale)):
        raise ValueError(f"Non-finite LoRA scale: {scale}")
    if c_len == 0 or scale == 0.0:
        return

    x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
    z_c = np.ascontiguousarray(z_f32, dtype=np.float32)
    dy_c = np.ascontiguousarray(dy_f32, dtype=np.float32)
    dyb_c = np.ascontiguousarray(dy_b_f32, dtype=np.float32)

    lib = _get_lib()
    if lib is None:
        da_acc += np.float32(scale) * (x_c.T @ dyb_c)
        db_acc += np.float32(scale) * (z_c.T @ dy_c)
        return

    rc = lib.ls_cblas_lora_dw_accum(
        x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        z_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        dy_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        dyb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        c_len,
        d_in,
        d_out,
        rank,
        ctypes.c_float(float(scale)),
        da_acc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        db_acc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"ls_cblas_lora_dw_accum failed with rc={rc}")
