"""Python ctypes wrapper and thread-safe atomic compiler for `ane_bridge.m`."""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ANE_MODE_FP16 = 0
ANE_MODE_W8 = 1

ANE_BACKEND_NONE = 0
ANE_BACKEND_HW = 1
ANE_BACKEND_AMX = 2

_INT32_MAX = (1 << 31) - 1
_FLT32_MAX = 3.402823466e38

BACKEND_NAMES = {
    ANE_BACKEND_NONE: "none",
    ANE_BACKEND_HW: "ane_hw",
    ANE_BACKEND_AMX: "amx_fallback",
}


class _CDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("has_ane", ctypes.c_int32),
        ("num_anes", ctypes.c_int32),
        ("num_ane_cores", ctypes.c_int32),
        ("compile_count", ctypes.c_int32),
        ("arch", ctypes.c_char * 32),
        ("product", ctypes.c_char * 64),
        ("build", ctypes.c_char * 32),
    ]


@dataclass(frozen=True)
class ANEDeviceInfo:
    has_ane: bool
    num_anes: int
    num_ane_cores: int
    compile_count: int
    arch: str
    product: str
    build: str
    native_supported: bool


_LIB_CACHE: ctypes.CDLL | None = None
_BUILD_LOCK = threading.Lock()


def _source_path() -> Path:
    return Path(__file__).resolve().parent / "ane_bridge.m"


def _default_build_dir() -> Path:
    override = os.environ.get("LAYERSTREAM_ANE_BUILD_DIR", "").strip()
    if override:
        p = Path(override).expanduser().resolve()
    else:
        p = Path(__file__).resolve().parent / "_build"
    p.mkdir(parents=True, exist_ok=True)
    return p


def compile_ane_bridge(*, force: bool = False) -> Path | None:
    """Compile `ane_bridge.m` into `libane_bridge_<sha12>.dylib` on macOS arm64.

    Thread-safe and multi-process-safe via `_BUILD_LOCK` + PID/TID-scoped temp output.
    Returns None on non-macOS platforms.
    """
    if platform.system().lower() != "darwin":
        return None
    src = _source_path()
    if not src.is_file():
        raise FileNotFoundError(f"Missing ANE Objective-C bridge source: {src}")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    build_dir = _default_build_dir()
    out_dylib = build_dir / f"libane_bridge_{digest}.dylib"

    with _BUILD_LOCK:
        if out_dylib.is_file() and not force:
            return out_dylib
        tid = threading.get_ident()
        tmp_dylib = build_dir / f".libane_bridge_{digest}.tmp.{os.getpid()}.{tid}.dylib"
        cmd = [
            "clang",
            "-O3",
            "-dynamiclib",
            "-fobjc-arc",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            str(src),
            "-framework",
            "Foundation",
            "-framework",
            "CoreFoundation",
            "-framework",
            "IOSurface",
            "-framework",
            "Accelerate",
            "-o",
            str(tmp_dylib),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)
            os.replace(tmp_dylib, out_dylib)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Failed to compile ane_bridge.m (rc={exc.returncode}):\n{exc.stderr}") from exc
        finally:
            tmp_dylib.unlink(missing_ok=True)
    return out_dylib


def load_bridge_lib() -> ctypes.CDLL | None:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    dylib = compile_ane_bridge()
    if dylib is None:
        return None
    with _BUILD_LOCK:
        if _LIB_CACHE is not None:
            return _LIB_CACHE
        lib = ctypes.CDLL(str(dylib))
        lib.ane_query_device_info.argtypes = [ctypes.POINTER(_CDeviceInfo)]
        lib.ane_query_device_info.restype = None

        lib.ane_get_compile_count.argtypes = []
        lib.ane_get_compile_count.restype = ctypes.c_int32

        lib.ane_tile_create.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.ane_tile_create.restype = ctypes.c_void_p

        lib.ane_tile_backend.argtypes = [ctypes.c_void_p]
        lib.ane_tile_backend.restype = ctypes.c_int32

        lib.ane_tile_last_error.argtypes = [ctypes.c_void_p]
        lib.ane_tile_last_error.restype = ctypes.c_char_p

        lib.ane_tile_get_effective_row.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ane_tile_get_effective_row.restype = ctypes.c_int32

        lib.ane_tile_get_effective_matrix.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ane_tile_get_effective_matrix.restype = ctypes.c_int32

        lib.ane_tile_eval.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_double,
        ]
        lib.ane_tile_eval.restype = ctypes.c_int32

        lib.ane_tile_destroy.argtypes = [ctypes.c_void_p]
        lib.ane_tile_destroy.restype = None

        _LIB_CACHE = lib
    return _LIB_CACHE


def ane_device_info() -> ANEDeviceInfo:
    lib = load_bridge_lib()
    if lib is None:
        return ANEDeviceInfo(
            has_ane=False,
            num_anes=0,
            num_ane_cores=0,
            compile_count=0,
            arch=platform.machine(),
            product=platform.system(),
            build="",
            native_supported=False,
        )
    raw = _CDeviceInfo()
    lib.ane_query_device_info(ctypes.byref(raw))
    return ANEDeviceInfo(
        has_ane=bool(raw.has_ane),
        num_anes=int(raw.num_anes),
        num_ane_cores=int(raw.num_ane_cores),
        compile_count=int(raw.compile_count),
        arch=raw.arch.decode("utf-8", errors="replace"),
        product=raw.product.decode("utf-8", errors="replace"),
        build=raw.build.decode("utf-8", errors="replace"),
        native_supported=True,
    )


class ANELinearTile:
    """Single SRAM-sized linear projection `y = extra_scale * (x @ W^T)` backed by ANE 1x1 conv or AMX."""

    def __init__(
        self,
        weight_out_in: np.ndarray,
        *,
        mode: int = ANE_MODE_FP16,
        die_hint: int = -1,
        max_compiles: int = 90,
        force_amx: bool = False,
    ):
        w = np.ascontiguousarray(weight_out_in, dtype=np.float32)
        if (
            w.ndim != 2
            or not (1 <= w.shape[0] <= _INT32_MAX)
            or not (1 <= w.shape[1] <= _INT32_MAX)
        ):
            raise ValueError(f"Expected 2D int32-bounded weight matrix, got {w.shape}")
        if not np.isfinite(w).all():
            raise ValueError("Non-finite weights passed to ANELinearTile")
        self.c_out, self.c_in = int(w.shape[0]), int(w.shape[1])
        self._lock = threading.Lock()
        self._lib = load_bridge_lib()
        self._handle: int | None = None
        self._np_fallback: np.ndarray | None = None
        self.mode = int(mode)

        if self._lib is None:
            max_l2 = float(np.max(np.linalg.norm(w.astype(np.float64), axis=1)))
            raw_s = max_l2 / 16.0
            s_tile = float(2.0 ** -23) if raw_s < 1e-7 else float(2.0 ** math.ceil(math.log2(raw_s)))
            if self.mode == ANE_MODE_W8:
                w_norm = w.astype(np.float64) / s_tile
                sc = np.maximum(np.max(np.abs(w_norm), axis=1) / 127.0, 1e-3).astype(np.float16).astype(np.float64)
                q = np.clip(np.rint(w_norm / sc[:, None]), -127, 127)
                deq = (q * sc[:, None]).astype(np.float16).astype(np.float64) * s_tile
                self._np_fallback = deq.astype(np.float32)
            else:
                self._np_fallback = ((w.astype(np.float64) / s_tile).astype(np.float16).astype(np.float64) * s_tile).astype(
                    np.float32
                )
            self._backend_code = ANE_BACKEND_AMX
            return

        ptr = w.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        handle = self._lib.ane_tile_create(
            ptr,
            self.c_out,
            self.c_in,
            self.mode,
            int(die_hint),
            int(max_compiles),
            1 if force_amx else 0,
        )
        if not handle:
            raise RuntimeError("ane_tile_create returned NULL")
        self._handle = int(handle)
        self._backend_code = int(self._lib.ane_tile_backend(ctypes.c_void_p(self._handle)))

    @property
    def backend(self) -> str:
        return BACKEND_NAMES.get(self._backend_code, "unknown")

    @property
    def last_error(self) -> str:
        with self._lock:
            if self._lib is None or not self._handle:
                return ""
            raw = self._lib.ane_tile_last_error(ctypes.c_void_p(self._handle))
            return raw.decode("utf-8", errors="replace") if raw else ""

    def effective_row(self, row_idx: int) -> np.ndarray:
        if not (0 <= int(row_idx) < self.c_out):
            raise IndexError(f"row_idx {row_idx} outside [0, {self.c_out})")
        with self._lock:
            if self._np_fallback is not None:
                return self._np_fallback[int(row_idx)].copy()
            if not self._handle or self._lib is None:
                raise RuntimeError("ANELinearTile is closed")
            out = np.empty(self.c_in, dtype=np.float32)
            rc = self._lib.ane_tile_get_effective_row(
                ctypes.c_void_p(self._handle),
                int(row_idx),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise RuntimeError(f"ane_tile_get_effective_row failed rc={rc}")
            return out

    def effective_matrix(self) -> np.ndarray:
        with self._lock:
            if self._np_fallback is not None:
                return self._np_fallback.copy()
            if not self._handle or self._lib is None:
                raise RuntimeError("ANELinearTile is closed")
            out = np.empty((self.c_out, self.c_in), dtype=np.float32)
            rc = self._lib.ane_tile_get_effective_matrix(
                ctypes.c_void_p(self._handle),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise RuntimeError(f"ane_tile_get_effective_matrix failed rc={rc}")
            return out

    def eval(self, x: np.ndarray, *, scale: float = 1.0) -> np.ndarray:
        x_f32 = np.ascontiguousarray(x, dtype=np.float32)
        if (
            x_f32.ndim != 2
            or x_f32.shape[1] != self.c_in
            or not (1 <= x_f32.shape[0] <= (_INT32_MAX - 64))
        ):
            raise ValueError(f"Expected input [1..INT32_MAX-64, {self.c_in}], got {x_f32.shape}")
        sc = float(scale)
        if not math.isfinite(sc) or abs(sc) > _FLT32_MAX or not np.isfinite(x_f32).all():
            raise ValueError("Non-finite or out-of-FP32-range input/scale passed to ANELinearTile.eval")
        n_rows = int(x_f32.shape[0])
        with self._lock:
            if self._np_fallback is not None:
                return ((x_f32.astype(np.float64) @ self._np_fallback.T.astype(np.float64)) * sc).astype(np.float32)
            if not self._handle or self._lib is None:
                raise RuntimeError("ANELinearTile is closed")
            y = np.empty((n_rows, self.c_out), dtype=np.float32)
            rc = self._lib.ane_tile_eval(
                ctypes.c_void_p(self._handle),
                x_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_rows,
                sc,
            )
            if rc < 0:
                raise RuntimeError(f"ane_tile_eval failed rc={rc}")
            self._backend_code = int(rc)
            return y

    def close(self) -> None:
        with self._lock:
            h, lib = self._handle, self._lib
            self._handle = None
            self._np_fallback = None
            if h and lib is not None:
                lib.ane_tile_destroy(ctypes.c_void_p(h))

    def __enter__(self) -> ANELinearTile:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
