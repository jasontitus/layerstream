"""Sharded multi-worker ANE Vocabulary Head & Tiled Linear Runtime (`ANEVocabHeadPool`).

Streams and coalesces weights one tile at a time (zero multi-GB FP32 memory spikes), shards tiles across
isolated zero-Metal worker subprocesses (keeping per-process ANE compile counts <= 72, isolating TMPDIRs,
preventing stderr pipe deadlocks, and lighting up dual ANE dies on Ultra chips), and merges partial
reductions in exact FP64.
"""

from __future__ import annotations

import atexit
import math
import mmap
import os
import subprocess
import sys
import tempfile
import threading
import weakref
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .bridge import compile_ane_bridge
from .ipc_worker import read_json_frame, write_json_frame


def _align64(n: int) -> int:
    return (int(n) + 63) & ~63


@dataclass(frozen=True)
class ANETeacherOutput:
    top_ids: np.ndarray            # [N, K] int32
    top_logprobs: np.ndarray       # [N, K] float32
    lse: np.ndarray                # [N] float64
    gathered_logprobs: np.ndarray | None  # [N, G] float32 if gather_ids supplied
    hw_tiles: int
    amx_tiles: int


@dataclass(frozen=True)
class ANEHeadGradOutput:
    loss_sum: float                # float64 sum of CE losses across N supervised tokens
    dx: np.ndarray                 # [N, H] float32 hidden-state cotangent
    hw_tiles: int
    amx_tiles: int


class _WorkerClient:
    def __init__(
        self,
        *,
        worker_idx: int,
        shm_size: int,
        die_hint: int,
        max_compiles: int,
        force_amx: bool,
    ):
        self.worker_idx = int(worker_idx)
        self.shm_size = _align64(max(65536, int(shm_size)))
        self._closed = False
        self._shm_file: Any = None
        self._stderr_file: Any = None
        self._worker_tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self.mm: mmap.mmap | None = None
        self._cmd_w: int | None = None
        self._resp_r: int | None = None
        self._life_w: int | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self.device_hello: dict[str, Any] = {}

        cmd_r = resp_w = life_r = None
        try:
            self._shm_file = tempfile.TemporaryFile()
            self._shm_file.truncate(self.shm_size)
            shm_fd = self._shm_file.fileno()
            self.mm = mmap.mmap(shm_fd, self.shm_size, access=mmap.ACCESS_WRITE)

            # Unlinked file-backed stderr (fixes C2.1: zero 64 KB pipe buffer deadlock, zero SIGKILL disk leak)
            self._stderr_file = tempfile.TemporaryFile()
            # Private TMPDIR per worker subprocess (fixes C3.1: zero hexId collisions across workers/processes)
            self._worker_tmpdir = tempfile.TemporaryDirectory(prefix="ls_ane_")

            cmd_r, cmd_w = os.pipe()
            self._cmd_w = cmd_w
            resp_r, resp_w = os.pipe()
            self._resp_r = resp_r
            life_r, life_w = os.pipe()
            self._life_w = life_w

            src_root = str(Path(__file__).resolve().parents[2])
            env = dict(os.environ)
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{src_root}:{existing_pp}" if existing_pp else src_root
            env["TMPDIR"] = self._worker_tmpdir.name
            env["LAYERSTREAM_WORKER_PRIVATE_TMPDIR"] = self._worker_tmpdir.name

            cmd = [
                sys.executable,
                "-m",
                "layerstream.ane.ipc_worker",
                "--shm-fd",
                str(shm_fd),
                "--shm-size",
                str(self.shm_size),
                "--cmd-fd",
                str(cmd_r),
                "--resp-fd",
                str(resp_w),
                "--lifeline-fd",
                str(life_r),
                "--die-hint",
                str(int(die_hint)),
                "--max-compiles",
                str(int(max_compiles)),
            ]
            if force_amx:
                cmd.append("--force-amx")

            self.proc = subprocess.Popen(
                cmd,
                env=env,
                pass_fds=(shm_fd, cmd_r, resp_w, life_r),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_file,
                close_fds=True,
            )
            # Close child-only pipe ends in parent immediately
            for fd_name, fd_val in (("cmd_r", cmd_r), ("resp_w", resp_w), ("life_r", life_r)):
                if fd_val is not None:
                    os.close(fd_val)
                    if fd_name == "cmd_r":
                        cmd_r = None
                    elif fd_name == "resp_w":
                        resp_w = None
                    else:
                        life_r = None

            hello = read_json_frame(self._resp_r, timeout_s=15.0)
            if not hello or not hello.get("ok"):
                raise RuntimeError(f"ANE worker #{worker_idx} failed handshake: {hello!r} {self._read_stderr_tail()}")
            self.device_hello = hello
        except BaseException:
            for fd_val in (cmd_r, resp_w, life_r):
                if fd_val is not None:
                    try:
                        os.close(fd_val)
                    except OSError:
                        pass
            self.close()
            raise

    def _read_stderr_tail(self, max_bytes: int = 8192) -> str:
        if self._stderr_file is None:
            return ""
        try:
            self._stderr_file.flush()
            self._stderr_file.seek(0, os.SEEK_END)
            sz = self._stderr_file.tell()
            self._stderr_file.seek(max(0, sz - max_bytes), os.SEEK_SET)
            return self._stderr_file.read().decode("utf-8", errors="replace")
        except Exception:
            return ""

    def request(self, msg: dict[str, Any], *, timeout_s: float = 120.0) -> dict[str, Any]:
        if self._closed or self._cmd_w is None or self._resp_r is None:
            raise RuntimeError(f"ANE worker #{self.worker_idx} is closed")
        write_json_frame(self._cmd_w, msg)
        resp = read_json_frame(self._resp_r, timeout_s=timeout_s)
        if resp is None:
            raise RuntimeError(f"ANE worker #{self.worker_idx} exited unexpectedly: {self._read_stderr_tail()}")
        if not resp.get("ok"):
            raise RuntimeError(f"ANE worker #{self.worker_idx} error: {resp.get('error')}")
        return resp

    def write_array(self, offset: int, arr: np.ndarray) -> int:
        if self.mm is None:
            raise RuntimeError(f"ANE worker #{self.worker_idx} SHM is closed")
        c = np.ascontiguousarray(arr)
        end = offset + c.nbytes
        if offset < 0 or end > self.shm_size:
            raise ValueError(f"SHM write overflow: {end} > {self.shm_size}")
        view = np.ndarray(shape=c.shape, dtype=c.dtype, buffer=self.mm, offset=offset)
        view[:] = c
        return _align64(end)

    def read_array(self, offset: int, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        if self.mm is None:
            raise RuntimeError(f"ANE worker #{self.worker_idx} SHM is closed")
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        if offset < 0 or offset + nbytes > self.shm_size:
            raise ValueError(f"SHM read overflow: {offset + nbytes} > {self.shm_size}")
        return np.ndarray(shape=shape, dtype=dt, buffer=self.mm, offset=offset).copy()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # 1. Non-hanging bounded graceful shutdown attempt (fixes C2.3: never block untimed on wedged worker!)
        if self.proc is not None and self.proc.poll() is None and self._cmd_w is not None and self._resp_r is not None:
            try:
                write_json_frame(self._cmd_w, {"op": "shutdown"})
                read_json_frame(self._resp_r, timeout_s=0.4)
            except Exception:
                pass
        # 2. Close write-side pipes (`_cmd_w`, `_life_w`) first so worker sees EOF immediately
        for fd_attr in ("_cmd_w", "_life_w"):
            fd = getattr(self, fd_attr, None)
            if fd is not None:
                setattr(self, fd_attr, None)
                try:
                    os.close(fd)
                except OSError:
                    pass
        # 3. Terminate/kill worker process BEFORE closing `_resp_r` and `self.mm`
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
                except Exception:
                    pass
        if self._resp_r is not None:
            fd_r = self._resp_r
            self._resp_r = None
            try:
                os.close(fd_r)
            except OSError:
                pass
        if self.mm is not None:
            try:
                self.mm.close()
            except Exception:
                pass
            self.mm = None
        for f_attr in ("_shm_file", "_stderr_file"):
            f_obj = getattr(self, f_attr, None)
            if f_obj is not None:
                setattr(self, f_attr, None)
                try:
                    f_obj.close()
                except Exception:
                    pass
        if self._worker_tmpdir is not None:
            td = self._worker_tmpdir
            self._worker_tmpdir = None
            try:
                td.cleanup()
            except Exception:
                pass


def _auto_tile_rows(width: int, *, mode: str, include_backward: bool, max_tile_bytes: int = 20 << 20) -> int:
    bpw = 2 if (include_backward or mode == "fp16") else 1
    raw = max(64, min(8192, int(max_tile_bytes) // max(1, int(width) * bpw)))
    p2 = 1 << (raw.bit_length() - 1)
    return max(64, min(8192, p2))


def iter_weight_slices(weight_source: Any, tile_rows: int) -> tuple[int, int, Iterator[tuple[int, np.ndarray]]]:
    """Yield `(v_start, f32_tile [count, width])` one tile at a time from a NumPy array or MLX array."""
    if tile_rows < 1:
        raise ValueError(f"tile_rows must be >= 1, got {tile_rows}")
    if isinstance(weight_source, np.ndarray):
        if weight_source.ndim != 2:
            raise ValueError(f"Expected 2D weight matrix, got {weight_source.shape}")
        vocab, width = int(weight_source.shape[0]), int(weight_source.shape[1])

        def _gen_np() -> Iterator[tuple[int, np.ndarray]]:
            for v0 in range(0, vocab, tile_rows):
                v1 = min(vocab, v0 + tile_rows)
                yield v0, np.ascontiguousarray(weight_source[v0:v1], dtype=np.float32)

        return vocab, width, _gen_np()

    if hasattr(weight_source, "shape") and hasattr(weight_source, "dtype") and type(weight_source).__module__.startswith("mlx"):
        import mlx.core as mx

        shape = tuple(int(s) for s in weight_source.shape)
        if len(shape) != 2:
            raise ValueError(f"Expected 2D MLX head weight, got {shape}")
        vocab, width = shape

        def _gen_mx() -> Iterator[tuple[int, np.ndarray]]:
            for v0 in range(0, vocab, tile_rows):
                v1 = min(vocab, v0 + tile_rows)
                sl = weight_source[v0:v1].astype(mx.float32)
                mx.eval(sl)
                yield v0, np.ascontiguousarray(np.array(sl, dtype=np.float32, copy=True))

        return vocab, width, _gen_mx()

    raise TypeError(f"Unsupported weight_source type {type(weight_source)!r}; pass ndarray or mx.array")


def _drain_futures(futs: list[Future[Any]]) -> list[Any]:
    """Wait for all submitted worker futures before releasing pool lock so no thread touches SHM unlocked."""
    results: list[Any] = []
    first_exc: BaseException | None = None
    for f in futs:
        try:
            results.append(f.result())
        except BaseException as exc:
            if first_exc is None:
                first_exc = exc
    if first_exc is not None:
        raise first_exc
    return results


class ANEVocabHeadPool:
    """Sharded, process-isolated ANE vocabulary head engine supporting teacher Top-K/NLL and student CE+dx."""

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_dim: int,
        tile_iterator: Iterable[tuple[int, np.ndarray]],
        mode: str = "w8",
        include_backward: bool = False,
        num_workers: int = 2,
        tile_rows: int | None = None,
        max_rows_per_call: int = 256,
        max_compiles_per_worker: int = 72,
        force_amx: bool = False,
    ):
        if vocab_size <= 0 or hidden_dim <= 0:
            raise ValueError(f"Invalid head dimensions: vocab={vocab_size}, hidden={hidden_dim}")
        if mode not in ("fp16", "w8"):
            raise ValueError(f"mode must be 'fp16' or 'w8', got {mode!r}")
        if tile_rows is not None and int(tile_rows) < 1:
            raise ValueError(f"tile_rows must be >= 1, got {tile_rows}")

        compile_ane_bridge()

        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.include_backward = bool(include_backward)
        self.mode = "fp16" if include_backward else mode
        self.tile_rows = int(tile_rows) if tile_rows is not None else _auto_tile_rows(
            self.hidden_dim, mode=self.mode, include_backward=self.include_backward
        )
        self.max_rows_per_call = max(16, int(max_rows_per_call))

        total_tiles = math.ceil(self.vocab_size / self.tile_rows)
        compiles_per_tile = 2 if self.include_backward else 1
        min_workers = math.ceil((total_tiles * compiles_per_tile) / max(8, int(max_compiles_per_worker)))
        eff_workers = max(1, min(total_tiles, max(int(num_workers), min_workers)))

        init_bytes = self.tile_rows * self.hidden_dim * 4 + 65536
        call_bytes = self.max_rows_per_call * (self.hidden_dim * 24 + 32768) + 131072
        self._shm_size = _align64(max(init_bytes, call_bytes))

        self._lock = threading.Lock()
        self._closed = False
        self._workers: list[_WorkerClient] = []
        self._worker_pool: ThreadPoolExecutor | None = None
        self._async_pool: ThreadPoolExecutor | None = None
        self.hw_tiles_loaded = 0
        self.amx_tiles_loaded = 0

        try:
            for w_idx in range(eff_workers):
                wc = _WorkerClient(
                    worker_idx=w_idx,
                    shm_size=self._shm_size,
                    die_hint=w_idx,
                    max_compiles=max_compiles_per_worker + 8,
                    force_amx=force_amx,
                )
                self._workers.append(wc)

            # Coalesce incoming chunks up to `self.tile_rows` before dispatching `add_tile` (fixes H4)
            covered_in = 0
            dispatched_v = 0
            tile_idx = 0
            pending_chunks: list[np.ndarray] = []
            pending_rows = 0

            def _flush_tile(sub: np.ndarray) -> None:
                nonlocal dispatched_v, tile_idx
                v_start = dispatched_v
                dispatched_v += int(sub.shape[0])
                target_w = self._workers[tile_idx % len(self._workers)]
                tile_idx += 1
                target_w.write_array(0, sub)
                ack = target_w.request(
                    {
                        "op": "add_tile",
                        "v_start": v_start,
                        "count": int(sub.shape[0]),
                        "width": self.hidden_dim,
                        "w_off": 0,
                        "mode": self.mode,
                        "include_backward": self.include_backward,
                    }
                )
                if ack.get("fwd_backend") == "ane_hw":
                    self.hw_tiles_loaded += 1
                else:
                    self.amx_tiles_loaded += 1
                if self.include_backward:
                    if ack.get("bwd_backend") == "ane_hw":
                        self.hw_tiles_loaded += 1
                    else:
                        self.amx_tiles_loaded += 1

            for v0_raw, block_arr in tile_iterator:
                b_f32 = np.ascontiguousarray(block_arr, dtype=np.float32)
                if b_f32.ndim != 2 or b_f32.shape[1] != self.hidden_dim:
                    raise ValueError(f"Expected tile [*, {self.hidden_dim}], got {b_f32.shape}")
                if int(v0_raw) != covered_in:
                    raise ValueError(f"Non-contiguous vocab tile offset {v0_raw} != expected {covered_in}")
                covered_in += int(b_f32.shape[0])
                pending_chunks.append(b_f32)
                pending_rows += int(b_f32.shape[0])
                while pending_rows >= self.tile_rows:
                    merged = pending_chunks[0] if len(pending_chunks) == 1 else np.concatenate(pending_chunks, axis=0)
                    _flush_tile(np.ascontiguousarray(merged[: self.tile_rows], dtype=np.float32))
                    rem = merged[self.tile_rows :]
                    pending_chunks = [rem] if rem.shape[0] > 0 else []
                    pending_rows = int(rem.shape[0])

            if pending_rows > 0:
                merged_tail = pending_chunks[0] if len(pending_chunks) == 1 else np.concatenate(pending_chunks, axis=0)
                _flush_tile(np.ascontiguousarray(merged_tail, dtype=np.float32))

            if dispatched_v != self.vocab_size:
                raise ValueError(f"Loaded {dispatched_v} vocabulary rows != declared vocab_size {self.vocab_size}")

            self._worker_pool = ThreadPoolExecutor(max_workers=len(self._workers), thread_name_prefix="ane-shard")
            self._async_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ane-async")
        except BaseException:
            self.close()
            raise

        self_ref = weakref.ref(self)
        atexit.register(lambda: (self_ref() is not None) and self_ref().close())

    @classmethod
    def from_weights(
        cls,
        weight_source: Any,
        *,
        mode: str = "w8",
        include_backward: bool = False,
        num_workers: int = 2,
        tile_rows: int | None = None,
        max_rows_per_call: int = 256,
        max_compiles_per_worker: int = 72,
        force_amx: bool = False,
    ) -> ANEVocabHeadPool:
        if tile_rows is not None and int(tile_rows) < 1:
            raise ValueError(f"tile_rows must be >= 1, got {tile_rows}")
        eff_mode = "fp16" if include_backward else mode
        if hasattr(weight_source, "shape"):
            width_peek = int(weight_source.shape[1])
        else:
            raise TypeError("Use ANEVocabHeadPool(...) directly for custom iterators")
        tr = int(tile_rows) if tile_rows is not None else _auto_tile_rows(
            width_peek, mode=eff_mode, include_backward=include_backward
        )
        vocab, width, it = iter_weight_slices(weight_source, tr)
        return cls(
            vocab_size=vocab,
            hidden_dim=width,
            tile_iterator=it,
            mode=eff_mode,
            include_backward=include_backward,
            num_workers=num_workers,
            tile_rows=tr,
            max_rows_per_call=max_rows_per_call,
            max_compiles_per_worker=max_compiles_per_worker,
            force_amx=force_amx,
        )

    @property
    def num_workers(self) -> int:
        return len(self._workers)

    def _eval_teacher_chunk_locked(
        self,
        x_chunk: np.ndarray,
        *,
        k: int,
        scale: float,
        gather_ids_chunk: np.ndarray | None,
    ) -> ANETeacherOutput:
        n_rows = int(x_chunk.shape[0])
        k_req = max(0, min(int(k), self.vocab_size))
        n_gather = 0 if gather_ids_chunk is None else int(gather_ids_chunk.shape[1])
        if n_gather > 1024:
            raise ValueError(f"gather_ids width {n_gather} exceeds per-call limit 1024")

        def _call_worker(wc: _WorkerClient):
            off = 0
            x_off = off
            off = wc.write_array(off, x_chunk)
            g_off = 0
            if gather_ids_chunk is not None and n_gather > 0:
                g_off = off
                off = wc.write_array(off, gather_ids_chunk)

            peak_off = off
            off = _align64(off + n_rows * 8)
            sum_off = off
            off = _align64(off + n_rows * 8)
            ts_off = off
            off = _align64(off + n_rows * max(1, k_req) * 8)
            ti_off = off
            off = _align64(off + n_rows * max(1, k_req) * 4)
            gs_off = off
            off = _align64(off + n_rows * max(1, n_gather) * 8)
            gm_off = off
            off = _align64(off + n_rows * max(1, n_gather) * 1)
            if off > wc.shm_size:
                raise ValueError(f"Teacher SHM frame {off} exceeds worker shm_size {wc.shm_size}")

            resp = wc.request(
                {
                    "op": "eval_teacher",
                    "rows": n_rows,
                    "k": k_req,
                    "scale": float(scale),
                    "n_gather": n_gather,
                    "x_off": x_off,
                    "gather_ids_off": g_off,
                    "peak_off": peak_off,
                    "sum_off": sum_off,
                    "top_scores_off": ts_off,
                    "top_ids_off": ti_off,
                    "gathered_scores_off": gs_off,
                    "gathered_mask_off": gm_off,
                }
            )
            k_out = int(resp["k_out"])
            p_w = wc.read_array(peak_off, (n_rows,), np.float64)
            s_w = wc.read_array(sum_off, (n_rows,), np.float64)
            ts_w = wc.read_array(ts_off, (n_rows, k_out), np.float64) if k_out > 0 else None
            ti_w = wc.read_array(ti_off, (n_rows, k_out), np.int32) if k_out > 0 else None
            gs_w = wc.read_array(gs_off, (n_rows, n_gather), np.float64) if n_gather > 0 else None
            gm_w = wc.read_array(gm_off, (n_rows, n_gather), np.uint8) if n_gather > 0 else None
            return p_w, s_w, ts_w, ti_w, gs_w, gm_w, int(resp["hw_tiles"]), int(resp["amx_tiles"])

        assert self._worker_pool is not None
        futs = [self._worker_pool.submit(_call_worker, wc) for wc in self._workers]
        parts = _drain_futures(futs)

        peaks = np.stack([p[0] for p in parts], axis=0)
        sums = np.stack([p[1] for p in parts], axis=0)
        g_peak = np.max(peaks, axis=0)
        g_sum = np.sum(sums * np.exp(peaks - g_peak[None, :]), axis=0)
        lse = g_peak + np.log(g_sum)

        if k_req > 0:
            all_ts = np.concatenate([p[2] for p in parts if p[2] is not None], axis=1)
            all_ti = np.concatenate([p[3] for p in parts if p[3] is not None], axis=1)
            if all_ts.shape[1] > k_req:
                idx_part = np.argpartition(-all_ts, kth=k_req - 1, axis=1)[:, :k_req]
                sel_ts = np.take_along_axis(all_ts, idx_part, axis=1)
                sel_ti = np.take_along_axis(all_ti, idx_part, axis=1)
            else:
                sel_ts, sel_ti = all_ts, all_ti
            order = np.argsort(-sel_ts, axis=1)
            top_ids = np.take_along_axis(sel_ti, order, axis=1).astype(np.int32)
            top_lp = (np.take_along_axis(sel_ts, order, axis=1) - lse[:, None]).astype(np.float32)
        else:
            top_ids = np.zeros((n_rows, 0), dtype=np.int32)
            top_lp = np.zeros((n_rows, 0), dtype=np.float32)

        gathered_lp: np.ndarray | None = None
        if n_gather > 0:
            g_scores = np.zeros((n_rows, n_gather), dtype=np.float64)
            g_found = np.zeros((n_rows, n_gather), dtype=np.uint8)
            for p in parts:
                assert p[4] is not None and p[5] is not None
                hit = p[5] != 0
                g_scores = np.where(hit, p[4], g_scores)
                g_found |= p[5]
            if not np.all(g_found != 0):
                raise ValueError("gather_ids contained out-of-vocabulary token ID")
            gathered_lp = (g_scores - lse[:, None]).astype(np.float32)

        return ANETeacherOutput(
            top_ids=top_ids,
            top_logprobs=top_lp,
            lse=lse,
            gathered_logprobs=gathered_lp,
            hw_tiles=sum(p[6] for p in parts),
            amx_tiles=sum(p[7] for p in parts),
        )

    def eval_teacher(
        self,
        x: np.ndarray,
        *,
        k: int = 128,
        scale: float = 1.0,
        gather_ids: np.ndarray | None = None,
    ) -> ANETeacherOutput:
        x_f32 = np.ascontiguousarray(x, dtype=np.float32)
        if x_f32.ndim != 2 or x_f32.shape[1] != self.hidden_dim or x_f32.shape[0] <= 0:
            raise ValueError(f"Expected x [N, {self.hidden_dim}], got {x_f32.shape}")
        if not np.isfinite(x_f32).all() or not math.isfinite(float(scale)):
            raise ValueError("Non-finite input passed to ANEVocabHeadPool.eval_teacher")

        k_req = max(0, min(int(k), self.vocab_size))
        g_i32: np.ndarray | None = None
        n_gather = 0
        if gather_ids is not None:
            g_arr = np.asarray(gather_ids, dtype=np.int32)
            if g_arr.ndim == 1:
                g_arr = np.broadcast_to(g_arr[None, :], (x_f32.shape[0], g_arr.shape[0]))
            if g_arr.ndim != 2 or g_arr.shape[0] != x_f32.shape[0]:
                raise ValueError(f"gather_ids shape {g_arr.shape} incompatible with N={x_f32.shape[0]}")
            if g_arr.shape[1] > 1024:
                raise ValueError(f"gather_ids width {g_arr.shape[1]} exceeds per-call limit 1024")
            if g_arr.size > 0 and (g_arr.min() < 0 or g_arr.max() >= self.vocab_size):
                raise ValueError("gather_ids out of vocabulary range")
            g_i32 = np.ascontiguousarray(g_arr, dtype=np.int32)
            n_gather = int(g_i32.shape[1])

        # Dynamic per-row SHM sizing so arbitrary k / n_gather never overflows shm_size (fixes H1)
        bytes_per_row = self.hidden_dim * 4 + 32 + 12 * max(1, k_req) + 13 * max(1, n_gather) + 512
        usable_shm = self._shm_size - 65536
        if bytes_per_row > usable_shm:
            raise ValueError(f"Requested k={k_req}, n_gather={n_gather} requires {bytes_per_row} B/row > {usable_shm} B SHM")
        step_rows = min(self.max_rows_per_call, max(1, usable_shm // bytes_per_row))

        with self._lock:
            if self._closed:
                raise RuntimeError("ANEVocabHeadPool is closed")
            outs: list[ANETeacherOutput] = []
            for r0 in range(0, x_f32.shape[0], step_rows):
                r1 = min(x_f32.shape[0], r0 + step_rows)
                gc = None if g_i32 is None else np.ascontiguousarray(g_i32[r0:r1])
                outs.append(self._eval_teacher_chunk_locked(x_f32[r0:r1], k=k_req, scale=scale, gather_ids_chunk=gc))

        if len(outs) == 1:
            return outs[0]
        return ANETeacherOutput(
            top_ids=np.concatenate([o.top_ids for o in outs], axis=0),
            top_logprobs=np.concatenate([o.top_logprobs for o in outs], axis=0),
            lse=np.concatenate([o.lse for o in outs], axis=0),
            gathered_logprobs=(
                None
                if outs[0].gathered_logprobs is None
                else np.concatenate([o.gathered_logprobs for o in outs if o.gathered_logprobs is not None], axis=0)
            ),
            hw_tiles=sum(o.hw_tiles for o in outs),
            amx_tiles=sum(o.amx_tiles for o in outs),
        )

    def submit_teacher(
        self,
        x: np.ndarray,
        *,
        k: int = 128,
        scale: float = 1.0,
        gather_ids: np.ndarray | None = None,
    ) -> Future[ANETeacherOutput]:
        x_copy = np.ascontiguousarray(x, dtype=np.float32)
        g_copy = None if gather_ids is None else np.array(gather_ids, dtype=np.int32, copy=True)
        if self._async_pool is None or self._closed:
            raise RuntimeError("ANEVocabHeadPool is closed")
        return self._async_pool.submit(self.eval_teacher, x_copy, k=k, scale=scale, gather_ids=g_copy)

    def _eval_head_fwd_bwd_chunk_locked(
        self,
        x_chunk: np.ndarray,
        targets_chunk: np.ndarray,
        scale: float,
    ) -> ANEHeadGradOutput:
        n_rows = int(x_chunk.shape[0])
        d = self.hidden_dim

        def _call_worker(wc: _WorkerClient):
            off = 0
            x_off = off
            off = wc.write_array(off, x_chunk)
            t_off = off
            off = wc.write_array(off, targets_chunk)

            peak_off = off
            off = _align64(off + n_rows * 8)
            sum_off = off
            off = _align64(off + n_rows * 8)
            w_off = off
            off = _align64(off + n_rows * d * 8)
            tl_off = off
            off = _align64(off + n_rows * 8)
            tr_off = off
            off = _align64(off + n_rows * d * 4)
            ht_off = off
            off = _align64(off + n_rows * 1)
            if off > wc.shm_size:
                raise ValueError(f"Head fwd+bwd SHM frame {off} exceeds worker shm_size {wc.shm_size}")

            resp = wc.request(
                {
                    "op": "eval_head_fwd_bwd",
                    "rows": n_rows,
                    "scale": float(scale),
                    "x_off": x_off,
                    "targets_off": t_off,
                    "peak_off": peak_off,
                    "sum_off": sum_off,
                    "weighted_off": w_off,
                    "target_logit_off": tl_off,
                    "truth_off": tr_off,
                    "has_target_off": ht_off,
                }
            )
            return (
                wc.read_array(peak_off, (n_rows,), np.float64),
                wc.read_array(sum_off, (n_rows,), np.float64),
                wc.read_array(w_off, (n_rows, d), np.float64),
                wc.read_array(tl_off, (n_rows,), np.float64),
                wc.read_array(tr_off, (n_rows, d), np.float32),
                wc.read_array(ht_off, (n_rows,), np.uint8),
                int(resp["hw_tiles"]),
                int(resp["amx_tiles"]),
            )

        assert self._worker_pool is not None
        futs = [self._worker_pool.submit(_call_worker, wc) for wc in self._workers]
        parts = _drain_futures(futs)

        peaks = np.stack([p[0] for p in parts], axis=0)
        sums = np.stack([p[1] for p in parts], axis=0)
        weighteds = np.stack([p[2] for p in parts], axis=0)

        g_peak = np.max(peaks, axis=0)
        factors = np.exp(peaks - g_peak[None, :])
        g_sum = np.sum(sums * factors, axis=0)
        g_weighted = np.sum(weighteds * factors[:, :, None], axis=0)

        target_logit = np.zeros(n_rows, dtype=np.float64)
        truth = np.zeros((n_rows, d), dtype=np.float64)
        found = np.zeros(n_rows, dtype=np.uint8)
        for p in parts:
            hit = p[5] != 0
            target_logit = np.where(hit, p[3], target_logit)
            truth = np.where(hit[:, None], p[4].astype(np.float64), truth)
            found |= p[5]
        if not np.all(found != 0):
            raise ValueError("Target token ID missing across sharded vocabulary tiles")

        losses = (g_peak - target_logit) + np.log(g_sum)
        loss_sum = float(np.sum(losses, dtype=np.float64))
        dx = ((g_weighted / g_sum[:, None] - truth) * float(scale)).astype(np.float32)
        if not math.isfinite(loss_sum) or not np.isfinite(dx).all():
            raise ValueError("Non-finite ANE head loss or dx")

        return ANEHeadGradOutput(
            loss_sum=loss_sum,
            dx=dx,
            hw_tiles=sum(p[6] for p in parts),
            amx_tiles=sum(p[7] for p in parts),
        )

    def eval_head_loss_and_dx(
        self,
        x: np.ndarray,
        targets: np.ndarray,
        *,
        scale: float = 1.0,
    ) -> ANEHeadGradOutput:
        if not self.include_backward:
            raise RuntimeError("ANEVocabHeadPool initialized with include_backward=False")
        x_f32 = np.ascontiguousarray(x, dtype=np.float32)
        t_i32 = np.ascontiguousarray(targets, dtype=np.int32)
        if x_f32.ndim != 2 or x_f32.shape[1] != self.hidden_dim or x_f32.shape[0] <= 0:
            raise ValueError(f"Expected x [N, {self.hidden_dim}], got {x_f32.shape}")
        if t_i32.ndim != 1 or t_i32.shape[0] != x_f32.shape[0]:
            raise ValueError(f"Expected 1D targets of length {x_f32.shape[0]}, got {t_i32.shape}")
        if t_i32.min() < 0 or t_i32.max() >= self.vocab_size:
            raise ValueError("Target token ID outside vocabulary range")
        if not np.isfinite(x_f32).all() or not math.isfinite(float(scale)):
            raise ValueError("Non-finite x or scale passed to eval_head_loss_and_dx")

        bytes_per_row = self.hidden_dim * 16 + 64 + 512
        step_rows = min(self.max_rows_per_call, max(1, (self._shm_size - 65536) // bytes_per_row))

        with self._lock:
            if self._closed:
                raise RuntimeError("ANEVocabHeadPool is closed")
            loss_tot = 0.0
            dx_parts: list[np.ndarray] = []
            hw_tot = 0
            amx_tot = 0
            for r0 in range(0, x_f32.shape[0], step_rows):
                r1 = min(x_f32.shape[0], r0 + step_rows)
                sub = self._eval_head_fwd_bwd_chunk_locked(x_f32[r0:r1], t_i32[r0:r1], float(scale))
                loss_tot += sub.loss_sum
                dx_parts.append(sub.dx)
                hw_tot += sub.hw_tiles
                amx_tot += sub.amx_tiles

        return ANEHeadGradOutput(
            loss_sum=loss_tot,
            dx=dx_parts[0] if len(dx_parts) == 1 else np.concatenate(dx_parts, axis=0),
            hw_tiles=hw_tot,
            amx_tiles=amx_tot,
        )

    def submit_head_loss_and_dx(
        self,
        x: np.ndarray,
        targets: np.ndarray,
        *,
        scale: float = 1.0,
    ) -> Future[ANEHeadGradOutput]:
        x_copy = np.ascontiguousarray(x, dtype=np.float32)
        t_copy = np.ascontiguousarray(targets, dtype=np.int32)
        if self._async_pool is None or self._closed:
            raise RuntimeError("ANEVocabHeadPool is closed")
        return self._async_pool.submit(self.eval_head_loss_and_dx, x_copy, t_copy, scale=scale)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._async_pool is not None:
            self._async_pool.shutdown(wait=False)
            self._async_pool = None
        # Acquire lock briefly so active SHM copies finish; if a worker is wedged, proceed to force-kill workers after 1.5s
        acquired = self._lock.acquire(timeout=1.5)
        try:
            for wc in self._workers:
                try:
                    wc.close()
                except Exception:
                    pass
            self._workers.clear()
            if self._worker_pool is not None:
                self._worker_pool.shutdown(wait=False)
                self._worker_pool = None
        finally:
            if acquired:
                self._lock.release()

    def __enter__(self) -> ANEVocabHeadPool:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
