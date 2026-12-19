"""Isolated zero-Metal ANE worker subprocess over unlinked mmap + parent-lifeline pipe.

Guarantees:
1. Never imports `mlx`, `torch`, or links `Metal.framework` (strict zero GPU co-residency).
2. Uses an already-unlinked `tempfile` fd mapped `MAP_SHARED` (zero kernel `shm_open` leak on SIGKILL).
3. Monitors a parent-lifeline pipe FD so `kill -9` on the parent trainer cleanly tears down idle tiles,
   removes its private `TMPDIR`, and exits without heap use-after-free races.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import select
import shutil
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .bridge import ANE_MODE_FP16, ANE_MODE_W8, ANELinearTile, ane_device_info


@dataclass
class _HostedTile:
    v_start: int
    v_end: int
    fwd: ANELinearTile
    bwd: ANELinearTile | None


def _read_exact(fd: int, n: int, *, timeout_s: float | None = None) -> bytes:
    chunks: list[bytes] = []
    rem = n
    deadline = (time.monotonic() + float(timeout_s)) if timeout_s is not None else None
    while rem > 0:
        if deadline is not None:
            wait = deadline - time.monotonic()
            if wait <= 0.0:
                raise TimeoutError(f"IPC read timed out after {timeout_s}s")
            rlist, _, _ = select.select([fd], [], [], wait)
            if not rlist:
                raise TimeoutError(f"IPC read timed out after {timeout_s}s")
        b = os.read(fd, rem)
        if not b:
            return b""
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def read_json_frame(fd: int, *, timeout_s: float | None = None) -> dict[str, Any] | None:
    deadline = (time.monotonic() + float(timeout_s)) if timeout_s is not None else None
    hdr = _read_exact(fd, 4, timeout_s=timeout_s)
    if not hdr:
        return None
    if len(hdr) != 4:
        return None
    (length,) = struct.unpack("<I", hdr)
    if length == 0 or length > (16 << 20):
        raise ValueError(f"Invalid IPC JSON frame length: {length}")
    rem_timeout = None if deadline is None else max(0.001, deadline - time.monotonic())
    payload = _read_exact(fd, length, timeout_s=rem_timeout)
    if len(payload) != length:
        return None
    return json.loads(payload.decode("utf-8"))


def write_json_frame(fd: int, obj: dict[str, Any]) -> None:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    pkt = struct.pack("<I", len(raw)) + raw
    view = memoryview(pkt)
    off = 0
    while off < len(pkt):
        n = os.write(fd, view[off:])
        if n <= 0:
            raise BrokenPipeError("IPC pipe closed during write")
        off += n


def _shm_view(mm: mmap.mmap, offset: int, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    dt = np.dtype(dtype)
    nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
    if offset < 0 or offset + nbytes > len(mm):
        raise ValueError(f"SHM slice out of bounds: offset={offset} nbytes={nbytes} cap={len(mm)}")
    return np.ndarray(shape=shape, dtype=dt, buffer=mm, offset=offset)


def _cleanup_private_tmpdir() -> None:
    td = os.environ.get("LAYERSTREAM_WORKER_PRIVATE_TMPDIR", "").strip()
    if td:
        p = Path(td)
        if p.name.startswith("ls_ane_"):
            shutil.rmtree(p, ignore_errors=True)


class _WorkerState:
    def __init__(self, mm: mmap.mmap, die_hint: int, max_compiles: int, force_amx: bool):
        self.mm = mm
        self.die_hint = int(die_hint)
        self.max_compiles = int(max_compiles)
        self.force_amx = bool(force_amx)
        self.tiles: list[_HostedTile] = []
        self.hidden_dim: int | None = None
        self.lock = threading.Lock()
        self.closed = False

    def cleanup(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for t in self.tiles:
                if t.bwd is not None:
                    t.bwd.close()
                t.fwd.close()
            self.tiles.clear()

    def handle_add_tile(self, msg: dict[str, Any]) -> dict[str, Any]:
        v_start = int(msg["v_start"])
        count = int(msg["count"])
        width = int(msg["width"])
        include_bwd = bool(msg.get("include_backward", False))
        req_mode = ANE_MODE_FP16 if include_bwd else (
            ANE_MODE_W8 if msg.get("mode", "fp16") == "w8" else ANE_MODE_FP16
        )
        w_in = _shm_view(self.mm, int(msg["w_off"]), (count, width), np.float32)
        if self.hidden_dim is None:
            self.hidden_dim = width
        elif self.hidden_dim != width:
            raise ValueError(f"Hidden dim mismatch: {width} != {self.hidden_dim}")

        fwd = ANELinearTile(
            w_in,
            mode=req_mode,
            die_hint=self.die_hint,
            max_compiles=self.max_compiles,
            force_amx=self.force_amx,
        )
        bwd: ANELinearTile | None = None
        if include_bwd:
            w_eff_t = np.ascontiguousarray(fwd.effective_matrix().T, dtype=np.float32)
            bwd = ANELinearTile(
                w_eff_t,
                mode=ANE_MODE_FP16,
                die_hint=self.die_hint,
                max_compiles=self.max_compiles,
                force_amx=self.force_amx,
            )
        self.tiles.append(_HostedTile(v_start=v_start, v_end=v_start + count, fwd=fwd, bwd=bwd))
        info = ane_device_info()
        return {
            "ok": True,
            "fwd_backend": fwd.backend,
            "bwd_backend": bwd.backend if bwd is not None else None,
            "fwd_error": fwd.last_error,
            "compile_count": info.compile_count,
        }

    def handle_eval_teacher(self, msg: dict[str, Any]) -> dict[str, Any]:
        if not self.tiles or self.hidden_dim is None:
            raise RuntimeError("Worker has no loaded vocabulary tiles")
        n_rows = int(msg["rows"])
        k_req = int(msg["k"])
        scale = float(msg.get("scale", 1.0))
        n_gather = int(msg.get("n_gather", 0))

        x = _shm_view(self.mm, int(msg["x_off"]), (n_rows, self.hidden_dim), np.float32).copy()
        gather_ids = (
            _shm_view(self.mm, int(msg["gather_ids_off"]), (n_rows, n_gather), np.int32).copy()
            if n_gather > 0
            else None
        )

        peak = np.full(n_rows, -np.inf, dtype=np.float64)
        sum_exp = np.zeros(n_rows, dtype=np.float64)
        top_scores: np.ndarray | None = None
        top_ids: np.ndarray | None = None
        gathered_scores = np.zeros((n_rows, n_gather), dtype=np.float64) if n_gather > 0 else None
        gathered_mask = np.zeros((n_rows, n_gather), dtype=np.uint8) if n_gather > 0 else None

        hw_tiles = 0
        amx_tiles = 0
        row_arange = np.arange(n_rows)[:, None]

        for t in self.tiles:
            scores = t.fwd.eval(x, scale=scale).astype(np.float64)
            if t.fwd.backend == "ane_hw":
                hw_tiles += 1
            else:
                amx_tiles += 1
            cnt = t.v_end - t.v_start

            tile_max = np.max(scores, axis=1)
            new_peak = np.maximum(peak, tile_max)
            corr_old = np.where(np.isfinite(peak), np.exp(peak - new_peak), 0.0)
            sum_exp = sum_exp * corr_old + np.sum(np.exp(scores - new_peak[:, None]), axis=1)
            peak = new_peak

            if k_req > 0:
                tile_ids = np.broadcast_to(
                    np.arange(t.v_start, t.v_end, dtype=np.int32)[None, :], (n_rows, cnt)
                )
                if cnt > k_req:
                    part = np.argpartition(-scores, kth=k_req - 1, axis=1)[:, :k_req]
                    cand_s = np.take_along_axis(scores, part, axis=1)
                    cand_i = np.take_along_axis(tile_ids, part, axis=1)
                else:
                    cand_s = scores
                    cand_i = tile_ids.copy()

                if top_scores is None:
                    top_scores, top_ids = cand_s, cand_i
                else:
                    comb_s = np.concatenate([top_scores, cand_s], axis=1)
                    comb_i = np.concatenate([top_ids, cand_i], axis=1)
                    if comb_s.shape[1] > k_req:
                        part2 = np.argpartition(-comb_s, kth=k_req - 1, axis=1)[:, :k_req]
                        top_scores = np.take_along_axis(comb_s, part2, axis=1)
                        top_ids = np.take_along_axis(comb_i, part2, axis=1)
                    else:
                        top_scores, top_ids = comb_s, comb_i

            if gather_ids is not None and gathered_scores is not None and gathered_mask is not None:
                in_tile = (gather_ids >= t.v_start) & (gather_ids < t.v_end)
                if np.any(in_tile):
                    safe_local = np.where(in_tile, gather_ids - t.v_start, 0)
                    picked = scores[row_arange, safe_local]
                    gathered_scores = np.where(in_tile, picked, gathered_scores)
                    gathered_mask = np.where(in_tile, np.uint8(1), gathered_mask)

        k_out = 0 if top_scores is None else int(top_scores.shape[1])
        _shm_view(self.mm, int(msg["peak_off"]), (n_rows,), np.float64)[:] = peak
        _shm_view(self.mm, int(msg["sum_off"]), (n_rows,), np.float64)[:] = sum_exp
        if k_out > 0 and top_scores is not None and top_ids is not None:
            _shm_view(self.mm, int(msg["top_scores_off"]), (n_rows, k_out), np.float64)[:] = top_scores
            _shm_view(self.mm, int(msg["top_ids_off"]), (n_rows, k_out), np.int32)[:] = top_ids
        if n_gather > 0 and gathered_scores is not None and gathered_mask is not None:
            _shm_view(self.mm, int(msg["gathered_scores_off"]), (n_rows, n_gather), np.float64)[:] = gathered_scores
            _shm_view(self.mm, int(msg["gathered_mask_off"]), (n_rows, n_gather), np.uint8)[:] = gathered_mask

        return {
            "ok": True,
            "k_out": k_out,
            "hw_tiles": hw_tiles,
            "amx_tiles": amx_tiles,
        }

    def handle_eval_head_fwd_bwd(self, msg: dict[str, Any]) -> dict[str, Any]:
        if not self.tiles or self.hidden_dim is None:
            raise RuntimeError("Worker has no loaded vocabulary tiles")
        n_rows = int(msg["rows"])
        scale = float(msg.get("scale", 1.0))
        d = self.hidden_dim

        x = _shm_view(self.mm, int(msg["x_off"]), (n_rows, d), np.float32).copy()
        targets = _shm_view(self.mm, int(msg["targets_off"]), (n_rows,), np.int32).copy()

        peak = np.full(n_rows, -np.inf, dtype=np.float64)
        sum_exp = np.zeros(n_rows, dtype=np.float64)
        weighted = np.zeros((n_rows, d), dtype=np.float64)
        target_logit = np.zeros(n_rows, dtype=np.float64)
        truth = np.zeros((n_rows, d), dtype=np.float32)
        has_target = np.zeros(n_rows, dtype=np.uint8)

        hw_tiles = 0
        amx_tiles = 0

        for t in self.tiles:
            if t.bwd is None:
                raise RuntimeError("Tile loaded without backward kernel (`include_backward=False`)")
            scores = t.fwd.eval(x, scale=scale).astype(np.float64)
            if t.fwd.backend == "ane_hw":
                hw_tiles += 1
            else:
                amx_tiles += 1

            in_tile = (targets >= t.v_start) & (targets < t.v_end)
            if np.any(in_tile):
                hit_rows = np.flatnonzero(in_tile)
                for r_idx in hit_rows:
                    loc_y = int(targets[r_idx]) - t.v_start
                    target_logit[r_idx] = scores[r_idx, loc_y]
                    truth[r_idx] = t.fwd.effective_row(loc_y)
                    has_target[r_idx] = 1

            tile_max = np.max(scores, axis=1)
            u = np.exp(scores - tile_max[:, None])
            u_scaled_f32 = (u * 32.0).astype(np.float32)
            partial_w = t.bwd.eval(u_scaled_f32, scale=(1.0 / 32.0)).astype(np.float64)
            if t.bwd.backend == "ane_hw":
                hw_tiles += 1
            else:
                amx_tiles += 1

            tile_sum = np.sum(u, axis=1)
            new_peak = np.maximum(peak, tile_max)
            corr_old = np.where(np.isfinite(peak), np.exp(peak - new_peak), 0.0)
            corr_tile = np.exp(tile_max - new_peak)

            sum_exp = sum_exp * corr_old + tile_sum * corr_tile
            weighted = weighted * corr_old[:, None] + partial_w * corr_tile[:, None]
            peak = new_peak

        _shm_view(self.mm, int(msg["peak_off"]), (n_rows,), np.float64)[:] = peak
        _shm_view(self.mm, int(msg["sum_off"]), (n_rows,), np.float64)[:] = sum_exp
        _shm_view(self.mm, int(msg["weighted_off"]), (n_rows, d), np.float64)[:] = weighted
        _shm_view(self.mm, int(msg["target_logit_off"]), (n_rows,), np.float64)[:] = target_logit
        _shm_view(self.mm, int(msg["truth_off"]), (n_rows, d), np.float32)[:] = truth
        _shm_view(self.mm, int(msg["has_target_off"]), (n_rows,), np.uint8)[:] = has_target

        return {
            "ok": True,
            "hw_tiles": hw_tiles,
            "amx_tiles": amx_tiles,
        }


def _run_worker(
    shm_fd: int,
    shm_size: int,
    cmd_r: int,
    resp_w: int,
    lifeline_r: int,
    die_hint: int,
    max_compiles: int,
    force_amx: bool,
) -> int:
    mm = mmap.mmap(shm_fd, shm_size, access=mmap.ACCESS_WRITE)
    state = _WorkerState(mm, die_hint=die_hint, max_compiles=max_compiles, force_amx=force_amx)

    def _lifeline_watchdog() -> None:
        try:
            while True:
                b = os.read(lifeline_r, 64)
                if not b:
                    break
        except OSError:
            pass
        # Only run userspace CFRelease/free teardown if we actually acquire `state.lock` (fixes C4 UAF!);
        # otherwise go directly to `_cleanup_private_tmpdir()` + `os._exit(0)` and let XNU reclaim IOKit handles.
        acquired = state.lock.acquire(timeout=2.0)
        if acquired:
            try:
                if not state.closed:
                    state.closed = True
                    for t in state.tiles:
                        if t.bwd is not None:
                            t.bwd.close()
                        t.fwd.close()
                    state.tiles.clear()
            finally:
                state.lock.release()
        _cleanup_private_tmpdir()
        os._exit(0)

    wd = threading.Thread(target=_lifeline_watchdog, name="ane-parent-lifeline", daemon=True)
    wd.start()

    info = ane_device_info()
    write_json_frame(
        resp_w,
        {
            "ok": True,
            "ready": True,
            "has_ane": info.has_ane,
            "num_anes": info.num_anes,
            "num_ane_cores": info.num_ane_cores,
            "arch": info.arch,
        },
    )

    try:
        while True:
            msg = read_json_frame(cmd_r)
            if msg is None:
                break
            op = msg.get("op")
            if op == "shutdown":
                state.cleanup()
                write_json_frame(resp_w, {"ok": True, "shutdown": True})
                break
            try:
                with state.lock:
                    if state.closed:
                        raise RuntimeError("Worker shutting down")
                    if op == "add_tile":
                        res = state.handle_add_tile(msg)
                    elif op == "eval_teacher":
                        res = state.handle_eval_teacher(msg)
                    elif op == "eval_head_fwd_bwd":
                        res = state.handle_eval_head_fwd_bwd(msg)
                    elif op == "ping":
                        di = ane_device_info()
                        res = {"ok": True, "compile_count": di.compile_count, "tiles": len(state.tiles)}
                    else:
                        raise ValueError(f"Unknown worker op: {op!r}")
                write_json_frame(resp_w, res)
            except Exception as exc:
                write_json_frame(resp_w, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        state.cleanup()
        _cleanup_private_tmpdir()
        try:
            mm.close()
        except Exception:
            pass
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LayerStream Isolated ANE Worker")
    ap.add_argument("--shm-fd", type=int, required=True)
    ap.add_argument("--shm-size", type=int, required=True)
    ap.add_argument("--cmd-fd", type=int, required=True)
    ap.add_argument("--resp-fd", type=int, required=True)
    ap.add_argument("--lifeline-fd", type=int, required=True)
    ap.add_argument("--die-hint", type=int, default=-1)
    ap.add_argument("--max-compiles", type=int, default=90)
    ap.add_argument("--force-amx", action="store_true")
    args = ap.parse_args(argv)
    return _run_worker(
        shm_fd=args.shm_fd,
        shm_size=args.shm_size,
        cmd_r=args.cmd_fd,
        resp_w=args.resp_fd,
        lifeline_r=args.lifeline_fd,
        die_hint=args.die_hint,
        max_compiles=args.max_compiles,
        force_amx=args.force_amx,
    )


if __name__ == "__main__":
    raise SystemExit(main())
