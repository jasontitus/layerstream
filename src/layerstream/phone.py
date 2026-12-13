"""One bounded dense LoRA gradient tile per step. No optimizer, model or job-control access."""

from __future__ import annotations

import os
import secrets
import socket
import socketserver
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .relay import Handler, service

HEADER = struct.Struct("<III")
WIDTH = 64
MAX_RANK = 32
MAX_ROWS = 512
WAIT = 0.35


def socket_path():
    # Use a short private directory to stay inside macOS's AF_UNIX path limit.
    folder = Path("/tmp") / f"layerstream-{os.getuid()}"
    folder.mkdir(mode=0o700, exist_ok=True)
    if folder.is_symlink() or folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o077:
        raise PermissionError("Unsafe phone socket directory")
    return str(folder / "gradient.sock")


@dataclass
class Job:
    data: bytes
    expected: int
    id: str = field(default_factory=lambda: secrets.token_hex(16))
    event: threading.Event = field(default_factory=threading.Event)
    result: bytes = b""
    taken: bool = False


class Broker:
    def __init__(self):
        self.jobs = {}
        self.ready = threading.Condition()
        self.waiters = 0

    def submit(self, job):
        with self.ready:
            if not self.waiters or len(self.jobs) >= 8:
                return b""
            self.jobs[job.id] = job
            self.ready.notify()
        job.event.wait(WAIT)
        with self.ready:
            self.jobs.pop(job.id, None)
            return job.result

    def take(self):
        deadline = time.monotonic() + 12
        with self.ready:
            self.waiters += 1
            try:
                while (left := deadline - time.monotonic()) > 0:
                    for job in self.jobs.values():
                        if not job.taken:
                            job.taken = True
                            return job
                    self.ready.wait(left)
            finally:
                self.waiters -= 1
        return None

    def finish(self, key, result):
        with self.ready:
            job = self.jobs.get(key)
            if not job or not job.taken or job.result or len(result) != job.expected:
                return False
            job.result = result
            job.event.set()
            return True


class Local(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(1)
        header = self.rfile.read(HEADER.size)
        if len(header) != HEADER.size:
            return
        n, r, c = HEADER.unpack(header)
        if not (1 <= n <= MAX_ROWS and 1 <= r <= MAX_RANK and c == WIDTH):
            return
        size = 4 * n * (r + c)
        data = self.rfile.read(size)
        if len(data) == size:
            self.wfile.write(self.server.broker.submit(Job(header + data, r * c * 4)))


class Mobile(Handler):
    def do_GET(self):
        pages = {
            "/": ("phone.html", "text/html"),
            "/phone.js": ("phone.js", "text/javascript"),
            "/phone.css": ("phone.css", "text/css"),
        }
        if self.path in pages:
            name, mime = pages[self.path]
            return self.reply(
                200, (Path(__file__).parent / "ui" / name).read_bytes(), mime + "; charset=utf-8"
            )
        if not self.authorized():
            return self.reply(401)
        if self.path != "/next":
            return self.reply(404)
        job = self.server.broker.take()
        if not job:
            return self.reply(204)
        self.reply(200, bytes.fromhex(job.id) + job.data)

    def do_POST(self):
        if not self.authorized():
            return self.reply(401)
        if not self.path.startswith("/result/"):
            return self.reply(404)
        try:
            result = self.read_body(MAX_RANK * WIDTH * 4)
        except ValueError:
            return self.reply(400)
        self.reply(204 if self.server.broker.finish(self.path[8:], result) else 409)


def serve_phone(args):
    import fcntl

    path = Path(socket_path())
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path.unlink(missing_ok=True)
        with (
            service(args, Mobile) as http,
            socketserver.ThreadingUnixStreamServer(str(path), Local) as local,
        ):
            local.broker = http.broker = Broker()
            threading.Thread(target=local.serve_forever, daemon=True).start()
            print(
                f"Foreground worker at {http.server_address}. Use the separate phone token.",
                flush=True,
            )
            try:
                http.serve_forever()
            finally:
                local.shutdown()
                path.unlink(missing_ok=True)


def request_tile(z, dy):
    n, r = z.shape
    if dy.shape != (n, WIDTH) or not 1 <= n <= MAX_ROWS or not 1 <= r <= MAX_RANK:
        return None
    packet = (
        HEADER.pack(n, r, WIDTH)
        + z.astype("<f4", copy=False).tobytes()
        + dy.astype("<f4", copy=False).tobytes()
    )
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(WAIT + 0.1)
        conn.connect(socket_path())
        conn.sendall(packet)
        with conn.makefile("rb") as f:
            raw = f.read(r * WIDTH * 4)
        if len(raw) != r * WIDTH * 4:
            return None
        result = np.frombuffer(raw, dtype="<f4").reshape(r, WIDTH)
        # Trust paired machines only. Check every entry against a small independent
        # CPU reference for this experimental path before accepting any result.
        reference = z.astype(np.float64).T @ dy.astype(np.float64)
        if np.isfinite(result).all() and np.allclose(result, reference, rtol=1e-5, atol=1e-9):
            return result.copy()
    return None


def compute_tile(z, dy, stats):
    """Backend-neutral wire format. An absent or incorrect answer always falls back locally."""
    stats["attempts"] += 1
    try:
        answer = request_tile(z, dy)
    except (OSError, ValueError, RuntimeError, TypeError):
        return None
    if answer is not None:
        stats["accepted"] += 1
    return answer


def assisted_grad(backend, fn, example, h, weight, stats, *, step=1, projection=""):
    """Capture a dense projection's output gradient with a zero-valued offset.

    Only the first invocation in a repeated layer detaches B[:, :64]. Keep dZ
    and dA local. Restore the missing dB term before accumulation and clipping.
    """
    mx = backend.mx
    model = backend.container
    sites = [
        (idx, name, m)
        for idx, name, m in backend._iter_lora_wrappers()
        if not m.is_switch
        and m.out_dims >= WIDTH
        and 1 <= m.rank <= MAX_RANK
        and (not projection or name == projection or name.endswith("." + projection))
    ]
    if not sites:
        return None
    i, name, module = sites[(step - 1) % len(sites)]
    params = model.trainable_parameters()
    block_idx = i - backend.boundary_layer
    block = model.blocks_group.blocks[block_idx]
    path = ["blocks_group", "blocks", str(block_idx), *name.split(".")]

    def locate(tree):
        for k in path:
            tree = tree[int(k)] if isinstance(tree, list) else tree[k]
        return tree

    class UnsupportedTile(Exception):
        pass

    try:
        selected = locate(params)
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if "lora_b" not in selected:
        return None

    def loss_with_offset(inputs):
        captured = []

        def project(z, b):
            if captured:
                return z @ b
            if z.size != example.seq_len * module.rank or z.shape[-1] != module.rank:
                raise UnsupportedTile
            first = mx.stop_gradient(b[:, :WIDTH])
            frozen = mx.concatenate([first, b[:, WIDTH:]], axis=1) if b.shape[1] > WIDTH else first
            value = z @ frozen
            captured.append(z)
            cols = value[..., :WIDTH] + inputs["offset"].reshape(value[..., :WIDTH].shape)
            return (
                mx.concatenate([cols, value[..., WIDTH:]], axis=-1) if b.shape[1] > WIDTH else cols
            )

        model.update(inputs["params"])
        module.tile_projection = project
        # Checkpoint recomputation cannot capture arrays across the AD boundary.
        # Keep just this block's intermediates alive on the assisted example.
        block._browser_tile = True
        try:
            loss = fn(model, h, example.labels, weight)
            if not captured:
                raise UnsupportedTile
            return loss, captured[0]
        finally:
            module.tile_projection = None
            block._browser_tile = False

    try:
        (loss, z), grad = mx.value_and_grad(loss_with_offset)(
            {"params": params, "offset": mx.zeros((example.seq_len, WIDTH), dtype=mx.float32)}
        )
    except UnsupportedTile:
        return None
    finally:
        model.update(params)
    x = z.reshape(-1, module.rank)
    dy = grad["offset"]
    n = min(MAX_ROWS, x.shape[0])
    chunk, upstream = x[-n:], dy[-n:]
    mx.eval(chunk, upstream)
    stats["site"] = f"{i}.{name}"
    answer = compute_tile(np.asarray(chunk), np.asarray(upstream), stats)
    tile = mx.array(answer) if answer is not None else chunk.T @ upstream
    if x.shape[0] > n:
        tile = tile + x[:-n].T @ dy[:-n]
    target = locate(grad["params"])
    previous = target["lora_b"]
    tile = previous[:, :WIDTH] + tile
    target["lora_b"] = (
        mx.concatenate([tile, previous[:, WIDTH:]], axis=1) if previous.shape[1] > WIDTH else tile
    )
    return loss, grad["params"]
