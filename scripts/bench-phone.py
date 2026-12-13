"""Run from the repository with the project Python and Playwright on NODE_PATH.

NODE_PATH="$HOME/.npm/_npx/e41f203b7505f1fb/node_modules" .venv/bin/python scripts/bench-phone.py

Only synthetic host-to-host arithmetic and loopback HTTP. No checkpoint, training
data, production token, existing phone listener, or Unix socket is used.
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from layerstream import phone  # noqa: E402

SHAPES = ((160, 4), (512, 32))
WARMUPS, SAMPLES = 4, 15


def tensor(rows, cols, seed, scale):
    # Same deterministic hash as bench-browser.cjs. Power-of-two scales.
    v = np.arange(seed, rows * cols + seed, dtype=np.uint32)
    v = (v ^ (v >> 16)) * np.uint32(0x7FEB352D)
    v = (v ^ (v >> 15)) * np.uint32(0x846CA68B)
    return (
        (((v ^ (v >> 16)).astype(np.float64) / (2**31) - 1) * scale)
        .astype("<f4")
        .reshape(rows, cols)
    )


def tile(n, r):
    return tensor(n, r, 1, 0.125), tensor(n, 64, 29833, 0.0001220703125)


def summary(samples):
    if not samples:
        return {"samples": 0}
    return dict(
        samples=len(samples),
        mean_ms=float(np.mean(samples)),
        median_ms=float(np.median(samples)),
        p95_ms=float(np.percentile(samples, 95)),
    )


def series(broker, n, r):
    z, dy = tile(n, r)
    ref = z.astype(np.float64).T @ dy.astype(np.float64)
    packet = phone.HEADER.pack(n, r, 64) + z.tobytes() + dy.tobytes()
    times, waits, accepted, max_err = [], [], 0, 0.0
    for i in range(-WARMUPS, SAMPLES):
        job = phone.Job(packet, r * 64 * 4)
        start = time.perf_counter()
        while True:
            with broker.ready:
                if broker.waiters:
                    break
            if time.perf_counter() - start > 4:
                raise TimeoutError("Phone did not poll for a tile")
            time.sleep(0.0005)
        begin = time.perf_counter()
        answer = broker.submit(job)
        end = time.perf_counter()
        if i >= 0:
            waits.append((begin - start) * 1000)
        if not answer:  # Actual trainer deadline applies, do not count a miss as a fast tile.
            continue
        actual = np.frombuffer(answer, dtype="<f4").reshape(r, 64)
        if not np.allclose(actual, ref, rtol=1e-4, atol=1e-8):
            raise ValueError("HTTP gradient differs from FP64 estimate")
        if i >= 0:
            max_err = max(max_err, float(np.abs(actual - ref).max()))
            accepted += int(np.allclose(actual, ref, rtol=1e-5, atol=1e-9))
            times.append((end - begin) * 1000)
    return dict(
        n=n,
        rank=r,
        delivered=summary(times),
        waiting_for_poll=summary(waits),
        missed=SAMPLES - len(times),
        accepted=accepted,
        max_abs_error=max_err,
    )


class Harness(phone.Mobile):
    # Browser routes, authentication, GET and POST all use the production Mobile handler.
    def do_PUT(self):
        if not self.authorized():
            return self.reply(401)
        if self.path == "/bench/reset":
            # A previous tab can leave a 12-second long poll. Isolate it from the next tab.
            self.server.broker = phone.Broker()
            return self.reply(204)
        if self.path != "/bench/series":
            return self.reply(404)
        try:
            results = [series(self.server.broker, *shape) for shape in SHAPES]
        except (TimeoutError, ValueError) as e:
            return self.reply(500, str(e).encode())
        self.reply(200, json.dumps(results).encode(), "application/json")


def native():
    try:
        import mlx.core as mx
    except ImportError:
        return {"skipped": "MLX unavailable"}
    if not mx.metal.is_available():
        return {"skipped": "Metal unavailable"}
    mx.set_default_device(mx.gpu)

    def run(values, op, refs, atol, rtol):
        samples = []
        for i in range(-WARMUPS, SAMPLES):
            start = time.perf_counter()
            results = op(*(mx.array(v) for v in values))
            mx.eval(*results)
            host = [np.array(v, copy=True) for v in results]
            elapsed = time.perf_counter() - start
            if i >= 0:
                samples.append(elapsed * 1000)
            if i in (-1, SAMPLES - 1):
                for actual, ref in zip(host, refs, strict=True):
                    np.testing.assert_allclose(actual, ref, atol=atol, rtol=rtol)
        return dict(
            **summary(samples),
            max_abs_error=max(float(np.abs(a - r).max()) for a, r in zip(host, refs, strict=True)),
        )

    tiles = []
    for n, r in SHAPES:
        z, dy = tile(n, r)
        ref = z.astype(np.float64).T @ dy.astype(np.float64)
        tile_result = run([z, dy], lambda z, dy: [z.T @ dy], [ref], 1e-8, 1e-4)
        tiles.append(dict(n=n, rank=r, **tile_result))

    def lora(x, a, b, dy):
        dz = dy @ b.T
        return [x.T @ dz, (x @ a).T @ dy, dz @ a.T]

    values = [
        tensor(160, 2048, 1, 1),
        tensor(2048, 4, 401001, 1 / 32),
        tensor(4, 2048, 501003, 1 / 32),
        tensor(160, 2048, 631007, 1 / 1024),
    ]
    refs = lora(*(v.astype(np.float64) for v in values))
    return dict(tiles=tiles, dense=run(values, lora, refs, 5e-5, 5e-4))


def browser(url, token):
    script = Path(__file__).with_name("bench-browser.cjs")
    proc = subprocess.Popen(
        ["node", script, url],
        env={**os.environ, "PHONE_TOKEN": token},
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = proc.communicate(timeout=140)
        if proc.returncode:
            raise RuntimeError(f"Browser harness exited with code {proc.returncode}")
        return json.loads(output)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def main():
    def stop(*_):
        raise SystemExit(128 + signal.SIGTERM)

    signal.signal(signal.SIGTERM, stop)
    token = secrets.token_urlsafe(32)
    with ThreadingHTTPServer(("127.0.0.1", 0), Harness) as server:
        server.auth = ("Bearer " + token).encode()
        server.broker = phone.Broker()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = browser(f"http://127.0.0.1:{server.server_port}", token)
        finally:
            server.shutdown()
            thread.join()
    result["mlx"] = native()
    result["http_deadline_ms"] = phone.WAIT * 1000
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
