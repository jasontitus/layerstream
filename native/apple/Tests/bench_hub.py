"""Opt-in Swift HTTPS benchmark. Uses temporary TLS, synthetic data and real broker endpoints."""

from __future__ import annotations

import argparse
import base64
import ipaddress
import json
import os
import ssl
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path
from time import perf_counter

import numpy as np

APPLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APPLE.parents[1] / "src"))

from layerstream.native_compute import compute, io_sizes, memory_bytes  # noqa: E402
from layerstream.native_hub import Broker  # noqa: E402
from layerstream.native_service import Handler  # noqa: E402


class TimedBroker(Broker):
    def __init__(self, root):
        super().__init__(root)
        self.starts = {}
        self.elapsed = {}
        self.downloaded = Counter()

    def poll(self, token, report):
        start = perf_counter()
        job = super().poll(token, report)
        if job:
            self.starts[job["id"]] = start
        return job

    def input(self, token, id, lease, digest):
        path = super().input(token, id, lease, digest)
        self.downloaded[id] += path.stat().st_size
        return path

    def finish(self, token, id, lease, metrics=None, error=None):
        super().finish(token, id, lease, metrics, error)
        self.elapsed[id] = perf_counter() - self.starts[id]


def certificate(root, host="127.0.0.1"):
    """Issue one local certificate. Trust is scoped to the opted-in test session."""

    def ssl_command(*args):
        subprocess.run(
            ["openssl", *args], cwd=root, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

    (root / "test.cnf").write_text(f"""[req]
distinguished_name = dn
prompt = no
[dn]
CN = LayerStream ephemeral test CA
[root]
basicConstraints = critical,CA:TRUE,pathlen:0
keyUsage = critical,keyCertSign,cRLSign
subjectKeyIdentifier = hash
[leaf]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature,keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = IP:{host}
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid
""")
    ssl_command(
        "req",
        "-new",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-days",
        "1",
        "-sha256",
        "-config",
        "test.cnf",
        "-extensions",
        "root",
        "-keyout",
        "ca.key",
        "-out",
        "ca.pem",
    )
    ssl_command("x509", "-in", "ca.pem", "-outform", "DER", "-out", "ca.der")
    ssl_command(
        "req",
        "-new",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-sha256",
        "-config",
        "test.cnf",
        "-subj",
        f"/CN={host}",
        "-keyout",
        "leaf.key",
        "-out",
        "leaf.csr",
    )
    ssl_command(
        "x509",
        "-req",
        "-days",
        "1",
        "-sha256",
        "-in",
        "leaf.csr",
        "-CA",
        "ca.pem",
        "-CAkey",
        "ca.key",
        "-CAcreateserial",
        "-extfile",
        "test.cnf",
        "-extensions",
        "leaf",
        "-out",
        "leaf.pem",
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(root / "leaf.pem", root / "leaf.key")
    return context


def fixtures():
    n, d, r, v = 160, 2048, 4, 8192
    rng = np.random.default_rng(457)

    def array(shape, scale, dtype="<f4"):
        a = rng.random(shape, dtype=np.float32)
        a -= 0.5
        a *= 2 * scale
        return a.astype(dtype, copy=False).tobytes()

    a, b = array((d, r), 0.025), array((r, d), 0.025)
    for _ in range(2):
        yield (
            "lora",
            dict(rows=n, width=d, out=d, rank=r, layer=39, target="o_proj", scale=2.0),
            dict(x=array((n, d), 1), dy=array((n, d), 0.005), a=a, b=b),
        )
    weight = array((v, d), 0.05)
    for _ in range(2):
        yield (
            "head",
            dict(rows=n, width=d, vocab=v, dtype="f32", scale=1.0),
            dict(
                x=array((n, d), 1),
                targets=rng.integers(0, v, n, dtype="<u4").tobytes(),
                weight=weight,
            ),
        )


def launch_device(root, device, peers):
    for peer in peers:
        peer["anchor"] = base64.b64encode((root / "ca.der").read_bytes()).decode()
    subprocess.run(
        [
            "xcrun",
            "devicectl",
            "device",
            "process",
            "launch",
            "--device",
            device,
            "--timeout",
            "45",
            "--terminate-existing",
            "org.layerstream.helper.mobile",
        ],
        stdout=sys.stderr,
        env={
            **os.environ,
            "DEVICECTL_CHILD_LAYERSTREAM_DEVICE_TRIAL": json.dumps(peers),
        },
        check=True,
    )


def check_address(device, host):
    addr = ipaddress.IPv4Address(host)
    if device:
        if not any(
            addr in ipaddress.IPv4Network(block)
            for block in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
        ):
            raise ValueError("Choose the private LAN IPv4 address of this Mac")
    elif not addr.is_loopback:
        raise ValueError("A network benchmark requires --device")


def benchmark(root, engines, device=None, host="127.0.0.1"):
    check_address(device, host)
    hub = TimedBroker(root)
    cert = certificate(root, host)
    peers, jobs = [], {}
    cases = list(fixtures())
    with ThreadingHTTPServer((host, 0), Handler) as server:
        server.broker = hub
        server.socket = cert.wrap_socket(
            server.socket, server_side=True, do_handshake_on_connect=False
        )
        for backend in engines:
            name = "swift-" + backend
            token = hub.enroll(name, kinds=["head", "lora"], models=["synthetic"])
            peers.append(
                dict(
                    url=f"https://{host}:{server.server_port}",
                    token=token,
                    name=name,
                    backend=backend,
                    jobs=len(cases),
                )
            )
            for i, (kind, spec, inputs) in enumerate(cases):
                if memory_bytes(kind, spec) > 512 << 20:
                    raise ValueError("Fixture exceeds the benchmark worker memory")
                key = hub.submit(
                    kind=kind,
                    model="synthetic",
                    spec=spec,
                    inputs=inputs,
                    worker=name,
                    pool="lan",
                    backend=backend,
                )
                jobs[key] = (backend, i)

        pairing = root / "peers.json"
        with os.fdopen(os.open(pairing, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
            json.dump(peers, f)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            if device:
                launch_device(root, device, peers)
                for index, key in enumerate(jobs):
                    hub.wait(key, timeout=180)
                    print(f"Received {index + 1}/{len(jobs)}", flush=True)
            else:
                subprocess.run(
                    [
                        "swift",
                        "test",
                        "-c",
                        "release",
                        "-j",
                        "1",
                        "--filter",
                        "LayerStreamBenchmarks/testTLS",
                    ],
                    cwd=APPLE,
                    env={**os.environ, "LAYERSTREAM_APPLE_LOOPBACK": str(root)},
                    check=True,
                )
        finally:
            server.shutdown()
            thread.join()
    # Verification is outside the measured path, after the Swift worker exits.
    reference = [compute(kind, spec, inputs, "cpu") for kind, spec, inputs in cases]
    seen = set()
    failed = False
    for key in sorted(jobs, key=lambda k: hub.starts.get(k, float("inf"))):
        backend, i = jobs[key]
        kind, spec, inputs = cases[i]
        paths, metrics = hub.wait(key, timeout=0)
        elapsed = hub.elapsed[key]
        expected, expected_metrics = reference[i]
        errors = {}
        ratios = []
        for name, data in expected.items():
            got = np.fromfile(paths[name], dtype="<f4").astype(np.float64)
            want = np.frombuffer(data, dtype="<f4").astype(np.float64)
            diff = np.abs(got - want)
            errors[name] = float(diff.max())
            ratios.append(float((diff / (5e-5 + 5e-4 * np.abs(want))).max()))
        for name, want in expected_metrics.items():
            errors[name] = abs(metrics[name] - want)
            ratios.append(errors[name] / max(5e-5, 5e-4 * abs(want)))
        repeat = (backend, kind) in seen
        seen.add((backend, kind))
        # On the second microbatch only the fixed LoRA matrices or head should hit.
        fixed = ("a", "b") if kind == "lora" else ("weight",)
        downloaded = hub.downloaded[key]
        expected_bytes = sum(len(v) for k, v in inputs.items() if not repeat or k not in fixed)
        passed = downloaded == expected_bytes and all(ratio <= 1 for ratio in ratios)
        failed |= not passed
        print(
            "APPLE_TLS "
            + json.dumps(
                dict(
                    backend=backend,
                    kind=kind,
                    cache="reuse" if repeat else "first",
                    elapsed_ms=1000 * elapsed,
                    rows_per_second=spec["rows"] / elapsed,
                    input_bytes=downloaded,
                    expected_input_bytes=expected_bytes,
                    output_bytes=sum(io_sizes(kind, spec)[1].values()),
                    max_abs_error=errors,
                    worst_tolerance_ratio=max(ratios),
                    metrics=metrics,
                    passed=passed,
                ),
                allow_nan=False,
                sort_keys=True,
            ),
            flush=True,
        )
    if failed:
        raise RuntimeError("Unexpected bytes transferred or numerical tolerance exceeded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["both", "metal", "accelerate"], default="both")
    parser.add_argument("--device", help="Paired iPhone or iPad with the opted-in test build")
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="layerstream-apple-") as path:
        benchmark(
            Path(path).resolve(),
            ["accelerate", "metal"] if args.backend == "both" else [args.backend],
            args.device,
            args.host,
        )
