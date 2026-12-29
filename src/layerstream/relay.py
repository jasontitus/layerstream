"""Explicitly scoped, read-only boundary cache replication. No Studio or training API."""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import math
import os
import re
import secrets
import ssl
import stat
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .quant_cache import CACHE_FORMAT_VERSION, CacheEntryMeta, PackedBoundaryCache
from .trainer import _atomic_write_json, _cache_access, _producer_dir, _sha

MAX_BATCH = 64
MAX_ROW = 512 << 20
MAX_PACK = 512 << 20
MAX_MANIFEST = 64 << 20


def read_token(path, create=False):
    path = Path(path).expanduser()
    if create and not path.exists():
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(secrets.token_urlsafe(32) + "\n")
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_size > 256
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise PermissionError("Use an owner-only regular token file (chmod 600)")
    token = path.read_text().strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
        raise ValueError("Use an independent 32–128 character random URL-safe token")
    return token


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, *args):
        pass

    def authorized(self):
        return hmac.compare_digest(self.headers.get("Authorization", "").encode(), self.server.auth)

    def headers_for(self, status, n, mime="application/octet-stream"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(n))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

    def reply(self, status=200, data=b"", mime="application/octet-stream"):
        if status >= 400:
            self.close_connection = True
        self.headers_for(status, len(data), mime)
        if data:
            self.wfile.write(data)

    def read_body(self, limit):
        n = int(self.headers.get("Content-Length", "-1"))
        if not 0 <= n <= limit or self.headers.get("Transfer-Encoding"):
            raise ValueError("Invalid size")
        data = self.rfile.read(n)
        if len(data) != n:
            raise ValueError("Truncated body")
        return data


def service(args, handler):
    server = ThreadingHTTPServer((args.host, args.port), handler, bind_and_activate=False)
    server.auth = ("Bearer " + read_token(args.token_file, True)).encode()
    if bool(args.cert) != bool(args.key):
        raise ValueError("Supply both --cert and --key")
    if args.cert and args.key:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(args.cert, args.key)
        server.socket = ctx.wrap_socket(
            server.socket, server_side=True, do_handshake_on_connect=False
        )
    elif args.host != "127.0.0.1":
        raise ValueError("Non-loopback listeners require --cert and --key")
    server.server_bind()
    server.server_activate()
    return server


def validate_entry(key, e, mode):
    q = e["quant_meta"]
    if (
        not re.fullmatch("[0-9a-f]{64}", key)
        or e["key"] != key
        or not re.fullmatch("[0-9a-f]{64}", e["sha256"])
        or q["mode"] != mode
        or mode not in ("bf16", "fp8", "int4")
    ):
        raise ValueError("Invalid cache key or precision")
    shape = q["shape"]
    if not 2 <= len(shape) <= 3 or not all(type(n) is int and 0 < n <= 2**24 for n in shape):
        raise ValueError("Invalid cache dimensions")
    size = math.prod(shape)
    if mode == "bf16":
        length = size * 2
    else:
        g = q["group_size"]
        if type(g) is not int or not 1 <= g <= 65536 or (mode == "int4" and g % 2):
            raise ValueError("Invalid quantization group")
        groups = (size + g - 1) // g
        if q["num_groups"] != groups or q["pad"] != groups * g - size or q["scale_dtype"] != "bf16":
            raise ValueError("Inconsistent scale metadata")
        length = groups * (2 + g if mode == "fp8" else 4 + g // 2)
    if type(e["length"]) is not int or not length == e["length"] <= MAX_ROW:
        raise ValueError("Invalid cache row length")


def _validate_receipt(binding, files):
    if not isinstance(files, dict) or binding.get("source_sha256") != _sha(files):
        raise ValueError("Missing or invalid producer receipt")
    for name, digest in files.items():
        if (Path(name).is_absolute() or ".." in Path(name).parts
                or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
            raise ValueError("Invalid shard identity in producer receipt")


def snapshot(root):
    meta = json.loads((root / "binding.json").read_text())
    index = json.loads((root / "index.json").read_text())
    mode = index["cache_dtype"]
    if index["format"] != CACHE_FORMAT_VERSION or meta["format"] != CACHE_FORMAT_VERSION:
        raise ValueError("Incompatible boundary cache")
    if "source_sha256" in meta["binding"]:
        with os.fdopen(os.open(root / "source_files.json", os.O_RDONLY | os.O_NOFOLLOW)) as f:
            files = json.load(f)
        _validate_receipt(meta["binding"], files)
        meta["source_files"] = files
    rows = {}
    for key, e in index["entries"].items():
        validate_entry(key, e, mode)
        name = e["pack_file"]
        if not re.fullmatch(r"pack_[0-9]+\.bin", name) or (root / name).is_symlink():
            raise ValueError("Invalid cache pack path")
        if e["offset"] < 0 or (root / name).stat().st_size < e["offset"] + e["length"]:
            raise ValueError("Invalid cache pack range")
        rows[key] = {k: e[k] for k in ("key", "length", "sha256", "quant_meta")}
    data = json.dumps(dict(meta, cache_dtype=mode, entries=rows), separators=(",", ":")).encode()
    if len(data) > MAX_MANIFEST:
        raise ValueError("Split this cache into smaller snapshots")
    return index["entries"], data


class CacheHandler(Handler):
    def do_GET(self):
        if not self.authorized():
            return self.reply(401)
        if self.path != "/manifest":
            return self.reply(404)
        self.reply(200, self.server.manifest, "application/json")

    def do_POST(self):
        if not self.authorized():
            return self.reply(401)
        if self.path != "/rows":
            return self.reply(404)
        try:
            keys = json.loads(self.read_body(8192))
            if not isinstance(keys, list) or not 1 <= len(keys) <= MAX_BATCH:
                raise ValueError("Invalid batch")
            rows = [self.server.entries[k] for k in keys]
            if sum(row["length"] for row in rows) > MAX_PACK or len(set(keys)) != len(keys):
                raise ValueError("Invalid batch")
        except (KeyError, ValueError, TypeError):
            return self.reply(400)
        self.headers_for(200, sum(row["length"] for row in rows))
        for row in rows:
            path = self.server.root / row["pack_file"]
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
                f.seek(row["offset"])
                left = row["length"]
                while left:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        self.close_connection = True
                        return
                    self.wfile.write(chunk)
                    left -= len(chunk)


def serve_cache(args):
    root = Path(args.directory).expanduser().resolve()
    entries, manifest = snapshot(root)
    with service(args, CacheHandler) as server:
        server.entries, server.manifest, server.root = entries, manifest, root
        print(f"Read-only snapshot of {len(entries)} rows at {server.server_address}", flush=True)
        server.serve_forever()


def receive_batch(cache, rows, response):
    """Stage a whole pack and commit the index only after verifying every byte."""
    idx = cache._active_pack_idx + 1
    while (cache.dir / f"pack_{idx:04d}.bin").exists():
        idx += 1
    path = cache.dir / f"pack_{idx:04d}.bin"
    staged = {}
    with path.open("xb") as out:
        try:
            for e in rows:
                start = out.tell()
                sha = hashlib.sha256()
                left = e["length"]
                while left:
                    buf = response.read(min(left, 1 << 20))
                    if not buf:
                        raise ValueError("Truncated response")
                    sha.update(buf)
                    out.write(buf)
                    left -= len(buf)
                if sha.hexdigest() != e["sha256"]:
                    raise ValueError("Downloaded activation checksum mismatch")
                staged[e["key"]] = CacheEntryMeta(
                    key=e["key"],
                    quant_meta=e["quant_meta"],
                    sha256=e["sha256"],
                    length=e["length"],
                    pack_file=path.name,
                    offset=start,
                )
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    cache.entries.update(staged)
    cache.total_bytes += sum(e.length for e in staged.values())
    cache._active_pack_idx = idx
    cache.flush_index()


def batches(rows):
    batch, size = [], 0
    for e in rows:
        if len(batch) == MAX_BATCH or size + e["length"] > MAX_PACK:
            yield batch
            batch, size = [], 0
        batch.append(e)
        size += e["length"]
    if batch:
        yield batch


def pull(args):
    if not math.isfinite(args.quota) or args.quota <= 0:
        raise ValueError("Use a positive, finite quota in GiB")
    u = urlsplit(args.url)
    if not u.hostname or u.username or u.path not in ("", "/") or u.query or u.fragment:
        raise ValueError("Use the relay origin only")
    if u.scheme == "https":
        conn = http.client.HTTPSConnection(
            u.hostname, u.port, timeout=60, context=ssl.create_default_context(cafile=args.ca)
        )
    elif u.scheme == "http" and u.hostname == "127.0.0.1":
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
    else:
        raise ValueError("Use HTTPS or a loopback SSH tunnel")
    headers = {"Authorization": "Bearer " + read_token(args.token_file)}
    try:
        conn.request("GET", "/manifest", headers=headers)
        res = conn.getresponse()
        if res.status != 200 or not res.length or res.length > MAX_MANIFEST:
            raise ValueError(f"Invalid cache manifest (HTTP {res.status})")
        meta = json.loads(res.read())
        if meta.get("format") != CACHE_FORMAT_VERSION:
            raise ValueError("Incompatible cache format")
        binding = meta["binding"]
        mode = meta["cache_dtype"]
        if (
            mode not in ("bf16", "fp8", "int4")
            or not isinstance(binding, dict)
            or binding.get("backend_family") != "hf-causal-lm"
            or not re.fullmatch("[0-9a-f]{64}", binding.get("model_sha256", ""))
            or type(binding.get("boundary_layer")) is not int
            or binding["boundary_layer"] < 0
            or type(binding.get("hidden_size")) is not int
            or binding["hidden_size"] < 1
        ):
            raise ValueError("Invalid model binding or precision")
        if args.model_sha and binding["model_sha256"] != args.model_sha:
            raise ValueError("Model digest mismatch")
        files = meta.get("source_files")
        _validate_receipt(binding, files)
        keys = meta["entries"].keys()
        if args.keys:
            keys = dict.fromkeys(Path(args.keys).read_text().split())
        if not keys:
            raise ValueError("No rows requested")
        for key in keys:
            if key not in meta["entries"]:
                raise ValueError("Requested row missing from snapshot")
            validate_entry(key, meta["entries"][key], mode)
        dest = Path(args.directory).expanduser().resolve()
        with _cache_access(dest, False):
            if (dest / "index.json").exists() and json.loads((dest / "index.json").read_text())[
                "cache_dtype"
            ] != mode:
                raise ValueError("Destination precision mismatch")
            marker = dest / "source_files.json"
            fresh = _producer_dir(dest) is None
            if not fresh and (not (dest / "binding.json").is_file() or not marker.is_file()
                              or json.loads(marker.read_text()) != files):
                raise ValueError("Missing or inconsistent local producer receipt")
            cache = PackedBoundaryCache(dest, binding, cache_dtype=mode, disk_quota_gb=args.quota)
            if fresh:
                _atomic_write_json(marker, files)
            missing = []
            for key in keys:
                e = meta["entries"][key]
                if cache.has(key):
                    local = cache.entries[key]
                    if local.sha256 != e["sha256"] or local.quant_meta != e["quant_meta"]:
                        raise ValueError("Local activation differs from source")
                    cache._read_raw_slice(key, verify_checksum=True)
                else:
                    missing.append(e)
            total = sum(e["length"] for e in missing)
            if total + cache.total_bytes > cache.quota_bytes:
                raise ValueError("Would exceed local cache quota")
            for batch in batches(missing):
                conn.request("POST", "/rows", json.dumps([e["key"] for e in batch]), headers)
                res = conn.getresponse()
                if res.status != 200 or res.length != sum(e["length"] for e in batch):
                    raise ValueError("Relay rejected batch or size mismatch")
                receive_batch(cache, batch, res)
            print(
                json.dumps(
                    {"copied": len(missing), "bytes": total, "reused": len(keys) - len(missing)}
                )
            )
        return 0
    finally:
        conn.close()


def public_metrics(snap):
    """Explicit allowlist. Never include log text, paths, names or user-provided labels."""
    from .telemetry import finite

    status = snap["status"]
    state = status.get("state")
    states = ("running", "initializing", "queued", "interrupted", "failed", "completed", "stopped")

    def numbers(src, keys):
        return {k: src[k] for k in keys if finite(src.get(k))}

    report = numbers(status, ("updated_at", "step", "total_steps", "best_step", "best_val_nll"))
    report["state"] = state if state in states else "unknown"
    report["training"] = [
        numbers(e, ("step", "loss", "grad_norm", "tok_per_sec", "step_sec"))
        for e in snap["train_curve"]
    ]
    report["validation"] = [numbers(e, ("step", "nll", "perplexity")) for e in snap["val_curve"]]
    report["memory"] = [
        numbers(e, ("ts", "step", "active_memory_gb", "peak_memory_gb", "process_rss_gb"))
        for e in snap["telemetry"]["points"]
    ]
    report["eta"] = numbers(snap["telemetry"].get("eta") or {}, ("finish", "seconds"))
    return report


class MetricsHandler(Handler):
    def do_GET(self):
        from .supervisor import read_run_snapshot

        if not self.authorized():
            return self.reply(401)
        if self.path != "/metrics":
            return self.reply(404)
        snap = read_run_snapshot(self.server.root)
        self.reply(
            200, json.dumps(public_metrics(snap), allow_nan=False).encode(), "application/json"
        )


def serve_metrics(args):
    root = Path(args.directory).expanduser().resolve()
    if not (root / "status.json").is_file():
        raise ValueError("Choose one existing run")
    with service(args, MetricsHandler) as server:
        server.root = root
        print(f"Read-only metrics at {server.server_address}/metrics", flush=True)
        server.serve_forever()


def add_commands(sub):
    from .phone import serve_phone

    for name, fn, port, help_text in (
        ("share-cache", serve_cache, 8790, "Read-only cache snapshot"),
        ("phone", serve_phone, 8791, "Foreground browser gradient service"),
        ("share-metrics", serve_metrics, 8792, "Read-only numerical metrics for one run"),
    ):
        sp = sub.add_parser(name, help=help_text)
        if name != "phone":
            sp.add_argument("directory")
        sp.add_argument("--host", default="127.0.0.1")
        sp.add_argument("--port", type=int, default=port)
        sp.add_argument("--cert")
        sp.add_argument("--key")
        sp.add_argument("--token-file", required=True)
        sp.set_defaults(func=fn)
    sp = sub.add_parser(
        "pull-cache", help="Copy missing verified rows from a trusted cache snapshot"
    )
    sp.add_argument("url")
    sp.add_argument("directory")
    sp.add_argument("--keys", help="Text file of token-row keys, whitespace separated")
    sp.add_argument("--model-sha")
    sp.add_argument("--ca")
    sp.add_argument("--token-file", required=True)
    sp.add_argument("--quota", default=256, type=float)
    sp.set_defaults(func=pull)
