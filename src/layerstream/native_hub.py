"""Local persistent queue for paired, outbound-only native workers.

Studio owns the control plane. Only the four data-plane operations and leased
blob transfers are exposed to clients. No paths or user credentials on the wire.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

LEASE = 120
KINDS = {"trial", "lora", "head"}
BACKENDS = {"cpu", "cuda", "mlx", "metal", "accelerate"}
MAX_INPUT = 16 << 30
MAX_OUTPUT = 256 << 20
HASH = re.compile("[0-9a-f]{64}")
ID = re.compile("[0-9a-f]{32}")


class Expired(ValueError):
    pass


def name_of(s):
    if not isinstance(s, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,96}", s) or s in (".", ".."):
        raise ValueError("Invalid name, use 1–96 ASCII letters, digits, dot, dash or underscore")
    return s


def number(x, low, high):
    if type(x) not in (int, float) or not low <= x <= high:
        raise ValueError("Number outside range")
    return x


def names(values, limit=128):
    if not isinstance(values, list) or len(values) > limit:
        raise ValueError("Expected a bounded list")
    return sorted(set(map(name_of, values)))


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


def capability(d):
    if d.get("version") != 1 or d.get("backend") not in BACKENDS:
        raise ValueError("Unknown native protocol or backend")
    cached = names(d.get("cached", []), 2048)
    if any(not HASH.fullmatch(v) for v in cached):
        raise ValueError("Invalid cached object")
    return dict(
        platform=name_of(d["platform"]),
        backend=d["backend"],
        cached=cached,
        kinds=names(d["kinds"]),
        models=names(d.get("models", [])),
        receive_models=names(d.get("receive_models", [])),
        max_steps=int(number(d.get("max_steps", 128), 1, 1000000)),
        max_seq=int(number(d.get("max_seq", 4096), 2, 1 << 24)),
        cache_bytes=int(number(d.get("cache_bytes", 1 << 59), 0, 1 << 59)),
        memory_bytes=int(number(d["memory_bytes"], 0, 1 << 55)),
        disk_bytes=int(number(d["disk_bytes"], 0, 1 << 59)),
        rate=number(d.get("rate", 1), 0.0001, 10000),
        mbps=number(d.get("mbps", 100), 0.001, 1e7),
        rtt_ms=number(d.get("rtt_ms", 20), 0, 60000),
    )


def estimate(job, caps):
    """Conservative transport floor plus user-rated compute time. No speed probes."""
    missing = {
        v["sha256"]: v["size"] for v in job["inputs"].values() if v["sha256"] not in caps["cached"]
    }
    download = sum(missing.values())
    if sum({b["sha256"]: b["size"] for b in job["inputs"].values()}.values()) > caps["cache_bytes"]:
        return None
    if caps["memory_bytes"] < job["memory_bytes"] or download > caps["disk_bytes"]:
        return None
    transfer = 8 * (download + job["return_bytes"]) / (1e6 * caps["mbps"])
    transfer += (len(missing) + len(job["outputs"]) + 2) * caps["rtt_ms"] / 1000
    return transfer + job["seconds"] / caps["rate"]


def eligible(job, peer):
    c = peer["caps"]
    if (
        not c
        or job["worker"] not in (None, peer["name"])
        or job["pool"] not in ("any", peer["pool"])
    ):
        return False
    spec = job["spec"]
    if job["kind"] == "trial":
        if spec.get("steps", 0) > c["max_steps"] or spec.get("max_seq_len", 0) > c["max_seq"]:
            return False
        if (
            any(k.startswith("w") for k in job["inputs"])
            and job["model"] not in c["receive_models"]
        ):
            return False
    elif c["backend"] in ("metal", "accelerate"):
        if any(
            spec.get(k, 0) > limit
            for k, limit in (
                ("rows", 8192),
                ("width", 131072),
                ("vocab", 1048576),
                ("out", 131072),
                ("rank", 1024),
            )
        ):
            return False
    return (
        job["kind"] in c["kinds"]
        and job["kind"] in peer["kinds"]
        and (not peer["models"] or job["model"] in peer["models"])
        and (job["kind"] != "trial" or job["model"] in c["models"])
        and job["backend"] in (None, c["backend"])
    )


def fingerprint(token):
    return hashlib.sha256(token.encode()).hexdigest()


class Broker:
    def __init__(self, workspace="."):
        self.workspace = Path(workspace).expanduser().resolve()
        self.root = self.workspace / ".layerstream-native"
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.is_symlink():
            raise ValueError("Private queue directory must not be a symlink")
        self.blobs = self.root / "blobs"
        self.blobs.mkdir(exist_ok=True)
        with self.db() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS snapshots(path TEXT PRIMARY KEY, stamp TEXT, hash TEXT)"
            )
            db.execute("""CREATE TABLE IF NOT EXISTS peers(
                name TEXT PRIMARY KEY, secret TEXT UNIQUE, pool TEXT, kinds TEXT, models TEXT,
                caps TEXT, seen REAL DEFAULT 0)""")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, data TEXT, state TEXT, created REAL, owner TEXT, lease TEXT,
                deadline REAL, attempts INTEGER DEFAULT 0, metrics TEXT, error TEXT, ended REAL)""")
            db.execute("CREATE INDEX IF NOT EXISTS status ON jobs(state,created)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS service(host TEXT, port INTEGER, tls INTEGER, seen REAL)"
            )

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.root / "queue.sqlite", timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def enroll(self, name, *, pool="lan", kinds=None, models=None):
        name = name_of(name)
        kinds = names(
            kinds if kinds is not None else (["trial"] if pool == "wan" else ["head", "lora"])
        )
        models = names(models or [])
        if pool not in ("lan", "wan") or not kinds or not set(kinds) <= KINDS:
            raise ValueError("Choose lan or wan and supported kinds")
        if "trial" in kinds and not models:
            raise ValueError("Specify authorized model aliases for training with --models")
        token = secrets.token_urlsafe(32)
        with self.db() as db:
            if db.execute("SELECT 1 FROM peers WHERE name=?", (name,)).fetchone():
                raise ValueError(
                    "Name already paired. Revoke the existing credential before reusing it."
                )
            db.execute(
                "INSERT INTO peers(name,secret,pool,kinds,models) VALUES(?,?,?,?,?)",
                (name, fingerprint(token), pool, encode(kinds), encode(models)),
            )
        return token

    def revoke(self, name):
        with self.db() as db:
            if not db.execute("DELETE FROM peers WHERE name=?", (name_of(name),)).rowcount:
                raise ValueError("Unknown worker")
            db.execute("UPDATE jobs SET deadline=0 WHERE state='running' AND owner=?", (name,))
            self._expire(db)

    @staticmethod
    def auth(db, token):
        peer = db.execute("SELECT name FROM peers WHERE secret=?", (fingerprint(token),)).fetchone()
        if not peer:
            raise PermissionError("Worker credential not recognized")
        return peer[0]

    @staticmethod
    def stamp(st):
        return encode((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))

    def stage(self, value):
        if isinstance(value, Path) and value.parent == self.blobs and HASH.fullmatch(value.name):
            return dict(sha256=value.name, size=value.stat().st_size)
        if isinstance(value, dict):
            digest = value.get("sha256", "")
            if not HASH.fullmatch(digest) or (self.blobs / digest).stat().st_size != value["size"]:
                raise ValueError("Invalid staged input")
            return dict(sha256=digest, size=value["size"])
        cache_key = None
        if isinstance(value, Path) and value.suffix == ".safetensors" and value.is_file():
            cache_key = str(value.resolve())
            stat = value.stat()
            with self.db() as db:
                prev = db.execute(
                    "SELECT hash FROM snapshots WHERE path=? AND stamp=?",
                    (cache_key, self.stamp(stat)),
                ).fetchone()
            if prev:
                dest = self.blobs / prev["hash"]
                if dest.is_file() and dest.stat().st_size == stat.st_size:
                    return dict(sha256=prev["hash"], size=stat.st_size)
        with tempfile.NamedTemporaryFile(dir=self.blobs, delete=False) as file:
            tmp = Path(file.name)
            try:
                h = hashlib.sha256()
                if isinstance(value, (bytes, bytearray, memoryview)):
                    if len(value) > MAX_INPUT:
                        raise ValueError("Input too large")
                    file.write(value)
                    h.update(value)
                else:
                    src = Path(value)
                    if not src.is_file() or src.stat().st_size > MAX_INPUT:
                        raise ValueError("Use a regular file at most 16 GiB")
                    with src.open("rb") as inp:
                        before = self.stamp(os.fstat(inp.fileno()))
                        while chunk := inp.read(1 << 20):
                            if file.tell() + len(chunk) > MAX_INPUT:
                                raise ValueError("Input exceeded size limit")
                            file.write(chunk)
                            h.update(chunk)
                        if before != self.stamp(src.stat()):
                            raise ValueError("Input changed during snapshot")
                size = file.tell()
                if not 0 < size <= MAX_INPUT:
                    raise ValueError("Invalid blob size")
                file.flush()
                digest = h.hexdigest()
                file.close()
                os.replace(tmp, self.blobs / digest)
                if cache_key:
                    with self.db() as db:
                        db.execute(
                            "INSERT OR REPLACE INTO snapshots VALUES(?,?,?)",
                            (cache_key, before, digest),
                        )
                return dict(sha256=digest, size=size)
            finally:
                tmp.unlink(missing_ok=True)

    def submit(
        self,
        *,
        kind,
        model,
        spec,
        inputs,
        memory_bytes=None,
        backend=None,
        worker=None,
        pool=None,
        seconds=1,
    ):
        if kind not in KINDS or not isinstance(spec, dict) or len(encode(spec)) > 262144:
            raise ValueError("Invalid native job")
        if not 1 <= len(inputs) <= 512 or (backend and backend not in BACKENDS):
            raise ValueError("Invalid job inputs or backend")
        pool = pool or "lan"
        if pool not in ("lan", "wan", "any"):
            raise ValueError("Invalid worker pool")
        blobs = {name_of(k): self.stage(v) for k, v in inputs.items()}
        if kind == "trial":
            if backend not in ("mlx", "cuda"):
                raise ValueError("Trial requires mlx or cuda")
            outputs = {"adapter": MAX_OUTPUT, "report": 2 << 20}
            if "candidate" in blobs:
                del outputs["adapter"]
            predicted = 65536 if "candidate" in blobs else 8 << 20
        else:
            from .native_compute import io_sizes
            from .native_compute import memory_bytes as required

            expected, outputs = io_sizes(kind, spec)
            if {k: v["size"] for k, v in blobs.items()} != expected or max(
                outputs.values()
            ) > MAX_OUTPUT:
                raise ValueError("Tensor byte counts do not match the operation")
            memory_bytes = max(memory_bytes or 0, required(kind, spec))
            predicted = sum(outputs.values())
        job = dict(
            id=secrets.token_hex(16),
            kind=kind,
            model=name_of(model),
            spec=spec,
            inputs=blobs,
            worker=name_of(worker) if worker is not None else None,
            pool=pool,
            backend=backend,
            seconds=number(seconds, 0, 1e8),
            outputs=outputs,
            return_bytes=predicted,
            memory_bytes=int(number(memory_bytes, 1, 1 << 55)),
        )
        with self.db() as db:
            db.execute(
                "INSERT INTO jobs(id,data,state,created) VALUES(?,?,'queued',?)",
                (job["id"], encode(job), time.time()),
            )
        return job["id"]

    @staticmethod
    def _expire(db):
        now = time.time()
        db.execute(
            """UPDATE jobs SET state=CASE WHEN attempts>=3 THEN 'failed' ELSE 'queued' END,
                error='Lease expired',lease=NULL,deadline=NULL
                WHERE state='running' AND deadline<=?""",
            (now,),
        )

    @staticmethod
    def _peers(db):
        return [
            dict(
                name=p["name"],
                pool=p["pool"],
                models=json.loads(p["models"]),
                kinds=json.loads(p["kinds"]),
                caps=json.loads(p["caps"] or "{}"),
                seen=p["seen"],
            )
            for p in db.execute("SELECT * FROM peers")
        ]

    def poll(self, token, report):
        deadline = time.monotonic() + number(report.get("wait_ms", 0), 0, 15000) / 1000
        while True:
            job = self.claim(token, report)
            if job or time.monotonic() >= deadline:
                return job
            # Watch for changes without holding a write lock or rewriting cache inventories.
            with self.db() as db:
                db.commit()
                if db.execute("SELECT 1 FROM jobs WHERE state='queued' LIMIT 1").fetchone():
                    break
                until = min(deadline, time.monotonic() + 5)
                while time.monotonic() < until:
                    time.sleep(0.05)
                    if db.execute("SELECT 1 FROM jobs WHERE state='queued' LIMIT 1").fetchone():
                        break
        return self.claim(token, report)

    def claim(self, token, report):
        caps = capability(report)
        with self.db() as db:
            name = self.auth(db, token)
            if name != report["name"]:
                raise PermissionError("Name differs from paired identity")
            self._expire(db)
            now = time.time()
            db.execute("UPDATE peers SET seen=?,caps=? WHERE name=?", (now, encode(caps), name))
            busy = {r[0] for r in db.execute("SELECT owner FROM jobs WHERE state='running'")}
            if name in busy:
                return None
            idle = [p for p in self._peers(db) if now - p["seen"] < 10 and p["name"] not in busy]
            choices = []
            for item in db.execute(
                "SELECT data,created FROM jobs WHERE state='queued' ORDER BY created"
            ):
                job = json.loads(item["data"])
                costs = {p["name"]: estimate(job, p["caps"]) for p in idle if eligible(job, p)}
                mine = costs.get(name)
                if mine is None:
                    continue
                age = now - item["created"]
                best = min(v for v in costs.values() if v is not None)
                if age < 4 and mine > best * 1.05:
                    continue
                choices.append((mine / (1 + age / 15), job))
                if len(choices) >= 32:
                    break
            if not choices:
                return None
            job = min(choices, key=lambda pair: pair[0])[1]
            lease = secrets.token_hex(16)
            db.execute(
                """UPDATE jobs SET owner=?,lease=?,deadline=?,attempts=attempts+1,
                        state='running',error=NULL WHERE id=?""",
                (name, lease, now + LEASE, job["id"]),
            )
            return dict(
                {k: job[k] for k in ("id", "kind", "model", "inputs", "spec", "memory_bytes")},
                lease=lease,
                lease_seconds=LEASE,
            )

    def _leased(self, db, token, id, lease):
        name = self.auth(db, token)
        row = db.execute(
            """SELECT data FROM jobs WHERE id=? AND state='running' AND owner=? AND lease=? AND deadline>?""",
            (id, name, lease, time.time()),
        ).fetchone()
        if not row:
            raise Expired("Unknown or stale lease")
        return json.loads(row[0])

    def heartbeat(self, token, id, lease):
        with self.db() as db:
            self._leased(db, token, id, lease)
            db.execute("UPDATE peers SET seen=? WHERE secret=?", (time.time(), fingerprint(token)))
            db.execute("UPDATE jobs SET deadline=? WHERE id=?", (time.time() + LEASE, id))

    def input(self, token, id, lease, digest):
        with self.db() as db:
            job = self._leased(db, token, id, lease)
            if digest not in {b["sha256"] for b in job["inputs"].values()}:
                raise PermissionError("Blob outside lease")
            return self.blobs / digest

    def upload(self, token, id, lease, key, length, stream):
        with self.db() as db:
            job = self._leased(db, token, id, lease)
            size = job["outputs"].get(key, 0)
            if not 0 < length <= size or (job["kind"] != "trial" and length != size):
                raise ValueError("Invalid output or length")
        dest = self.root / "results" / id / lease
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest, delete=False) as out:
            tmp = Path(out.name)
            try:
                left = length
                while left:
                    buf = stream.read(min(1 << 20, left))
                    if not buf:
                        raise ValueError("Short output")
                    out.write(buf)
                    left -= len(buf)
                out.close()
                with self.db() as db:
                    self._leased(db, token, id, lease)
                    os.replace(tmp, dest / key)
            finally:
                tmp.unlink(missing_ok=True)

    def finish(self, token, id, lease, metrics=None, error=None):
        with self.db() as db:
            job = self._leased(db, token, id, lease)
            if error is not None:
                if not isinstance(error, str) or not error.strip():
                    raise ValueError("Expected a short error")
                db.execute(
                    "UPDATE jobs SET state='failed',error=?,ended=? WHERE id=?",
                    (error[:600], time.time(), id),
                )
                return
            values = metrics or {}
            if not isinstance(values, dict) or len(values) > 64:
                raise ValueError("Use numeric metrics")
            for k, v in values.items():
                name_of(k)
                if type(v) not in (int, float) or not math.isfinite(v):
                    raise ValueError("Expected finite metrics")
            if job["kind"] == "head" and values.get("loss", -1) < 0:
                raise ValueError("Missing CE loss")
            if not all((self.root / "results" / id / lease / k).is_file() for k in job["outputs"]):
                raise ValueError("Missing job outputs")
            db.execute(
                "UPDATE jobs SET state='completed',metrics=?,ended=? WHERE id=?",
                (encode(values), time.time(), id),
            )

    def cancel(self, id):
        with self.db() as db:
            db.execute(
                "UPDATE jobs SET state='cancelled',ended=? WHERE id=? AND state IN ('queued','running')",
                (time.time(), id),
            )

    def wait(self, id, timeout=120):
        end = time.monotonic() + timeout
        while True:
            with self.db() as db:
                self._expire(db)
                row = db.execute("SELECT * FROM jobs WHERE id=?", (id,)).fetchone()
                if not row:
                    raise ValueError("Unknown job")
                if row["state"] == "completed":
                    root = self.root / "results" / id / row["lease"]
                    return {k: root / k for k in json.loads(row["data"])["outputs"]}, json.loads(
                        row["metrics"]
                    )
                if row["state"] not in ("queued", "running"):
                    raise RuntimeError(row["error"] or row["state"])
            if time.monotonic() >= end:
                raise TimeoutError("No result before timeout")
            time.sleep(0.05)

    def prune(self, *, hours, apply=False):
        """Run while stopped. Keep shared blobs referenced by any surviving job."""
        cutoff = time.time() - number(hours, 0, 1e6) * 3600
        with self.db() as db:
            keep = set()
            remove = []
            for row in db.execute("SELECT * FROM jobs"):
                if row["state"] in ("running", "queued"):
                    raise ValueError("Finish or cancel outstanding jobs before pruning")
                if (row["ended"] or row["created"]) < cutoff:
                    remove.append(row["id"])
                else:
                    keep.update(b["sha256"] for b in json.loads(row["data"])["inputs"].values())
            unused = [
                p
                for p in self.blobs.iterdir()
                if HASH.fullmatch(p.name) and p.name not in keep and p.stat().st_mtime < cutoff
            ]
            stats = dict(
                jobs=len(remove),
                blobs=len(unused),
                bytes=sum(p.stat().st_size for p in unused),
                applied=apply,
            )
            if apply:
                for key in remove:
                    out = self.root / "results" / key
                    if out.exists() and ID.fullmatch(key):
                        shutil.rmtree(out)
                    db.execute("DELETE FROM jobs WHERE id=?", (key,))
                for path in unused:
                    db.execute("DELETE FROM snapshots WHERE hash=?", (path.name,))
                    path.unlink(missing_ok=True)
            return stats

    def announce(self, host, port, tls):
        with self.db() as db:
            db.execute("DELETE FROM service")
            if host:
                db.execute(
                    "INSERT INTO service VALUES(?,?,?,?)", (host, port, int(tls), time.time())
                )

    def status(self):
        with self.db() as db:
            self._expire(db)
            peers = self._peers(db)
            info = db.execute("SELECT * FROM service WHERE seen>?", (time.time() - 20,)).fetchone()
            jobs = []
            for r in db.execute(
                "SELECT * FROM jobs ORDER BY state IN ('queued','running') DESC, created DESC LIMIT 100"
            ):
                data = json.loads(r["data"])
                placement = None
                if r["state"] == "queued":
                    candidates = [
                        p for p in peers if time.time() - p["seen"] < 65 and eligible(data, p)
                    ]
                    fits = [(estimate(data, p["caps"]), p["name"]) for p in candidates]
                    fits = sorted(x for x in fits if x[0] is not None)
                    if not candidates:
                        placement = "Waiting for an authorized worker with matching settings"
                    elif not fits:
                        placement = "Waiting for sufficient memory, cache space or disk"
                    else:
                        placement = f"Best estimated fit: {fits[0][1]}"
                jobs.append(
                    dict(
                        id=r["id"],
                        kind="evaluation" if "candidate" in data["inputs"] else data["kind"],
                        model=data["model"],
                        state=r["state"],
                        placement=placement,
                        worker=r["owner"] if r["state"] != "queued" else data["worker"],
                        pool=data["pool"],
                        attempts=r["attempts"],
                        error=r["error"],
                        metrics=json.loads(r["metrics"] or "{}"),
                        created=r["created"],
                        inputs_bytes=sum(b["size"] for b in data["inputs"].values()),
                        memory_bytes=data["memory_bytes"],
                    )
                )
            for p in peers:
                p["cached"] = len(p["caps"].pop("cached", []))
                p["online"] = time.time() - p["seen"] < 65
            return dict(workers=peers, jobs=jobs, service=dict(info) if info else None)
