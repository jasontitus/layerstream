"""Control-plane and HTTP protocol checks. No model, training or accelerator."""

import io
import threading
from http.server import ThreadingHTTPServer

import pytest

from layerstream.native_hub import Broker, Expired
from layerstream.native_service import Handler
from layerstream.native_worker import Client


def caps(name="mac", **changes):
    data = dict(
        version=1,
        name=name,
        platform="macos",
        backend="mlx",
        kinds=["lora", "head", "trial"],
        models=["q4"],
        memory_bytes=1 << 30,
        disk_bytes=1 << 30,
        cached=[],
    )
    return {**data, **changes}


def enqueue(b, **changes):
    args = dict(
        kind="head",
        model="q4",
        spec=dict(rows=1, width=1, vocab=2, scale=1.0, dtype="f16"),
        inputs=dict(weight=b"abcd", x=b"0123", targets=bytes(4)),
    )
    return b.submit(**{**args, **changes})


def test_isolation_recovery_and_prune(tmp_path):
    b = Broker(tmp_path)
    token = b.enroll("mac")
    other = b.enroll("other")
    id = enqueue(b)
    assert b.claim(token, caps(memory_bytes=123)) is None
    assert b.claim(token, caps(disk_bytes=1)) is None
    with pytest.raises(PermissionError):
        b.claim(other, caps())
    job = b.claim(token, caps())
    assert job["id"] == id
    assert b.claim(other, caps("other")) is None
    lease = job["lease"]
    with pytest.raises(Expired):
        b.heartbeat(other, id, lease)
    with pytest.raises(PermissionError):
        b.input(token, id, lease, b.stage(b"secret")["sha256"])
    with pytest.raises(ValueError):
        b.upload(token, id, lease, "../bad", 4, io.BytesIO(b"nope"))
    with pytest.raises(ValueError):
        b.upload(token, id, lease, "dx", 2, io.BytesIO(b"no"))
    b.upload(token, id, lease, "dx", 4, io.BytesIO(b"late"))
    with pytest.raises(ValueError):
        b.finish(token, id, lease, {"loss": float("nan")})
    b.revoke("mac")
    with pytest.raises(PermissionError):
        b.finish(token, id, lease, {"loss": 1})
    second = b.claim(other, caps("other"))
    assert second["id"] == id and lease != second["lease"]
    with pytest.raises(ValueError, match="Missing job outputs"):
        b.finish(other, id, second["lease"], {"loss": 1})
    with pytest.raises(ValueError, match="outstanding"):
        b.prune(hours=0)
    b.cancel(id)
    with pytest.raises(Expired):
        b.heartbeat(other, id, second["lease"])
    assert b.prune(hours=0)["jobs"] == 1
    assert b.status()["jobs"][0]["state"] == "cancelled"
    assert b.prune(hours=0, apply=True)["blobs"] == 4
    assert not b.status()["jobs"]


def test_internet_scope_and_fit(tmp_path):
    b = Broker(tmp_path)
    wan = b.enroll("remote", pool="wan", models=["q4"])
    lan = b.enroll("local", kinds=["trial"], models=["q4"])
    c = caps("remote")
    enqueue(b)
    assert b.claim(wan, c) is None
    id = b.submit(
        model="q4",
        kind="trial",
        pool="wan",
        backend="mlx",
        spec=dict(steps=16, max_seq_len=128),
        inputs={"w0": b"weight"},
        memory_bytes=1024,
    )
    assert b.claim(lan, caps("local", receive_models=["q4"])) is None
    assert b.claim(wan, c) is None
    c.update(receive_models=["q4"])
    for field, value in [
        ("models", ["other"]),
        ("memory_bytes", 1023),
        ("max_steps", 8),
        ("cache_bytes", 3),
        ("backend", "cuda"),
        ("kinds", ["head"]),
    ]:
        assert b.claim(wan, {**c, field: value}) is None
    job = b.claim(wan, c)
    assert job["id"] == id
    b.heartbeat(wan, id, job["lease"])
    with b.db() as db:
        db.execute("UPDATE jobs SET deadline=0 WHERE id=?", (id,))
    newer = b.claim(wan, c)
    with pytest.raises(Expired):
        b.upload(wan, id, job["lease"], "report", 2, io.BytesIO(b"{}"))
    assert newer["id"] == id


def test_hot_worker_priority_and_aliases(tmp_path):
    b = Broker(tmp_path)
    warm = b.enroll("warm", models=["q4"])
    cold = b.enroll("cold")
    assert b.claim(warm, caps("warm", rate=4)) is None
    first = enqueue(b)
    other = enqueue(b, model="other")
    assert b.claim(cold, caps("cold"))["id"] == other
    assert b.claim(warm, caps("warm", rate=4))["id"] == first


def test_wire_round_trip_with_fixture_bytes(tmp_path):
    b = Broker(tmp_path)
    token = b.enroll("mac")
    id = enqueue(b)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.broker = b
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = Client(
                dict(name="mac", token=token, url=f"http://127.0.0.1:{server.server_port}")
            )
            job = client.post("claim", caps(wait_ms=10))["job"]
            ref = dict(id=id, lease=job["lease"])
            prefix = id + "/" + job["lease"]
            assert client.post("heartbeat", ref)["ok"]
            with client.request(
                "GET",
                "input/" + prefix + "/" + job["inputs"]["weight"]["sha256"],
                headers={"Range": "bytes=2-"},
            ) as r:
                assert r.status == 206 and r.read() == b"cd"
            answer = tmp_path / "answer"
            answer.write_bytes(b"test")
            client.upload(prefix, "dx", answer)
            client.post("finish", dict(ref, metrics={"loss": 2}))
            paths, metrics = Broker(tmp_path).wait(id, timeout=0)
            assert paths["dx"].read_bytes() == b"test" and metrics["loss"] == 2
        finally:
            server.shutdown()
            thread.join()
