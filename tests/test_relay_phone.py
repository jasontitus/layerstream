"""Local fixture coverage for replication, browser gradients and resident configuration."""

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from layerstream import phone, relay, warm
from layerstream.config import RunConfig
from layerstream.quant_cache import PackedBoundaryCache, token_row_key


@pytest.mark.parametrize("mode", ["bf16", "fp8", "int4"])
def test_snapshot_pack_roundtrip(tmp_path, mode):
    binding = dict(
        model_sha256="b" * 64, boundary_layer=38, hidden_size=7, backend_family="hf-causal-lm"
    )
    source = PackedBoundaryCache(tmp_path / "src", binding, cache_dtype=mode)
    keys = [token_row_key([i]) for i in range(2)]
    for i, k in enumerate(keys):
        source.put(k, np.arange(21, dtype=np.float32).reshape(3, 7) + i, ref_logprob=1.0)
    source.flush_index()
    entries, data = relay.snapshot(source.dir)
    rows = list(json.loads(data)["entries"].values())
    assert all("pack_file" not in row and "ref_logprob" not in row for row in rows)
    encoded = b"".join(bytes(source._read_raw_slice(k)[0]) for k in entries)
    dest = PackedBoundaryCache(tmp_path / "dest", binding, cache_dtype=mode)
    for bad in (encoded[:-1], encoded[:-1] + bytes([encoded[-1] ^ 1])):
        with pytest.raises(ValueError):
            relay.receive_batch(dest, rows, io.BytesIO(bad))
        assert not dest.entries and not list(dest.dir.glob("*.bin"))
    relay.receive_batch(dest, rows, io.BytesIO(encoded))
    reopened = PackedBoundaryCache(dest.dir, binding, cache_dtype=mode)
    for k in keys:
        np.testing.assert_array_equal(source.get(k), reopened.get(k, verify_checksum=True))
    rows[0]["length"] += 1
    with pytest.raises(ValueError):
        relay.validate_entry(rows[0]["key"], rows[0], mode)


def test_private_token_and_batches(tmp_path):
    path = tmp_path / "token"
    assert relay.read_token(path, True) == relay.read_token(path)
    path.chmod(0o644)
    with pytest.raises(PermissionError):
        relay.read_token(path)
    assert [len(b) for b in relay.batches([{"length": 1}] * 65)] == [64, 1]
    assert [len(b) for b in relay.batches([{"length": relay.MAX_PACK}] * 2)] == [1, 1]


def test_broker_no_listener_bad_length_duplicates():
    broker = phone.Broker()
    job = phone.Job(b"inputs", 4)
    assert not broker.submit(job)
    broker.jobs[job.id] = job
    assert not broker.finish(job.id, b"1234")
    assert broker.take() is job
    assert not broker.finish(job.id, b"too long")
    assert broker.finish(job.id, b"1234")
    assert not broker.finish(job.id, b"abcd")
    assert not broker.finish("stale", b"1234")


def test_tile_protocol(monkeypatch):
    z = np.arange(12, dtype=np.float32).reshape(3, 4)
    dy = np.ones((3, 64), dtype=np.float32)
    response = z.T @ dy

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def connect(self, *_):
            pass

        def settimeout(self, *_):
            pass

        def sendall(self, packet):
            assert phone.HEADER.unpack(packet[:12]) == (3, 4, 64)
            assert packet[12:] == z.tobytes() + dy.tobytes()

        def makefile(self, *_):
            return io.BytesIO(response.tobytes())

    monkeypatch.setattr(phone, "socket_path", lambda: "unused")
    monkeypatch.setattr(
        phone, "socket", SimpleNamespace(AF_UNIX=0, SOCK_STREAM=0, socket=lambda *_: Connection())
    )
    np.testing.assert_array_equal(phone.request_tile(z, dy), response)
    response[1, 3] += 10
    assert phone.request_tile(z, dy) is None
    response[1, 3] = np.nan
    assert phone.request_tile(z, dy) is None


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("projection", ["o_proj", "down_proj"])
def test_mlx_gradient_parity(monkeypatch, paired, projection):
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from layerstream.backends.mlx_backend import _build_mlx_modules

    layer, _ = _build_mlx_modules()
    site = layer(nn.Linear(8, 80), rank=4, alpha=12)
    site.lora_b = mx.ones((4, 80)) * 0.2
    container = nn.Module()
    container.blocks_group = nn.Module()
    block = nn.Module()
    setattr(block, projection, site)
    container.blocks_group.blocks = [block]
    backend = SimpleNamespace(
        mx=mx,
        container=container,
        boundary_layer=38,
        _iter_lora_wrappers=lambda: [(38, projection, site)],
    )
    ex = SimpleNamespace(labels=[], seq_len=3)

    def loss(model, h, labels, weight):
        return mx.mean(mx.square(getattr(model.blocks_group.blocks[0], projection)(h))) * weight

    x = mx.arange(24, dtype=mx.float32).reshape(1, 3, 8) * 0.05
    expected, grads = nn.value_and_grad(container, loss)(container, x, [], 0.7)
    mx.eval(expected, grads)
    monkeypatch.setattr(phone, "request_tile", lambda z, dy: (z.T @ dy) if paired else None)
    stats = {"attempts": 0, "accepted": 0}
    assert phone.assisted_grad(backend, loss, ex, x, 0.7, stats, projection="unknown") is None
    value, actual = phone.assisted_grad(backend, loss, ex, x, 0.7, stats, projection=projection)
    assert stats == {"attempts": 1, "accepted": int(paired), "site": f"38.{projection}"}
    assert site.tile_projection is None
    np.testing.assert_allclose(np.asarray(value), np.asarray(expected), rtol=1e-5)
    ref = dict(tree_flatten(grads))
    got = dict(tree_flatten(actual))
    assert got.keys() == ref.keys()
    for k in ref:
        np.testing.assert_allclose(np.asarray(got[k]), np.asarray(ref[k]), atol=1e-6, rtol=1e-5)


def test_warm_eligibility_and_identity(tmp_path):
    cfg = RunConfig(
        str(tmp_path),
        "data",
        "trial",
        backend="mlx",
        quant_mode="stq_4",
        require_cache=True,
        boundary_layer=38,
    )
    cfg.eval.compare_generations = False
    cfg.cache.cache_dir = "boundaries"
    cfg.lora_dropout = 0
    assert warm.compatible(cfg) and not warm.compatible(cfg, True)
    key = warm.signature(cfg)
    cfg.learning_rate *= 2
    assert warm.signature(cfg) == key
    cfg.stq_resident_gb = 5
    assert warm.signature(cfg) != key
    cfg.stq_resident_gb = 0
    cfg.quant_mode = "nvfp4"
    assert not warm.compatible(cfg)
    cfg.boundary_layer = 18
    assert warm.compatible(cfg)
    cfg.quant_mode, cfg.boundary_layer = "stq_4", 38
    cfg.lora_rank += 1
    assert warm.signature(cfg) != key
    cfg.phone_gradient = True
    assert not warm.compatible(cfg)
    cfg.early_stopping_patience = -1
    with pytest.raises(ValueError, match="Patience"):
        cfg.validate()


def test_read_only_metrics_omit_private_fields():
    secret = {"question": "private", "path": "private", "loss": "private", "secret": 1}
    snap = dict(
        status=dict(**secret, state="running", step=3, error="private"),
        train_curve=[dict(**secret, step=3)],
        val_curve=[secret],
        telemetry=dict(points=[secret], eta=dict(**secret, seconds=45)),
        config=secret,
        log_tail="private",
    )
    metrics = relay.public_metrics(snap)
    assert "private" not in json.dumps(metrics) and "secret" not in json.dumps(metrics)
    assert metrics["step"] == 3 and metrics["eta"] == {"seconds": 45}
