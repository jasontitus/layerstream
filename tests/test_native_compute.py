"""Numerical and wire-format contracts with tiny deterministic tensors."""

from __future__ import annotations

import numpy as np
import pytest

from layerstream import native_compute as native


def _head(dtype="f16"):
    spec = dict(rows=4, width=3, vocab=5, dtype=dtype, scale=1.25)
    values = dict(
        weight=np.array(
            [[0, -1, 0], [2, 1, 1], [1, 0, 2], [3, 0, -1], [-1, 2, 0]],
            dtype="<f2" if dtype == "f16" else "<f4",
        ),
        x=np.array([[0.5, 0.25, 1], [-1, 0, 0], [1000, 2, 0], [0, 0, 0]], dtype="<f4"),
        targets=np.array([0, 4, 1, 2], dtype="<u4"),
    )
    return spec, values


def _lora():
    spec = dict(rows=5, width=7, out=9, rank=3, layer=85, target="mixer.out_proj", scale=1.75)
    rng = np.random.default_rng(5)
    values = dict(
        x=rng.normal(size=(5, 7)),
        dy=rng.normal(size=(5, 9)),
        a=rng.normal(size=(7, 3)),
        b=rng.normal(size=(3, 9)),
    )
    return spec, {k: v.astype("<f4") for k, v in values.items()}


def _as_files(root, values):
    paths = {}
    for name, array in values.items():
        p = root / name
        p.write_bytes(array.tobytes())
        paths[name] = p
    return paths


@pytest.mark.parametrize("dtype", ["f16", "f32"])
def test_tiled_head_matches_dense_logsumexp(dtype, tmp_path, monkeypatch):
    spec, data = _head(dtype)
    monkeypatch.setattr(native, "_tile", lambda *args: 2)
    paths = _as_files(tmp_path, data)
    outputs, metrics = native.compute("head", spec, paths, "cpu")
    w = data["weight"].astype(np.float64)
    scores = (data["x"] @ w.T) * spec["scale"]
    shifted = scores - scores.max(axis=1, keepdims=True)
    labels = (np.arange(len(scores)), data["targets"])
    expected = (np.log(np.exp(shifted).sum(axis=1)) - shifted[labels]).sum()
    assert metrics["loss"] == pytest.approx(expected, rel=1e-6)
    prob = np.exp(shifted)
    prob /= prob.sum(axis=1, keepdims=True)
    prob[labels] -= 1
    dx = np.frombuffer(outputs["dx"], dtype="<f4").reshape(data["x"].shape)
    np.testing.assert_allclose(dx, spec["scale"] * (prob @ w), atol=1e-6)
    with pytest.raises(ValueError, match="loss"):
        native.verify_result("head", spec, paths, outputs, dict(loss=float(expected) + 10))


def test_lora_matches_directional_derivatives(tmp_path):
    spec, data = _lora()
    outputs, metrics = native.compute("lora", spec, _as_files(tmp_path, data), "cpu")
    assert metrics == {}

    def value(kw):
        return float(((kw["x"] @ kw["a"] @ kw["b"]) * kw["dy"]).sum()) * spec["scale"]

    data = {k: v.astype(np.float64) for k, v in data.items()}
    rng = np.random.default_rng(4)
    for name in ("a", "b", "x"):
        grad = np.frombuffer(outputs["d" + name], dtype="<f4").reshape(data[name].shape)
        direction = rng.normal(size=grad.shape)
        step = direction * 1e-5
        finite = (
            value({**data, name: data[name] + step}) - value({**data, name: data[name] - step})
        ) / (2e-5)
        assert (grad * direction).sum() == pytest.approx(finite, abs=1e-5, rel=1e-6)


@pytest.mark.parametrize("kind", ["head", "lora"])
@pytest.mark.parametrize("backend", ["cuda", "mlx"])
def test_optional_device_matches_cpu(tmp_path, backend, kind):
    if backend == "cuda":
        if not pytest.importorskip("torch").cuda.is_available():
            pytest.skip("CUDA device unavailable")
    else:
        pytest.importorskip("mlx.core")
    spec, values = _head() if kind == "head" else _lora()
    inputs = _as_files(tmp_path, values)
    output, metrics = native.compute(kind, spec, inputs, backend)
    assert native.verify_result(kind, spec, inputs, output, metrics)


def test_protocol_checks():
    spec, data = _head()
    inputs = {k: v.tobytes() for k, v in data.items()}
    assert native.io_sizes("head", spec) == ({"weight": 30, "targets": 16, "x": 48}, {"dx": 48})
    assert native.memory_bytes("head", dict(spec, vocab=250000, width=2048)) < 1 << 30
    for modified in (
        dict(width=True),
        dict(rows=0),
        dict(scale=float("inf")),
        dict(dtype="int4"),
        dict(unsafe="x"),
    ):
        with pytest.raises(ValueError):
            native.io_sizes("head", {**spec, **modified})
    for modified in (dict(targets=b"\xff" * 16), dict(weight=b"\xff" * 30), dict(x=b"x")):
        with pytest.raises(ValueError):
            native.compute("head", spec, {**inputs, **modified}, "cpu")
    for dx in (bytes(48), b"\xff" * 48, bytes(4)):
        with pytest.raises(ValueError):
            native.verify_result("head", spec, inputs, dict(dx=dx), dict(loss=1.0))


class Broker:
    def __init__(self):
        self.jobs = []
        self.staged = []
        self.cancelled = []

    def stage(self, blob):
        self.staged.append(blob)
        return blob

    def submit(self, **job):
        index = len(self.jobs)
        self.jobs.append(job)
        return str(index)

    def wait(self, job_id, timeout):
        job = self.jobs[int(job_id)]
        return native.compute(job["kind"], job["spec"], job["inputs"], "cpu")

    def cancel(self, job_id):
        self.cancelled.append(job_id)


def test_head_batch(tmp_path):
    broker = Broker()
    spec, data = _head()
    path = tmp_path / "head"
    path.write_bytes(data["weight"].tobytes())
    out = native.head_microbatch(
        broker,
        model="m",
        weight=path,
        x=data["x"],
        targets=data["targets"],
        scale=spec["scale"],
        rows_per_job=3,
    )
    assert broker.staged == [path]
    assert [j["spec"]["rows"] for j in broker.jobs] == [3, 1]
    assert native.verify_result(
        "head",
        spec,
        {k: v.tobytes() for k, v in data.items()},
        dict(dx=out["dx"].tobytes()),
        dict(loss=out["loss"]),
    )


def test_lora_batch_and_timeout(monkeypatch):
    spec, data = _lora()
    broker = Broker()
    options = dict(
        model="model",
        layer=spec["layer"],
        target=spec["target"],
        scale=spec["scale"],
        rows_per_job=2,
        **data,
    )
    out = native.lora_microbatch(broker, **options)
    assert [j["spec"]["rows"] for j in broker.jobs] == [2, 2, 1]
    assert native.verify_result(
        "lora",
        spec,
        {k: v.tobytes() for k, v in data.items()},
        {k: v.tobytes() for k, v in out.items()},
        {},
    )

    def fail(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(broker, "wait", fail)
    with pytest.raises(TimeoutError):
        native.lora_microbatch(broker, **options)
    assert broker.cancelled == ["3", "4", "5"]


@pytest.mark.parametrize("mode", ["direct", "checkpoint", "stream"])
def test_native_torch_backward_preserves_full_input_and_parameter_grads(mode):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from layerstream.backends import torch_backend as backend

    layer = backend.TorchLoRALinear(torch.nn.Linear(7, 9), rank=3, alpha=5.25)
    spec, values = _lora()
    site = "model.layers.85.mixer.out_proj"
    with torch.no_grad():
        layer.lora_A.copy_(torch.from_numpy(values["a"].T))
        layer.lora_B.copy_(torch.from_numpy(values["b"].T))
    x = torch.from_numpy(values["x"]).unsqueeze(0).requires_grad_(True)
    dy = torch.from_numpy(values["dy"]).unsqueeze(0)
    variables = (x, layer.lora_A, layer.lora_B)
    ref = torch.autograd.grad(layer(x), variables, dy)
    assert backend._native_site({site: layer}, "out_proj", 1) == (site, layer)
    with pytest.raises(ValueError, match="No trainable"):
        backend._native_site({site: layer}, "proj", 1)
    stats = dict(site=site, rows=0, jobs=0)
    config = SimpleNamespace(
        native_rows=2, native_model="example", native_verify=True, native_timeout=10
    )
    broker = Broker()
    layer._native_request = (broker, config, stats)
    if mode == "stream":
        stream = SimpleNamespace(
            _layers_list=lambda: {85: layer},
            _materialize_unpinned_layer=lambda i: None,
            _evict_unpinned_layer=lambda i: None,
            _run_decoder_layer=lambda mod, h, **kwargs: mod(h),
        )
        out = backend._StreamedLayerAutogradFn.apply(x, stream, 85, layer.lora_A, layer.lora_B)
    elif mode == "checkpoint":
        out = backend.torch_ckpt(layer, x, use_reentrant=False)
    else:
        out = layer(x)
    assert not broker.jobs
    actual = torch.autograd.grad(out, variables, dy)
    assert stats["rows"] == 5 and stats["jobs"] == len(broker.jobs) == 3
    assert all(j["pool"] == "lan" and j["spec"]["target"] == spec["target"] for j in broker.jobs)
    for grad, reference in zip(actual, ref):
        torch.testing.assert_close(grad, reference, atol=1e-5, rtol=1e-5)


def test_invalid_worker_cancels_other_jobs(monkeypatch):
    broker = Broker()
    spec, values = _lora()
    original = broker.wait

    def bad(*args, **kwargs):
        out, metrics = original(*args, **kwargs)
        out["dx"] = bytes(len(out["dx"]))
        return out, metrics

    monkeypatch.setattr(broker, "wait", bad)
    with pytest.raises(ValueError, match="disagrees"):
        native.lora_microbatch(
            broker,
            model="test",
            layer=spec["layer"],
            target=spec["target"],
            rows_per_job=2,
            **values,
        )
    assert broker.cancelled == ["1", "2"]


def test_cli_native_overrides_and_invalid_settings(tmp_path):
    from layerstream.cli import _build_run_config_from_args, build_parser
    from layerstream.config import RunConfig

    parser = build_parser()
    args = ["train", "--model", "local", "--output", "runs/run", "--data", "examples.jsonl"]
    options = [
        "--backend",
        "torch",
        "--native-workspace",
        str(tmp_path),
        "--native-model",
        "my-model",
        "--native-target",
        "model.layers.39.self_attn.q_proj",
        "--native-rows",
        "37",
        "--native-timeout",
        "45",
        "--native-trust-results",
    ]
    cfg = _build_run_config_from_args(parser.parse_args(args + options))
    assert cfg.native_target == "model.layers.39.self_attn.q_proj" and not cfg.native_verify
    assert cfg.native_rows == 37 and cfg.native_timeout == 45 and cfg.backend == "torch"
    assert cfg.native_workspace == str(tmp_path.resolve())
    path = cfg.save(tmp_path / "template.json")
    override = _build_run_config_from_args(
        parser.parse_args(
            [
                "train",
                "--config",
                str(path),
                "--native-workspace",
                str(tmp_path),
                "--native-rows",
                "7",
            ]
        )
    )
    assert override.native_verify and override.native_rows == 7 and override.native_timeout == 45
    with pytest.raises(ValueError, match="native-workspace"):
        _build_run_config_from_args(parser.parse_args(args + ["--native-model", "model"]))
    for changes in [
        {"native_target": "bad/path"},
        {"native_rows": True},
        {"native_verify": 1},
        {"native_timeout": float("inf")},
        {"backend": "mlx"},
        {"phone_gradient": True},
    ]:
        with pytest.raises(ValueError):
            RunConfig.from_dict({**cfg.to_dict(), **changes})


def test_experiment_clears_native_consent(tmp_path):
    from types import SimpleNamespace

    from layerstream import experiments
    from layerstream.config import CacheConfig, RunConfig

    cfg = RunConfig(
        model=str(tmp_path),
        data="data",
        output_dir="output",
        backend="torch",
        native_workspace="private",
        native_model="private-model",
        native_verify=False,
        native_target="q_proj",
        boundary_layer=3,
        cache=CacheConfig(cache_dir="cache"),
    )
    cfg.save(tmp_path / "run_config.json")
    (tmp_path / "status.json").write_text('{"state":"completed"}')
    supervisor = SimpleNamespace(workspace_dir=tmp_path, studio_run=lambda name: tmp_path)
    copied = experiments._template(supervisor, dict(template="run"))
    assert copied.native_workspace is None and copied.native_verify
    assert not copied.native_model and not copied.native_target


def test_stage_head_replaces_stale_blob_without_following_links(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    from layerstream import native_head

    matrix = np.arange(12, dtype="<f4").reshape(4, 3)
    broker = SimpleNamespace(blobs=tmp_path)
    target = tmp_path / hashlib.sha256(matrix.tobytes()).hexdigest()
    original = tmp_path / "other"
    original.write_bytes(b"unrelated")
    target.symlink_to(original)
    monkeypatch.setattr(native_head, "weight_tiles", lambda *_: iter((matrix[:2], matrix[2:])))
    got = native_head.stage_head(broker, None, None)
    assert got == target and not target.is_symlink()
    assert got.read_bytes() == matrix.tobytes() and original.read_bytes() == b"unrelated"
    matrix[0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid decoded"):
        native_head.stage_head(broker, None, None)


def test_mlx_native_head_matches_masked_weighted_local_vjp(tmp_path, monkeypatch):
    from types import SimpleNamespace

    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn

    from layerstream import native_head
    from layerstream.loss import mlx_chunked_ce_loss

    broker = Broker()
    broker.workspace = tmp_path.resolve()
    broker.blobs = tmp_path
    monkeypatch.setattr(native_head, "Broker", lambda path: broker)

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(3, 4, bias=False)
            self.head = nn.Linear(4, 5, bias=False)
            self.head.freeze()

    model = Toy()
    calls = []

    def features(h, *, use_ckpt, loop_passes):
        calls.append((use_ckpt, loop_passes))
        return model.projection(h)

    backend = SimpleNamespace(container=model, _forward_container=features)
    cfg = SimpleNamespace(
        native_workspace=str(tmp_path),
        native_model="m",
        native_verify=True,
        native_rows=1,
        native_timeout=10,
        ce_chunk_tokens=16,
    )
    labels = [-100, -100, 1, -100, 4]
    h = mx.array(np.arange(15, dtype=np.float32).reshape(1, 5, 3) / 10)
    weight = 3.5
    ref, grads = nn.value_and_grad(
        model, lambda net: mlx_chunked_ce_loss(net.projection(h), labels, net.head)[0] * weight
    )(model)
    stats = dict(rows=0, jobs=0)
    loss, actual = native_head.assisted_head(backend, h, labels, weight, cfg, stats, use_ckpt=False)
    assert stats == dict(rows=2, jobs=2) and calls == [(False, 1)]
    assert loss.item() == pytest.approx(ref.item(), abs=2e-5)
    np.testing.assert_allclose(
        np.asarray(actual["projection"]["weight"]),
        np.asarray(grads["projection"]["weight"]),
        atol=1e-5,
        rtol=1e-4,
    )
    assert all(j["pool"] == "lan" for j in broker.jobs)
    assert [np.frombuffer(j["inputs"]["targets"], dtype="<u4")[0] for j in broker.jobs] == [1, 4]
    original = broker.wait

    def corrupt(*args, **kwargs):
        outputs, metrics = original(*args, **kwargs)
        outputs["dx"] = bytes(len(outputs["dx"]))
        return outputs, metrics

    monkeypatch.setattr(broker, "wait", corrupt)
    with pytest.raises(ValueError, match="diverged"):
        native_head.assisted_head(backend, h, labels, weight, cfg, stats, use_ckpt=False)


def test_mlx_stq_decoded_head_uses_both_rotations_and_scales(monkeypatch):
    """Use a synthetic decoded lattice with asymmetric scales and a short final tile."""
    import importlib

    mx = pytest.importorskip("mlx.core")
    from layerstream import native_head
    from layerstream.models import stq

    decoder = importlib.import_module("layerstream.models.stq.decode")
    rng = np.random.default_rng(3)
    m = mx.array(rng.normal(size=(128, 4224)).astype(np.float32))

    class Projection:
        routed = False
        output_dims = 4224
        decoder = None
        trellis = m.reshape(128, 264, 16)
        suh = mx.array(rng.uniform(0.1, 1.0, 128).astype(np.float32))
        svh = mx.array(rng.uniform(0.1, 1.0, 4224).astype(np.float32))

    head = Projection()
    monkeypatch.setattr(stq, "STQLinear", Projection)

    def decode_tile(trellis, _, *, tn_off, tn_count, out_dtype):
        assert trellis is head.trellis
        assert out_dtype == mx.float32
        return trellis[:, tn_off : tn_off + tn_count].reshape(128, -1)

    monkeypatch.setattr(decoder, "decode", decode_tile)
    tiles = list(native_head.weight_tiles(head, mx))
    assert [t.shape for t in tiles] == [(4096, 128), (128, 128)]
    x = mx.array(rng.normal(size=(2, 128)).astype(np.float32))
    expected = decoder.hadamard128(decoder.hadamard128(x * head.suh) @ m) * head.svh
    actual = x @ mx.concatenate(tiles).T
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-4, atol=5e-5)
