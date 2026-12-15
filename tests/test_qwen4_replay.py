"""Regression tests for short, heterogeneous Qwen4 replay batches."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_lm")
from layerstream.models.qwen4_moe_mlx import (  # noqa: E402
    Attention,
    TextArgs,
    _qkv_gradient_boundary,
)
from layerstream.models.qwen4_replay import ReplayAttention, TailPolicy  # noqa: E402


def test_ragged_replay_cannot_read_poison_padding():
    mx.random.seed(905)
    args = TextArgs(
        hidden_size=64, head_dim=32, num_attention_heads=2, num_key_value_heads=1, indexer_n_heads=0
    )
    layer = Attention(args)
    xs = mx.random.normal((3, 1, 64))
    lengths = mx.array([2, 5, 7])
    k = mx.random.normal((3, 1, 7, 32))
    v = mx.random.normal(k.shape)
    poison = mx.arange(7)[None, None, :, None] >= lengths[:, None, None, None]
    replay = ReplayAttention(mx.where(poison, 1200.0, k), mx.where(poison, -1200.0, v), lengths)
    actual = layer(xs, cache=replay)
    from layerstream.models.qwen4_moe_mlx import QSACache

    ref = []
    for i, n in enumerate(lengths.tolist()):
        state = QSACache()
        state.kv.keys = k[i : i + 1, :, :n]
        state.kv.values = v[i : i + 1, :, :n]
        state.kv.offset = n
        ref.append(layer(xs[i : i + 1], cache=state))
    np.testing.assert_allclose(
        np.array(actual), np.array(mx.concatenate(ref)), rtol=1e-4, atol=1e-5
    )
    with pytest.raises(ValueError):
        layer(mx.ones((3, 2, 64)), cache=replay)


def test_compensation_and_gradient():
    p = TailPolicy(0.5, 1.0, "expert", experts=6)
    ids = mx.array([[3, 1, 4, 0]])
    w = mx.array([[0.6, 0.4, 0.3, 0.2]])
    out = p(ids, w, 2)
    np.testing.assert_allclose(np.array(out), [[0.48, 0.32, 0.12, 0.08]], atol=1e-6)
    _, g = nn.value_and_grad(p, lambda: p(ids, w, 2)[0, 0])()
    assert set(np.nonzero(np.asarray(g["delta"]))[0]) == {0, 4}
    assert mx.all(mx.isfinite(g["delta"])).item()


def test_strided_history_gradient_matches_materialized_qkv():
    mx.random.seed(907)
    op = nn.Linear(256, 1024, bias=False).to_quantized(group_size=64, bits=4)
    x = mx.random.normal((16, 1, 256))
    history = mx.random.normal((16, 3, 1024))
    dy = mx.random.normal((16, 4, 1024))

    def loss(t):
        y = _qkv_gradient_boundary(op(t))
        return mx.sum(mx.concatenate([history, y], axis=1) * dy)

    grad = mx.grad(loss)(x)
    w = mx.dequantize(op.weight, op.scales, op.biases, group_size=64, bits=4)
    expected = mx.contiguous(dy[:, -1:]) @ w
    np.testing.assert_allclose(np.array(grad), np.array(expected), atol=2e-4, rtol=1e-3)


def test_study_rejects_stale_results_and_early_holdout(tmp_path):
    import runpy
    from pathlib import Path

    study = runpy.run_path(str(Path(__file__).parents[1] / "scripts/qwen4-expert-sweep.py"))
    bind, check = study["bind_study"], study["check_phase"]
    for split in ("train", "dev", "confirm", "test"):
        (tmp_path / f"{split}.jsonl").write_text(split)
    check(tmp_path, "screen")
    with pytest.raises(ValueError, match="before opening"):
        check(tmp_path, "test")
    bind(tmp_path, "first")
    bind(tmp_path, "first")
    with pytest.raises(ValueError, match="inputs changed"):
        bind(tmp_path, "second")
    (tmp_path / "dev.jsonl").write_text("new label")
    with pytest.raises(ValueError, match="inputs changed"):
        bind(tmp_path, "first")
    (tmp_path / "locked.json").write_text("{}")
    check(tmp_path, "test")
    with pytest.raises(ValueError, match="locked"):
        check(tmp_path, "screen")
    (tmp_path / "test-results.json").write_text("{}")
    with pytest.raises(ValueError, match="retired"):
        check(tmp_path, "test")


def test_ordinary_decoder_disagreement_blocks_selection(tmp_path, monkeypatch):
    import hashlib
    import runpy
    from pathlib import Path
    from types import SimpleNamespace

    from layerstream import generation

    study = runpy.run_path(str(Path(__file__).parents[1] / "scripts/qwen4-expert-sweep.py"))
    weights = tmp_path / "confirmation" / "example.safetensors"
    weights.parent.mkdir()
    mx.save_safetensors(str(weights), {"delta": mx.ones((1,))})
    trial = dict(
        spec={},
        weights=hashlib.sha256(weights.read_bytes()).hexdigest(),
        tokens=[42],
        tag="example",
    )
    backend = SimpleNamespace(enable_decision=lambda: None)
    engine = SimpleNamespace(
        cfg=SimpleNamespace(cache=SimpleNamespace()),
        b=backend,
        c=SimpleNamespace(eval=lambda: None),
        configure=lambda spec: None,
        restore=lambda saved: None,
    )
    session = SimpleNamespace(generate=lambda *args: [[41]], stats={})
    monkeypatch.setattr(generation, "Session", lambda *args: session)
    lock = {"control": trial, "expanded": trial}
    with pytest.raises(ValueError, match="disagrees"):
        study["check_finalists"](engine, None, [[12]], lock, tmp_path)
    session.generate = lambda *args: [[42]]
    study["check_finalists"](engine, None, [[12]], lock, tmp_path)
    assert not backend.split_decode
