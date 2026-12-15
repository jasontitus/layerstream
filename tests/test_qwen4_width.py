"""Numerical checks of experimental Qwen4 routing, independent of large weights."""

import numpy as np
import pytest


@pytest.fixture
def router():
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from layerstream.models.qwen4_moe_mlx import expanded_routes

    return mx, expanded_routes


@pytest.mark.parametrize("scale", [0.0, 0.5, 1.0, 1.5])
def test_original_mass_and_extra_weight(router, scale):
    mx, route = router
    probs = np.random.default_rng(123).random((2, 5, 256)).astype("f")
    probs /= probs.sum(-1, keepdims=True)
    idx, weights = route(mx.array(probs), 8, 16, scale)
    idx = np.asarray(idx)
    ref = np.argsort(-probs, axis=-1)
    for start in (0, 8):
        np.testing.assert_array_equal(
            np.sort(idx[..., start : start + 8]), np.sort(ref[..., start : start + 8])
        )
    expected = np.take_along_axis(probs, idx, axis=-1)
    expected /= np.take_along_axis(probs, ref[..., :8], axis=-1).sum(-1, keepdims=True)
    expected[..., 8:] *= scale
    np.testing.assert_allclose(np.asarray(weights), expected, rtol=1e-6)


def test_ties_and_zeros_do_not_repeat_experts(router):
    mx, route = router
    gates = mx.array([[1.0, 0.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]], dtype=mx.bfloat16)
    idx, w = route(gates, 2, 4)
    assert idx[:, :2].tolist() == mx.argpartition(gates, kth=-2, axis=-1)[:, -2:].tolist()
    assert all(sorted(row) == [0, 1, 2, 3] for row in idx.tolist())
    assert w.sum(-1).tolist() == [1.0, 2.0]


def test_gradients_for_coefficients_and_router(router):
    mx, route = router

    def loss(x, s):
        _, w = route(mx.softmax(x, axis=-1), 2, 3, s)
        return w[..., 2].sum()

    x = mx.array([[3.0, 2.0, 1.0, 0.0]])
    s = mx.array(1.0)
    dx, ds = mx.grad(loss, argnums=(0, 1))(x, s)
    assert mx.all(mx.isfinite(dx)).item()
    assert dx[0, 2].item() > 0 and dx[0, 0].item() < 0
    assert ds.item() == pytest.approx(1 / (np.exp(2) + np.exp(1)), rel=1e-5)
    for k, n in [(0, 2), (2, 2), (3, 2), (2, 5)]:
        with pytest.raises(ValueError):
            route(x, k, n)


def test_sparse_module_active_width_and_weight_scaling(router):
    from layerstream.models.qwen4_moe_mlx import SparseMoeBlock, TextArgs

    mx, _ = router
    mod = SparseMoeBlock(
        TextArgs(
            hidden_size=8,
            num_experts=32,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
        )
    )
    gates = mx.softmax(mx.arange(32, dtype=mx.float32) / 32)
    idx, weights = mod.routes(gates)
    assert idx.shape == (8,)
    mod.expanded_k = 16
    expanded, w = mod.routes(gates)
    assert expanded.shape == (16,)
    assert expanded[:8].tolist() == idx.tolist()
    np.testing.assert_allclose(np.array(w[:8]), np.array(weights))
    mod.extra_logit = mx.array([-1.0])
    _, scaled = mod.routes(gates)
    assert scaled[:8].tolist() == w[:8].tolist()
    assert mx.all(scaled[8:] < w[8:]).item()
    mod.norm_topk_prob = False
    with pytest.raises(ValueError):
        mod.routes(gates)
