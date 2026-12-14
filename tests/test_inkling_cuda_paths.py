"""Equivalence checks for the MLX CUDA paths: skewed relative bias, dense experts, device copies."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")


def gather_bias(scores, size, sliding, extent):
    """The original take_along_axis formulation that relative_bias replaces."""
    length = scores.shape[2]
    distance = mx.arange(length)[:, None] - mx.arange(size)[None, :]
    bias = mx.take_along_axis(scores, mx.clip(distance, 0, extent - 1)[None, None], axis=-1)
    bias = mx.where(distance >= extent, 0, bias)
    masked = distance < 0
    if sliding:
        masked = masked | (distance >= sliding)
    return mx.where(masked, mx.array(-1e30, scores.dtype), bias)


@pytest.mark.parametrize(
    "length,size,extent,sliding",
    [(1, 1, 4, 0), (7, 7, 4, 0), (37, 37, 8, 8), (64, 64, 16, 0), (33, 50, 8, 8), (300, 300, 32, 32)],
)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_relative_bias_matches_gather_bitwise(length, size, extent, sliding, dtype):
    from layerstream.models.inkling import relative_bias

    rng = np.random.default_rng(length * 31 + size)
    scores = mx.array(rng.standard_normal((2, 3, length, extent)).astype("float32")).astype(getattr(mx, dtype))
    got = relative_bias(scores, size, sliding, extent)
    want = gather_bias(scores, size, sliding, extent)
    assert got.shape == want.shape == (2, 3, length, size)
    assert got.dtype == want.dtype
    assert mx.array_equal(got, want).item()


def test_relative_bias_gradient_matches_gather():
    from layerstream.models.inkling import relative_bias

    rng = np.random.default_rng(3)
    scores = mx.array(rng.standard_normal((1, 2, 48, 16)).astype("float32"))
    weight = mx.array(rng.standard_normal((1, 2, 48, 48)).astype("float32"))

    def loss(fn):
        # Exclude masked logits so the loss stays finite.
        return lambda s: mx.sum(mx.where(fn(s, 48, 16, 16) < -1e29, 0, fn(s, 48, 16, 16)) * weight)

    g_new = mx.grad(loss(relative_bias))(scores)
    g_ref = mx.grad(loss(gather_bias))(scores)
    assert mx.allclose(g_new, g_ref, atol=1e-5, rtol=1e-5).item()


def test_relative_bias_rejects_unsupported_shapes():
    from layerstream.models.inkling import relative_bias

    with pytest.raises(ValueError):
        relative_bias(mx.zeros((1, 1, 9, 4)), 8, 0, 4)  # more queries than keys
    with pytest.raises(ValueError):
        relative_bias(mx.zeros((1, 1, 4, 5)), 8, 0, 4)  # width != extent


def test_to_device_is_bitwise_identity():
    from layerstream.backends.mlx_device import to_device

    for array in (
        mx.array(np.arange(12, dtype=np.uint32).reshape(3, 4)),
        mx.array(np.linspace(-2, 2, 10, dtype=np.float32)).astype(mx.bfloat16),
        mx.array([True, False, True]),
    ):
        copied = to_device(array)
        assert copied.dtype == array.dtype and copied.shape == array.shape
        assert mx.array_equal(copied, array).item()


def test_device_copy_can_be_disabled(monkeypatch):
    import layerstream.backends.mlx_device as device

    monkeypatch.setattr(device, "_ENABLED", None)
    monkeypatch.setenv("LAYERSTREAM_DEVICE_COPY", "0")
    array = mx.array([1, 2, 3])
    assert device.to_device(array) is array
    monkeypatch.setattr(device, "_ENABLED", None)


@pytest.mark.parametrize("resident", [True, False])
def test_dense_experts_match_quantized_switch_glu(resident):
    switch_layers = pytest.importorskip("mlx_vlm.models.switch_layers")
    from layerstream.models.inkling import DenseExperts

    mx.random.seed(0)
    switch = switch_layers.SwitchGLU(64, 128, 8)
    nn.quantize(switch, group_size=32, bits=4)
    switch.freeze()
    assert DenseExperts.supports(switch)
    dense = DenseExperts(switch, resident=resident)
    x = (mx.random.normal((2, 40, 64)) * 0.5).astype(mx.bfloat16)
    indices = mx.random.randint(0, 8, (2, 40, 3)).astype(mx.uint32)
    want = switch(x, indices).astype(mx.float32)
    got = dense(x, indices).astype(mx.float32)
    assert got.shape == want.shape
    scale = mx.max(mx.abs(want)).item()
    assert mx.max(mx.abs(got - want)).item() <= 2e-2 * scale


def test_dense_experts_skip_unquantized_switch():
    switch_layers = pytest.importorskip("mlx_vlm.models.switch_layers")
    from layerstream.models.inkling import DenseExperts

    assert not DenseExperts.supports(switch_layers.SwitchGLU(16, 32, 4))


def test_expert_mode_override(monkeypatch):
    from layerstream.models.inkling import expert_mode

    monkeypatch.setenv("LAYERSTREAM_INKLING_EXPERTS", "quantized")
    assert expert_mode() == "quantized"
    monkeypatch.setenv("LAYERSTREAM_INKLING_EXPERTS", "dense")
    assert expert_mode() == "dense"
    monkeypatch.setenv("LAYERSTREAM_INKLING_EXPERTS", "fast")
    with pytest.raises(ValueError):
        expert_mode()
