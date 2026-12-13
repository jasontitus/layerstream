import numpy as np
import pytest


def _mlx_gpu_available() -> bool:
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize(
    ("table_name", "rate"),
    [("pair1-w16-v1", n) for n in (24, 26, 32, 40, 64)]
    + [("spec1-w15", 64), ("spec1-w15", 96), ("spec1-w16", 64), ("std1", 64)],
)
@pytest.mark.parametrize("dtype_name", ["uint16", "int16"])
def test_stq_decode_vec4_bit_exact_and_strided(table_name: str, rate: int, dtype_name: str):
    import mlx.core as mx

    from layerstream.models.stq.decode import TABLES, StqDecode, decode, decode_ops

    dec = StqDecode(
        TABLES[table_name].codebook, 15 if table_name == "spec1-w15" else 16, table_name
    )
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 65536, size=(4, 16, rate), dtype=np.uint16)
    packed = mx.array(raw.view(np.int16) if dtype_name == "int16" else raw)

    # Full matrix bit-exact parity
    ref_full = decode_ops(packed, dec)
    got_full_f16 = decode(packed, dec, out_dtype=mx.float16)
    got_full_f32 = decode(packed, dec, out_dtype=mx.float32)
    mx.eval(ref_full, got_full_f16, got_full_f32)
    assert bool(
        mx.array_equal(mx.view(ref_full, mx.uint16), mx.view(got_full_f16, mx.uint16)).item()
    )
    assert bool(mx.array_equal(ref_full.astype(mx.float32), got_full_f32).item())

    # Strided slice (tn_off=4, tn_count=8) bit-exact parity
    ref_slice = decode_ops(packed[:, 4:12, :], dec)
    got_slice_f16 = decode(packed, dec, tn_off=4, tn_count=8, out_dtype=mx.float16)
    got_slice_f32 = decode(packed, dec, tn_off=4, tn_count=8, out_dtype=mx.float32)
    mx.eval(ref_slice, got_slice_f16, got_slice_f32)
    assert bool(
        mx.array_equal(mx.view(ref_slice, mx.uint16), mx.view(got_slice_f16, mx.uint16)).item()
    )
    assert bool(mx.array_equal(ref_slice.astype(mx.float32), got_slice_f32).item())


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize("table_name", ["pair1-w16-v1", "spec1-w15", "spec1-w16", "std1"])
@pytest.mark.parametrize("m_rows", [1, 17, 37, 80])
def test_stq_mm_fused_forward_and_transpose(table_name: str, m_rows: int):
    import mlx.core as mx

    from layerstream.models.stq.decode import TABLES, StqDecode, decode_ops, stq_mm

    dec = StqDecode(
        TABLES[table_name].codebook, 15 if table_name == "spec1-w15" else 16, table_name
    )
    rng = np.random.default_rng(123 + m_rows)
    packed = mx.array(rng.integers(0, 65536, size=(9, 13, 64), dtype=np.uint16))
    w_ref = decode_ops(packed, dec).astype(mx.float32)

    x_fwd = mx.array(rng.standard_normal((m_rows, 9 * 16)).astype(np.float16))
    y_fwd_ref = x_fwd.astype(mx.float32) @ w_ref
    y_fwd_got = stq_mm(x_fwd, packed, dec, transpose=False)

    x_bwd = mx.array(rng.standard_normal((m_rows, 13 * 16)).astype(np.float16))
    y_bwd_ref = x_bwd.astype(mx.float32) @ w_ref.T
    y_bwd_got = stq_mm(x_bwd, packed, dec, transpose=True)

    mx.eval(y_fwd_ref, y_fwd_got, y_bwd_ref, y_bwd_got)
    np.testing.assert_allclose(np.asarray(y_fwd_got), np.asarray(y_fwd_ref), atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(np.asarray(y_bwd_got), np.asarray(y_bwd_ref), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
def test_stq_linear_fused_env_parity(monkeypatch):
    import mlx.core as mx

    from layerstream.models.stq import STQLinear

    block = dict(
        format="stq",
        codebook="pair1",
        codebook_table="pair1-w16-v1",
        codebook_digest="c089b4eb",
        window=16,
    )
    rng = np.random.default_rng(7)
    tr = mx.array(rng.integers(0, 65536, size=(8, 8, 64), dtype=np.uint16))
    scales = mx.ones((128,), dtype=mx.float32) * 0.25
    x = mx.cos(mx.arange(37 * 128, dtype=mx.float32)).reshape(1, 37, 128)
    layer = STQLinear(tr, scales, scales, {"trunk_quant": block})

    monkeypatch.delenv("LAYERSTREAM_STQ_FUSED", raising=False)
    y_exact = layer(x)
    g_exact = mx.grad(lambda z: mx.sum(layer(z) ** 2))(x)
    mx.eval(y_exact, g_exact)

    monkeypatch.setenv("LAYERSTREAM_STQ_FUSED", "1")
    y_fused = layer(x)
    g_fused = mx.grad(lambda z: mx.sum(layer(z) ** 2))(x)
    mx.eval(y_fused, g_fused)

    np.testing.assert_allclose(np.asarray(y_fused), np.asarray(y_exact), atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(np.asarray(g_fused), np.asarray(g_exact), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize("routed", [True, False])
def test_cached_and_routed_keep_float_precision(monkeypatch, routed):
    import mlx.core as mx

    from layerstream.models.stq import STQLinear

    cfg = dict(
        format="stq",
        codebook="pair1",
        codebook_table="pair1-w16-v1",
        codebook_digest="c089b4eb",
        window=16,
    )
    shape = (2,) if routed else ()
    tr = mx.array(np.random.default_rng(19).integers(0, 65536, (*shape, 8, 8, 40), dtype=np.uint16))
    scale = mx.ones((*shape, 128))
    layer = STQLinear(tr, scale, scale, dict(expert_quant=cfg, trunk_quant=cfg))
    x = mx.full((2, 1, 128), 1e5)
    ids = mx.array([1, 0]) if routed else None
    monkeypatch.delenv("LAYERSTREAM_STQ_FUSED", raising=False)
    y = layer(x, ids)
    mx.eval(y)
    monkeypatch.setenv("LAYERSTREAM_STQ_FUSED", "1")
    if routed:
        assert mx.array_equal(y, layer(x, ids)).item()
    layer.cache_frozen_matrix()
    assert mx.array_equal(y, layer(x, ids)).item()
