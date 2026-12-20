"""Differential parity, adversarial edge-case, fallback, and benchmark tests for `mistral5_gdp_metal`."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_WORKTREE_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _WORKTREE_SRC not in sys.path:
    sys.path.insert(0, _WORKTREE_SRC)

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from layerstream.models.mistral5_gdp_metal import (  # noqa: E402
    can_use_gdp_metal,
    gdp_metal_fwd_with_tape,
    gdp_metal_recurrence,
)
from layerstream.models.mistral5_mlx import (  # noqa: E402
    _gdp_chunked_inner,
    gdp_chunked_recurrence,
    gdp_sequential_scan,
)


def _make_gdp_inputs(
    *,
    bsz: int = 1,
    seq_len: int = 64,
    heads: int = 4,
    num_u: int = 3,
    dk: int = 128,
    dv: int = 64,
    with_init: bool = False,
    seed: int = 42,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array | None]:
    rng = np.random.default_rng(seed)
    q_raw = rng.standard_normal((bsz, seq_len, heads, dk)).astype(np.float32)
    q_norm = q_raw / (np.sqrt(np.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6) * np.sqrt(dk))

    k_raw = rng.standard_normal((bsz, seq_len, heads, num_u, dk)).astype(np.float32)
    k_norm = k_raw / np.sqrt(np.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)

    v = (0.25 * rng.standard_normal((bsz, seq_len, heads, num_u, dv))).astype(np.float32)
    log_decay = rng.uniform(-0.35, -0.005, size=(bsz, seq_len, heads)).astype(np.float32)
    beta = rng.uniform(0.05, 0.95, size=(bsz, seq_len, heads, num_u)).astype(np.float32)

    init_st = None
    if with_init:
        init_st = mx.array(
            (0.2 * rng.standard_normal((bsz, heads, dv, dk))).astype(np.float32)
        )

    return (
        mx.array(q_norm),
        mx.array(k_norm),
        mx.array(v),
        mx.array(log_decay),
        mx.array(beta),
        init_st,
    )


def _max_abs_diff(a: mx.array, b: mx.array) -> float:
    mx.eval(a, b)
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def test_can_use_gdp_metal_preconditions(monkeypatch: pytest.MonkeyPatch) -> None:
    q, k, v, g, b, init_ok = _make_gdp_inputs(
        bsz=2, seq_len=7, heads=3, num_u=3, dk=128, dv=64, with_init=True
    )
    assert can_use_gdp_metal(q, k, v, g, b) is mx.metal.is_available()
    assert can_use_gdp_metal(q, k, v, g, b, init_ok) is mx.metal.is_available()

    # Non-floating dtypes rejected
    assert can_use_gdp_metal(q.astype(mx.int32), k, v, g, b) is False
    assert init_ok is not None
    assert can_use_gdp_metal(q, k, v, g, b, init_ok.astype(mx.int32)) is False

    # Broadcast / wrong-shape initial_state rejected
    bad_init_bcast = mx.zeros((1, 1, 64, 128), dtype=mx.float32)
    assert can_use_gdp_metal(q, k, v, g, b, bad_init_bcast) is False

    # Env disable check
    monkeypatch.setenv("LAYERSTREAM_FAST_GDP", "0")
    assert can_use_gdp_metal(q, k, v, g, b) is False
    monkeypatch.setenv("LAYERSTREAM_FAST_GDP", "1")

    # Unsupported dk (e.g. 96), unsupported dv % 8 != 0, unsupported U > 4
    q_bad_dk, k_bad_dk, v_ok, g_ok, b_ok, _ = _make_gdp_inputs(
        seq_len=7, heads=2, num_u=3, dk=96, dv=64
    )
    assert can_use_gdp_metal(q_bad_dk, k_bad_dk, v_ok, g_ok, b_ok) is False

    q_ok, k_ok, v_bad_dv, g_ok, b_ok, _ = _make_gdp_inputs(
        seq_len=7, heads=2, num_u=3, dk=64, dv=60
    )
    assert can_use_gdp_metal(q_ok, k_ok, v_bad_dv, g_ok, b_ok) is False

    q_u5, k_u5, v_u5, g_u5, b_u5, _ = _make_gdp_inputs(
        seq_len=7, heads=2, num_u=5, dk=64, dv=64
    )
    assert can_use_gdp_metal(q_u5, k_u5, v_u5, g_u5, b_u5) is False


@pytest.mark.parametrize("seq_len", [1, 7, 21, 63, 64, 65, 199])
@pytest.mark.parametrize("num_u", [1, 3])
@pytest.mark.parametrize("dk", [64, 128])
@pytest.mark.parametrize("with_init", [False, True])
def test_short_and_odd_tail_fwd_bwd_parity(
    seq_len: int,
    num_u: int,
    dk: int,
    with_init: bool,
) -> None:
    q, k, v, g, b, init_st = _make_gdp_inputs(
        bsz=2 if seq_len in (1, 65) else 1,
        seq_len=seq_len,
        heads=3,
        num_u=num_u,
        dk=dk,
        dv=32 if dk == 64 else 64,
        with_init=with_init,
        seed=1000 + seq_len * 13 + num_u * 7 + dk + int(with_init),
    )
    rng = np.random.default_rng(777 + seq_len)
    dy = mx.array(
        rng.standard_normal((q.shape[0], seq_len, q.shape[2], v.shape[-1])).astype(np.float32)
    )
    d_final_zero = mx.zeros((q.shape[0], q.shape[2], v.shape[-1], dk), dtype=mx.float32)

    # 1. Forward + tape backward parity vs exact `gdp_sequential_scan`
    y_tape, st_tape, bwd_fn = gdp_metal_fwd_with_tape(q, k, v, g, b, initial_state=init_st)
    dq_t, dk_t, dv_t, dg_t, db_t = bwd_fn(dy)

    if with_init:
        assert init_st is not None
        (y_ref, st_ref), grads_ref = mx.vjp(
            lambda qs, ks, vs, gs, bs, s0: gdp_sequential_scan(qs, ks, vs, gs, bs, s0),
            [q, k, v, g, b, init_st],
            [dy, d_final_zero],
        )
    else:
        (y_ref, st_ref), grads_ref = mx.vjp(
            lambda qs, ks, vs, gs, bs: gdp_sequential_scan(qs, ks, vs, gs, bs),
            [q, k, v, g, b],
            [dy, d_final_zero],
        )

    assert _max_abs_diff(y_tape, y_ref) < 1e-5
    assert _max_abs_diff(st_tape, st_ref) < 1e-5
    assert _max_abs_diff(dq_t, grads_ref[0]) < 5e-5
    assert _max_abs_diff(dk_t, grads_ref[1]) < 5e-5
    assert _max_abs_diff(dv_t, grads_ref[2]) < 5e-5
    assert _max_abs_diff(dg_t, grads_ref[3]) < 5e-5
    assert _max_abs_diff(db_t, grads_ref[4]) < 5e-5

    # 2. `@mx.custom_function` `gdp_metal_recurrence` parity including non-zero `d_final_state`
    d_final_nz = mx.array(
        (0.1 * rng.standard_normal((q.shape[0], q.shape[2], v.shape[-1], dk))).astype(np.float32)
    )
    if with_init:
        assert init_st is not None
        (y_cf, st_cf), grads_cf = mx.vjp(
            lambda qs, ks, vs, gs, bs, s0: gdp_metal_recurrence(qs, ks, vs, gs, bs, s0),
            [q, k, v, g, b, init_st],
            [dy, d_final_nz],
        )
        (_, _), grads_ref_nz = mx.vjp(
            lambda qs, ks, vs, gs, bs, s0: gdp_sequential_scan(qs, ks, vs, gs, bs, s0),
            [q, k, v, g, b, init_st],
            [dy, d_final_nz],
        )
        assert _max_abs_diff(grads_cf[5], grads_ref_nz[5]) < 5e-5
    else:
        (y_cf, st_cf), grads_cf = mx.vjp(
            lambda qs, ks, vs, gs, bs: gdp_metal_recurrence(qs, ks, vs, gs, bs),
            [q, k, v, g, b],
            [dy, d_final_nz],
        )
        (_, _), grads_ref_nz = mx.vjp(
            lambda qs, ks, vs, gs, bs: gdp_sequential_scan(qs, ks, vs, gs, bs),
            [q, k, v, g, b],
            [dy, d_final_nz],
        )

    assert _max_abs_diff(y_cf, y_ref) < 1e-5
    assert _max_abs_diff(st_cf, st_ref) < 1e-5
    for idx in range(5):
        assert _max_abs_diff(grads_cf[idx], grads_ref_nz[idx]) < 5e-5


@pytest.mark.parametrize("num_u,dk", [(2, 32), (4, 64)])
def test_additional_supported_u_and_dk_variants(num_u: int, dk: int) -> None:
    q, k, v, g, b, init_st = _make_gdp_inputs(
        bsz=1, seq_len=73, heads=2, num_u=num_u, dk=dk, dv=16, with_init=True, seed=901 + num_u
    )
    assert init_st is not None
    dy = mx.ones((1, 73, 2, 16), dtype=mx.float32) * 0.1
    d_st = mx.zeros((1, 2, 16, dk), dtype=mx.float32)

    (y_m, st_m), grads_m = mx.vjp(
        lambda qs, ks, vs, gs, bs, s0: gdp_metal_recurrence(qs, ks, vs, gs, bs, s0),
        [q, k, v, g, b, init_st],
        [dy, d_st],
    )
    (y_r, st_r), grads_r = mx.vjp(
        lambda qs, ks, vs, gs, bs, s0: gdp_sequential_scan(qs, ks, vs, gs, bs, s0),
        [q, k, v, g, b, init_st],
        [dy, d_st],
    )
    assert _max_abs_diff(y_m, y_r) < 1e-5
    assert _max_abs_diff(st_m, st_r) < 1e-5
    for gm, gr in zip(grads_m, grads_r):
        assert _max_abs_diff(gm, gr) < 5e-5


def test_clean_fallback_when_disabled_or_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    q, k, v, g, b, _ = _make_gdp_inputs(seq_len=35, heads=2, num_u=3, dk=96, dv=24, seed=55)
    dy = mx.ones((1, 35, 2, 24), dtype=mx.float32) * 0.05
    y_t, st_t, bwd_fn = gdp_metal_fwd_with_tape(q, k, v, g, b)
    dq, dk_o, dv_o, dg_o, db_o = bwd_fn(dy)

    y_ref, st_ref = gdp_sequential_scan(q, k, v, g, b)
    assert _max_abs_diff(y_t, y_ref) < 1e-5
    assert _max_abs_diff(st_t, st_ref) < 1e-5
    assert dq.shape == q.shape and dk_o.shape == k.shape and dv_o.shape == v.shape
    assert dg_o.shape == g.shape and db_o.shape == b.shape

    # Test macro-segmented LAYERSTREAM_FAST_GDP=0 fallback at S=700 (> seg_tokens=336) with initial_state
    monkeypatch.setenv("LAYERSTREAM_FAST_GDP", "0")
    q2, k2, v2, g2, b2, init2 = _make_gdp_inputs(
        seq_len=700, heads=2, num_u=3, dk=128, dv=16, with_init=True, seed=56
    )
    assert init2 is not None
    dy2 = mx.ones((1, 700, 2, 16), dtype=mx.float32) * 0.02
    d_st2 = mx.zeros((1, 2, 16, 128), dtype=mx.float32)

    y_fb_t, st_fb_t, fb_bwd_fn = gdp_metal_fwd_with_tape(q2, k2, v2, g2, b2, initial_state=init2)
    grads_fb_t = fb_bwd_fn(dy2)
    (y_fb_c, st_fb_c), grads_fb_c = mx.vjp(
        lambda qs, ks, vs, gs, bs, s0: gdp_metal_recurrence(qs, ks, vs, gs, bs, s0),
        [q2, k2, v2, g2, b2, init2],
        [dy2, d_st2],
    )
    (y_r2, st_r2), grads_r2 = mx.vjp(
        lambda qs, ks, vs, gs, bs, s0: _gdp_chunked_inner(qs, ks, vs, gs, bs, s0, 21),
        [q2, k2, v2, g2, b2, init2],
        [dy2, d_st2],
    )
    assert _max_abs_diff(y_fb_t, y_r2) < 1e-5
    assert _max_abs_diff(st_fb_t, st_r2) < 1e-5
    assert _max_abs_diff(y_fb_c, y_r2) < 1e-5
    assert _max_abs_diff(st_fb_c, st_r2) < 1e-5
    for idx in range(5):
        assert _max_abs_diff(grads_fb_t[idx], grads_r2[idx]) < 5e-5
        assert _max_abs_diff(grads_fb_c[idx], grads_r2[idx]) < 5e-5
    assert _max_abs_diff(grads_fb_c[5], grads_r2[5]) < 5e-5


def test_adversarial_high_concurrency_u1_s2048() -> None:
    # (a) High-concurrency num_u=1 (S=2048, H=16, num_u=1, dk=128, dv=64) backward parity
    q, k, v, g, b, _ = _make_gdp_inputs(
        bsz=1, seq_len=2048, heads=16, num_u=1, dk=128, dv=64, seed=4001
    )
    rng = np.random.default_rng(4002)
    dy = mx.array((0.1 * rng.standard_normal((1, 2048, 16, 64))).astype(np.float32))
    y_m, st_m, bwd_m = gdp_metal_fwd_with_tape(q, k, v, g, b)
    dq_m, dk_m, dv_m, dg_m, db_m = bwd_m(dy)

    (y_r, st_r), grads_r = mx.vjp(
        lambda qs, ks, vs, gs, bs: gdp_chunked_recurrence(qs, ks, vs, gs, bs),
        [q, k, v, g, b],
        [dy, mx.zeros((1, 16, 64, 128), dtype=mx.float32)],
    )
    assert _max_abs_diff(y_m, y_r) < 1e-5
    assert _max_abs_diff(st_m, st_r) < 1e-5
    assert _max_abs_diff(dq_m, grads_r[0]) < 5e-5
    assert _max_abs_diff(dk_m, grads_r[1]) < 5e-5
    assert _max_abs_diff(dv_m, grads_r[2]) < 5e-5
    assert _max_abs_diff(dg_m, grads_r[3]) < 5e-5
    assert _max_abs_diff(db_m, grads_r[4]) < 5e-5


@pytest.mark.parametrize("dk", [64, 128])
def test_adversarial_misaligned_4byte_offset_slices_and_transposed_views(dk: int) -> None:
    # (b) 4-byte-offset zero-copy slices (`flat[1 : 1 + n].reshape(...)`) and non-contiguous transposed views
    q_base, k_base, v_base, g_base, b_base, init_base = _make_gdp_inputs(
        bsz=1, seq_len=67, heads=3, num_u=3, dk=dk, dv=16, with_init=True, seed=5000 + dk
    )
    assert init_base is not None

    def _offset_slice(arr: mx.array) -> mx.array:
        flat = mx.concatenate([mx.zeros((1,), dtype=mx.float32), arr.reshape(-1)])
        mx.eval(flat)
        return flat[1 : 1 + arr.size].reshape(arr.shape)

    q_off = _offset_slice(q_base)
    k_off = _offset_slice(k_base)
    v_off = _offset_slice(v_base)
    g_off = _offset_slice(g_base)
    b_off = _offset_slice(b_base)
    init_off = _offset_slice(init_base)
    dy_off = _offset_slice(mx.ones((1, 67, 3, 16), dtype=mx.float32) * 0.07)

    y_m, st_m, bwd_m = gdp_metal_fwd_with_tape(
        q_off, k_off, v_off, g_off, b_off, initial_state=init_off
    )
    grads_m = bwd_m(dy_off)

    # Also test transposed non-contiguous input views through `gdp_metal_recurrence`
    q_tr = mx.transpose(mx.transpose(q_base, (0, 2, 1, 3)), (0, 2, 1, 3))
    k_tr = mx.transpose(mx.transpose(k_base, (0, 2, 1, 3, 4)), (0, 2, 1, 3, 4))
    (y_tr, st_tr), grads_tr = mx.vjp(
        lambda qs, ks, vs, gs, bs, s0: gdp_metal_recurrence(qs, ks, vs, gs, bs, s0),
        [q_tr, k_tr, v_off, g_off, b_off, init_off],
        [dy_off, mx.zeros((1, 3, 16, dk), dtype=mx.float32)],
    )

    (y_ref, st_ref), grads_ref = mx.vjp(
        lambda qs, ks, vs, gs, bs, s0: gdp_sequential_scan(qs, ks, vs, gs, bs, s0),
        [q_base, k_base, v_base, g_base, b_base, init_base],
        [dy_off, mx.zeros((1, 3, 16, dk), dtype=mx.float32)],
    )
    assert _max_abs_diff(y_m, y_ref) < 1e-5
    assert _max_abs_diff(st_m, st_ref) < 1e-5
    assert _max_abs_diff(y_tr, y_ref) < 1e-5
    assert _max_abs_diff(st_tr, st_ref) < 1e-5
    for idx in range(5):
        assert _max_abs_diff(grads_m[idx], grads_ref[idx]) < 5e-5
        assert _max_abs_diff(grads_tr[idx], grads_ref[idx]) < 5e-5


def test_adversarial_wrong_shape_and_dtype_validation() -> None:
    # (c) Broadcast / wrong-shape initial_state, dy, d_final_state, and non-floating dtypes
    q, k, v, g, b, _ = _make_gdp_inputs(bsz=2, seq_len=15, heads=3, num_u=3, dk=64, dv=16)

    with pytest.raises(ValueError, match="initial_state"):
        gdp_metal_fwd_with_tape(q, k, v, g, b, initial_state=mx.zeros((1, 1, 16, 64)))

    with pytest.raises(ValueError, match="initial_state"):
        gdp_metal_recurrence(q, k, v, g, b, initial_state=mx.zeros((2, 3, 16)))

    with pytest.raises(ValueError, match="floating"):
        gdp_metal_recurrence(q.astype(mx.int32), k, v, g, b)

    _, _, bwd_fn = gdp_metal_fwd_with_tape(q, k, v, g, b)
    with pytest.raises(ValueError, match="dy"):
        bwd_fn(mx.zeros((1, 15, 3, 16)))


def test_adversarial_extreme_decay_and_beta_boundaries() -> None:
    # (d) Extreme values: log_decay in {-100.0, 0.0}, beta in {0.0, 1.0}
    q, k, v, _, _, init_st = _make_gdp_inputs(
        bsz=1, seq_len=66, heads=2, num_u=3, dk=128, dv=16, with_init=True, seed=6001
    )
    assert init_st is not None
    g_ext = mx.where(
        (mx.arange(66)[None, :, None] % 2) == 0,
        mx.array(-100.0, dtype=mx.float32),
        mx.array(0.0, dtype=mx.float32),
    )
    g_ext = mx.broadcast_to(g_ext, (1, 66, 2))
    b_ext = mx.where(
        (mx.arange(3)[None, None, None, :] % 2) == 0,
        mx.array(1.0, dtype=mx.float32),
        mx.array(0.0, dtype=mx.float32),
    )
    b_ext = mx.broadcast_to(b_ext, (1, 66, 2, 3))
    dy = mx.ones((1, 66, 2, 16), dtype=mx.float32) * 0.1
    d_st = mx.zeros((1, 2, 16, 128), dtype=mx.float32)

    (y_m, st_m), grads_m = mx.vjp(
        lambda qs, ks, vs, gs, bs, s0: gdp_metal_recurrence(qs, ks, vs, gs, bs, s0),
        [q, k, v, g_ext, b_ext, init_st],
        [dy, d_st],
    )
    (y_r, st_r), grads_r = mx.vjp(
        lambda qs, ks, vs, gs, bs, s0: gdp_sequential_scan(qs, ks, vs, gs, bs, s0),
        [q, k, v, g_ext, b_ext, init_st],
        [dy, d_st],
    )
    for arr in (y_m, st_m, *grads_m):
        mx.eval(arr)
        assert not bool(mx.any(mx.isnan(arr)).item())
        assert not bool(mx.any(mx.isinf(arr)).item())
    assert _max_abs_diff(y_m, y_r) < 1e-5
    assert _max_abs_diff(st_m, st_r) < 1e-5
    for gm, gr in zip(grads_m, grads_r):
        assert _max_abs_diff(gm, gr) < 5e-5


def test_adversarial_bfloat16_vjp_and_tape_double_consume(monkeypatch: pytest.MonkeyPatch) -> None:
    # (e) bfloat16 inputs through mx.vjp(gdp_metal_recurrence, ...)
    q, k, v, g, b, init_st = _make_gdp_inputs(
        bsz=1, seq_len=65, heads=2, num_u=3, dk=128, dv=16, with_init=True, seed=7001
    )
    assert init_st is not None
    qb, kb, vb, gb, bb, sb = [t.astype(mx.bfloat16) for t in (q, k, v, g, b, init_st)]
    dyb = (mx.ones((1, 65, 2, 16), dtype=mx.float32) * 0.125).astype(mx.bfloat16)
    dstb = mx.zeros((1, 2, 16, 128), dtype=mx.bfloat16)

    (y_bf, st_bf), grads_bf = mx.vjp(
        lambda qs, ks, vs, gs, bs, s0: gdp_metal_recurrence(qs, ks, vs, gs, bs, s0),
        [qb, kb, vb, gb, bb, sb],
        [dyb, dstb],
    )
    assert y_bf.dtype == mx.float32 and st_bf.dtype == mx.float32
    assert all(gr.dtype == mx.bfloat16 for gr in grads_bf)

    (y_ref, _), grads_ref = mx.vjp(
        lambda qs, ks, vs, gs, bs, s0: gdp_sequential_scan(
            qs.astype(mx.float32),
            ks.astype(mx.float32),
            vs.astype(mx.float32),
            gs.astype(mx.float32),
            bs.astype(mx.float32),
            s0.astype(mx.float32),
        ),
        [qb, kb, vb, gb, bb, sb],
        [dyb.astype(mx.float32), dstb.astype(mx.float32)],
    )
    assert _max_abs_diff(y_bf, y_ref) < 1e-4
    for g_got, g_exp in zip(grads_bf, grads_ref):
        assert _max_abs_diff(g_got, g_exp) < 5e-3

    # (f) Tape release / double-consume RuntimeError on both Metal and fallback paths
    _, _, bwd_metal = gdp_metal_fwd_with_tape(q, k, v, g, b)
    _ = bwd_metal(dyb.astype(mx.float32))
    with pytest.raises(RuntimeError, match="already been consumed"):
        bwd_metal(dyb.astype(mx.float32))

    monkeypatch.setenv("LAYERSTREAM_FAST_GDP", "0")
    _, _, bwd_fb = gdp_metal_fwd_with_tape(q, k, v, g, b)
    _ = bwd_fb(dyb.astype(mx.float32))
    with pytest.raises(RuntimeError, match="already been consumed"):
        bwd_fb(dyb.astype(mx.float32))


def test_long_sequence_s2048_and_s16364_parity() -> None:
    # 1. S=2048 full forward + backward parity vs chunked WY inner VJP
    q2k, k2k, v2k, g2k, b2k, init2k = _make_gdp_inputs(
        bsz=1, seq_len=2048, heads=4, num_u=3, dk=128, dv=64, with_init=True, seed=2048
    )
    assert init2k is not None
    rng = np.random.default_rng(2049)
    dy2k = mx.array((0.1 * rng.standard_normal((1, 2048, 4, 64))).astype(np.float32))
    d_st_zero = mx.zeros((1, 4, 64, 128), dtype=mx.float32)

    y_m, st_m, bwd_m = gdp_metal_fwd_with_tape(q2k, k2k, v2k, g2k, b2k, initial_state=init2k)
    dq_m, dk_m, dv_m, dg_m, db_m = bwd_m(dy2k)

    (y_wy, st_wy), grads_wy = mx.vjp(
        lambda qs, ks, vs, gs, bs: _gdp_chunked_inner(qs, ks, vs, gs, bs, init2k, 21),
        [q2k, k2k, v2k, g2k, b2k],
        [dy2k, d_st_zero],
    )
    assert _max_abs_diff(y_m, y_wy) < 1e-5
    assert _max_abs_diff(st_m, st_wy) < 1e-5
    assert _max_abs_diff(dq_m, grads_wy[0]) < 5e-5
    assert _max_abs_diff(dk_m, grads_wy[1]) < 5e-5
    assert _max_abs_diff(dv_m, grads_wy[2]) < 5e-5
    assert _max_abs_diff(dg_m, grads_wy[3]) < 5e-5
    assert _max_abs_diff(db_m, grads_wy[4]) < 5e-5

    # 2. S=16364 odd-tail long-sequence forward + backward parity
    q16k, k16k, v16k, g16k, b16k, _ = _make_gdp_inputs(
        bsz=1, seq_len=16364, heads=2, num_u=3, dk=128, dv=64, with_init=False, seed=16364
    )
    dy16k = mx.array((0.05 * rng.standard_normal((1, 16364, 2, 64))).astype(np.float32))
    y16_m, st16_m, bwd16_m = gdp_metal_fwd_with_tape(q16k, k16k, v16k, g16k, b16k)
    dq16_m, dk16_m, dv16_m, dg16_m, db16_m = bwd16_m(dy16k)

    (y16_ref, st16_ref), grads16_ref = mx.vjp(
        lambda qs, ks, vs, gs, bs: gdp_chunked_recurrence(qs, ks, vs, gs, bs),
        [q16k, k16k, v16k, g16k, b16k],
        [dy16k, mx.zeros((1, 2, 64, 128), dtype=mx.float32)],
    )
    assert _max_abs_diff(y16_m, y16_ref) < 1e-5
    assert _max_abs_diff(st16_m, st16_ref) < 1e-5
    assert _max_abs_diff(dq16_m, grads16_ref[0]) < 5e-5
    assert _max_abs_diff(dk16_m, grads16_ref[1]) < 5e-5
    assert _max_abs_diff(dv16_m, grads16_ref[2]) < 5e-5
    assert _max_abs_diff(dg16_m, grads16_ref[3]) < 5e-5
    assert _max_abs_diff(db16_m, grads16_ref[4]) < 5e-5


@pytest.mark.skipif(
    os.environ.get("RUN_NEMOCHONK_GDP_BENCH", "0") != "1",
    reason="Set RUN_NEMOCHONK_GDP_BENCH=1 under gpu-lock.sh run to record uncontended NemoChonk S=16364 timings.",
)
def test_nemochonk_s16364_h24_timed_benchmark() -> None:
    q, k, v, g, b, _ = _make_gdp_inputs(
        bsz=1, seq_len=16364, heads=24, num_u=3, dk=128, dv=64, seed=999
    )
    dy = mx.ones((1, 16364, 24, 64), dtype=mx.float32) * 0.01
    mx.eval(q, k, v, g, b, dy)

    # Warmup
    for _ in range(2):
        yw, stw, bwdf = gdp_metal_fwd_with_tape(q, k, v, g, b)
        mx.eval(yw, stw)
        gw = bwdf(dy)
        mx.eval(*gw)

    fwd_ms_list: list[float] = []
    bwd_ms_list: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        y_out, st_out, bwd_fn = gdp_metal_fwd_with_tape(q, k, v, g, b)
        mx.eval(y_out, st_out)
        t1 = time.perf_counter()
        grads = bwd_fn(dy)
        mx.eval(*grads)
        t2 = time.perf_counter()
        fwd_ms_list.append((t1 - t0) * 1000.0)
        bwd_ms_list.append((t2 - t1) * 1000.0)

    fwd_med = float(np.median(fwd_ms_list))
    bwd_med = float(np.median(bwd_ms_list))
    total_med = fwd_med + bwd_med
    print(
        f"\n[NemoChonk S=16364 H=24 U=3 dk=128 dv=64] "
        f"fwd={fwd_med:.2f} ms, bwd={bwd_med:.2f} ms, total={total_med:.2f} ms"
    )
    assert total_med < 500.0
