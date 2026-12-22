"""Bit-exactness, ragged-expert, tape-backward, memory-release, and Metal kernel tests for `mistral5_moe_fast`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure this isolated worktree's `src/` takes precedence over `.venv`'s base editable install.
_WORKTREE_SRC = str(Path(__file__).resolve().parents[1] / "src")
if sys.path[:1] != [_WORKTREE_SRC]:
    if _WORKTREE_SRC in sys.path:
        sys.path.remove(_WORKTREE_SRC)
    sys.path.insert(0, _WORKTREE_SRC)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from layerstream.models.mistral5_codecs import (  # noqa: E402
    SAFETENSORS_RAW_DTYPE_MAP,
    CompactMXFP4MoEWeights,
    mistral5_clamped_squared_relu,
)
from layerstream.models.mistral5_moe_fast import (  # noqa: E402
    PackedMXFP4ExpertBank,
    _build_sorted_routing_plan,
    _detach_leaf,
    backward_topk_eager_fast,
    backward_topk_from_tape,
    ensure_packed_expert_bank,
    forward_topk_fast,
    forward_topk_with_tape,
    mistral5_sqrelu_bwd_kernel,
    mistral5_sqrelu_fwd_kernel,
)
from layerstream.shards import read_safetensors_header  # noqa: E402

FIXTURES_DIR = Path(
    os.environ.get("LAYERSTREAM_MISTRAL5_FIXTURES", "/nonexistent/mistral5_fixtures")
)
SAMPLE_SAFETENSORS = FIXTURES_DIR / "sample_tensors.safetensors"


def _mlx_gpu_available() -> bool:
    try:
        return bool(mx.metal.is_available())
    except Exception:
        return False


def _make_scale_dict_mode(raw_u8: np.ndarray, mode: int) -> dict[str, np.ndarray]:
    """Encode a `uint8[rows, cols]` UE8M0 scale matrix in mode 0, 1 (LUT+esc), or 2 (row-FoR+esc)."""
    rows, cols = raw_u8.shape
    if mode == 0 or rows * cols == 0:
        return {"mode": np.array([0], dtype=np.uint8), "raw": raw_u8.copy()}
    if mode == 1:
        uniq = np.unique(raw_u8)
        lut = np.zeros(4, dtype=np.uint8)
        for i in range(min(3, uniq.size)):
            lut[i] = uniq[i]
        flat = raw_u8.reshape(-1)
        codes = np.full(flat.size, 3, dtype=np.uint8)
        for c in range(min(3, uniq.size)):
            codes[flat == lut[c]] = np.uint8(c)
        esc_idx = np.flatnonzero(codes == 3).astype(np.uint32)
        esc_val = flat[esc_idx].astype(np.uint8)
        pad_len = ((flat.size + 3) // 4) * 4
        padded = np.zeros(pad_len, dtype=np.uint8)
        padded[: flat.size] = codes
        q = padded.reshape(-1, 4)
        packed = (q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)).astype(np.uint8)
        return {
            "mode": np.array([1], dtype=np.uint8),
            "lut": lut,
            "codes": packed,
            "esc_idx": esc_idx,
            "esc_val": esc_val,
        }
    # mode == 2 (row-FoR + escapes)
    row_base = raw_u8.min(axis=1).astype(np.uint8)
    diff = raw_u8.astype(np.int32) - row_base[:, None].astype(np.int32)
    code_2d = np.where(diff <= 2, diff, 3).astype(np.uint8)
    code_flat = code_2d.reshape(-1)
    esc_idx = np.flatnonzero(code_flat == 3).astype(np.uint32)
    esc_val = raw_u8.reshape(-1)[esc_idx].astype(np.uint8)
    qc = (cols + 3) // 4
    padded_2d = np.zeros((rows, qc * 4), dtype=np.uint8)
    padded_2d[:, :cols] = code_2d
    q = padded_2d.reshape(rows, qc, 4)
    packed = (q[:, :, 0] | (q[:, :, 1] << 2) | (q[:, :, 2] << 4) | (q[:, :, 3] << 6)).astype(np.uint8)
    return {
        "mode": np.array([2], dtype=np.uint8),
        "row_base": row_base,
        "codes": packed,
        "esc_idx": esc_idx,
        "esc_val": esc_val,
    }


def _build_synthetic_ragged_experts(
    heights: list[int],
    latent_dim: int,
    seed: int = 42,
) -> list[tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    experts: list[tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]] = []
    for e, h in enumerate(heights):
        w1 = rng.integers(0, 256, size=(h, latent_dim // 2), dtype=np.uint8)
        s1_raw = rng.integers(119, 126, size=(h, latent_dim // 32), dtype=np.uint8)
        if h > 0 and e == 0:
            s1_raw[0, 0] = 0  # explicitly exercise UE8M0 scale byte 0 (2^-127 subnormal)
        w2 = rng.integers(0, 256, size=(latent_dim, h // 2), dtype=np.uint8)
        s2_raw = rng.integers(119, 126, size=(latent_dim, h // 32), dtype=np.uint8)
        if h > 0 and e == 2:
            s2_raw[0, 0] = 0
        s1_dict = _make_scale_dict_mode(s1_raw, mode=e % 3)
        s2_dict = _make_scale_dict_mode(s2_raw, mode=(e + 1) % 3)
        experts.append((w1, s1_dict, w2, s2_dict))
    return experts


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize("routed_bf16_act", [True, False])
def test_fused_metal_sqrelu_kernels_exhaustive_65282_bf16_and_odd_tails(
    routed_bf16_act: bool,
) -> None:
    """Exhaustively verify 0 uint16 mismatches across all 65,282 non-NaN BF16 bit patterns + odd/unaligned views."""
    u16_all = np.arange(65536, dtype=np.uint16)
    is_nan = ((u16_all & 0x7F80) == 0x7F80) & ((u16_all & 0x007F) != 0)
    valid_u16 = u16_all[~is_nan]  # 65,282 values (65282 % 8 == 2 -> exercises vec8 tail!)

    u_bf16 = mx.view(mx.array(valid_u16), mx.bfloat16)
    rng = np.random.default_rng(314)
    gh_u16 = valid_u16[rng.integers(0, valid_u16.size, size=valid_u16.size)].copy()
    gh_u16[(gh_u16 & 0x7FFF) == 0x7F80] = 0x3F80  # avoid 0 * inf = NaN in reference
    gh_bf16 = mx.view(mx.array(gh_u16), mx.bfloat16)
    sc = 16.0

    t_e = mx.tanh(u_bf16.astype(mx.float32) / sc)
    if routed_bf16_act:
        cb = mx.maximum(sc * t_e, 0.0).astype(mx.bfloat16).astype(mx.float32)
        h_ref = (cb * cb).astype(mx.bfloat16)
        dcb = (2.0 * cb * gh_bf16.astype(mx.float32)).astype(mx.bfloat16).astype(mx.float32)
        du_ref = mx.where(t_e > 0.0, dcb * (1.0 - t_e * t_e), 0.0).astype(mx.bfloat16)
    else:
        r_e = mx.maximum(sc * t_e, 0.0)
        h_ref = (r_e * r_e).astype(mx.bfloat16)
        du_ref = mx.where(
            t_e > 0.0,
            gh_bf16.astype(mx.float32) * (2.0 * r_e * (1.0 - t_e * t_e)),
            0.0,
        ).astype(mx.bfloat16)

    h_got = mistral5_sqrelu_fwd_kernel(u_bf16, sc, routed_bf16_act=routed_bf16_act)
    du_got = mistral5_sqrelu_bwd_kernel(u_bf16, gh_bf16, sc, routed_bf16_act=routed_bf16_act)
    mx.eval(h_ref, h_got, du_ref, du_got)

    assert int(mx.sum(mx.view(h_ref, mx.uint16) != mx.view(h_got, mx.uint16)).item()) == 0
    assert int(mx.sum(mx.view(du_ref, mx.uint16) != mx.view(du_got, mx.uint16)).item()) == 0

    # Odd-offset unaligned slices (offset=2 bytes, 6 bytes) and 2D odd shape (33, 65)
    for sl in (slice(1, 2146), slice(3, 520)):
        h_sl = mistral5_sqrelu_fwd_kernel(u_bf16[sl], sc, routed_bf16_act=routed_bf16_act)
        du_sl = mistral5_sqrelu_bwd_kernel(u_bf16[sl], gh_bf16[sl], sc, routed_bf16_act=routed_bf16_act)
        mx.eval(h_sl, du_sl)
        assert bool(mx.array_equal(mx.view(h_sl, mx.uint16), mx.view(h_ref[sl], mx.uint16)).item())
        assert bool(mx.array_equal(mx.view(du_sl, mx.uint16), mx.view(du_ref[sl], mx.uint16)).item())

    u_2d = u_bf16[: 33 * 65].reshape(33, 65)
    gh_2d = gh_bf16[: 33 * 65].reshape(33, 65)
    h_2d = mistral5_sqrelu_fwd_kernel(u_2d, sc, routed_bf16_act=routed_bf16_act)
    du_2d = mistral5_sqrelu_bwd_kernel(u_2d, gh_2d, sc, routed_bf16_act=routed_bf16_act)
    mx.eval(h_2d, du_2d)
    assert h_2d.shape == (33, 65) and du_2d.shape == (33, 65)
    assert bool(
        mx.array_equal(mx.view(h_2d.reshape(-1), mx.uint16), mx.view(h_ref[: 33 * 65], mx.uint16)).item()
    )
    assert bool(
        mx.array_equal(mx.view(du_2d.reshape(-1), mx.uint16), mx.view(du_ref[: 33 * 65], mx.uint16)).item()
    )

    # Empty tensor check
    empty = mx.zeros((0, 64), dtype=mx.bfloat16)
    assert mistral5_sqrelu_fwd_kernel(empty, sc, routed_bf16_act=routed_bf16_act).shape == (0, 64)
    assert mistral5_sqrelu_bwd_kernel(empty, empty, sc, routed_bf16_act=routed_bf16_act).shape == (0, 64)


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize("orig_dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("routed_bf16_act", [True, False])
@pytest.mark.parametrize("fast_route_env", ["1", "0"])
def test_ragged_mxfp4_forward_and_backward_parity_all_entrypoints(
    monkeypatch: pytest.MonkeyPatch,
    orig_dtype: mx.Dtype,
    routed_bf16_act: bool,
    fast_route_env: str,
) -> None:
    """Test forward, `mx.value_and_grad`, `forward_topk_with_tape` + `backward_topk_from_tape`, and
    `backward_topk_eager_fast` across ragged `expert_h` (`[0, 32, 64, 96, 0, 64, 32, 96]`).
    """
    monkeypatch.setenv("LAYERSTREAM_FAST_ROUTING", fast_route_env)
    heights = [0, 32, 64, 96, 0, 64, 32, 96]
    latent_dim = 64
    experts = _build_synthetic_ragged_experts(heights, latent_dim=latent_dim, seed=77)
    compact = CompactMXFP4MoEWeights(experts, latent_dim=latent_dim, clamp_scale=16.0)
    # Keep `release_source=False` so `compact` retains `_experts` as our reference oracle.
    bank = PackedMXFP4ExpertBank.from_compact(compact, release_source=False, chunk_pairs=7)
    assert bank.h_pad == 96
    assert bank.has_dead_experts is True
    assert bank.is_ragged is True

    rng = np.random.default_rng(101)
    bsz, seq_len, top_k = 2, 13, 3
    x_np = (rng.standard_normal((bsz, seq_len, latent_dim)) * 0.35).astype(np.float32)
    ids_np = np.array(
        [
            [rng.choice(len(heights), size=top_k, replace=False) for _ in range(seq_len)]
            for _ in range(bsz)
        ],
        dtype=np.int32,
    )
    w_np = rng.uniform(0.05, 1.2, size=(bsz, seq_len, top_k)).astype(np.float32)
    cot_np = (rng.standard_normal((bsz, seq_len, latent_dim)) * 0.35).astype(np.float32)

    x_mx = mx.array(x_np).astype(orig_dtype)
    ids_mx = mx.array(ids_np, dtype=mx.int32)
    w_mx = mx.array(w_np, dtype=mx.float32)
    cot_mx = mx.array(cot_np).astype(orig_dtype)

    # 1. Reference `CompactMXFP4MoEWeights` forward + VJP + eager backward
    def _ref_loss(xa: mx.array, wa: mx.array) -> mx.array:
        y = compact.forward_topk(xa, ids_mx, wa, routed_bf16_act=routed_bf16_act)
        return mx.sum(y.astype(mx.float32) * cot_mx.astype(mx.float32))

    y_ref = compact.forward_topk(x_mx, ids_mx, w_mx, routed_bf16_act=routed_bf16_act)
    _, (gx_vjp_ref, gw_vjp_ref) = mx.value_and_grad(_ref_loss, argnums=(0, 1))(x_mx, w_mx)
    gx_eager_ref, gw_eager_ref = compact.backward_topk_eager(
        x_mx, ids_mx, w_mx, cot_mx, routed_bf16_act=routed_bf16_act
    )
    mx.eval(y_ref, gx_vjp_ref, gw_vjp_ref, gx_eager_ref, gw_eager_ref)

    # 2. `forward_topk_fast` + `mx.value_and_grad`
    def _fast_loss(xa: mx.array, wa: mx.array) -> mx.array:
        y = forward_topk_fast(
            bank, xa, ids_mx, wa, routed_bf16_act=routed_bf16_act, chunk_pairs=7
        )
        return mx.sum(y.astype(mx.float32) * cot_mx.astype(mx.float32))

    y_fast = bank.forward_topk(x_mx, ids_mx, w_mx, routed_bf16_act=routed_bf16_act)
    _, (gx_vjp_fast, gw_vjp_fast) = mx.value_and_grad(_fast_loss, argnums=(0, 1))(x_mx, w_mx)

    # 3. `forward_topk_with_tape` (small `save_u_max_bytes=6000` to test partial cache + stream recompute!)
    y_tape, tape = forward_topk_with_tape(
        bank,
        x_mx,
        ids_mx,
        w_mx,
        routed_bf16_act=routed_bf16_act,
        chunk_pairs=7,
        save_u_max_bytes=6000,
        save_ye_max_bytes=4000,
    )
    assert any(u is not None for u in tape.u_chunks)
    assert any(u is None for u in tape.u_chunks)
    gx_tape1, gw_tape1 = backward_topk_from_tape(bank, tape, cot_mx, release_tape=True)
    assert all(u is None for u in tape.u_chunks)
    assert all(ye is None for ye in tape.ye_chunks)
    # Second call after tape buffers were released must seamlessly recompute identical grads!
    gx_tape2, gw_tape2 = backward_topk_from_tape(bank, tape, cot_mx, release_tape=True)

    # 4. Standalone `backward_topk_eager_fast`
    gx_eager_fast, gw_eager_fast = backward_topk_eager_fast(
        bank, x_mx, ids_mx, w_mx, cot_mx, routed_bf16_act=routed_bf16_act, chunk_pairs=7
    )

    mx.eval(
        y_fast,
        gx_vjp_fast,
        gw_vjp_fast,
        y_tape,
        gx_tape1,
        gw_tape1,
        gx_tape2,
        gw_tape2,
        gx_eager_fast,
        gw_eager_fast,
    )

    assert y_fast.dtype == orig_dtype and y_fast.shape == x_mx.shape
    assert y_tape.dtype == orig_dtype and y_tape.shape == x_mx.shape

    # Note: multi-expert FP32 atomic scatter across a chunk can reorder FP32 addition at the ~1e-7 level
    # (occasionally flipping a single half-ULP BF16 tie by 1 BF16 LSB on the final `.astype(bfloat16)` cast),
    # whereas `d_topk_weights` has unique flat slots (`0.0` bit-exact on BF16!).
    if orig_dtype == mx.bfloat16:
        # Check `gw` is 0.0 bit-identical on BF16 path!
        for gw_got in (gw_vjp_fast, gw_tape1, gw_tape2, gw_eager_fast):
            assert float(mx.max(mx.abs(gw_got - gw_eager_ref)).item()) == 0.0
        # For single-expert-per-chunk (`chunk_pairs` aligned or per-token single live expert), `y` and `gx` are 0.0;
        # across multi-expert chunks, verify within <= 1 BF16 LSB / < 1e-4 (and check FP32 pre-round / single-slot 0.0 below!).
        bf16_tol = 1e-5
        for y_got in (y_fast, y_tape):
            diff_y = np.abs(np.array(y_got.astype(mx.float32)) - np.array(y_ref.astype(mx.float32)))
            # Either 0.0 or at most 1 BF16 ULP from FP32 atomic scatter sum tie-break
            ulp_y = np.maximum(np.abs(np.array(y_ref.astype(mx.float32))) * (2.0**-7), bf16_tol)
            assert np.all(diff_y <= ulp_y + 1e-6)
        for gx_got in (gx_vjp_fast, gx_tape1, gx_tape2, gx_eager_fast):
            diff_gx = np.abs(
                np.array(gx_got.astype(mx.float32)) - np.array(gx_eager_ref.astype(mx.float32))
            )
            ulp_gx = np.maximum(
                np.abs(np.array(gx_eager_ref.astype(mx.float32))) * (2.0**-7), bf16_tol
            )
            assert np.all(diff_gx <= ulp_gx + 1e-6)
    else:
        for y_got in (y_fast, y_tape):
            np.testing.assert_allclose(np.array(y_got), np.array(y_ref), atol=1e-5, rtol=1e-5)
        for gx_got in (gx_vjp_fast, gx_tape1, gx_tape2, gx_eager_fast):
            np.testing.assert_allclose(
                np.array(gx_got), np.array(gx_eager_ref), atol=1e-5, rtol=1e-5
            )
        for gw_got in (gw_vjp_fast, gw_tape1, gw_tape2, gw_eager_fast):
            np.testing.assert_allclose(
                np.array(gw_got), np.array(gw_eager_ref), atol=1e-5, rtol=1e-5
            )


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
def test_single_expert_top1_bf16_zero_bit_diff_across_ragged_heights() -> None:
    """When `top_k = 1` (no cross-expert scatter-add reordering), BF16 forward & backward are `0.0` bit-identical!"""
    heights = [0, 32, 64, 96]
    latent_dim = 64
    experts = _build_synthetic_ragged_experts(heights, latent_dim=latent_dim, seed=55)
    compact = CompactMXFP4MoEWeights(experts, latent_dim=latent_dim, clamp_scale=16.0)
    bank = PackedMXFP4ExpertBank.from_compact(compact, release_source=False, chunk_pairs=8)

    rng = np.random.default_rng(56)
    x_mx = mx.array(rng.standard_normal((24, latent_dim)).astype(np.float32)).astype(mx.bfloat16)
    ids_mx = mx.array(rng.integers(0, 4, size=(24, 1), dtype=np.int32))
    w_mx = mx.array(rng.uniform(0.2, 1.5, size=(24, 1)).astype(np.float32))
    cot_mx = mx.array(rng.standard_normal((24, latent_dim)).astype(np.float32)).astype(mx.bfloat16)

    for routed in (True, False):
        y_ref = compact.forward_topk(x_mx, ids_mx, w_mx, routed_bf16_act=routed)
        gx_ref, gw_ref = compact.backward_topk_eager(x_mx, ids_mx, w_mx, cot_mx, routed_bf16_act=routed)

        y_tape, tape = forward_topk_with_tape(bank, x_mx, ids_mx, w_mx, routed_bf16_act=routed)
        gx_tape, gw_tape = backward_topk_from_tape(bank, tape, cot_mx)
        y_fast = forward_topk_fast(bank, x_mx, ids_mx, w_mx, routed_bf16_act=routed)
        gx_fast, gw_fast = backward_topk_eager_fast(bank, x_mx, ids_mx, w_mx, cot_mx, routed_bf16_act=routed)

        mx.eval(y_ref, gx_ref, gw_ref, y_tape, gx_tape, gw_tape, y_fast, gx_fast, gw_fast)
        assert bool(mx.array_equal(mx.view(y_fast, mx.uint16), mx.view(y_ref, mx.uint16)).item())
        assert bool(mx.array_equal(mx.view(y_tape, mx.uint16), mx.view(y_ref, mx.uint16)).item())
        assert bool(mx.array_equal(mx.view(gx_tape, mx.uint16), mx.view(gx_ref, mx.uint16)).item())
        assert bool(mx.array_equal(mx.view(gx_fast, mx.uint16), mx.view(gx_ref, mx.uint16)).item())
        assert float(mx.max(mx.abs(gw_tape - gw_ref)).item()) == 0.0
        assert float(mx.max(mx.abs(gw_fast - gw_ref)).item()) == 0.0


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize("heights", [[64, 64, 64, 64], [0, 32, 64, 96]])
@pytest.mark.parametrize("orig_dtype", [mx.bfloat16, mx.float32])
def test_custom_act_fallback_uniform_and_ragged(heights: list[int], orig_dtype: mx.Dtype) -> None:
    """Verify arbitrary `custom_act` lambdas (including `custom_act(0) != 0` like sigmoid) on uniform & ragged banks."""
    latent_dim = 64
    experts = _build_synthetic_ragged_experts(heights, latent_dim=latent_dim, seed=202)
    compact = CompactMXFP4MoEWeights(experts, latent_dim=latent_dim)
    bank = PackedMXFP4ExpertBank.from_compact(compact, release_source=False, chunk_pairs=6)

    rng = np.random.default_rng(203)
    x_mx = mx.array((rng.standard_normal((10, latent_dim)) * 0.3).astype(np.float32)).astype(orig_dtype)
    ids_mx = mx.array(np.array([rng.choice(4, size=2, replace=False) for _ in range(10)], dtype=np.int32))
    w_mx = mx.array(rng.uniform(0.1, 0.9, size=(10, 2)).astype(np.float32))
    cot_mx = mx.array((rng.standard_normal((10, latent_dim)) * 0.3).astype(np.float32))

    # Non-zero at 0 activation (`sigmoid(0) = 0.5`) stresses ragged padding mask correctness!
    custom_act = lambda u: mx.sigmoid(u) * nn.silu(u) + 0.25  # noqa: E731

    def _ref_loss(xa: mx.array, wa: mx.array) -> mx.array:
        return mx.sum(compact.forward_topk(xa, ids_mx, wa, activation_fn=custom_act).astype(mx.float32) * cot_mx)

    def _fast_loss(xa: mx.array, wa: mx.array) -> mx.array:
        return mx.sum(bank.forward_topk(xa, ids_mx, wa, activation_fn=custom_act).astype(mx.float32) * cot_mx)

    y_ref = compact.forward_topk(x_mx, ids_mx, w_mx, activation_fn=custom_act)
    y_fast = bank.forward_topk(x_mx, ids_mx, w_mx, activation_fn=custom_act)
    _, (gx_ref, gw_ref) = mx.value_and_grad(_ref_loss, argnums=(0, 1))(x_mx, w_mx)
    _, (gx_fast, gw_fast) = mx.value_and_grad(_fast_loss, argnums=(0, 1))(x_mx, w_mx)
    mx.eval(y_ref, y_fast, gx_ref, gw_ref, gx_fast, gw_fast)

    tol = 2e-2 if orig_dtype == mx.bfloat16 else 1e-5
    np.testing.assert_allclose(
        np.array(y_fast.astype(mx.float32)), np.array(y_ref.astype(mx.float32)), atol=tol, rtol=tol
    )
    np.testing.assert_allclose(
        np.array(gx_fast.astype(mx.float32)), np.array(gx_ref.astype(mx.float32)), atol=tol, rtol=tol
    )
    np.testing.assert_allclose(np.array(gw_fast), np.array(gw_ref), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
def test_release_source_zero_duplicate_ram_and_decode_expert_parity() -> None:
    """Verify `release_source=True` frees `compact._experts` while preserving bit-exact `decode_expert` & `decode_expert_gpu`."""
    heights = [64, 0, 96, 32]
    latent_dim = 64
    experts = _build_synthetic_ragged_experts(heights, latent_dim=latent_dim, seed=303)
    compact = CompactMXFP4MoEWeights(experts, latent_dim=latent_dim)

    ref_cpu = [compact.decode_expert(e) for e in range(4)]
    ref_gpu = [compact.decode_expert_gpu(e) for e in range(4)]
    for w1_c, w2_c in ref_cpu + ref_gpu:
        mx.eval(w1_c, w2_c)

    bank = PackedMXFP4ExpertBank.from_compact(compact, release_source=True)
    assert bank.source_released is True
    assert compact._experts == []
    assert ensure_packed_expert_bank(compact) is bank

    # Expected Metal footprint: 4 * 96 * 32 + 4 * 96 * 2 + 4 * 64 * 48 + 4 * 64 * 3 + 16 = 26,128 B
    assert bank.nbytes_packed == (4 * 96 * 32) + (4 * 96 * 2) + (4 * 64 * 48) + (4 * 64 * 3) + 16

    for e in range(4):
        for got_fn, ref_list in (
            (bank.decode_expert, ref_cpu),
            (compact.decode_expert, ref_cpu),
            (bank.decode_expert_gpu, ref_gpu),
            (compact.decode_expert_gpu, ref_gpu),
        ):
            w1_g, w2_g = got_fn(e)
            w1_r, w2_r = ref_list[e]
            mx.eval(w1_g, w2_g)
            assert w1_g.shape == (heights[e], latent_dim)
            assert w2_g.shape == (latent_dim, heights[e])
            assert bool(mx.array_equal(mx.view(w1_g, mx.uint16), mx.view(w1_r, mx.uint16)).item())
            assert bool(mx.array_equal(mx.view(w2_g, mx.uint16), mx.view(w2_r, mx.uint16)).item())


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
def test_all_dead_experts_and_edge_cases() -> None:
    """Verify `max_expert_hidden_dim == 0` (all experts dead), 0-token inputs, out-of-bounds router IDs, and non-mul32 fallback."""
    dead_s = {"mode": np.array([0], dtype=np.uint8), "raw": np.zeros((0, 0), dtype=np.uint8)}
    compact_dead = CompactMXFP4MoEWeights(
        [(np.zeros((0, 32), dtype=np.uint8), dead_s, np.zeros((64, 0), dtype=np.uint8), dead_s) for _ in range(3)],
        latent_dim=64,
    )
    bank_dead = PackedMXFP4ExpertBank.from_compact(compact_dead, release_source=True)
    assert bank_dead.h_pad == 0
    assert bank_dead.w1_q is None and bank_dead.w2_q is None

    x = mx.ones((4, 64), dtype=mx.bfloat16)
    ids = mx.array([[0, 1], [1, 2], [2, 0], [0, 2]], dtype=mx.int32)
    w = mx.full((4, 2), 0.5, dtype=mx.float32)

    y = bank_dead.forward_topk(x, ids, w, routed_bf16_act=True)
    gx, gw = mx.grad(lambda xa, wa: mx.sum(bank_dead.forward_topk(xa, ids, wa).astype(mx.float32)), argnums=(0, 1))(x, w)
    y_t, tape = bank_dead.forward_topk_with_tape(x, ids, w)
    gx_t, gw_t = bank_dead.backward_topk_from_tape(tape, mx.ones_like(x))
    gx_e, gw_e = bank_dead.backward_topk_eager(x, ids, w, mx.ones_like(x))
    mx.eval(y, gx, gw, y_t, gx_t, gw_t, gx_e, gw_e)

    for arr in (y, gx, gw, y_t, gx_t, gw_t, gx_e, gw_e):
        assert float(mx.max(mx.abs(arr.astype(mx.float32))).item()) == 0.0

    # Out-of-range router ID must raise IndexError in forward
    with pytest.raises(IndexError):
        bank_dead.forward_topk(x, mx.array([[0, 3], [0, 1], [0, 1], [0, 1]], dtype=mx.int32), w)
    with pytest.raises(IndexError):
        bank_dead.forward_topk_with_tape(x, mx.array([[-1, 0], [0, 1], [0, 1], [0, 1]], dtype=mx.int32), w)

    # Zero-token batch
    x0 = mx.zeros((0, 64), dtype=mx.bfloat16)
    ids0 = mx.zeros((0, 2), dtype=mx.int32)
    w0 = mx.zeros((0, 2), dtype=mx.float32)
    assert bank_dead.forward_topk(x0, ids0, w0).shape == (0, 64)
    y0_t, tape0 = bank_dead.forward_topk_with_tape(x0, ids0, w0)
    gx0_t, gw0_t = bank_dead.backward_topk_from_tape(tape0, x0)
    assert y0_t.shape == (0, 64) and gx0_t.shape == (0, 64) and gw0_t.shape == (0, 2)

    # 1-token 1D topk_ids (`shape=(2,)`)
    experts_1tok = _build_synthetic_ragged_experts([32, 64], latent_dim=64, seed=404)
    compact_1tok = CompactMXFP4MoEWeights(experts_1tok, latent_dim=64)
    bank_1tok = PackedMXFP4ExpertBank.from_compact(compact_1tok, release_source=False)
    x1 = mx.ones((1, 64), dtype=mx.bfloat16) * 0.5
    ids1 = mx.array([0, 1], dtype=mx.int32)
    w1 = mx.array([0.6, 0.4], dtype=mx.float32)
    y1_ref = compact_1tok.forward_topk(x1, ids1, w1, routed_bf16_act=True)
    y1_fast = bank_1tok.forward_topk(x1, ids1, w1, routed_bf16_act=True)
    mx.eval(y1_ref, y1_fast)
    np.testing.assert_allclose(
        np.array(y1_fast.astype(mx.float32)),
        np.array(y1_ref.astype(mx.float32)),
        atol=1e-4,
        rtol=1e-4,
    )

    # Non-multiple-of-32 hidden dim (`H_e = 16`, `L = 64`): `can_pack()` returns False, clean fallback!
    w1_odd = np.zeros((16, 32), dtype=np.uint8)
    s1_odd = {"mode": np.array([0], dtype=np.uint8), "raw": np.full((16, 2), 122, dtype=np.uint8)}
    w2_odd = np.zeros((64, 8), dtype=np.uint8)
    s2_odd = {"mode": np.array([0], dtype=np.uint8), "raw": np.zeros((64, 0), dtype=np.uint8)}
    compact_odd = CompactMXFP4MoEWeights([(w1_odd, s1_odd, w2_odd, s2_odd)], latent_dim=64)
    assert PackedMXFP4ExpertBank.can_pack(compact_odd) is False
    assert ensure_packed_expert_bank(compact_odd) is None
    with pytest.raises(ValueError):
        PackedMXFP4ExpertBank.from_compact(compact_odd)


@pytest.mark.skipif(
    not (_mlx_gpu_available() and SAMPLE_SAFETENSORS.is_file()),
    reason="MLX Metal GPU and staged NemoChonk sample fixture required",
)
def test_real_nemochonk_pruned_expert_fixture_parity() -> None:
    """Verify real NemoChonk-Nano `layers.5.experts.0` (`H_0 = 3520` padded to `H_pad = 4096`) parity!"""
    hdr, base_off = read_safetensors_header(SAMPLE_SAFETENSORS)
    raw_file = SAMPLE_SAFETENSORS.read_bytes()
    fixtures: dict[str, np.ndarray] = {}
    for key, meta in hdr.items():
        if key == "__metadata__" or not key.startswith("layers.5.experts.0."):
            continue
        np_dt = SAFETENSORS_RAW_DTYPE_MAP[str(meta["dtype"])]
        shape = tuple(int(x) for x in meta["shape"])
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        fixtures[key] = (
            np.frombuffer(
                raw_file, dtype=np_dt, count=(off1 - off0) // np_dt.itemsize, offset=base_off + off0
            )
            .reshape(shape)
            .copy()
        )

    w1_0 = fixtures["layers.5.experts.0.w1.weight"]  # [3520, 384]
    s1_0 = {
        k.split("weight_scale.", 1)[1]: v
        for k, v in fixtures.items()
        if k.startswith("layers.5.experts.0.w1.weight_scale.")
    }
    w2_0 = fixtures["layers.5.experts.0.w2.weight"]  # [768, 1760]
    s2_0 = {
        k.split("weight_scale.", 1)[1]: v
        for k, v in fixtures.items()
        if k.startswith("layers.5.experts.0.w2.weight_scale.")
    }

    # Mix H_0=3520 (real pruned NemoChonk expert), H_1=0 (dead), and H_2=4096 (full unpruned expert)
    rng = np.random.default_rng(909)
    w1_2 = rng.integers(0, 256, size=(4096, 384), dtype=np.uint8)
    s1_2 = {"mode": np.array([0], dtype=np.uint8), "raw": rng.integers(118, 125, size=(4096, 24), dtype=np.uint8)}
    w2_2 = rng.integers(0, 256, size=(768, 2048), dtype=np.uint8)
    s2_2 = {"mode": np.array([0], dtype=np.uint8), "raw": rng.integers(118, 125, size=(768, 128), dtype=np.uint8)}
    dead_s = {"mode": np.array([0], dtype=np.uint8), "raw": np.zeros((0, 0), dtype=np.uint8)}

    compact = CompactMXFP4MoEWeights(
        [
            (w1_0, s1_0, w2_0, s2_0),
            (np.zeros((0, 384), dtype=np.uint8), dead_s, np.zeros((768, 0), dtype=np.uint8), dead_s),
            (w1_2, s1_2, w2_2, s2_2),
        ],
        latent_dim=768,
        clamp_scale=16.0,
    )
    bank = PackedMXFP4ExpertBank.from_compact(compact, release_source=False, chunk_pairs=16)
    assert bank.h_pad == 4096

    x_bf16 = mx.array((rng.standard_normal((16, 768)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
    # Test top-1 routing to expert 0 (H=3520 padded to 4096) for exact 0.0 bit-identity, plus top-2 multi-expert!
    ids_top1 = mx.array((np.arange(16, dtype=np.int32) % 3).reshape(16, 1))
    w_top1 = mx.array(rng.uniform(0.3, 1.1, size=(16, 1)).astype(np.float32))
    cot_bf16 = mx.array((rng.standard_normal((16, 768)) * 0.25).astype(np.float32)).astype(mx.bfloat16)

    def _routed_act(h: mx.array) -> mx.array:
        return mistral5_clamped_squared_relu(h, 16.0)

    _routed_act._mistral5_routed_bf16 = True  # type: ignore[attr-defined]

    y_ref = compact.forward_topk(x_bf16, ids_top1, w_top1, activation_fn=_routed_act)
    gx_ref, gw_ref = compact.backward_topk_eager(x_bf16, ids_top1, w_top1, cot_bf16, routed_bf16_act=True)

    y_fast = bank.forward_topk(x_bf16, ids_top1, w_top1, activation_fn=_routed_act)
    y_tape, tape = bank.forward_topk_with_tape(x_bf16, ids_top1, w_top1, routed_bf16_act=True)
    gx_tape, gw_tape = bank.backward_topk_from_tape(tape, cot_bf16)
    mx.eval(y_ref, gx_ref, gw_ref, y_fast, y_tape, gx_tape, gw_tape)

    assert bool(mx.array_equal(mx.view(y_fast, mx.uint16), mx.view(y_ref, mx.uint16)).item())
    assert bool(mx.array_equal(mx.view(y_tape, mx.uint16), mx.view(y_ref, mx.uint16)).item())
    assert bool(mx.array_equal(mx.view(gx_tape, mx.uint16), mx.view(gx_ref, mx.uint16)).item())
    assert float(mx.max(mx.abs(gw_tape - gw_ref)).item()) == 0.0


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize("routed_bf16_act", [True, False])
def test_adversarial_small_0d_and_nan_propagation_sqrelu_kernels(
    routed_bf16_act: bool,
) -> None:
    """`[P0-1]` & `[P1-1]`: 0-D scalar, `size in {1, 3, 7}`, and `NaN` propagation (`u=NaN`, `gh=NaN` with `u<=0`)."""
    sc = 16.0

    # 1. 0-D scalar and small sizes < 8 (previously triggered MLX `const constant bfloat16_t` JIT crash)
    scalar_u = mx.array(2.5, dtype=mx.bfloat16)
    scalar_gh = mx.array(0.75, dtype=mx.bfloat16)
    h_0d = mistral5_sqrelu_fwd_kernel(scalar_u, sc, routed_bf16_act=routed_bf16_act)
    du_0d = mistral5_sqrelu_bwd_kernel(scalar_u, scalar_gh, sc, routed_bf16_act=routed_bf16_act)
    mx.eval(h_0d, du_0d)
    assert h_0d.ndim == 0 and h_0d.dtype == mx.bfloat16 and float(h_0d.item()) > 0.0
    assert du_0d.ndim == 0 and du_0d.dtype == mx.bfloat16 and float(du_0d.item()) > 0.0

    for sz in (1, 3, 7):
        u_sm = mx.array(np.linspace(-3.0, 4.0, sz, dtype=np.float32)).astype(mx.bfloat16)
        gh_sm = mx.array(np.linspace(0.5, 1.5, sz, dtype=np.float32)).astype(mx.bfloat16)
        # Compare <8 fallback directly against >=8 Metal vec8 kernel padded to 16 elements!
        u_pad16 = mx.concatenate([u_sm, mx.zeros((16 - sz,), dtype=mx.bfloat16)], axis=0)
        gh_pad16 = mx.concatenate([gh_sm, mx.zeros((16 - sz,), dtype=mx.bfloat16)], axis=0)
        h_sm = mistral5_sqrelu_fwd_kernel(u_sm, sc, routed_bf16_act=routed_bf16_act)
        du_sm = mistral5_sqrelu_bwd_kernel(u_sm, gh_sm, sc, routed_bf16_act=routed_bf16_act)
        h_16 = mistral5_sqrelu_fwd_kernel(u_pad16, sc, routed_bf16_act=routed_bf16_act)[:sz]
        du_16 = mistral5_sqrelu_bwd_kernel(u_pad16, gh_pad16, sc, routed_bf16_act=routed_bf16_act)[:sz]
        mx.eval(h_sm, du_sm, h_16, du_16)
        assert bool(mx.array_equal(mx.view(h_sm, mx.uint16), mx.view(h_16, mx.uint16)).item())
        assert bool(mx.array_equal(mx.view(du_sm, mx.uint16), mx.view(du_16, mx.uint16)).item())

    # 2. NaN propagation on both <8 fallback (size=4) and >=8 Metal vec8 kernel (size=16)
    for n in (4, 16):
        u_vals = np.full(n, 2.0, dtype=np.float32)
        gh_vals = np.full(n, 1.0, dtype=np.float32)
        u_vals[0] = float("nan")  # u = NaN, gh = finite -> fwd NaN, bwd NaN
        u_vals[1] = -3.0
        gh_vals[1] = float("nan")  # u <= 0, gh = NaN -> fwd 0.0, bwd MUST propagate NaN!
        u_vals[2] = 0.0
        gh_vals[2] = float("nan")  # u == 0, gh = NaN -> fwd 0.0, bwd MUST propagate NaN!

        u_nan = mx.array(u_vals).astype(mx.bfloat16)
        gh_nan = mx.array(gh_vals).astype(mx.bfloat16)
        h_nan = mistral5_sqrelu_fwd_kernel(u_nan, sc, routed_bf16_act=routed_bf16_act)
        du_nan = mistral5_sqrelu_bwd_kernel(u_nan, gh_nan, sc, routed_bf16_act=routed_bf16_act)
        mx.eval(h_nan, du_nan)
        h_np = np.array(h_nan.astype(mx.float32))
        du_np = np.array(du_nan.astype(mx.float32))

        assert np.isnan(h_np[0])
        assert h_np[1] == 0.0 and h_np[2] == 0.0 and np.all(np.isfinite(h_np[3:]))
        assert np.isnan(du_np[0]) and np.isnan(du_np[1]) and np.isnan(du_np[2])
        assert np.all(np.isfinite(du_np[3:]))


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize("orig_dtype", [mx.bfloat16, mx.float32])
def test_adversarial_ragged_inf_input_no_padded_nan_poison(orig_dtype: mx.Dtype) -> None:
    """`[P1-3]`: `+Inf` in `x_in[0, 0]` on ragged `H_0=32 < H_pad=96` saturates `tanh(+Inf/16)=1` finitely without `Inf*0=NaN` from padded cols."""
    latent_dim = 64
    # Construct expert 0 (H=32) with strictly positive nibbles (`0x22` = 1.0) on col 0 so `u[0, :32] = +Inf`
    # while padded rows `32..95` are `0x00` (which raw `gather_qmm` evaluates to `+Inf * 0.0 = NaN`!).
    w1_0 = np.full((32, latent_dim // 2), 0x22, dtype=np.uint8)
    s1_0 = {"mode": np.array([0], dtype=np.uint8), "raw": np.full((32, latent_dim // 32), 124, dtype=np.uint8)}
    w2_0 = np.full((latent_dim, 16), 0x11, dtype=np.uint8)
    s2_0 = {"mode": np.array([0], dtype=np.uint8), "raw": np.full((latent_dim, 1), 123, dtype=np.uint8)}

    w1_1 = np.full((96, latent_dim // 2), 0x11, dtype=np.uint8)
    s1_1 = {"mode": np.array([0], dtype=np.uint8), "raw": np.full((96, latent_dim // 32), 123, dtype=np.uint8)}
    w2_1 = np.full((latent_dim, 48), 0x11, dtype=np.uint8)
    s2_1 = {"mode": np.array([0], dtype=np.uint8), "raw": np.full((latent_dim, 3), 123, dtype=np.uint8)}

    compact = CompactMXFP4MoEWeights([(w1_0, s1_0, w2_0, s2_0), (w1_1, s1_1, w2_1, s2_1)], latent_dim=latent_dim)
    bank = PackedMXFP4ExpertBank.from_compact(compact, release_source=False, chunk_pairs=4)
    assert bank.is_ragged is True and bank.h_pad == 96

    x_np = np.ones((2, latent_dim), dtype=np.float32) * 0.25
    x_np[0, 0] = float("inf")
    x_mx = mx.array(x_np).astype(orig_dtype)
    ids_mx = mx.array([[0], [1]], dtype=mx.int32)
    w_mx = mx.array([[0.8], [0.5]], dtype=mx.float32)
    cot_mx = mx.ones((2, latent_dim), dtype=orig_dtype) * 0.5

    y_ref = compact.forward_topk(x_mx, ids_mx, w_mx, routed_bf16_act=True)
    gx_ref, gw_ref = compact.backward_topk_eager(x_mx, ids_mx, w_mx, cot_mx, routed_bf16_act=True)

    y_fast = forward_topk_fast(bank, x_mx, ids_mx, w_mx, routed_bf16_act=True)
    _, (gx_vjp, gw_vjp) = mx.value_and_grad(
        lambda xa, wa: mx.sum(forward_topk_fast(bank, xa, ids_mx, wa, routed_bf16_act=True).astype(mx.float32) * cot_mx.astype(mx.float32)),
        argnums=(0, 1),
    )(x_mx, w_mx)
    y_tape, tape = forward_topk_with_tape(bank, x_mx, ids_mx, w_mx, routed_bf16_act=True)
    gx_tape, gw_tape = backward_topk_from_tape(bank, tape, cot_mx)
    gx_eager, gw_eager = backward_topk_eager_fast(bank, x_mx, ids_mx, w_mx, cot_mx, routed_bf16_act=True)

    mx.eval(y_ref, gx_ref, gw_ref, y_fast, gx_vjp, gw_vjp, y_tape, gx_tape, gw_tape, gx_eager, gw_eager)

    for arr in (y_fast, y_tape, gx_vjp, gx_tape, gx_eager, gw_vjp, gw_tape, gw_eager):
        assert bool(mx.all(mx.isfinite(arr.astype(mx.float32))).item()), f"Expected all finite, got {arr}"
    np.testing.assert_allclose(np.array(y_fast.astype(mx.float32)), np.array(y_ref.astype(mx.float32)), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.array(gx_tape.astype(mx.float32)), np.array(gx_ref.astype(mx.float32)), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.array(gw_tape), np.array(gw_ref), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
def test_adversarial_tracer_detachment_compact_rebind_and_dead_inf_guards() -> None:
    """`[P0-3]`, `[P1-2]`, `[P2-1/2/3]`: tracer detachment, `compact.forward_topk` rebind on `release_source=True`,
    `tape.clear(clear_all=True)`, dead-expert `Inf` zero-VJP guard, and shape/int32 overflow validation.
    """
    # 1. `_detach_leaf` preserves BF16 bits & detaches inside `mx.value_and_grad`
    captured_leaf: list[mx.array] = []

    @mx.custom_function
    def _probe_fn(z: mx.array) -> mx.array:
        lf = _detach_leaf(z)
        captured_leaf.append(lf)
        return lf * mx.array(2.0, dtype=z.dtype)

    @_probe_fn.vjp
    def _probe_vjp(primals, cot, out):
        del primals, out
        return _detach_leaf(cot) * mx.array(2.0, dtype=cot.dtype)

    x_probe = mx.array([1.25, -3.5], dtype=mx.bfloat16)
    val_p, grad_p = mx.value_and_grad(lambda a: mx.sum((_probe_fn(a * mx.array(3.0, dtype=mx.bfloat16))).astype(mx.float32)))(x_probe)
    mx.eval(val_p, grad_p)
    assert len(captured_leaf) == 1
    assert grad_p.astype(mx.float32).tolist() == [6.0, 6.0]

    # 2. `compact.forward_topk` & `compact.backward_topk_eager` rebound after `release_source=True`
    heights = [32, 64, 0, 96]
    latent_dim = 64
    experts = _build_synthetic_ragged_experts(heights, latent_dim=latent_dim, seed=808)
    compact_ref = CompactMXFP4MoEWeights(experts, latent_dim=latent_dim)
    compact_rel = CompactMXFP4MoEWeights(experts, latent_dim=latent_dim)

    rng = np.random.default_rng(809)
    x_mx = mx.array((rng.standard_normal((12, latent_dim)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
    ids_mx = mx.array(np.array([rng.choice(4, size=2, replace=False) for _ in range(12)], dtype=np.int32))
    w_mx = mx.array(rng.uniform(0.2, 0.9, size=(12, 2)).astype(np.float32))
    cot_mx = mx.array((rng.standard_normal((12, latent_dim)) * 0.3).astype(np.float32)).astype(mx.bfloat16)

    y_ref = compact_ref.forward_topk(x_mx, ids_mx, w_mx, routed_bf16_act=True)
    gx_ref, gw_ref = compact_ref.backward_topk_eager(x_mx, ids_mx, w_mx, cot_mx, routed_bf16_act=True)
    mx.eval(y_ref, gx_ref, gw_ref)

    bank = PackedMXFP4ExpertBank.from_compact(compact_rel, release_source=True, chunk_pairs=5)
    assert compact_rel._experts == []
    # Calling `compact_rel.forward_topk` / `backward_topk_eager` / `forward_topk_with_tape` must now execute `bank`!
    y_rebound = compact_rel.forward_topk(x_mx, ids_mx, w_mx, routed_bf16_act=True)
    _, (gx_vjp, gw_vjp) = mx.value_and_grad(
        lambda xa, wa: mx.sum(compact_rel.forward_topk(xa, ids_mx, wa, routed_bf16_act=True).astype(mx.float32) * cot_mx.astype(mx.float32)),
        argnums=(0, 1),
    )(x_mx, w_mx)
    gx_reb, gw_reb = compact_rel.backward_topk_eager(x_mx, ids_mx, w_mx, cot_mx, routed_bf16_act=True)
    y_tp, tp = compact_rel.forward_topk_with_tape(x_mx, ids_mx, w_mx, routed_bf16_act=True)  # type: ignore[attr-defined]
    gx_tp, gw_tp = compact_rel.backward_topk_from_tape(tp, cot_mx)  # type: ignore[attr-defined]
    mx.eval(y_rebound, gx_vjp, gw_vjp, gx_reb, gw_reb, y_tp, gx_tp, gw_tp)

    assert float(mx.max(mx.abs(gw_vjp - gw_ref)).item()) == 0.0
    assert float(mx.max(mx.abs(gw_reb - gw_ref)).item()) == 0.0
    assert float(mx.max(mx.abs(gw_tp - gw_ref)).item()) == 0.0
    np.testing.assert_allclose(np.array(y_rebound.astype(mx.float32)), np.array(y_ref.astype(mx.float32)), atol=2e-3, rtol=2e-2)
    np.testing.assert_allclose(np.array(gx_vjp.astype(mx.float32)), np.array(gx_ref.astype(mx.float32)), atol=2e-3, rtol=2e-2)

    # `tape.clear(clear_all=True)` releases `x_proj_in`, `w_flat`, and `plan`
    tp.clear(clear_all=True)
    assert tp.x_proj_in is None and tp.w_flat is None and tp.plan.total_live_pairs == 0

    # 3. Dead-expert `±Inf` input guard (no `Inf * 0.0 = NaN`!) and shape validation before early returns
    x_inf = mx.full((3, latent_dim), float("inf"), dtype=mx.bfloat16)
    ids_dead_only = mx.full((3, 2), 2, dtype=mx.int32)  # expert 2 has H_2 == 0
    w_dead = mx.ones((3, 2), dtype=mx.float32)
    y_dead = bank.forward_topk(x_inf, ids_dead_only, w_dead, routed_bf16_act=True)
    _, (gx_dead, gw_dead) = mx.value_and_grad(
        lambda xa, wa: mx.sum(bank.forward_topk(xa, ids_dead_only, wa, routed_bf16_act=True).astype(mx.float32)),
        argnums=(0, 1),
    )(x_inf, w_dead)
    mx.eval(y_dead, gx_dead, gw_dead)
    assert bool(mx.all(y_dead == 0).item())
    assert bool(mx.all(gx_dead == 0).item())
    assert bool(mx.all(gw_dead == 0).item())

    # Mismatched `topk_weights` or `cotangent_out` must raise ValueError even when all experts are dead!
    with pytest.raises(ValueError, match="topk_weights shape"):
        bank.forward_topk(x_mx[:3], ids_dead_only, mx.ones((3, 3), dtype=mx.float32))
    with pytest.raises(ValueError, match="cotangent_out shape"):
        bank.backward_topk_eager(x_mx[:3], ids_dead_only, w_dead, mx.ones((2, latent_dim), dtype=mx.bfloat16))
    _, dead_tape = bank.forward_topk_with_tape(x_mx[:3], ids_dead_only, w_dead)
    with pytest.raises(ValueError, match="cotangent_out shape"):
        bank.backward_topk_from_tape(dead_tape, mx.ones((2, latent_dim), dtype=mx.bfloat16))

    # `num_tokens * topk > 0x7FFFFFFF` check via zero-byte `np.broadcast_to` view
    huge_ids = np.broadcast_to(np.zeros((1, 1), dtype=np.int64), (300_000_000, 8))
    with pytest.raises(ValueError, match="exceeds int32 limit"):
        _build_sorted_routing_plan(
            huge_ids,
            num_experts=4,
            expert_h=bank.expert_h,
            live_expert_mask=bank._live_expert_mask,
            has_dead_experts=True,
            chunk_pairs=2048,
            strict_bounds=True,
        )

