"""Verification tests for Sushi v1.11 `mistral5_lossless_v1` codecs, MoE autograd, and LoRA trunk-fold exporter."""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

# Ensure this isolated worktree's `src/` takes precedence over `.venv`'s base editable install.
_WORKTREE_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _WORKTREE_SRC not in sys.path:
    sys.path.insert(0, _WORKTREE_SRC)

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from layerstream.mistral5_fold import fold_lora_into_sushi_pack  # noqa: E402
from layerstream.models.mistral5_codecs import (  # noqa: E402
    SAFETENSORS_RAW_DTYPE_MAP,
    CompactMXFP4MoEWeights,
    Mistral5PackLoader,
    decode_fast6_g1,
    decode_fast8,
    decode_mxfp4_expert,
    decode_mxfp4_scales_u8,
    encode_fast6_g1,
    encode_fast8,
    k_from_words,
    mistral5_clamped_squared_relu,
    rotate_sm64_fwht128_f32,
    sm64_signs_f32,
    unrotate_sm64_fwht128_f32,
    words_for_k,
)
from layerstream.shards import f32_to_bf16_u16, read_safetensors_header  # noqa: E402

FIXTURES_DIR = Path(
    os.environ.get("LAYERSTREAM_MISTRAL5_FIXTURES", "/nonexistent/mistral5_fixtures")
)
SAMPLE_SAFETENSORS = FIXTURES_DIR / "sample_tensors.safetensors"


def _write_raw_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for key, (dtype, shape, raw) in tensors.items():
        hdr[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (64 - ((8 + len(hdr_bytes)) % 64)) % 64
    hdr_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for blob in blobs:
            f.write(blob)


def _read_fixture_tensors() -> dict[str, tuple[np.ndarray, str]]:
    if not SAMPLE_SAFETENSORS.is_file():
        pytest.skip("Set LAYERSTREAM_MISTRAL5_FIXTURES to local Mistral-5 fixture directory")
    hdr, base_off = read_safetensors_header(SAMPLE_SAFETENSORS)
    raw_file = SAMPLE_SAFETENSORS.read_bytes()
    out: dict[str, tuple[np.ndarray, str]] = {}
    for key, meta in hdr.items():
        if key == "__metadata__":
            continue
        dt_str = str(meta["dtype"])
        np_dt = SAFETENSORS_RAW_DTYPE_MAP[dt_str]
        shape = tuple(int(x) for x in meta["shape"])
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        arr = np.frombuffer(raw_file, dtype=np_dt, count=(off1 - off0) // np_dt.itemsize, offset=base_off + off0).reshape(
            shape
        ).copy()
        out[key] = (arr, dt_str)
    return out


def _mlx_to_f32_np(arr: mx.array) -> np.ndarray:
    f32 = arr.astype(mx.float32)
    mx.eval(f32)
    return np.array(f32, dtype=np.float32)


def _rel_frob_error(ref: np.ndarray, got: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref.astype(np.float64)))
    if denom == 0.0:
        return float(np.linalg.norm(got.astype(np.float64)))
    return float(np.linalg.norm(ref.astype(np.float64) - got.astype(np.float64)) / denom)


def _sqnr_db(ref: np.ndarray, got: np.ndarray) -> float:
    r64 = ref.astype(np.float64)
    g64 = got.astype(np.float64)
    noise = float(np.sum((r64 - g64) ** 2))
    if noise == 0.0:
        return float("inf")
    signal = float(np.sum(r64**2))
    return float(10.0 * np.log10(signal / noise))


def test_sm64_fwht128_zig_vectors_and_involution() -> None:
    # Exact Zig reference bitmasks from mistral5_lossless_pack.zig line 1494.
    for base, expected_mask in ((0, 0x0223B88B), (128, 0x9496DB16), (8192, 0xBB072F89)):
        signs = sm64_signs_f32(128, base=base)
        mask = 0
        for i in range(32):
            if signs[i] < 0:
                mask |= 1 << i
        assert mask == expected_mask

    # Exact word-width bijection from Zig test line 1541.
    for k, expected_words in ((512, 98), (640, 124), (2048, 392), (2560, 490), (3072, 588), (12288, 2352)):
        assert words_for_k(k) == expected_words
        assert k_from_words(expected_words) == k

    rng = np.random.default_rng(7)
    x = rng.standard_normal((8, 640)).astype(np.float32)
    rot = rotate_sm64_fwht128_f32(x)
    rec = unrotate_sm64_fwht128_f32(rot)
    np.testing.assert_allclose(rec, x, atol=1e-6, rtol=1e-6)


def test_synthetic_fast6_g1_and_fast8_roundtrip_and_zero_rows() -> None:
    rng = np.random.default_rng(42)
    w_src = (rng.standard_normal((32, 640)) * 0.05).astype(np.float32)
    w_src[7] = 0.0  # Verify exact zero-row preservation

    # FAST6-G1 encode -> decode -> re-encode -> decode
    w6_i32, s6_f32 = encode_fast6_g1(w_src)
    assert w6_i32.dtype == np.int32
    assert w6_i32.shape == (32, 124)
    assert s6_f32.dtype == np.float32
    assert s6_f32.shape == (1, 32)
    assert s6_f32[0, 7] == 0.0
    assert np.all(w6_i32[7] == 0)
    # Trailing metadata padding words for G=5 must be zero (words[123] == 0 and words[122] >> 16 == 0).
    w6_u32 = w6_i32.view(np.uint32)
    assert np.all(w6_u32[:, 123] == 0)
    assert np.all((w6_u32[:, 122] >> np.uint32(16)) == 0)

    dec6 = _mlx_to_f32_np(decode_fast6_g1(w6_i32, s6_f32))
    assert dec6.shape == (32, 640)
    assert np.all(dec6[7] == 0.0)
    assert _sqnr_db(w_src, dec6) > 33.0
    assert _rel_frob_error(w_src, dec6) < 2.5e-2

    # Byte-view decode must be bit-identical to int32 decode.
    dec6_u8 = _mlx_to_f32_np(decode_fast6_g1(w6_i32.view(np.uint8), s6_f32, out_shape=(32, 640)))
    np.testing.assert_array_equal(dec6, dec6_u8)

    # Decode -> re-encode -> decode distortion bound (< 1e-2 relative).
    w6_re, s6_re = encode_fast6_g1(mx.array(dec6).astype(mx.bfloat16))
    dec6_re = _mlx_to_f32_np(decode_fast6_g1(w6_re, s6_re))
    assert _rel_frob_error(dec6, dec6_re) < 1e-2

    # FAST8 encode -> decode -> re-encode -> decode
    w8_i8, s8_f16 = encode_fast8(w_src)
    assert w8_i8.dtype == np.int8
    assert w8_i8.shape == (32, 640)
    assert np.all(w8_i8 != -128)
    assert s8_f16.dtype == np.float16
    assert s8_f16.shape == (5, 32)
    assert np.all(s8_f16[:, 7] == 0)
    assert np.all(w8_i8[7] == 0)

    dec8 = _mlx_to_f32_np(decode_fast8(w8_i8, s8_f16))
    assert dec8.shape == (32, 640)
    assert np.all(dec8[7] == 0.0)
    assert _sqnr_db(w_src, dec8) > 43.0
    assert _rel_frob_error(w_src, dec8) < 8e-3

    # Byte-view uint8 decode must match int8 decode bit-for-bit.
    dec8_u8 = _mlx_to_f32_np(decode_fast8(w8_i8.view(np.uint8), s8_f16, out_shape=(32, 640)))
    np.testing.assert_array_equal(dec8, dec8_u8)

    w8_re, s8_re = encode_fast8(mx.array(dec8).astype(mx.bfloat16))
    dec8_re = _mlx_to_f32_np(decode_fast8(w8_re, s8_re))
    assert _rel_frob_error(dec8, dec8_re) < 1e-2


def test_real_checkpoint_fast6_g1_and_fast8_decode_reencode_bounds() -> None:
    if not SAMPLE_SAFETENSORS.is_file():
        pytest.skip("Set LAYERSTREAM_MISTRAL5_FIXTURES to local Mistral-5 fixture directory")
    fixtures = _read_fixture_tensors()

    # Real FAST6-G1 tensors from consolidated-00001.safetensors
    for prefix, expected_rows in (
        ("layers.0.attention.w_beta", 72),
        ("layers.0.attention.w_decay", 24),
    ):
        w_raw, w_dt = fixtures[f"{prefix}.weight"]
        s_raw, s_dt = fixtures[f"{prefix}.scales"]
        assert w_dt == "I32" and w_raw.shape == (expected_rows, 588)
        assert s_dt == "F32" and s_raw.shape == (1, expected_rows)

        dec_bf16 = decode_fast6_g1(w_raw, s_raw)
        assert dec_bf16.dtype == mx.bfloat16
        assert dec_bf16.shape == (expected_rows, 3072)
        dec_f32 = _mlx_to_f32_np(dec_bf16)
        assert np.all(np.isfinite(dec_f32))
        assert float(np.linalg.norm(dec_f32)) > 0.0

        w_re, s_re = encode_fast6_g1(dec_bf16)
        assert w_re.dtype == w_raw.dtype and w_re.shape == w_raw.shape
        assert s_re.dtype == s_raw.dtype and s_re.shape == s_raw.shape
        assert w_re.nbytes == w_raw.nbytes and s_re.nbytes == s_raw.nbytes

        dec_re_f32 = _mlx_to_f32_np(decode_fast6_g1(w_re, s_re))
        rel_err = _rel_frob_error(dec_f32, dec_re_f32)
        assert rel_err < 1e-2, f"Real FAST6-G1 roundtrip relative error {rel_err:.6f} >= 1e-2 for {prefix}"

    # Real FAST8 slice (64 rows of output.weight from consolidated-00002.safetensors)
    w8_raw, w8_dt = fixtures["sample_fast8.output.weight"]
    s8_full, s8_dt = fixtures["sample_fast8.output.scales"]
    assert w8_dt == "I8" and w8_raw.shape == (64, 3072)
    assert s8_dt == "F16" and s8_full.shape == (24, 262144)
    s8_slice = np.ascontiguousarray(s8_full[:, :64])

    dec8_bf16 = decode_fast8(w8_raw, s8_slice)
    assert dec8_bf16.dtype == mx.bfloat16
    assert dec8_bf16.shape == (64, 3072)
    dec8_f32 = _mlx_to_f32_np(dec8_bf16)
    assert np.all(np.isfinite(dec8_f32))
    assert float(np.linalg.norm(dec8_f32)) > 0.0

    w8_re, s8_re = encode_fast8(dec8_bf16)
    assert w8_re.dtype == np.int8 and w8_re.shape == (64, 3072)
    assert s8_re.dtype == np.float16 and s8_re.shape == (24, 64)
    assert w8_re.nbytes == w8_raw.nbytes and s8_re.nbytes == s8_slice.nbytes

    dec8_re_f32 = _mlx_to_f32_np(decode_fast8(w8_re, s8_re))
    rel_err8 = _rel_frob_error(dec8_f32, dec8_re_f32)
    assert rel_err8 < 1e-2, f"Real FAST8 roundtrip relative error {rel_err8:.6f} >= 1e-2"


def test_mxfp4_scale_modes_zig_vectors_and_active_rows() -> None:
    # Exact test vectors from mistral5_lossless_kernels.zig lines 711-729!
    # Mode 1 (LUT + escapes)
    s_mode1 = decode_mxfp4_scales_u8(
        {
            "mode": np.array([1], dtype=np.uint8),
            "lut": np.array([120, 127, 134, 0], dtype=np.uint8),
            "codes": np.array([0b11_10_01_11, 0b11_01_00_10], dtype=np.uint8),
            "esc_idx": np.array([0, 3, 7], dtype=np.uint32),
            "esc_val": np.array([254, 0, 131], dtype=np.uint8),
        },
        rows=2,
        cols=4,
    )
    np.testing.assert_array_equal(
        s_mode1,
        np.array([[254, 127, 134, 0], [134, 120, 127, 131]], dtype=np.uint8),
    )

    # Mode 2 (row-FoR with cols=3 byte-padded rows AND unpadded escape indices!)
    s_mode2_pad = decode_mxfp4_scales_u8(
        {
            "mode": np.array([2], dtype=np.uint8),
            "row_base": np.array([0, 252], dtype=np.uint8),
            "codes": np.array([[0b00_10_01_11], [0b00_01_00_11]], dtype=np.uint8),
            "esc_idx": np.array([0, 3], dtype=np.uint32),
            "esc_val": np.array([254, 0], dtype=np.uint8),
        },
        rows=2,
        cols=3,
    )
    np.testing.assert_array_equal(
        s_mode2_pad,
        np.array([[254, 1, 2], [0, 252, 253]], dtype=np.uint8),
    )

    # Verify nibble order & scale=0 subnormal (2^-127) + active_rows scattering into full_out_rows
    w_small = np.zeros((2, 16), dtype=np.uint8)
    w_small[0, 0] = 0xF1  # even lane=1 (0.5), odd lane=15 (-6.0)
    w_small[1, 0] = 0x42  # even lane=2 (1.0), odd lane=4 (2.0)
    deq_scattered = _mlx_to_f32_np(
        decode_mxfp4_expert(
            w_small,
            {"mode": np.array([0], dtype=np.uint8), "raw": np.array([[127], [128]], dtype=np.uint8)},
            full_out_rows=4,
            active_rows=np.array([1, 3]),
        )
    )
    assert deq_scattered.shape == (4, 32)
    assert np.all(deq_scattered[0] == 0.0)
    assert np.all(deq_scattered[2] == 0.0)
    assert deq_scattered[1, 0] == 0.5 and deq_scattered[1, 1] == -6.0
    assert deq_scattered[3, 0] == 2.0 and deq_scattered[3, 1] == 4.0


def test_real_mxfp4_expert_decode_forward_topk_and_mlx_grad() -> None:
    fixtures = _read_fixture_tensors()

    w1_u8 = fixtures["layers.5.experts.0.w1.weight"][0]
    s1_tensors = {
        k.split("weight_scale.", 1)[1]: v[0]
        for k, v in fixtures.items()
        if k.startswith("layers.5.experts.0.w1.weight_scale.")
    }
    w2_u8 = fixtures["layers.5.experts.0.w2.weight"][0]
    s2_tensors = {
        k.split("weight_scale.", 1)[1]: v[0]
        for k, v in fixtures.items()
        if k.startswith("layers.5.experts.0.w2.weight_scale.")
    }

    assert w1_u8.shape == (3520, 384)  # H_0 = 3520 (pruned from 4096), L/2 = 384 -> L = 768
    assert w2_u8.shape == (768, 1760)  # L = 768, H_0/2 = 1760

    w1_bf16 = decode_mxfp4_expert(w1_u8, s1_tensors)
    w2_bf16 = decode_mxfp4_expert(w2_u8, s2_tensors)
    assert w1_bf16.dtype == mx.bfloat16 and w1_bf16.shape == (3520, 768)
    assert w2_bf16.dtype == mx.bfloat16 and w2_bf16.shape == (768, 3520)

    w1_f32 = _mlx_to_f32_np(w1_bf16)
    w2_f32 = _mlx_to_f32_np(w2_bf16)
    assert np.all(np.isfinite(w1_f32)) and float(np.linalg.norm(w1_f32)) > 0.0
    assert np.all(np.isfinite(w2_f32)) and float(np.linalg.norm(w2_f32)) > 0.0

    # Build a 3-expert compact bank:
    # - expert 0: real NemoChonk-Nano layers.5.experts.0 (Mode 2 w1 + Mode 1 w2)
    # - expert 1: dead ragged expert (H_1 = 0)
    # - expert 2: negated w2 variant of expert 0 so multi-expert top-k routing mixes distinct experts
    w2_alt_u8 = (w2_u8 ^ np.uint8(0x88)).copy()  # flip sign bit on both FP4 nibbles
    dead_s = {"mode": np.array([0], dtype=np.uint8), "raw": np.zeros((0, 0), dtype=np.uint8)}
    moe = CompactMXFP4MoEWeights(
        [
            (w1_u8, s1_tensors, w2_u8, s2_tensors),
            (np.zeros((0, 384), dtype=np.uint8), dead_s, np.zeros((768, 0), dtype=np.uint8), dead_s),
            (w1_u8, s1_tensors, w2_alt_u8, s2_tensors),
        ],
        latent_dim=768,
    )
    # Compact packed storage stays ~5.5 MB for 2 live experts (never 21.6 MB BF16 or 43.2 MB FP32).
    assert moe.nbytes_packed < 6_000_000

    rng = np.random.default_rng(123)
    x_np = (rng.standard_normal((3, 768)) * 0.25).astype(np.float32)
    ids_np = np.array([[0, 1], [0, 2], [2, 1]], dtype=np.int32)
    weights_np = np.array([[0.7, 0.3], [0.6, 0.4], [0.8, 0.2]], dtype=np.float32)

    x_mx = mx.array(x_np, dtype=mx.float32)
    ids_mx = mx.array(ids_np, dtype=mx.int32)
    weights_mx = mx.array(weights_np, dtype=mx.float32)
    proj_vec = mx.array(rng.standard_normal((3, 768)).astype(np.float32))

    def act_fn(u: mx.array) -> mx.array:
        return mistral5_clamped_squared_relu(u, 16.0)

    out_mx = moe.forward_topk(x_mx, ids_mx, weights_mx, activation_fn=act_fn)
    out_np = _mlx_to_f32_np(out_mx)
    assert out_np.shape == (3, 768)

    # Explicit NumPy reference check:
    # Expert 1 is dead (0); Expert 2 has -w2_f32, so token 1 with weights (0.6, 0.4) equals (0.6 - 0.4) * f_0(x_1)!
    def _ref_e0(vec: np.ndarray) -> np.ndarray:
        u = vec @ w1_f32.T
        c = np.maximum(16.0 * np.tanh(u / 16.0), 0.0)
        return (c * c) @ w2_f32.T

    ref_out = np.stack(
        [
            0.7 * _ref_e0(x_np[0]),
            (0.6 - 0.4) * _ref_e0(x_np[1]),
            -0.8 * _ref_e0(x_np[2]),
        ],
        axis=0,
    )
    np.testing.assert_allclose(out_np, ref_out, rtol=1e-4, atol=1e-4)

    # Also verify BF16 3D [B, S, L] input contract preserves shape and bfloat16 dtype.
    x_bf16_3d = mx.array(x_np.reshape(1, 3, 768)).astype(mx.bfloat16)
    out_bf16_3d = moe.forward_topk(
        x_bf16_3d,
        ids_mx.reshape(1, 3, 2),
        weights_mx.reshape(1, 3, 2),
        activation_fn=act_fn,
    )
    assert out_bf16_3d.dtype == mx.bfloat16 and out_bf16_3d.shape == (1, 3, 768)

    # Verify MLX autograd wrt BOTH x_in and topk_weights against finite differences!
    def loss_fn(x_arg: mx.array, w_arg: mx.array) -> mx.array:
        y = moe.forward_topk(x_arg, ids_mx, w_arg, activation_fn=act_fn)
        return mx.sum(y * proj_vec)

    grad_x, grad_w = mx.grad(loss_fn, argnums=(0, 1))(x_mx, weights_mx)
    mx.eval(grad_x, grad_w)
    grad_x_np = np.array(grad_x, dtype=np.float32)
    grad_w_np = np.array(grad_w, dtype=np.float32)

    assert grad_x_np.shape == x_np.shape and np.all(np.isfinite(grad_x_np))
    assert grad_w_np.shape == weights_np.shape and np.all(np.isfinite(grad_w_np))
    assert float(np.linalg.norm(grad_x_np)) > 0.0
    # Dead expert slots (ids == 1 at [0, 1] and [2, 1]) have zero gradient; live expert slots have exact non-zero grad.
    assert grad_w_np[0, 1] == 0.0 and grad_w_np[2, 1] == 0.0
    assert abs(float(grad_w_np[0, 0])) > 0.0 and abs(float(grad_w_np[1, 1])) > 0.0

    # Central finite-difference check on topk_weights (linear -> exact!) and x_in coordinates.
    eps = 1e-3
    for r in range(3):
        for c in range(2):
            wp = weights_np.copy()
            wm = weights_np.copy()
            wp[r, c] += eps
            wm[r, c] -= eps
            lp = float(loss_fn(x_mx, mx.array(wp)).item())
            lm = float(loss_fn(x_mx, mx.array(wm)).item())
            fd_w = (lp - lm) / (2.0 * eps)
            np.testing.assert_allclose(grad_w_np[r, c], fd_w, rtol=2e-3, atol=2e-3)

    for coord in ((0, 0), (0, 17), (1, 129), (2, 511)):
        xp = x_np.copy()
        xm = x_np.copy()
        xp[coord] += eps
        xm[coord] -= eps
        lp = float(loss_fn(mx.array(xp), weights_mx).item())
        lm = float(loss_fn(mx.array(xm), weights_mx).item())
        fd_x = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(grad_x_np[coord], fd_x, rtol=1e-2, atol=1e-3)


def test_pack_loader_and_end_to_end_fold_lora_into_sushi_pack(tmp_path: Path) -> None:
    if not FIXTURES_DIR.is_dir():
        pytest.skip("Set LAYERSTREAM_MISTRAL5_FIXTURES to local Mistral-5 fixture directory")
    # Verify header-only index parsing on full NemoChonk-Nano lossless pack index (180,200 tensors) with zero shard reads.
    meta_loader = Mistral5PackLoader(FIXTURES_DIR)
    assert len(meta_loader.weight_map) == 180200
    assert meta_loader.has_tensor("layers.0.attention.wq.weight")
    assert meta_loader.has_tensor("layers.5.experts.0.w1.weight")
    assert not meta_loader.has_tensor("layers.999.missing.weight")

    # Build a synthetic multi-shard Sushi v1.11 pack with:
    # - consolidated-00001.safetensors: FAST6-G1 trunk linear, BF16 gate linear, BF16 norm, BF16 read_logit
    # - consolidated-00002.safetensors: FAST8 output linear (untouched in test 1, folded in test 2)
    # - consolidated-00003.safetensors: MXFP4 routed experts for layers.2.experts.{0,1} (untouched -> symlinked!)
    base_dir = tmp_path / "base_pack"
    base_dir.mkdir()

    params = {
        "dim": 256,
        "n_layers": 4,
        "hybrid_layer_pattern": "M-*E",
        "squared_relu_tanh_clamp_scale": 16.0,
        "moe": {
            "num_experts": 2,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 64,
            "expert_latent_dim": 64,
        },
        "sushi_mistral5_pack": {
            "format": "mistral5_lossless_v1",
            "pack_version": 1,
            "prune_mode": "per_expert",
            "trunk_codec": "fast6_g1",
            "output_codec": "fast8",
            "embedding_codec": "fast8",
            "expert_format": "mxfp4",
        },
    }
    (base_dir / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (base_dir / "tekken.json").write_text('{"vocab": []}', encoding="utf-8")

    rng = np.random.default_rng(2026)
    w_wq_orig = (rng.standard_normal((128, 256)) * 0.08).astype(np.float32)
    wq_i32, wq_sc = encode_fast6_g1(w_wq_orig)

    w_gate_orig = (rng.standard_normal((16, 256)) * 0.05).astype(np.float32)
    gate_u16 = f32_to_bf16_u16(w_gate_orig)

    norm_u16 = f32_to_bf16_u16(np.ones((256,), dtype=np.float32))
    read_logit_u16 = f32_to_bf16_u16(np.array([0.5, -1.0, 0.25], dtype=np.float32))

    w_out_orig = (rng.standard_normal((64, 256)) * 0.06).astype(np.float32)
    out_i8, out_sc = encode_fast8(w_out_orig)

    shard1_tensors = {
        "layers.0.attention.wq.weight": ("I32", list(wq_i32.shape), wq_i32.tobytes()),
        "layers.0.attention.wq.scales": ("F32", list(wq_sc.shape), wq_sc.tobytes()),
        "layers.0.attention_norm.weight": ("BF16", [256], norm_u16.tobytes()),
        "layers.0.attention_connection.reader.read_logit": ("BF16", [3], read_logit_u16.tobytes()),
        "layers.2.gate.weight": ("BF16", list(gate_u16.shape), gate_u16.tobytes()),
    }
    shard2_tensors = {
        "output.weight": ("I8", list(out_i8.shape), out_i8.tobytes()),
        "output.scales": ("F16", list(out_sc.shape), out_sc.tobytes()),
    }
    exp_w1 = rng.integers(0, 256, size=(64, 32), dtype=np.uint8)
    exp_s1 = np.full((64, 2), 126, dtype=np.uint8)
    exp_w2 = rng.integers(0, 256, size=(64, 32), dtype=np.uint8)
    exp_s2 = np.full((64, 2), 126, dtype=np.uint8)
    shard3_tensors = {
        "layers.2.experts.0.w1.weight": ("U8", [64, 32], exp_w1.tobytes()),
        "layers.2.experts.0.w1.weight_scale.mode": ("U8", [1], b"\x00"),
        "layers.2.experts.0.w1.weight_scale": ("U8", [64, 2], exp_s1.tobytes()),
        "layers.2.experts.0.w2.weight": ("U8", [64, 32], exp_w2.tobytes()),
        "layers.2.experts.0.w2.weight_scale.mode": ("U8", [1], b"\x00"),
        "layers.2.experts.0.w2.weight_scale": ("U8", [64, 2], exp_s2.tobytes()),
        "layers.2.experts.1.w1.weight": ("U8", [32, 32], exp_w1[:32].tobytes()),
        "layers.2.experts.1.w1.weight_scale.mode": ("U8", [1], b"\x00"),
        "layers.2.experts.1.w1.weight_scale": ("U8", [32, 2], exp_s1[:32].tobytes()),
        "layers.2.experts.1.w2.weight": ("U8", [64, 16], exp_w2[:, :16].tobytes()),
        "layers.2.experts.1.w2.weight_scale.mode": ("U8", [1], b"\x00"),
        "layers.2.experts.1.w2.weight_scale": ("U8", [64, 1], exp_s2[:, :1].tobytes()),
        "layers.2.experts.expert_h": ("U32", [2], np.array([64, 32], dtype=np.uint32).tobytes()),
    }

    _write_raw_safetensors(base_dir / "consolidated-00001.safetensors", shard1_tensors)
    _write_raw_safetensors(base_dir / "consolidated-00002.safetensors", shard2_tensors)
    _write_raw_safetensors(base_dir / "consolidated-00003.safetensors", shard3_tensors)

    weight_map: dict[str, str] = {}
    for k in shard1_tensors:
        weight_map[k] = "consolidated-00001.safetensors"
    for k in shard2_tensors:
        weight_map[k] = "consolidated-00002.safetensors"
    for k in shard3_tensors:
        weight_map[k] = "consolidated-00003.safetensors"
    (base_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map, "metadata": {"total_size": 12345}}, indent=2),
        encoding="utf-8",
    )

    base_loader = Mistral5PackLoader(base_dir)
    base_wq_dec = _mlx_to_f32_np(base_loader.load_linear_bf16("layers.0.attention.wq"))
    base_gate_dec = _mlx_to_f32_np(base_loader.load_linear_bf16("layers.2.gate"))
    base_out_dec = _mlx_to_f32_np(base_loader.load_linear_bf16("output"))
    read_f32 = base_loader.load_bf16("layers.0.attention_connection.reader.read_logit", as_f32=True)
    assert read_f32.dtype == mx.float32
    np.testing.assert_allclose(np.array(read_f32), np.array([0.5, -1.0, 0.25], dtype=np.float32))

    # Also verify load_moe_experts resolves both Megatron sublayer=2 and hybrid block_idx=1 / ffn_sublayer=3!
    moe_direct = base_loader.load_moe_experts(2)
    moe_by_ffn = base_loader.load_moe_experts(3)
    assert moe_direct.num_experts == 2 and moe_by_ffn.num_experts == 2
    assert list(moe_direct.expert_h) == [64, 32]

    # Create rank-8 LoRA adapter modifying ONLY consolidated-00001.safetensors (FAST6-G1 wq + BF16 gate).
    rank = 8
    lora_scale = 2.0
    wq_a = (rng.standard_normal((256, rank)) * 0.04).astype(np.float32)  # [in, rank]
    wq_b = (rng.standard_normal((rank, 128)) * 0.04).astype(np.float32)  # [rank, out]
    gate_a = (rng.standard_normal((256, rank)) * 0.03).astype(np.float32)
    gate_b = (rng.standard_normal((rank, 16)) * 0.03).astype(np.float32)

    lora_safetensors_path = tmp_path / "adapters.safetensors"
    _write_raw_safetensors(
        lora_safetensors_path,
        {
            "layers.0.attention.wq.lora_a": ("F32", list(wq_a.shape), wq_a.tobytes()),
            "layers.0.attention.wq.lora_b": ("F32", list(wq_b.shape), wq_b.tobytes()),
            "layers.2.gate.lora_a": ("BF16", list(gate_a.shape), f32_to_bf16_u16(gate_a).tobytes()),
            "layers.2.gate.lora_b": ("BF16", list(gate_b.shape), f32_to_bf16_u16(gate_b).tobytes()),
        },
    )

    out_dir = tmp_path / "folded_pack"
    report = fold_lora_into_sushi_pack(
        base_dir,
        lora_safetensors_path,
        out_dir,
        lora_scale=lora_scale,
    )

    assert report["modified_shards"] == ["consolidated-00001.safetensors"]
    assert report["symlinked_shards"] == [
        "consolidated-00002.safetensors",
        "consolidated-00003.safetensors",
    ]
    assert report["folded_codecs"] == {
        "layers.0.attention.wq": "fast6_g1",
        "layers.2.gate": "bf16",
    }

    # Verify symlink vs copied/rewritten file invariants!
    assert not (out_dir / "consolidated-00001.safetensors").is_symlink()
    assert (out_dir / "consolidated-00001.safetensors").is_file()
    assert (out_dir / "consolidated-00002.safetensors").is_symlink()
    assert (out_dir / "consolidated-00003.safetensors").is_symlink()
    assert (out_dir / "tekken.json").is_symlink()
    assert not (out_dir / "params.json").is_symlink() and (out_dir / "params.json").is_file()
    assert not (out_dir / "consolidated.safetensors.index.json").is_symlink()

    # Verify exact wire dtypes and shapes in rewritten consolidated-00001.safetensors
    out_hdr, _ = read_safetensors_header(out_dir / "consolidated-00001.safetensors")
    base_hdr, _ = read_safetensors_header(base_dir / "consolidated-00001.safetensors")
    for key, b_meta in base_hdr.items():
        if key == "__metadata__":
            continue
        assert out_hdr[key]["dtype"] == b_meta["dtype"]
        assert out_hdr[key]["shape"] == b_meta["shape"]

    # Verify folded decoded values match W + delta within 6-bit FAST6-G1 rate-distortion (~34 dB SQNR)
    # and clearly reflect the folded LoRA delta rather than the un-folded base weight!
    folded_loader = Mistral5PackLoader(out_dir)
    delta_wq = lora_scale * (wq_b.T @ wq_a.T)
    expected_wq = base_wq_dec + delta_wq
    got_wq = _mlx_to_f32_np(folded_loader.load_linear_bf16("layers.0.attention.wq"))
    assert _sqnr_db(expected_wq, got_wq) > 33.5
    assert _rel_frob_error(expected_wq, got_wq) < 2.5e-2
    assert float(np.max(np.abs(expected_wq - got_wq))) < 1e-2
    assert float(np.linalg.norm(got_wq - expected_wq)) < 0.25 * float(np.linalg.norm(delta_wq))

    gate_a_bf = _mlx_to_f32_np(mx.array(gate_a).astype(mx.bfloat16))
    gate_b_bf = _mlx_to_f32_np(mx.array(gate_b).astype(mx.bfloat16))
    expected_gate = base_gate_dec + lora_scale * (gate_b_bf.T @ gate_a_bf.T)
    got_gate = _mlx_to_f32_np(folded_loader.load_linear_bf16("layers.2.gate"))
    assert _rel_frob_error(expected_gate, got_gate) < 5e-3

    # Untouched tensors in rewritten shard 1 and symlinked shard 2 are bit-for-bit identical.
    np.testing.assert_array_equal(
        folded_loader.load_raw_numpy("layers.0.attention_norm.weight")[0],
        base_loader.load_raw_numpy("layers.0.attention_norm.weight")[0],
    )
    np.testing.assert_array_equal(
        _mlx_to_f32_np(folded_loader.load_linear_bf16("output")),
        base_out_dec,
    )

    # Also verify dict-based LoRA folding into FAST8 shard 2 works cleanly.
    out_dir_fast8 = tmp_path / "folded_pack_fast8"
    out_a = (rng.standard_normal((256, 4)) * 0.03).astype(np.float32)
    out_b = (rng.standard_normal((4, 64)) * 0.03).astype(np.float32)
    report2 = fold_lora_into_sushi_pack(
        base_dir,
        {"output.lora_a": out_a, "output.lora_b": out_b},
        out_dir_fast8,
        lora_scale=1.5,
    )
    assert report2["modified_shards"] == ["consolidated-00002.safetensors"]
    assert (out_dir_fast8 / "consolidated-00001.safetensors").is_symlink()
    assert not (out_dir_fast8 / "consolidated-00002.safetensors").is_symlink()
    assert (out_dir_fast8 / "consolidated-00003.safetensors").is_symlink()
    folded_out_dec = _mlx_to_f32_np(Mistral5PackLoader(out_dir_fast8).load_linear_bf16("output"))
    assert _rel_frob_error(base_out_dec + 1.5 * (out_b.T @ out_a.T), folded_out_dec) < 1e-2
