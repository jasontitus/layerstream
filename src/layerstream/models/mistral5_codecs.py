"""Exact Python/NumPy/MLX codecs and lazy pack loader for Sushi v1.11 `mistral5_lossless_v1`.

Implements bit-exact equivalents of Sushi's Zig pack & runtime kernels:
- `sm64_fwht128_v1` (`SplitMix64` global column signs + 128-lane normalized FWHT butterfly).
- `FAST6-G1` (`FAST6-V2-G1-EBCH12-C2K`): `[N, wordsForK(K)]` `int32` + `[1, N]` `float32` scales.
- `FAST8` (`I8-H128-B128H`): `[N, K]` `int8` + `[K // 128, N]` `float16` group-major scales.
- Ragged dead-pruned `MXFP4` routed experts (`E2M1` nibbles + `UE8M0` scales in raw / LUT / row-FoR modes).
- `CompactMXFP4MoEWeights`: compact packed `uint8` storage (~1.5 GiB/MoE layer, zero full-bank BF16 inflation)
  with on-the-fly active-expert dequantization in `forward_topk` preserving `mx.grad` wrt `x_in` and `topk_weights`.
- `Mistral5PackLoader`: header-only lazy per-tensor safetensors reader supporting `BF16`, `F32`, `F16`,
  `FAST6-G1`, `FAST8`, and ragged `MXFP4` expert banks without full-shard memory spikes.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..backends.mlx_device import to_device
from ..shards import bf16_u16_to_f32, f32_to_bf16_u16, read_safetensors_header

_FWHT128_NORM = np.float32(0.08838834764831845)  # 1 / sqrt(128) in binary32
_RNE_BIAS_F32 = np.float32(8388608.0)  # 0x1p23 round-to-nearest-even bias for positive f32
_FAST8_MIN_SCALE_F32 = np.float32(2.0**-14)  # 0x1p-14 minimum positive f16 normal

_SPLITMIX_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_SPLITMIX_M1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_M2 = np.uint64(0x94D049BB133111EB)

# Raw safetensors wire dtype -> NumPy storage dtype (BF16 kept as raw uint16 bit pattern).
SAFETENSORS_RAW_DTYPE_MAP: dict[str, np.dtype[Any]] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "F8_E4M3": np.dtype("u1"),
    "F8_E4M3FN": np.dtype("u1"),
    "F8_E8M0": np.dtype("u1"),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "BOOL": np.dtype("?"),
}

# FAST6-V2-G1-EBCH12-C2K positive magnitudes before the E2 right-shift (s >> 2).
_FAST6_BASE_POS_U8 = np.array(
    [
        [
            1, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11,
            12, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 21, 22, 23, 24, 24,
            25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
            41, 42, 43, 44, 46, 47, 48, 50, 51, 53, 55, 58, 60, 64, 68, 76,
        ],
        [
            1, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10, 11, 12, 13,
            14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
            30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46, 47,
            49, 50, 51, 53, 54, 56, 57, 59, 61, 63, 66, 68, 72, 76, 81, 90,
        ],
        [
            1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 31, 32, 33, 35,
            36, 37, 38, 40, 41, 42, 44, 45, 46, 48, 49, 50, 52, 53, 55, 56,
            58, 59, 61, 63, 65, 66, 68, 70, 73, 75, 78, 81, 85, 90, 96, 107,
        ],
        [
            1, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 17, 18,
            19, 21, 22, 24, 25, 26, 28, 29, 31, 32, 34, 35, 37, 38, 40, 41,
            43, 44, 46, 47, 49, 50, 52, 54, 55, 57, 58, 60, 62, 63, 65, 67,
            69, 71, 73, 75, 77, 79, 81, 84, 87, 90, 93, 97, 101, 107, 115, 127,
        ],
    ],
    dtype=np.uint8,
)

_COSET_BASIS_U128: tuple[int, int, int, int] = (
    0x66A5995A5569AA96A566A56696AA96AA,
    0x55FF9933A5F096C399CC550069C35AF0,
    0xCFFCCF035995596A65A965560C3F0CC0,
    0xAC5309F6CACA6F6FA35CF9063A3A6060,
)

# Include Zig's 9-point `fit_fast` grid PLUS exact `127 / m` codebook-peak ratios so re-encoding
# already-packed `FAST6-G1` weights (and small-delta LoRA folds) recovers the exact lattice scale (< 5e-4 rel err).
_CODEBOOK_PEAK_MAGS = np.unique(_FAST6_BASE_POS_U8[_FAST6_BASE_POS_U8 >= 25]).astype(np.float32)
_FIT_ALPHAS_F32 = np.unique(
    np.concatenate(
        [
            np.array([0.42, 0.52, 0.62, 0.72, 0.82, 0.92, 1.02, 1.12, 1.22], dtype=np.float32),
            np.linspace(0.42, 2.12, 35, dtype=np.float32),
            np.float32(127.0) / _CODEBOOK_PEAK_MAGS,
        ]
    )
).astype(np.float32)

# MXFP4 E2M1 nibble lookup table (low 3 bits = magnitude, bit 3 = sign).
_MXFP4_LUT_F32 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# UE8M0 scale byte -> exact IEEE-754 binary32 factor (byte 0 -> 0x00400000 = 2^-127; byte s -> s << 23 = 2^(s-127)).
_UE8M0_U32 = np.where(
    np.arange(256, dtype=np.uint32) == 0,
    np.uint32(0x00400000),
    np.arange(256, dtype=np.uint32) << np.uint32(23),
)
_UE8M0_LUT_F32: np.ndarray = _UE8M0_U32.view(np.float32).copy()


def _init_fast6_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute exact `FAST6-G1` coset signs, 12-bit eBCH parity masks, and 16 codebooks."""
    coset_bits = np.zeros((16, 128), dtype=np.uint8)
    for c in range(16):
        mask = 0
        for j, basis in enumerate(_COSET_BASIS_U128):
            if c & (1 << j):
                mask ^= basis
        for i in range(128):
            coset_bits[c, i] = (mask >> i) & 1
    coset_signs = np.where(coset_bits == 0, np.float32(1.0), np.float32(-1.0)).astype(np.float32)

    pop_parity_128 = np.array([bin(x).count("1") & 1 for x in range(128)], dtype=np.uint8)
    codes = np.arange(4096, dtype=np.int32)[:, None]
    lanes = np.arange(128, dtype=np.int32)[None, :]
    f7 = codes & 127
    inv = ((codes >> 7) & 1).astype(np.uint8)
    coset_idx = codes >> 8
    p_table_u8 = (pop_parity_128[f7 & lanes] ^ inv ^ coset_bits[coset_idx, lanes]).astype(np.uint8)

    # Pre-build the 16 books (`nearest[16, 255]`, `signed[16, 2, 64]`, and `decode_book_i8[2048]`).
    nearest = np.zeros((16, 255), dtype=np.float32)
    signed = np.zeros((16, 2, 64), dtype=np.float32)
    decode_book = np.zeros((16, 2, 4, 16), dtype=np.int8)

    for s in range(16):
        mags = (_FAST6_BASE_POS_U8[s & 3] >> np.uint8(s >> 2)).astype(np.int32)
        k = 0
        for i in range(255):
            while k < 63 and i > int(mags[k] + mags[k + 1]):
                k += 1
            nearest[s, i] = np.float32(mags[k])
        for p in range(2):
            for j in range(32):
                pos_val = int(mags[2 * j + p])
                neg_val = -int(mags[2 * j + (p ^ 1)])
                signed[s, p, 32 + j] = np.float32(pos_val)
                signed[s, p, 31 - j] = np.float32(neg_val)
                q4 = j & 15
                hi_bit = (j >> 4) & 1
                decode_book[s, p, hi_bit, q4] = np.int8(pos_val)
                decode_book[s, p, 2 | hi_bit, q4] = np.int8(neg_val)

    return coset_signs, p_table_u8, nearest, signed, decode_book.reshape(2048)


_COSET_SIGNS_F32, _EBCH12_P_U8, _BOOK_NEAREST_F32, _BOOK_SIGNED_F32, _BOOK_G1C_SIGNED_I8 = (
    _init_fast6_tables()
)

_SIGN_CACHE: dict[int, np.ndarray] = {}


def sm64_signs_f32(length: int, base: int = 0) -> np.ndarray:
    """Compute SplitMix64 `{-1.0, +1.0}` `float32` signs for column indices `[base .. base + length - 1]`."""
    if base == 0:
        cached = _SIGN_CACHE.get(length)
        if cached is not None:
            return cached
    idx = np.arange(base, base + length, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = idx + _SPLITMIX_GAMMA
        z = (z ^ (z >> np.uint64(30))) * _SPLITMIX_M1
        z = (z ^ (z >> np.uint64(27))) * _SPLITMIX_M2
        z = z ^ (z >> np.uint64(31))
    signs = np.where((z & np.uint64(1)) != 0, np.float32(-1.0), np.float32(1.0)).astype(np.float32)
    if base == 0 and length <= 65536:
        _SIGN_CACHE[length] = signs
    return signs


def fwht128_unnormalized_f32(blocks: np.ndarray) -> np.ndarray:
    """Exact 7-stage binary32 Fast Walsh-Hadamard Transform across last axis of size 128."""
    if blocks.shape[-1] != 128:
        raise ValueError(f"fwht128 requires last dimension 128, got {blocks.shape}")
    y = np.asarray(blocks, dtype=np.float32).copy()
    prefix = y.shape[:-1]
    for stride in (1, 2, 4, 8, 16, 32, 64):
        v = y.reshape(*prefix, 128 // (2 * stride), 2, stride)
        a = v[..., 0, :]
        b = v[..., 1, :]
        y = np.stack((a + b, a - b), axis=-2).reshape(*prefix, 128)
    return y


def rotate_sm64_fwht128_f32(rows_f32: np.ndarray) -> np.ndarray:
    """Forward `sm64_fwht128_v1` rotation: `H_128 @ (D_sm64 * x)` -> `[N, K // 128, 128]` `float32`."""
    if rows_f32.ndim != 2 or rows_f32.shape[0] == 0 or rows_f32.shape[1] == 0 or rows_f32.shape[1] % 128 != 0:
        raise ValueError(f"Expected 2D [N, K] with K % 128 == 0, got {rows_f32.shape}")
    n, k = rows_f32.shape
    signs = sm64_signs_f32(k)
    signed = (np.asarray(rows_f32, dtype=np.float32) * signs[None, :]).reshape(n, k // 128, 128)
    rot = fwht128_unnormalized_f32(signed) * _FWHT128_NORM
    if not np.all(np.isfinite(rot)):
        raise ValueError("InvalidWeight: non-finite values after sm64_fwht128_v1 rotation")
    return rot


def unrotate_sm64_fwht128_f32(blocks_f32: np.ndarray) -> np.ndarray:
    """Inverse `sm64_fwht128_v1` rotation: `D_sm64 * (H_128 @ v)` -> `[N, K]` `float32`."""
    if blocks_f32.ndim != 3 or blocks_f32.shape[-1] != 128:
        raise ValueError(f"Expected 3D [N, G, 128], got {blocks_f32.shape}")
    n, g, _ = blocks_f32.shape
    k = g * 128
    inv = (fwht128_unnormalized_f32(blocks_f32) * _FWHT128_NORM).reshape(n, k)
    return inv * sm64_signs_f32(k)[None, :]


def words_for_k(k: int) -> int:
    """Number of `int32` words per row in `FAST6-G1` for input width `k` (`k % 128 == 0`)."""
    if k <= 0 or k % 128 != 0:
        raise ValueError(f"FAST6-G1 requires K > 0 and K % 128 == 0, got {k}")
    g = k // 128
    return 24 * g + 2 * ((g + 3) // 4)


def k_from_words(k_words: int) -> int:
    """Exact bijective inverse of `words_for_k`: recover unquantized `K` from `FAST6-G1` `int32` row width."""
    if k_words < 26:
        raise ValueError(f"Invalid FAST6-G1 word width {k_words} (< 26)")
    d = k_words - 26
    q, rem = divmod(d, 98)
    if rem % 24 != 0:
        raise ValueError(f"Invalid FAST6-G1 word width {k_words} (rem={rem} not divisible by 24)")
    r = rem // 24 + 1
    if r > 4:
        raise ValueError(f"Invalid FAST6-G1 word width {k_words} (r={r} > 4)")
    return (4 * q + r) * 128


def _f32_np_to_mlx_bf16(arr_f32: np.ndarray) -> mx.array:
    """Convert `float32` NumPy array to `mx.bfloat16` using exact IEEE round-to-nearest-even."""
    u16 = f32_to_bf16_u16(arr_f32)
    return to_device(mx.view(mx.array(np.ascontiguousarray(u16, dtype=np.uint16)), mx.bfloat16))


def _weight_to_f32_np(weight_bf16: mx.array | np.ndarray) -> np.ndarray:
    """Convert an `mx.array` (`bfloat16`/`float32`/`float16`) or `np.ndarray` (`float32`/`float16`/`uint16` BF16) to 2D `float32`."""
    if isinstance(weight_bf16, mx.array):
        f32_mx = weight_bf16.astype(mx.float32)
        mx.eval(f32_mx)
        out = np.array(f32_mx, dtype=np.float32)
    else:
        arr = np.asarray(weight_bf16)
        if arr.dtype == np.uint16:
            out = bf16_u16_to_f32(arr)
        else:
            out = np.asarray(arr, dtype=np.float32)
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D weight matrix, got shape={out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError("InvalidWeight: weight contains NaN or Inf")
    return np.ascontiguousarray(out, dtype=np.float32)


def _tree_sum_128(x: np.ndarray) -> np.ndarray:
    """Match Zig `treeSum` reduction tree (`4`-lane sequential sum + pairwise binary tree) over last axis 128."""
    x4 = x.reshape(*x.shape[:-1], 32, 4)
    s = ((x4[..., 0] + x4[..., 1]) + x4[..., 2]) + x4[..., 3]
    for n in (16, 8, 4, 2, 1):
        s = s[..., 0 : 2 * n : 2] + s[..., 1 : 2 * n : 2]
    return s[..., 0]


def _fold4_groups(vals_rg: np.ndarray) -> np.ndarray:
    """Match Zig `sums[g & 3] += ...; (sums[0] + sums[1]) + (sums[2] + sums[3])` across `G` blocks."""
    rows, groups = vals_rg.shape
    acc = [np.zeros(rows, dtype=np.float32) for _ in range(4)]
    for g in range(groups):
        acc[g & 3] += vals_rg[:, g]
    return (acc[0] + acc[1]) + (acc[2] + acc[3])


def decode_fast6_g1_f32(
    weight_u8: np.ndarray,
    scales: np.ndarray,
    out_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Decode a Sushi `FAST6-G1` packed matrix directly into `[out_features, in_features]` `np.float32`."""
    w_arr = np.ascontiguousarray(weight_u8)
    sc_f32 = np.asarray(scales, dtype=np.float32).reshape(-1)

    if out_shape is not None:
        n, k = int(out_shape[0]), int(out_shape[1])
        w_words = words_for_k(k)
        expected_bytes = n * w_words * 4
        if w_arr.nbytes != expected_bytes:
            raise ValueError(
                f"FAST6-G1 byte size mismatch for out_shape={out_shape}: got {w_arr.nbytes}, expected {expected_bytes}"
            )
        words_u32 = w_arr.view(np.uint8).view("<u4").reshape(n, w_words)
    else:
        if w_arr.ndim != 2:
            raise ValueError(f"FAST6-G1 weight must be 2D when out_shape is omitted, got shape={w_arr.shape}")
        n = int(w_arr.shape[0])
        if w_arr.dtype in (np.int32, np.uint32):
            w_words = int(w_arr.shape[1])
            words_u32 = w_arr.view("<u4")
        elif w_arr.dtype in (np.uint8, np.int8):
            if w_arr.shape[1] % 4 != 0:
                raise ValueError(f"FAST6-G1 byte width must be divisible by 4, got {w_arr.shape[1]}")
            w_words = int(w_arr.shape[1]) // 4
            words_u32 = w_arr.view(np.uint8).view("<u4").reshape(n, w_words)
        else:
            raise ValueError(f"Unsupported FAST6-G1 weight dtype {w_arr.dtype}")
        k = k_from_words(w_words)

    if sc_f32.size != n:
        raise ValueError(f"FAST6-G1 scales length {sc_f32.size} does not match rows N={n}")

    g = k // 128
    blk_u32 = np.ascontiguousarray(words_u32[:, : 24 * g]).reshape(n, g, 24)
    meta_u16 = np.ascontiguousarray(words_u32[:, 24 * g :]).view("<u2")[:, :g]  # [N, G]

    # Unpack 128 4-bit nibbles q4 from blk_u32[..., :16] (64 bytes per block).
    q4_bytes = np.ascontiguousarray(blk_u32[:, :, :16]).view(np.uint8).reshape(n, g, 64)
    q4 = np.empty((n, g, 128), dtype=np.uint16)
    q4[:, :, 0::2] = q4_bytes & 0x0F
    q4[:, :, 1::2] = (q4_bytes >> 4) & 0x0F

    # Unpack 128 2-bit high/sign codes l2 from blk_u32[..., 16:24] (32 bytes per block).
    l2_bytes = np.ascontiguousarray(blk_u32[:, :, 16:24]).view(np.uint8).reshape(n, g, 32)
    l2 = np.empty((n, g, 128), dtype=np.uint16)
    l2[:, :, 0::4] = l2_bytes & 0x03
    l2[:, :, 1::4] = (l2_bytes >> 2) & 0x03
    l2[:, :, 2::4] = (l2_bytes >> 4) & 0x03
    l2[:, :, 3::4] = (l2_bytes >> 6) & 0x03

    s = (meta_u16 & np.uint16(15)).astype(np.uint16)
    code12 = (meta_u16 >> np.uint16(4)).astype(np.int32)
    p = _EBCH12_P_U8[code12].astype(np.uint16)  # [N, G, 128]

    book_idx = (s[:, :, None] << np.uint16(7)) | (p << np.uint16(6)) | (l2 << np.uint16(4)) | q4
    q_i8 = _BOOK_G1C_SIGNED_I8[book_idx]
    if n <= 16384:
        v_hat = q_i8.astype(np.float32) * sc_f32[:, None, None]
        return unrotate_sm64_fwht128_f32(v_hat)
    out_f32 = np.empty((n, k), dtype=np.float32)
    for r0 in range(0, n, 16384):
        r1 = min(n, r0 + 16384)
        v_sub = q_i8[r0:r1].astype(np.float32) * sc_f32[r0:r1, None, None]
        out_f32[r0:r1] = unrotate_sm64_fwht128_f32(v_sub)
    return out_f32


def decode_fast6_g1(
    weight_u8: np.ndarray,
    scales: np.ndarray,
    out_shape: tuple[int, int] | None = None,
) -> mx.array:
    """Decode a Sushi `FAST6-G1` packed matrix into `[out_features, in_features]` `mx.bfloat16`."""
    return _f32_np_to_mlx_bf16(decode_fast6_g1_f32(weight_u8, scales, out_shape=out_shape))


def _rank_scale_chunk(
    abs_v: np.ndarray,
    sc_per_block: np.ndarray,
    *,
    all_books: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized `rankScale` over `B` 128-wide blocks (`abs_v: [B, 128]`, `sc_per_block: [B]`)."""
    inv_sc = (np.float32(1.0) / sc_per_block)[:, None]
    y = abs_v * inv_sc
    bins = np.ceil(np.minimum(y + y, np.float32(254.0))).astype(np.uint8)  # [B, 128]

    # Evaluate all 16 books in float32 using the exact 128-lane treeSum.
    q_all = _BOOK_NEAREST_F32[:, bins]  # [16, B, 128]
    d_all = q_all * sc_per_block[None, :, None] - abs_v[None, :, :]
    errs = _tree_sum_128(d_all * d_all)  # [16, B]

    if not all_books:
        peaks = np.max(y, axis=1)  # [B]
        lo = np.where(peaks > np.float32(34.0), 0, np.where(peaks > np.float32(17.0), 4, 8))
        hi = np.where(peaks > np.float32(68.0), 4, lo + 8)
        s_grid = np.arange(16, dtype=np.int32)[:, None]
        valid = (s_grid >= lo[None, :]) & (s_grid < hi[None, :])
        errs = np.where(valid, errs, np.float32(np.inf))

    best_s = np.argmin(errs, axis=0).astype(np.int32)
    best_err = errs[best_s, np.arange(abs_v.shape[0])]
    return best_err, best_s


_FAST6_MLX_TABLES: dict[str, dict[str, mx.array]] = {}


def _get_fast6_mlx_tables() -> dict[str, mx.array]:
    dev_key = str(mx.default_device())
    cached = _FAST6_MLX_TABLES.get(dev_key)
    if cached is None:
        cached = {
            "nearest": to_device(mx.array(_BOOK_NEAREST_F32)),
            "signed": to_device(mx.array(_BOOK_SIGNED_F32)),
            "coset_signs": to_device(mx.array(_COSET_SIGNS_F32)),
            "ebch_p": to_device(mx.array(_EBCH12_P_U8)),
        }
        _FAST6_MLX_TABLES[dev_key] = cached
    return cached


def _fwht128_mx(y: mx.array) -> mx.array:
    prefix = y.shape[:-1]
    for stride in (1, 2, 4, 8, 16, 32, 64):
        v = y.reshape(*prefix, 128 // (2 * stride), 2, stride)
        a = v[..., 0, :]
        b = v[..., 1, :]
        y = mx.stack([a + b, a - b], axis=-2).reshape(*prefix, 128)
    return y


def _tree_sum_128_mx(x: mx.array) -> mx.array:
    x4 = x.reshape(*x.shape[:-1], 32, 4)
    s = ((x4[..., 0] + x4[..., 1]) + x4[..., 2]) + x4[..., 3]
    for n in (16, 8, 4, 2, 1):
        s = s[..., 0 : 2 * n : 2] + s[..., 1 : 2 * n : 2]
    return s[..., 0]


def _fold4_groups_mx(vals_rg: mx.array) -> mx.array:
    g = int(vals_rg.shape[-1])
    acc = [mx.zeros(vals_rg.shape[:-1], dtype=mx.float32) for _ in range(4)]
    for gi in range(g):
        acc[gi & 3] = acc[gi & 3] + vals_rg[..., gi]
    return (acc[0] + acc[1]) + (acc[2] + acc[3])


def _rank_scale_batch_mx(
    abs_v_mx: mx.array,
    sc_ab_mx: mx.array,
    nearest_mx: mx.array,
    *,
    all_books: bool,
) -> tuple[mx.array, mx.array]:
    """Batched GPU `rankScale` over `A` candidate scales x `B` blocks (`abs_v_mx: [B, 128]`, `sc_ab_mx: [A, B]`)."""
    a_cnt, b_cnt = int(sc_ab_mx.shape[0]), int(sc_ab_mx.shape[1])
    y = abs_v_mx[None, :, :] * (1.0 / sc_ab_mx)[:, :, None]  # [A, B, 128]
    bins = mx.minimum(mx.ceil(y + y), 254.0).astype(mx.int32)
    q_all = mx.take(nearest_mx, bins.reshape(-1), axis=1).reshape(16, a_cnt, b_cnt, 128)
    d_all = q_all * sc_ab_mx[None, :, :, None] - abs_v_mx[None, None, :, :]
    errs = _tree_sum_128_mx(d_all * d_all)  # [16, A, B]

    if not all_books:
        peaks = mx.max(y, axis=-1)  # [A, B]
        lo = mx.where(peaks > 34.0, 0, mx.where(peaks > 17.0, 4, 8))
        hi = mx.where(peaks > 68.0, 4, lo + 8)
        s_grid = mx.arange(16, dtype=mx.int32)[:, None, None]
        valid = (s_grid >= lo[None, :, :]) & (s_grid < hi[None, :, :])
        errs = mx.where(valid, errs, float("inf"))

    best_s = mx.argmin(errs, axis=0).astype(mx.int32)
    best_err = mx.min(errs, axis=0)
    return best_err, best_s


def _encode_fast6_g1_mlx(
    x_f32: np.ndarray,
    *,
    orig_scales: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Metal/CUDA MLX GPU-accelerated `FAST6-G1` encoder (~80-100x faster than single-core NumPy)."""
    n, k = x_f32.shape
    g = k // 128
    w_words = words_for_k(k)
    words_out = np.zeros((n, w_words), dtype=np.uint32)
    scales_out = np.zeros((1, n), dtype=np.float32)

    tbl = _get_fast6_mlx_tables()
    nearest_mx = tbl["nearest"]
    signed_mx = tbl["signed"]
    coset_signs_mx = tbl["coset_signs"]
    ebch_p_mx = tbl["ebch_p"]

    signs_mx = to_device(mx.array(sm64_signs_f32(k)))
    x_mx = to_device(mx.array(x_f32, dtype=mx.float32))
    blocks_all_mx = _fwht128_mx((x_mx * signs_mx[None, :]).reshape(n, g, 128)) * float(_FWHT128_NORM)
    row_peaks_mx = mx.max(mx.abs(blocks_all_mx), axis=(1, 2))
    mx.eval(blocks_all_mx, row_peaks_mx)
    row_peaks_np = np.array(row_peaks_mx, dtype=np.float32)
    if not np.all(np.isfinite(row_peaks_np)):
        raise ValueError("InvalidWeight: non-finite values after sm64_fwht128_v1 rotation")

    nonzero_rows = np.flatnonzero(row_peaks_np > np.float32(0.0))
    if nonzero_rows.size == 0:
        return words_out.view(np.int32), scales_out

    orig_sc_flat: np.ndarray | None = None
    if orig_scales is not None:
        arr_sc = np.asarray(orig_scales, dtype=np.float32).reshape(-1)
        if arr_sc.size == n:
            orig_sc_flat = arr_sc

    # Keep GPU scratch under ~256 MiB per dispatch (A_batch=8, B <= 6144 blocks) with Zig's 9-point
    # fit_fast grid + major codebook peak ratios + orig_scales anchor (zero mid-alpha host syncs!).
    max_rows_per_chunk = max(1, min(512, 6144 // max(1, g)))
    alpha_batch = 8
    alphas_np = np.unique(
        np.concatenate(
            [
                np.array([0.42, 0.52, 0.62, 0.72, 0.82, 0.92, 1.0, 1.02, 1.12, 1.22], dtype=np.float32),
                np.float32(127.0)
                / np.array([115, 101, 90, 81, 73, 63, 53, 43, 35, 31, 25, 15], dtype=np.float32),
            ]
        )
    ).astype(np.float32)

    for r_start in range(0, nonzero_rows.size, max_rows_per_chunk):
        r_ids = nonzero_rows[r_start : r_start + max_rows_per_chunk]
        rc = int(r_ids.size)
        r_ids_mx = to_device(mx.array(r_ids.astype(np.int32)))
        blks = mx.take(blocks_all_mx, r_ids_mx, axis=0)  # [rc, G, 128]
        B = rc * g
        v_flat = blks.reshape(B, 128)
        abs_blks = mx.abs(v_flat)
        base_sc = mx.maximum(mx.take(row_peaks_mx, r_ids_mx, axis=0) / 127.0, 1e-20)  # [rc]

        cand_rows: list[mx.array] = []
        if orig_sc_flat is not None:
            orig_sub = np.where(orig_sc_flat[r_ids] > 0.0, orig_sc_flat[r_ids], row_peaks_np[r_ids] / 127.0)
            cand_rows.append(to_device(mx.array(orig_sub.astype(np.float32)))[None, :])
        alphas_mx = to_device(mx.array(alphas_np))
        cand_rows.append(alphas_mx[:, None] * base_sc[None, :])
        all_cand_sc = mx.concatenate(cand_rows, axis=0)  # [A_total, rc]
        total_alphas = int(all_cand_sc.shape[0])

        best_row_err = mx.full((rc,), float("inf"), dtype=mx.float32)
        best_row_sc = base_sc

        for a0 in range(0, total_alphas, alpha_batch):
            a1 = min(total_alphas, a0 + alpha_batch)
            sc_chunk = all_cand_sc[a0:a1]  # [a_sub, rc]
            a_sub = a1 - a0
            sc_rep = mx.repeat(sc_chunk, g, axis=1)  # [a_sub, B]
            blk_err, _ = _rank_scale_batch_mx(abs_blks, sc_rep, nearest_mx, all_books=False)
            row_err = _fold4_groups_mx(blk_err.reshape(a_sub, rc, g))  # [a_sub, rc]
            win_slot = mx.argmin(row_err, axis=0).astype(mx.int32)  # [rc]
            win_err = mx.min(row_err, axis=0)  # [rc]
            win_sc = mx.take_along_axis(sc_chunk, win_slot[None, :], axis=0).squeeze(0)
            improved = win_err < best_row_err
            best_row_err = mx.where(improved, win_err, best_row_err)
            best_row_sc = mx.where(improved, win_sc, best_row_sc)
            mx.eval(best_row_err, best_row_sc)

        sc_flat = mx.repeat(best_row_sc, g)  # [B]
        _, s_idx_2d = _rank_scale_batch_mx(abs_blks, sc_flat[None, :], nearest_mx, all_books=True)
        s_idx = s_idx_2d[0]  # [B]

        y2 = (v_flat * (1.0 / sc_flat)[:, None]) * 2.0
        idx_list: list[mx.array] = []
        err_list: list[mx.array] = []
        mags_list: list[mx.array] = []
        for p in range(2):
            mags_p = mx.take(signed_mx[:, p, :], s_idx, axis=0)  # [B, 64]
            idx_p = mx.zeros((B, 128), dtype=mx.int32)
            for step in (32, 16, 8, 4, 2, 1):
                lo_v = mx.take_along_axis(mags_p, idx_p + (step - 1), axis=1)
                hi_v = mx.take_along_axis(mags_p, idx_p + step, axis=1)
                idx_p = idx_p + mx.where(y2 > (lo_v + hi_v), step, 0)
            q_p = mx.take_along_axis(mags_p, idx_p, axis=1)
            d_p = q_p * sc_flat[:, None] - v_flat
            idx_list.append(idx_p)
            err_list.append(d_p * d_p)
            mags_list.append(q_p)

        delta = err_list[0] - err_list[1]  # [B, 128]
        err_base = _tree_sum_128_mx((err_list[0] + err_list[1]) * 0.5)  # [B]

        # Single batched 16-coset FWHT128 Gold-trace eBCH search on GPU!
        w_all = _fwht128_mx(delta[:, None, :] * coset_signs_mx[None, :, :])  # [B, 16, 128]
        abs_w = mx.abs(w_all)
        peak_c = mx.max(abs_w, axis=-1)  # [B, 16]
        first_i = mx.argmax((abs_w == peak_c[:, :, None]).astype(mx.int32), axis=-1).astype(mx.int32)
        peak_val = mx.take_along_axis(w_all, first_i[:, :, None], axis=-1).squeeze(-1)
        sign_bit = (peak_val > 0.0).astype(mx.int32)
        c_ids = mx.arange(16, dtype=mx.int32)[None, :]
        codes_all = c_ids * 256 + sign_bit * 128 + first_i  # [B, 16]
        err_all = err_base[:, None] - 0.5 * peak_c  # [B, 16]
        best_c_slot = mx.argmin(err_all, axis=-1).astype(mx.int32)
        best_code = mx.take_along_axis(codes_all, best_c_slot[:, None], axis=-1).squeeze(-1)  # [B]

        meta_flat = (best_code * 16 + s_idx).astype(mx.uint16)  # [B]
        p_sel = mx.take(ebch_p_mx, best_code, axis=0)  # [B, 128], uint8
        p_is_zero = p_sel == 0
        chosen_idx = mx.where(p_is_zero, idx_list[0], idx_list[1])
        q_chosen = mx.where(p_is_zero, mags_list[0], mags_list[1])

        is_neg = chosen_idx < 32
        mag_u8 = mx.where(is_neg, 31 - chosen_idx, chosen_idx - 32).astype(mx.uint8)
        q4 = mag_u8 & 15
        l2 = (mag_u8 >> 4) | (is_neg.astype(mx.uint8) << 1)

        q4_pairs = q4.reshape(B, 64, 2)
        q4_bytes_mx = q4_pairs[:, :, 0] | (q4_pairs[:, :, 1] << 4)
        l2_quads = l2.reshape(B, 32, 4)
        l2_bytes_mx = (
            l2_quads[:, :, 0]
            | (l2_quads[:, :, 1] << 2)
            | (l2_quads[:, :, 2] << 4)
            | (l2_quads[:, :, 3] << 6)
        )

        num_blk = _tree_sum_128_mx(v_flat * q_chosen).reshape(rc, g)
        den_blk = _tree_sum_128_mx(q_chosen * q_chosen).reshape(rc, g)
        num_row = _fold4_groups_mx(num_blk)
        den_row = _fold4_groups_mx(den_blk)
        valid_ls = (num_row > 0.0) & (den_row > 0.0)
        refined_sc_mx = mx.where(valid_ls, num_row / mx.where(valid_ls, den_row, 1.0), best_row_sc)

        mx.eval(q4_bytes_mx, l2_bytes_mx, meta_flat, num_row, refined_sc_mx)
        num_row_np = np.array(num_row, dtype=np.float32)
        if not np.all(np.isfinite(num_row_np)):
            raise ValueError("InvalidRange: non-finite least-squares numerator in FAST6-G1")

        q4_bytes = np.ascontiguousarray(np.array(q4_bytes_mx, dtype=np.uint8))
        l2_bytes = np.ascontiguousarray(np.array(l2_bytes_mx, dtype=np.uint8))
        meta_np = np.array(meta_flat, dtype=np.uint16)
        refined_sc = np.array(refined_sc_mx, dtype=np.float32)

        blk_words = np.empty((B, 24), dtype=np.uint32)
        blk_words[:, :16] = q4_bytes.view("<u4")
        blk_words[:, 16:24] = l2_bytes.view("<u4")
        words_out[r_ids, : 24 * g] = blk_words.reshape(rc, 24 * g)

        meta_padded_u16 = np.zeros((rc, 4 * ((g + 3) // 4)), dtype=np.uint16)
        meta_padded_u16[:, :g] = meta_np.reshape(rc, g)
        words_out[r_ids, 24 * g :] = meta_padded_u16.view("<u4")
        scales_out[0, r_ids] = refined_sc

    return words_out.view(np.int32), scales_out


def encode_fast6_g1(
    weight_bf16: mx.array | np.ndarray,
    *,
    orig_scales: np.ndarray | None = None,
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a 2D `[N, K]` (`K % 128 == 0`) weight matrix into Sushi v1.11 `FAST6-G1` wire tensors.

    Returns:
        `(weight_i32, scales_f32)` where:
        - `weight_i32`: `np.ndarray` of dtype `int32` and shape `(N, words_for_k(K))`
        - `scales_f32`: `np.ndarray` of dtype `float32` and shape `(1, N)`
    """
    x_f32 = _weight_to_f32_np(weight_bf16)
    n, k = x_f32.shape
    if k % 128 != 0:
        raise ValueError(f"FAST6-G1 requires K % 128 == 0, got shape={x_f32.shape}")
    if use_gpu:
        return _encode_fast6_g1_mlx(x_f32, orig_scales=orig_scales)
    g = k // 128
    w_words = words_for_k(k)

    words_out = np.zeros((n, w_words), dtype=np.uint32)
    scales_out = np.zeros((1, n), dtype=np.float32)

    blocks_all = rotate_sm64_fwht128_f32(x_f32)  # [N, G, 128]
    row_peaks = np.max(np.abs(blocks_all), axis=(1, 2))
    nonzero_rows = np.flatnonzero(row_peaks > np.float32(0.0))
    if nonzero_rows.size == 0:
        return words_out.view(np.int32), scales_out

    # Process rows in cache-friendly chunks so peak scratch memory stays bounded (< 32 MiB) even on 12288x3072.
    max_rows_per_chunk = max(1, 2048 // max(1, g))
    for r_start in range(0, nonzero_rows.size, max_rows_per_chunk):
        r_ids = nonzero_rows[r_start : r_start + max_rows_per_chunk]
        rc = r_ids.size
        blks = blocks_all[r_ids]  # [rc, G, 128]
        abs_blks = np.abs(blks).reshape(rc * g, 128)
        peaks = row_peaks[r_ids]  # [rc]
        base_sc = np.maximum(peaks / np.float32(127.0), np.float32(1e-20))

        best_row_err = np.full(rc, np.float32(np.inf), dtype=np.float32)
        best_row_sc = base_sc.copy()

        for alpha in _FIT_ALPHAS_F32:
            cand_sc = base_sc * alpha  # [rc]
            sc_rep = np.repeat(cand_sc, g)  # [rc * G]
            blk_err, _ = _rank_scale_chunk(abs_blks, sc_rep, all_books=False)
            row_err = _fold4_groups(blk_err.reshape(rc, g))
            improved = row_err < best_row_err
            best_row_err = np.where(improved, row_err, best_row_err)
            best_row_sc = np.where(improved, cand_sc, best_row_sc)

        # Pack each block using all 16 books + 12-bit Gold-trace eBCH coset search.
        B = rc * g
        v_flat = blks.reshape(B, 128)
        sc_flat = np.repeat(best_row_sc, g)
        _, s_idx = _rank_scale_chunk(abs_blks, sc_flat, all_books=True)  # [B]

        y = v_flat * (np.float32(1.0) / sc_flat)[:, None]
        y2 = y * np.float32(2.0)
        b_arange = np.arange(B, dtype=np.int32)[:, None]

        indices = np.empty((2, B, 128), dtype=np.int32)
        errors = np.empty((2, B, 128), dtype=np.float32)
        for p in range(2):
            mags_p = _BOOK_SIGNED_F32[s_idx, p]  # [B, 64]
            idx_p = np.zeros((B, 128), dtype=np.int32)
            for step in (32, 16, 8, 4, 2, 1):
                thresh = mags_p[b_arange, idx_p + (step - 1)] + mags_p[b_arange, idx_p + step]
                idx_p += np.where(y2 > thresh, step, 0)
            q_p = mags_p[b_arange, idx_p]
            d_p = q_p * sc_flat[:, None] - v_flat
            indices[p] = idx_p
            errors[p] = d_p * d_p

        delta = errors[0] - errors[1]  # [B, 128]
        err_base = _tree_sum_128((errors[0] + errors[1]) * np.float32(0.5))  # [B]

        best_code_err = np.full(B, np.float32(np.inf), dtype=np.float32)
        best_code = np.zeros(B, dtype=np.int32)
        for c in range(16):
            w_c = fwht128_unnormalized_f32(delta * _COSET_SIGNS_F32[c][None, :])  # [B, 128]
            abs_w = np.abs(w_c)
            peak_c = np.max(abs_w, axis=1)  # [B]
            err_c = err_base - np.float32(0.5) * peak_c
            first_i = np.argmax(abs_w == peak_c[:, None], axis=1).astype(np.int32)
            peak_val = w_c[np.arange(B), first_i]
            sign_bit = (peak_val > np.float32(0.0)).astype(np.int32)
            code_c = c * 256 + sign_bit * 128 + first_i
            better = err_c < best_code_err
            best_code_err = np.where(better, err_c, best_code_err)
            best_code = np.where(better, code_c, best_code)

        meta_flat = (best_code * 16 + s_idx).astype(np.uint16)  # [B]
        p_sel = _EBCH12_P_U8[best_code]  # [B, 128]
        chosen_idx = np.where(p_sel == 0, indices[0], indices[1])  # [B, 128]
        mags_0 = _BOOK_SIGNED_F32[s_idx, 0]
        mags_1 = _BOOK_SIGNED_F32[s_idx, 1]
        q_chosen = np.where(
            p_sel == 0,
            mags_0[b_arange, indices[0]],
            mags_1[b_arange, indices[1]],
        )  # [B, 128]

        is_neg = chosen_idx < 32
        mag_u8 = np.where(is_neg, 31 - chosen_idx, chosen_idx - 32).astype(np.uint8)
        q4 = mag_u8 & np.uint8(15)  # [B, 128]
        l2 = (mag_u8 >> np.uint8(4)) | (is_neg.astype(np.uint8) << np.uint8(1))  # [B, 128]

        q4_pairs = q4.reshape(B, 64, 2)
        q4_bytes = np.ascontiguousarray(q4_pairs[:, :, 0] | (q4_pairs[:, :, 1] << np.uint8(4)))
        l2_quads = l2.reshape(B, 32, 4)
        l2_bytes = np.ascontiguousarray(
            l2_quads[:, :, 0]
            | (l2_quads[:, :, 1] << np.uint8(2))
            | (l2_quads[:, :, 2] << np.uint8(4))
            | (l2_quads[:, :, 3] << np.uint8(6))
        )

        blk_words = np.empty((B, 24), dtype=np.uint32)
        blk_words[:, :16] = q4_bytes.view("<u4")
        blk_words[:, 16:24] = l2_bytes.view("<u4")
        words_out[r_ids, : 24 * g] = blk_words.reshape(rc, 24 * g)

        meta_padded_u16 = np.zeros((rc, 4 * ((g + 3) // 4)), dtype=np.uint16)
        meta_padded_u16[:, :g] = meta_flat.reshape(rc, g)
        words_out[r_ids, 24 * g :] = meta_padded_u16.view("<u4")

        # Least-squares per-row scale refinement matching Zig `treeSum` + `fold4`.
        num_blk = _tree_sum_128(v_flat * q_chosen).reshape(rc, g)
        den_blk = _tree_sum_128(q_chosen * q_chosen).reshape(rc, g)
        num_row = _fold4_groups(num_blk)
        den_row = _fold4_groups(den_blk)
        if not np.all(np.isfinite(num_row)):
            raise ValueError("InvalidRange: non-finite least-squares numerator in FAST6-G1")
        valid_ls = (num_row > np.float32(0.0)) & (den_row > np.float32(0.0))
        refined_sc = np.where(valid_ls, num_row / np.where(valid_ls, den_row, np.float32(1.0)), best_row_sc)
        scales_out[0, r_ids] = refined_sc

    return words_out.view(np.int32), scales_out


def decode_fast8_f32(
    weight_u8: np.ndarray,
    scales: np.ndarray,
    out_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Decode a Sushi `FAST8` (`I8-H128-B128H`) matrix directly into `[out_features, in_features]` `np.float32`."""
    w_arr = np.ascontiguousarray(weight_u8)
    if w_arr.dtype not in (np.int8, np.uint8):
        raise ValueError(f"FAST8 expects int8 or uint8 weight array, got {w_arr.dtype}")
    w_i8 = w_arr.view(np.int8)
    if out_shape is not None:
        n, k = int(out_shape[0]), int(out_shape[1])
        w_i8 = w_i8.reshape(n, k)
    else:
        if w_i8.ndim != 2:
            raise ValueError(f"FAST8 weight must be 2D when out_shape is omitted, got shape={w_i8.shape}")
        n, k = int(w_i8.shape[0]), int(w_i8.shape[1])

    if k <= 0 or k % 128 != 0:
        raise ValueError(f"FAST8 requires K > 0 and K % 128 == 0, got K={k}")
    g = k // 128

    sc_arr = np.asarray(scales, dtype=np.float32)
    if sc_arr.shape == (g, n):
        sc_ng = sc_arr.T
    elif sc_arr.shape == (n, g):
        sc_ng = sc_arr
    else:
        raise ValueError(f"FAST8 scales shape {sc_arr.shape} incompatible with (K//128={g}, N={n})")

    if n <= 16384:
        v_hat = w_i8.reshape(n, g, 128).astype(np.float32) * sc_ng[:, :, None]
        return unrotate_sm64_fwht128_f32(v_hat)
    out_f32 = np.empty((n, k), dtype=np.float32)
    w_i8_3d = w_i8.reshape(n, g, 128)
    for r0 in range(0, n, 16384):
        r1 = min(n, r0 + 16384)
        v_sub = w_i8_3d[r0:r1].astype(np.float32) * sc_ng[r0:r1, :, None]
        out_f32[r0:r1] = unrotate_sm64_fwht128_f32(v_sub)
    return out_f32


def decode_fast8(
    weight_u8: np.ndarray,
    scales: np.ndarray,
    out_shape: tuple[int, int] | None = None,
) -> mx.array:
    """Decode a Sushi `FAST8` (`I8-H128-B128H`) matrix into `[out_features, in_features]` `mx.bfloat16`."""
    w_arr = np.ascontiguousarray(weight_u8)
    n_est = int(out_shape[0]) if out_shape is not None else (int(w_arr.shape[0]) if w_arr.ndim == 2 else 0)
    if n_est <= 16384:
        return _f32_np_to_mlx_bf16(decode_fast8_f32(weight_u8, scales, out_shape=out_shape))
    # Row-chunked BF16 materialization bounds peak CPU heap on [262144, 3072] `output`/`tok_embeddings` to < 250 MiB!
    if w_arr.dtype not in (np.int8, np.uint8):
        raise ValueError(f"FAST8 expects int8 or uint8 weight array, got {w_arr.dtype}")
    w_i8 = w_arr.view(np.int8)
    if out_shape is not None:
        n, k = int(out_shape[0]), int(out_shape[1])
        w_i8 = w_i8.reshape(n, k)
    else:
        n, k = int(w_i8.shape[0]), int(w_i8.shape[1])
    if k <= 0 or k % 128 != 0:
        raise ValueError(f"FAST8 requires K > 0 and K % 128 == 0, got K={k}")
    g = k // 128
    sc_arr = np.asarray(scales, dtype=np.float32)
    if sc_arr.shape == (g, n):
        sc_ng = sc_arr.T
    elif sc_arr.shape == (n, g):
        sc_ng = sc_arr
    else:
        raise ValueError(f"FAST8 scales shape {sc_arr.shape} incompatible with (K//128={g}, N={n})")
    u16_out = np.empty((n, k), dtype=np.uint16)
    w_i8_3d = w_i8.reshape(n, g, 128)
    for r0 in range(0, n, 16384):
        r1 = min(n, r0 + 16384)
        v_sub = w_i8_3d[r0:r1].astype(np.float32) * sc_ng[r0:r1, :, None]
        u16_out[r0:r1] = f32_to_bf16_u16(unrotate_sm64_fwht128_f32(v_sub))
    return to_device(mx.view(mx.array(u16_out), mx.bfloat16))


def encode_fast8(weight_bf16: mx.array | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode a 2D `[N, K]` (`K % 128 == 0`) weight matrix into Sushi v1.11 `FAST8` wire tensors.

    Returns:
        `(weight_i8, scales_f16)` where:
        - `weight_i8`: `np.ndarray` of dtype `int8` and shape `(N, K)` (values in `[-127, 127]`)
        - `scales_f16`: `np.ndarray` of dtype `float16` and shape `(K // 128, N)`
    """
    x_f32 = _weight_to_f32_np(weight_bf16)
    n, k = x_f32.shape
    if k % 128 != 0:
        raise ValueError(f"FAST8 requires K % 128 == 0, got shape={x_f32.shape}")

    v = rotate_sm64_fwht128_f32(x_f32)  # [N, G, 128]
    peak = np.max(np.abs(v), axis=2)  # [N, G]
    with np.errstate(over="ignore"):
        raw_sc_f16 = np.maximum(peak / np.float32(127.0), _FAST8_MIN_SCALE_F32).astype(np.float16)
    sc_f16 = np.where(peak == np.float32(0.0), np.float16(0.0), raw_sc_f16)
    if not np.all(np.isfinite(sc_f16)):
        raise ValueError("InvalidRange: FAST8 float16 scale overflow")

    denom = np.where(sc_f16 == np.float16(0.0), np.float32(1.0), sc_f16.astype(np.float32))[:, :, None]
    z = v / denom
    q = np.minimum((np.abs(z) + _RNE_BIAS_F32) - _RNE_BIAS_F32, np.float32(127.0))
    codes_i8 = np.where(z < np.float32(0.0), -q, q).astype(np.int8).reshape(n, k)
    scales_gn = np.ascontiguousarray(sc_f16.T, dtype=np.float16)  # [G, N]
    return np.ascontiguousarray(codes_i8, dtype=np.int8), scales_gn


def _find_scale_tensor(scale_tensors: Mapping[str, np.ndarray], suffixes: tuple[str, ...]) -> np.ndarray | None:
    for sfx in suffixes:
        if sfx in scale_tensors:
            return np.asarray(scale_tensors[sfx])
    for key, val in scale_tensors.items():
        for sfx in suffixes:
            if sfx and (key == sfx or key.endswith(f".{sfx}")):
                return np.asarray(val)
    return None


def decode_mxfp4_scales_u8(
    scale_tensors: Mapping[str, np.ndarray],
    rows: int,
    cols: int,
) -> np.ndarray:
    """Decode Sushi `mistral5_lossless_v1` `UE8M0` scale stream (`mode` 0=raw, 1=LUT, 2=row-FoR) to `uint8[rows, cols]`."""
    total = rows * cols
    if total == 0:
        return np.zeros((rows, cols), dtype=np.uint8)

    mode_arr = _find_scale_tensor(scale_tensors, ("mode",))
    if mode_arr is None:
        mode = 0
    else:
        mode = int(mode_arr.reshape(-1)[0])

    if mode == 0:
        raw_arr = _find_scale_tensor(scale_tensors, ("raw", "weight_scale", "codes", ""))
        if raw_arr is None and len(scale_tensors) == 1:
            raw_arr = np.asarray(next(iter(scale_tensors.values())))
        if raw_arr is None:
            raise ValueError("Missing raw UE8M0 scale tensor for mode=0")
        raw_u8 = np.ascontiguousarray(raw_arr, dtype=np.uint8)
        if raw_u8.size != total:
            raise ValueError(f"Mode-0 UE8M0 scale size {raw_u8.size} != {rows}*{cols}")
        esc_idx = _find_scale_tensor(scale_tensors, ("esc_idx",))
        if esc_idx is not None and esc_idx.size != 0:
            raise ValueError("Mode-0 UE8M0 scale stream cannot have non-empty escapes")
        return raw_u8.reshape(rows, cols)

    if mode not in (1, 2):
        raise ValueError(f"Unsupported MXFP4 UE8M0 scale mode {mode}")

    codes_arr = _find_scale_tensor(scale_tensors, ("codes",))
    if codes_arr is None:
        raise ValueError(f"Missing `.codes` tensor for MXFP4 scale mode={mode}")
    codes_u8 = np.ascontiguousarray(codes_arr, dtype=np.uint8).reshape(-1)

    esc_idx_arr = _find_scale_tensor(scale_tensors, ("esc_idx",))
    esc_val_arr = _find_scale_tensor(scale_tensors, ("esc_val",))
    esc_idx = (
        np.zeros((0,), dtype=np.uint32)
        if esc_idx_arr is None
        else np.ascontiguousarray(esc_idx_arr, dtype=np.uint32).reshape(-1)
    )
    esc_val = (
        np.zeros((0,), dtype=np.uint8)
        if esc_val_arr is None
        else np.ascontiguousarray(esc_val_arr, dtype=np.uint8).reshape(-1)
    )
    if esc_idx.size != esc_val.size:
        raise ValueError(f"Mismatched escape lengths: esc_idx={esc_idx.size}, esc_val={esc_val.size}")

    if mode == 1:
        lut_arr = _find_scale_tensor(scale_tensors, ("lut", "base"))
        if lut_arr is None or lut_arr.size != 4:
            raise ValueError("Mode-1 MXFP4 scale stream requires 4-byte `.lut`")
        lut_u8 = np.ascontiguousarray(lut_arr, dtype=np.uint8).reshape(4)
        expected_bytes = (total + 3) // 4
        if codes_u8.size != expected_bytes:
            raise ValueError(f"Mode-1 `.codes` byte length {codes_u8.size} != {expected_bytes}")
        unpacked = np.empty((expected_bytes, 4), dtype=np.uint8)
        unpacked[:, 0] = codes_u8 & 3
        unpacked[:, 1] = (codes_u8 >> 2) & 3
        unpacked[:, 2] = (codes_u8 >> 4) & 3
        unpacked[:, 3] = (codes_u8 >> 6) & 3
        code_flat = unpacked.reshape(-1)[:total]
        out_flat = lut_u8[code_flat]
    else:
        base_arr = _find_scale_tensor(scale_tensors, ("row_base", "base"))
        if base_arr is None or base_arr.size != rows:
            raise ValueError(f"Mode-2 MXFP4 scale stream requires `.row_base` of length {rows}")
        row_base_u16 = np.ascontiguousarray(base_arr, dtype=np.uint8).reshape(rows).astype(np.uint16)
        quarters_c = (cols + 3) // 4
        expected_bytes = rows * quarters_c
        if codes_u8.size != expected_bytes:
            raise ValueError(f"Mode-2 `.codes` byte length {codes_u8.size} != {expected_bytes}")
        row_bytes = codes_u8.reshape(rows, quarters_c)
        unpacked = np.empty((rows, quarters_c, 4), dtype=np.uint8)
        unpacked[:, :, 0] = row_bytes & 3
        unpacked[:, :, 1] = (row_bytes >> 2) & 3
        unpacked[:, :, 2] = (row_bytes >> 4) & 3
        unpacked[:, :, 3] = (row_bytes >> 6) & 3
        code_2d = unpacked.reshape(rows, quarters_c * 4)[:, :cols]
        non_esc_sum = row_base_u16[:, None] + np.where(code_2d == 3, np.uint16(0), code_2d.astype(np.uint16))
        if np.any(non_esc_sum > 255):
            raise ValueError("BadEscape / overflow in Mode-2 row_base + code")
        out_flat = non_esc_sum.astype(np.uint8).reshape(-1)
        code_flat = code_2d.reshape(-1)

    esc_positions = np.flatnonzero(code_flat == 3)
    if esc_positions.size != esc_idx.size or not np.array_equal(esc_positions, esc_idx.astype(np.intp)):
        raise ValueError("BadEscape: MXFP4 escape index stream does not match code==3 positions")
    if esc_idx.size > 0:
        out_flat[esc_idx.astype(np.intp)] = esc_val

    if np.any(out_flat == 255):
        raise ValueError("InvalidScale: UE8M0 scale byte 255 (NaN) is forbidden")
    return out_flat.reshape(rows, cols)


def _decode_mxfp4_expert_f32(
    weight_u8: np.ndarray,
    scale_tensors: Mapping[str, np.ndarray],
    *,
    full_out_rows: int | None = None,
    active_rows: np.ndarray | None = None,
) -> np.ndarray:
    """Internal helper decoding a packed `MXFP4` expert matrix (`U8[R, K/2]`) to `float32`."""
    w_u8 = np.ascontiguousarray(weight_u8, dtype=np.uint8)
    if w_u8.ndim != 2:
        raise ValueError(f"MXFP4 weight_u8 must be 2D [R, K//2], got shape={w_u8.shape}")
    rows, k_half = int(w_u8.shape[0]), int(w_u8.shape[1])
    k = k_half * 2
    if k % 32 != 0:
        raise ValueError(f"MXFP4 inner dimension K={k} must be divisible by 32")
    cols = k // 32

    if rows == 0 or cols == 0:
        deq = np.zeros((rows, k), dtype=np.float32)
    else:
        scales_u8 = decode_mxfp4_scales_u8(scale_tensors, rows, cols)  # [R, K // 32]
        w_blocks = w_u8.reshape(rows, cols, 16)
        lo = _MXFP4_LUT_F32[w_blocks & 0x0F]
        hi = _MXFP4_LUT_F32[(w_blocks >> 4) & 0x0F]
        fp4_vals = np.stack((lo, hi), axis=-1).reshape(rows, cols, 32)
        deq = (fp4_vals * _UE8M0_LUT_F32[scales_u8][:, :, None]).reshape(rows, k)

    if full_out_rows is None and active_rows is None:
        return deq

    target_rows = int(full_out_rows) if full_out_rows is not None else rows
    if target_rows < 0:
        raise ValueError(f"full_out_rows must be non-negative, got {target_rows}")
    out = np.zeros((target_rows, k), dtype=np.float32)
    if active_rows is not None:
        act = np.asarray(active_rows, dtype=np.intp).reshape(-1)
        if act.size > rows:
            raise ValueError(f"active_rows length {act.size} exceeds stored rows {rows}")
        if act.size > 0:
            out[act] = deq[: act.size]
    else:
        keep = min(rows, target_rows)
        if keep > 0:
            out[:keep] = deq[:keep]
    return out


def decode_mxfp4_expert(
    weight_u8: np.ndarray,
    scale_tensors: dict[str, np.ndarray],
    *,
    full_out_rows: int | None = None,
    active_rows: np.ndarray | None = None,
) -> mx.array:
    """Decode a Sushi `mistral5_lossless_v1` `MXFP4` expert matrix (`w1` or `w2`) into `mx.bfloat16`.

    Supports all three UE8M0 scale compression modes (`0`=raw, `1`=LUT+escapes, `2`=row-FoR+escapes),
    empty dead experts (`H=0`), and optional scattering/zero-padding into `full_out_rows` via `active_rows`.
    """
    deq_f32 = _decode_mxfp4_expert_f32(
        weight_u8,
        scale_tensors,
        full_out_rows=full_out_rows,
        active_rows=active_rows,
    )
    return _f32_np_to_mlx_bf16(deq_f32)


_MXFP4_GPU_TABLES: dict[str, tuple[mx.array, mx.array]] = {}


def _get_mxfp4_gpu_tables() -> tuple[mx.array, mx.array]:
    """Return cached `(byte_pair_lut_f32 [256, 2], ue8m0_lut_f32 [256])` on active MLX device."""
    dev_key = str(mx.default_device())
    cached = _MXFP4_GPU_TABLES.get(dev_key)
    if cached is None:
        b_idx = np.arange(256, dtype=np.uint8)
        pairs = np.stack([_MXFP4_LUT_F32[b_idx & 0x0F], _MXFP4_LUT_F32[b_idx >> 4]], axis=-1)
        cached = (to_device(mx.array(pairs)), to_device(mx.array(_UE8M0_LUT_F32)))
        _MXFP4_GPU_TABLES[dev_key] = cached
    return cached


def _decode_mxfp4_expert_gpu_bf16(
    weight_u8: np.ndarray,
    scale_tensors: Mapping[str, np.ndarray],
) -> mx.array:
    """Fast GPU-side MXFP4 -> `mx.bfloat16` dequantization (uploads only ~1.5 MiB `uint8` + 96 KiB scales)."""
    w_u8 = np.ascontiguousarray(weight_u8, dtype=np.uint8)
    rows, half_k = int(w_u8.shape[0]), int(w_u8.shape[1])
    k = half_k * 2
    if rows == 0 or k == 0:
        return to_device(mx.zeros((rows, k), dtype=mx.bfloat16))
    cols = k // 32
    scales_u8 = decode_mxfp4_scales_u8(scale_tensors, rows, cols)
    pair_lut, ue8_lut = _get_mxfp4_gpu_tables()
    w_mx = to_device(mx.array(w_u8))
    sc_mx = mx.take(ue8_lut, to_device(mx.array(scales_u8)))
    fp4 = mx.take(pair_lut, w_mx, axis=0).reshape(rows, cols, 32)
    return (fp4 * sc_mx[:, :, None]).reshape(rows, k).astype(mx.bfloat16)


def mistral5_clamped_squared_relu(x: mx.array, clamp_scale: float = 16.0) -> mx.array:
    """Default Mistral 5 routed expert activation: `max(0, clamp * tanh(x / clamp))^2`."""
    sc = float(clamp_scale)
    c = sc * mx.tanh(x / sc)
    r = mx.maximum(c, 0.0)
    return r * r


class CompactMXFP4MoEWeights:
    """Compact RAM-resident packed `MXFP4` bank for all routed experts of one MoE layer (~1.5 GiB/layer).

    Never pre-inflates all 512 experts to BF16 (`~6 GB/layer`). Instead, `forward_topk` decodes ONLY
    the unique active experts hit by the current token batch on-the-fly so MLX reverse-mode autograd
    (`mx.grad`) flows cleanly through both `x_in` and `topk_weights`.
    """

    def __init__(
        self,
        experts: Sequence[tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]],
        *,
        latent_dim: int | None = None,
        clamp_scale: float = 16.0,
    ):
        if not experts:
            raise ValueError("CompactMXFP4MoEWeights requires at least 1 expert")
        self._experts: list[tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]] = []
        heights: list[int] = []
        inferred_latent: int | None = int(latent_dim) if latent_dim is not None else None

        for idx, (w1_u8, s1_dict, w2_u8, s2_dict) in enumerate(experts):
            w1_c = np.ascontiguousarray(w1_u8, dtype=np.uint8)
            w2_c = np.ascontiguousarray(w2_u8, dtype=np.uint8)
            if w1_c.ndim != 2 or w2_c.ndim != 2:
                raise ValueError(f"Expert {idx} weights must be 2D, got w1={w1_c.shape}, w2={w2_c.shape}")
            h_e = int(w1_c.shape[0])
            l_from_w2 = int(w2_c.shape[0])
            if h_e > 0 and int(w1_c.shape[1]) * 2 != l_from_w2:
                raise ValueError(
                    f"Expert {idx} latent mismatch: w1.shape={w1_c.shape} vs w2.shape={w2_c.shape}"
                )
            if int(w2_c.shape[1]) * 2 != h_e:
                raise ValueError(
                    f"Expert {idx} hidden mismatch: w1.shape={w1_c.shape} vs w2.shape={w2_c.shape}"
                )
            if inferred_latent is None:
                inferred_latent = l_from_w2
            elif l_from_w2 != inferred_latent:
                raise ValueError(
                    f"Expert {idx} latent dim {l_from_w2} != expected {inferred_latent}"
                )
            s1_c = {str(k): np.ascontiguousarray(v) for k, v in s1_dict.items()}
            s2_c = {str(k): np.ascontiguousarray(v) for k, v in s2_dict.items()}
            self._experts.append((w1_c, s1_c, w2_c, s2_c))
            heights.append(h_e)

        assert inferred_latent is not None
        self.num_experts: int = len(self._experts)
        self.latent_dim: int = inferred_latent
        self.clamp_scale: float = float(clamp_scale)
        self.expert_h: np.ndarray = np.array(heights, dtype=np.uint32)
        self.max_expert_hidden_dim: int = int(self.expert_h.max()) if heights else 0

    @property
    def nbytes_packed(self) -> int:
        """Total RAM footprint in bytes of all packed `uint8` weights and compressed scale streams."""
        packed_bank = getattr(self, "_packed_bank", None)
        if not self._experts and packed_bank is not None:
            return int(packed_bank.nbytes_packed)
        total = int(self.expert_h.nbytes)
        for w1_c, s1_c, w2_c, s2_c in self._experts:
            total += int(w1_c.nbytes) + int(w2_c.nbytes)
            total += sum(int(v.nbytes) for v in s1_c.values())
            total += sum(int(v.nbytes) for v in s2_c.values())
        return total

    def decode_expert_gpu(self, expert_idx: int) -> tuple[mx.array, mx.array]:
        """Fast Metal/CUDA GPU dequantization of `(w1_bf16 [H_e, L], w2_bf16 [L, H_e])` without 25 MB CPU float32 alloc."""
        e = int(expert_idx)
        if e < 0 or e >= self.num_experts:
            raise IndexError(f"expert_idx {e} out of range [0, {self.num_experts})")
        w1_u8, s1_dict, w2_u8, s2_dict = self._experts[e]
        w1_bf16 = _decode_mxfp4_expert_gpu_bf16(w1_u8, s1_dict)
        w2_bf16 = _decode_mxfp4_expert_gpu_bf16(w2_u8, s2_dict)
        return w1_bf16, w2_bf16

    def decode_expert(self, expert_idx: int) -> tuple[mx.array, mx.array]:
        """Dequantize a single routed expert `(w1_bf16 [H_e, L], w2_bf16 [L, H_e])` on demand."""
        e = int(expert_idx)
        if e < 0 or e >= self.num_experts:
            raise IndexError(f"expert_idx {e} out of range [0, {self.num_experts})")
        w1_u8, s1_dict, w2_u8, s2_dict = self._experts[e]
        w1_bf16 = decode_mxfp4_expert(w1_u8, s1_dict)
        w2_bf16 = decode_mxfp4_expert(w2_u8, s2_dict)
        return w1_bf16, w2_bf16

    def backward_topk_eager(
        self,
        x_in: mx.array,
        topk_ids: mx.array,
        topk_weights: mx.array,
        cotangent_out: mx.array,
        *,
        routed_bf16_act: bool = True,
    ) -> tuple[mx.array, mx.array]:
        """Top-level (`in_tracing() == false`) analytic backward for `forward_topk`.

        Evaluates and frees 16 active experts at a time outside `mx.vjp` so MLX never retains
        multi-expert graphs (`< 4 GiB` peak across all 512 experts!).
        """
        orig_shape = x_in.shape
        orig_dtype = x_in.dtype
        num_tokens = int(x_in.size) // self.latent_dim
        if num_tokens == 0:
            return mx.zeros_like(x_in), mx.zeros_like(topk_weights)

        ids_stopped = mx.stop_gradient(topk_ids)
        x_sg = mx.stop_gradient(x_in.reshape(num_tokens, self.latent_dim))
        w_sg = mx.stop_gradient(topk_weights.reshape(num_tokens, -1).astype(mx.float32))
        go_sg = mx.stop_gradient(cotangent_out.reshape(num_tokens, self.latent_dim).astype(mx.float32))
        mx.eval(ids_stopped, x_sg, w_sg, go_sg)

        ids_np = np.array(ids_stopped, dtype=np.int64).reshape(num_tokens, -1)
        topk = int(ids_np.shape[1])
        use_f32_matmul = orig_dtype == mx.float32
        x_proj_in = x_sg.astype(mx.float32) if use_f32_matmul else x_sg.astype(mx.bfloat16)
        w_flat = w_sg.reshape(num_tokens * topk)
        sc = float(self.clamp_scale)

        grad_x_f32 = mx.zeros((num_tokens, self.latent_dim), dtype=mx.float32)
        grad_w_flat = mx.zeros((num_tokens * topk,), dtype=mx.float32)

        step_i = 0
        use_fast_route = os.environ.get("LAYERSTREAM_FAST_ROUTING", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        if use_fast_route and ids_np.size > 0 and int(ids_np.max()) < self.num_experts and int(ids_np.min()) >= -1:
            from ..cpu_accel import moe_expert_slots_np

            expert_iter: list[tuple[int, np.ndarray, np.ndarray]] = [
                (e, t_np, s_np)
                for e, (t_np, s_np) in enumerate(moe_expert_slots_np(ids_np, self.num_experts))
                if t_np.size > 0 and int(self.expert_h[e]) > 0
            ]
        else:
            expert_iter = []
            for e_raw in np.unique(ids_np):
                e = int(e_raw)
                if e < 0 or e >= self.num_experts or int(self.expert_h[e]) == 0:
                    continue
                t_np, s_np = np.nonzero(ids_np == e)
                if t_np.size > 0:
                    expert_iter.append((e, t_np, s_np))

        for e, tok_idx_np, slot_idx_np in expert_iter:
            step_i += 1
            tok_idx_mx = to_device(mx.array(tok_idx_np.astype(np.int32)))
            flat_slot_mx = to_device(mx.array((tok_idx_np * topk + slot_idx_np).astype(np.int32)))

            w1_b, w2_b = self.decode_expert_gpu(e)
            xe_in = x_proj_in[tok_idx_mx]
            we_in = w_flat[flat_slot_mx]
            goe_in = go_sg[tok_idx_mx]

            if routed_bf16_act and not use_f32_matmul:
                u_bf16 = xe_in @ w1_b.T
                t_e = mx.tanh(u_bf16.astype(mx.float32) / sc)
                cb = mx.maximum(sc * t_e, 0.0).astype(mx.bfloat16).astype(mx.float32)
                h_bf16 = (cb * cb).astype(mx.bfloat16)
                ye = (h_bf16 @ w2_b.T).astype(mx.float32)

                gw = mx.sum(goe_in * ye, axis=-1)
                gy_bf16 = (goe_in * we_in[:, None]).astype(mx.bfloat16)
                gh_bf16 = gy_bf16 @ w2_b
                dcb = (2.0 * cb * gh_bf16.astype(mx.float32)).astype(mx.bfloat16).astype(mx.float32)
                du = mx.where(t_e > 0.0, dcb * (1.0 - t_e * t_e), 0.0).astype(mx.bfloat16)
                gx = (du @ w1_b).astype(mx.float32)
            elif use_f32_matmul:
                w1_f = w1_b.astype(mx.float32)
                w2_f = w2_b.astype(mx.float32)
                u_f32 = xe_in @ w1_f.T
                t_e = mx.tanh(u_f32 / sc)
                r_e = mx.maximum(sc * t_e, 0.0)
                ye = (r_e * r_e) @ w2_f.T
                gw = mx.sum(goe_in * ye, axis=-1)
                gh = (goe_in * we_in[:, None]) @ w2_f
                du = mx.where(t_e > 0.0, gh * (2.0 * r_e * (1.0 - t_e * t_e)), 0.0)
                gx = du @ w1_f
            else:
                u_bf16 = xe_in @ w1_b.T
                t_e = mx.tanh(u_bf16.astype(mx.float32) / sc)
                r_e = mx.maximum(sc * t_e, 0.0)
                ye = ((r_e * r_e).astype(mx.bfloat16) @ w2_b.T).astype(mx.float32)
                gw = mx.sum(goe_in * ye, axis=-1)
                gh_f32 = ((goe_in * we_in[:, None]).astype(mx.bfloat16) @ w2_b).astype(mx.float32)
                du = mx.where(t_e > 0.0, gh_f32 * (2.0 * r_e * (1.0 - t_e * t_e)), 0.0).astype(mx.bfloat16)
                gx = (du @ w1_b).astype(mx.float32)

            grad_x_f32 = grad_x_f32.at[tok_idx_mx].add(gx)
            grad_w_flat = grad_w_flat.at[flat_slot_mx].add(gw)
            if step_i % 16 == 0:
                mx.eval(grad_x_f32, grad_w_flat)
            if step_i % 64 == 0:
                mx.synchronize()
                mx.clear_cache()

        gx_out = grad_x_f32.astype(orig_dtype).reshape(orig_shape)
        gw_out = grad_w_flat.reshape(topk_weights.shape).astype(topk_weights.dtype)
        mx.eval(gx_out, gw_out)
        mx.clear_cache()
        return gx_out, gw_out

    def forward_topk(
        self,
        x_in: mx.array,
        topk_ids: mx.array,
        topk_weights: mx.array,
        *,
        activation_fn: Callable[[mx.array], mx.array] | None = None,
        routed_bf16_act: bool = False,
    ) -> mx.array:
        """Compute routed MoE weighted sum across `top_k` active experts without full-bank BF16 inflation.

        Uses an analytic custom VJP with zero nested `mx.vjp` calls so MLX never enables higher-order
        `retain_graph=true` across 512 decoded experts during `value_and_grad` / layer-wise VJP.
        """
        use_routed_bf16 = bool(routed_bf16_act) or (
            activation_fn is not None and getattr(activation_fn, "_mistral5_routed_bf16", False)
        )
        custom_act = None if use_routed_bf16 else activation_fn
        sc = float(self.clamp_scale)

        orig_shape = x_in.shape
        orig_dtype = x_in.dtype
        if x_in.ndim < 1 or int(orig_shape[-1]) != self.latent_dim:
            raise ValueError(
                f"x_in shape {orig_shape} does not end with latent_dim={self.latent_dim}"
            )

        num_tokens = int(x_in.size) // self.latent_dim
        if num_tokens == 0:
            return mx.zeros_like(x_in)

        x_2d = x_in.reshape(num_tokens, self.latent_dim)
        ids_stopped = mx.stop_gradient(topk_ids)
        mx.eval(ids_stopped)
        ids_np = np.array(ids_stopped, dtype=np.int64)
        if ids_np.ndim == 1 and num_tokens == 1:
            ids_np = ids_np.reshape(1, -1)
        else:
            ids_np = ids_np.reshape(num_tokens, -1)
        topk = int(ids_np.shape[1])

        w_2d = topk_weights.reshape(num_tokens, topk).astype(mx.float32)
        use_f32_matmul = orig_dtype == mx.float32

        dispatch_plan: list[tuple[int, mx.array, mx.array]] = []
        use_fast_route = os.environ.get("LAYERSTREAM_FAST_ROUTING", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        if ids_np.size > 0 and (int(ids_np.max()) >= self.num_experts or int(ids_np.min()) < 0):
            for e_raw in np.unique(ids_np):
                e = int(e_raw)
                if e < 0 or e >= self.num_experts:
                    raise IndexError(f"Routed expert id {e} out of range [0, {self.num_experts})")
        if use_fast_route and ids_np.size > 0:
            from ..cpu_accel import moe_expert_slots_np

            for e, (tok_idx_np, slot_idx_np) in enumerate(moe_expert_slots_np(ids_np, self.num_experts)):
                if tok_idx_np.size == 0 or int(self.expert_h[e]) == 0:
                    continue
                tok_idx_mx = to_device(mx.array(tok_idx_np.astype(np.int32)))
                flat_slot_mx = to_device(mx.array((tok_idx_np * topk + slot_idx_np).astype(np.int32)))
                dispatch_plan.append((e, tok_idx_mx, flat_slot_mx))
        else:
            for e_raw in np.unique(ids_np):
                e = int(e_raw)
                if int(self.expert_h[e]) == 0:
                    continue
                tok_idx_np, slot_idx_np = np.nonzero(ids_np == e)
                if tok_idx_np.size == 0:
                    continue
                tok_idx_mx = to_device(mx.array(tok_idx_np.astype(np.int32)))
                flat_slot_mx = to_device(mx.array((tok_idx_np * topk + slot_idx_np).astype(np.int32)))
                dispatch_plan.append((e, tok_idx_mx, flat_slot_mx))

        if not dispatch_plan:
            zero_2d = (x_2d * 0.0 + mx.sum(w_2d) * 0.0).astype(orig_dtype)
            return zero_2d.reshape(orig_shape)

        latent_dim = self.latent_dim
        decode_expert_fn = self.decode_expert_gpu

        def _fwd_expert_analytic(
            xe_in: mx.array,
            we_in: mx.array,
            w1_b: mx.array,
            w2_b: mx.array,
        ) -> mx.array:
            if custom_act is not None:
                if use_f32_matmul:
                    h = custom_act(xe_in @ w1_b.astype(mx.float32).T)
                    ye = h.astype(mx.float32) @ w2_b.astype(mx.float32).T
                else:
                    h = custom_act(xe_in @ w1_b.T)
                    ye = (h.astype(mx.bfloat16) @ w2_b.T).astype(mx.float32)
                return ye * we_in[:, None]

            if use_routed_bf16 and not use_f32_matmul:
                u_bf16 = xe_in @ w1_b.T
                t_e = mx.tanh(u_bf16.astype(mx.float32) / sc)
                cb = mx.maximum(sc * t_e, 0.0).astype(mx.bfloat16).astype(mx.float32)
                h_bf16 = (cb * cb).astype(mx.bfloat16)
                ye = (h_bf16 @ w2_b.T).astype(mx.float32)
                return ye * we_in[:, None]

            if use_f32_matmul:
                u_f32 = xe_in @ w1_b.astype(mx.float32).T
                r_e = mx.maximum(sc * mx.tanh(u_f32 / sc), 0.0)
                ye = (r_e * r_e) @ w2_b.astype(mx.float32).T
            else:
                u_bf16 = xe_in @ w1_b.T
                r_e = mx.maximum(sc * mx.tanh(u_bf16.astype(mx.float32) / sc), 0.0)
                ye = ((r_e * r_e).astype(mx.bfloat16) @ w2_b.T).astype(mx.float32)
            return ye * we_in[:, None]

        def _bwd_expert_analytic(
            xe_in: mx.array,
            we_in: mx.array,
            goe_in: mx.array,
            w1_b: mx.array,
            w2_b: mx.array,
        ) -> tuple[mx.array, mx.array]:
            if custom_act is not None:
                # Fallback only for synthetic unit tests supplying arbitrary non-Mistral5 lambdas (<= 8 experts)
                def _local_fn(xe: mx.array, we: mx.array) -> mx.array:
                    return _fwd_expert_analytic(xe, we, w1_b, w2_b)

                _, (gx_c, gw_c) = mx.vjp(_local_fn, [xe_in, we_in], [goe_in])
                return gx_c.astype(mx.float32), gw_c.astype(mx.float32)

            if use_routed_bf16 and not use_f32_matmul:
                u_bf16 = xe_in @ w1_b.T
                t_e = mx.tanh(u_bf16.astype(mx.float32) / sc)
                c_pos = mx.maximum(sc * t_e, 0.0)
                cb = c_pos.astype(mx.bfloat16).astype(mx.float32)
                h_bf16 = (cb * cb).astype(mx.bfloat16)
                ye = (h_bf16 @ w2_b.T).astype(mx.float32)

                gw = mx.sum(goe_in * ye, axis=-1)
                gy_bf16 = (goe_in * we_in[:, None]).astype(mx.bfloat16)
                gh_bf16 = gy_bf16 @ w2_b
                dcb = (2.0 * cb * gh_bf16.astype(mx.float32)).astype(mx.bfloat16).astype(mx.float32)
                du = mx.where(t_e > 0.0, dcb * (1.0 - t_e * t_e), 0.0).astype(mx.bfloat16)
                gx = (du @ w1_b).astype(mx.float32)
                return gx, gw

            if use_f32_matmul:
                w1_f = w1_b.astype(mx.float32)
                w2_f = w2_b.astype(mx.float32)
                u_f32 = xe_in @ w1_f.T
                t_e = mx.tanh(u_f32 / sc)
                r_e = mx.maximum(sc * t_e, 0.0)
                h_f32 = r_e * r_e
                ye = h_f32 @ w2_f.T

                gw = mx.sum(goe_in * ye, axis=-1)
                gy = goe_in * we_in[:, None]
                gh = gy @ w2_f
                du = mx.where(t_e > 0.0, gh * (2.0 * r_e * (1.0 - t_e * t_e)), 0.0)
                gx = du @ w1_f
                return gx, gw

            u_bf16 = xe_in @ w1_b.T
            t_e = mx.tanh(u_bf16.astype(mx.float32) / sc)
            r_e = mx.maximum(sc * t_e, 0.0)
            h_bf16 = (r_e * r_e).astype(mx.bfloat16)
            ye = (h_bf16 @ w2_b.T).astype(mx.float32)

            gw = mx.sum(goe_in * ye, axis=-1)
            gy_bf16 = (goe_in * we_in[:, None]).astype(mx.bfloat16)
            gh_f32 = (gy_bf16 @ w2_b).astype(mx.float32)
            du = mx.where(t_e > 0.0, gh_f32 * (2.0 * r_e * (1.0 - t_e * t_e)), 0.0).astype(mx.bfloat16)
            gx = (du @ w1_b).astype(mx.float32)
            return gx, gw

        @mx.custom_function
        def _routed_moe_fn(x_arg: mx.array, w_arg: mx.array) -> mx.array:
            x_sg = mx.stop_gradient(x_arg.astype(mx.float32))
            w_sg = mx.stop_gradient(w_arg.astype(mx.float32))
            mx.eval(x_sg, w_sg)
            x_leaf = to_device(mx.array(np.array(x_sg, dtype=np.float32)))
            w_flat_local = to_device(mx.array(np.array(w_sg, dtype=np.float32))).reshape(num_tokens * topk)
            x_proj_in = x_leaf if use_f32_matmul else x_leaf.astype(mx.bfloat16)

            out_f32 = mx.zeros((num_tokens, latent_dim), dtype=mx.float32)
            for step_i, (e, tok_idx_mx, flat_slot_mx) in enumerate(dispatch_plan, 1):
                w1_bf16, w2_bf16 = decode_expert_fn(e)
                weighted_y = _fwd_expert_analytic(
                    x_proj_in[tok_idx_mx],
                    w_flat_local[flat_slot_mx],
                    w1_bf16,
                    w2_bf16,
                )
                out_f32 = out_f32.at[tok_idx_mx].add(weighted_y)
                if step_i % 16 == 0:
                    mx.eval(out_f32)
                if step_i % 64 == 0:
                    mx.synchronize()
                    mx.clear_cache()
            res = out_f32.astype(orig_dtype)
            mx.eval(res)
            mx.clear_cache()
            return res

        @_routed_moe_fn.vjp
        def _routed_moe_vjp(primals: Any, cotangent: mx.array, output: mx.array) -> tuple[mx.array, mx.array]:
            del output
            x_arg, w_arg = primals
            x_sg = mx.stop_gradient(x_arg.astype(mx.float32))
            w_sg = mx.stop_gradient(w_arg.astype(mx.float32))
            go_sg = mx.stop_gradient(cotangent.astype(mx.float32))
            mx.eval(x_sg, w_sg, go_sg)
            x_leaf = to_device(mx.array(np.array(x_sg, dtype=np.float32)))
            w_flat_local = to_device(mx.array(np.array(w_sg, dtype=np.float32))).reshape(num_tokens * topk)
            go_2d = to_device(mx.array(np.array(go_sg, dtype=np.float32)))
            x_proj_in = x_leaf if use_f32_matmul else x_leaf.astype(mx.bfloat16)

            grad_x_f32 = mx.zeros((num_tokens, latent_dim), dtype=mx.float32)
            grad_w_flat = mx.zeros((num_tokens * topk,), dtype=mx.float32)

            for step_i, (e, tok_idx_mx, flat_slot_mx) in enumerate(dispatch_plan, 1):
                w1_bf16, w2_bf16 = decode_expert_fn(e)
                gx_e, gw_e = _bwd_expert_analytic(
                    x_proj_in[tok_idx_mx],
                    w_flat_local[flat_slot_mx],
                    go_2d[tok_idx_mx],
                    w1_bf16,
                    w2_bf16,
                )
                grad_x_f32 = grad_x_f32.at[tok_idx_mx].add(gx_e)
                grad_w_flat = grad_w_flat.at[flat_slot_mx].add(gw_e)
                if step_i % 16 == 0:
                    mx.eval(grad_x_f32, grad_w_flat)
                if step_i % 64 == 0:
                    mx.clear_cache()

            gx_out = grad_x_f32.astype(x_arg.dtype)
            gw_out = grad_w_flat.reshape(w_arg.shape).astype(w_arg.dtype)
            mx.eval(gx_out, gw_out)
            mx.clear_cache()
            return gx_out, gw_out

        return _routed_moe_fn(x_2d, w_2d).reshape(orig_shape)


def _pread_exact(fd: int, offset: int, nbytes: int) -> bytearray:
    buf = bytearray(nbytes)
    if nbytes == 0:
        return buf
    mv = memoryview(buf)
    pos = 0
    if not hasattr(os, "pread"):
        os.lseek(fd, offset, os.SEEK_SET)
    while pos < nbytes:
        rem = nbytes - pos
        chunk = (
            os.pread(fd, rem, offset + pos)
            if hasattr(os, "pread")
            else os.read(fd, min(rem, 8 << 20))
        )
        if not chunk:
            raise EOFError(f"Unexpected EOF at offset={offset + pos} (wanted {nbytes} bytes)")
        mv[pos : pos + len(chunk)] = chunk
        pos += len(chunk)
    return buf


def _parse_hybrid_moe_sublayer_map(pattern: str) -> dict[int, int]:
    """Map non-mixer identifiers (`ffn_sublayer` and `block_idx` fallback) to Megatron `mixer_sublayer` for MoE blocks."""
    ffn_to_mixer: dict[int, int] = {}
    block_to_mixer: dict[int, int] = {}
    block_idx = -1
    cur_mixer = 0
    for sub_idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            block_idx += 1
            cur_mixer = sub_idx
        elif ch == "E":
            ffn_to_mixer[sub_idx] = cur_mixer
            block_to_mixer[block_idx] = cur_mixer
    # ffn_sublayer never collides with mixer_sublayer; block_idx is only used when not itself a mixer_sublayer.
    merged = dict(block_to_mixer)
    merged.update(ffn_to_mixer)
    return merged


class Mistral5PackLoader:
    """Lazy header-only per-tensor reader for Sushi v1.11 `mistral5_lossless_v1` packs."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir).expanduser().resolve()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Mistral5 pack directory does not exist: {self.model_dir}")

        params_path = self.model_dir / "params.json"
        if params_path.is_file():
            self.params: dict[str, Any] = json.loads(params_path.read_text(encoding="utf-8"))
        elif (self.model_dir / "config.json").is_file():
            self.params = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        else:
            self.params = {}

        self.pack_meta: dict[str, Any] = dict(self.params.get("sushi_mistral5_pack") or {})

        idx_path = self.model_dir / "consolidated.safetensors.index.json"
        if not idx_path.is_file():
            idx_path = self.model_dir / "model.safetensors.index.json"

        self._header_cache: dict[str, tuple[dict[str, Any], int]] = {}
        if idx_path.is_file():
            raw_idx = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = dict(raw_idx["weight_map"])
        else:
            self.weight_map = {}
            for sf in sorted(self.model_dir.glob("*.safetensors")):
                hdr, base_off = read_safetensors_header(sf)
                self._header_cache[sf.name] = (hdr, base_off)
                for key in hdr:
                    if key != "__metadata__":
                        self.weight_map[key] = sf.name

    def has_tensor(self, key: str) -> bool:
        return key in self.weight_map

    def _shard_header(self, shard_name: str) -> tuple[Path, dict[str, Any], int]:
        shard_path = self.model_dir / shard_name
        cached = self._header_cache.get(shard_name)
        if cached is None:
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing safetensors shard {shard_path}")
            cached = read_safetensors_header(shard_path)
            self._header_cache[shard_name] = cached
        return shard_path, cached[0], cached[1]

    def tensor_meta(self, key: str) -> tuple[Path, dict[str, Any], int]:
        if key not in self.weight_map:
            raise KeyError(f"Tensor {key!r} not found in {self.model_dir}")
        shard_path, hdr, base_off = self._shard_header(self.weight_map[key])
        if key not in hdr:
            raise KeyError(f"Tensor {key!r} listed in index but missing from {shard_path.name} header")
        return shard_path, hdr[key], base_off

    def load_raw_numpy(self, key: str) -> tuple[np.ndarray, str]:
        """Read a single tensor's exact raw byte range into a compact NumPy array without reading the rest of the shard."""
        shard_path, meta, base_off = self.tensor_meta(key)
        dt_str = str(meta["dtype"])
        np_dt = SAFETENSORS_RAW_DTYPE_MAP.get(dt_str)
        if np_dt is None:
            raise ValueError(f"Unsupported safetensors dtype {dt_str!r} for {key!r}")
        shape = tuple(int(x) for x in meta["shape"])
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        fd = os.open(shard_path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            buf = _pread_exact(fd, base_off + off0, off1 - off0)
        finally:
            os.close(fd)
        arr = np.frombuffer(buf, dtype=np_dt).reshape(shape)
        return arr, dt_str

    def load_bf16(self, key: str, *, as_f32: bool = False) -> mx.array:
        """Load a single tensor as `mx.bfloat16` (or `mx.float32` when `as_f32=True`)."""
        if key not in self.weight_map:
            raise KeyError(f"Tensor {key!r} not found in {self.model_dir}")
        _, meta, _ = self.tensor_meta(key)
        dt_str = str(meta["dtype"])

        # If caller asked for `{prefix}.weight` on a FAST6-G1 / FAST8 linear weight, decode cleanly.
        if key.endswith(".weight") and dt_str in ("I32", "I8"):
            stem = key[: -len(".weight")]
            if f"{stem}.scales" in self.weight_map:
                decoded = self.load_linear_bf16(stem)
                return decoded.astype(mx.float32) if as_f32 else decoded

        arr, _ = self.load_raw_numpy(key)
        if dt_str == "BF16":
            if as_f32:
                return to_device(mx.array(bf16_u16_to_f32(arr), dtype=mx.float32))
            return to_device(mx.view(mx.array(np.ascontiguousarray(arr, dtype=np.uint16)), mx.bfloat16))
        if dt_str == "F32":
            if as_f32:
                return to_device(mx.array(np.ascontiguousarray(arr, dtype=np.float32), dtype=mx.float32))
            return _f32_np_to_mlx_bf16(arr)
        if dt_str == "F16":
            out = to_device(mx.array(np.ascontiguousarray(arr, dtype=np.float16)))
            return out.astype(mx.float32 if as_f32 else mx.bfloat16)
        raise ValueError(f"load_bf16 does not support raw integer dtype {dt_str!r} for {key!r}")

    def detect_linear_codec(self, prefix: str) -> str:
        """Detect linear storage codec (`'fast6_g1'`, `'fast8'`, `'bf16'`, `'f32'`, or `'f16'`) for `{prefix}`."""
        stem = prefix[: -len(".weight")] if (not self.has_tensor(f"{prefix}.weight") and prefix.endswith(".weight")) else prefix
        w_key = f"{stem}.weight"
        s_key = f"{stem}.scales"
        _, w_meta, _ = self.tensor_meta(w_key)
        w_dt = str(w_meta["dtype"])
        w_shape = tuple(int(x) for x in w_meta["shape"])
        if len(w_shape) != 2:
            raise ValueError(f"Linear weight {w_key!r} must be 2D, got shape={w_shape}")

        if self.has_tensor(s_key):
            _, s_meta, _ = self.tensor_meta(s_key)
            s_dt = str(s_meta["dtype"])
            s_shape = tuple(int(x) for x in s_meta["shape"])
            if w_dt == "I32" or (s_dt == "F32" and s_shape in ((1, w_shape[0]), (w_shape[0],))):
                return "fast6_g1"
            if w_dt == "I8" or (s_dt == "F16" and len(s_shape) == 2 and s_shape[1] == w_shape[0]):
                return "fast8"
            # Fallback by byte ratio per row: FAST6-G1 uses < 0.80 bytes/elem while FAST8 uses 1.0 byte/elem.
            k_from_f8 = s_shape[0] * 128 if len(s_shape) == 2 else 0
            if k_from_f8 == w_shape[1]:
                return "fast8"
            return "fast6_g1"

        if w_dt == "BF16":
            return "bf16"
        if w_dt == "F32":
            return "f32"
        if w_dt == "F16":
            return "f16"
        raise ValueError(f"Cannot determine linear codec for {w_key!r} (dtype={w_dt!r}, has_scales=False)")

    def load_linear_f32(self, prefix: str) -> np.ndarray:
        """Auto-detect `{prefix}` as `FAST6-G1`, `FAST8`, or raw `BF16`/`F32`/`F16` and return `[out, in]` `np.float32`."""
        stem = prefix[: -len(".weight")] if (not self.has_tensor(f"{prefix}.weight") and prefix.endswith(".weight")) else prefix
        codec = self.detect_linear_codec(stem)
        w_key = f"{stem}.weight"
        s_key = f"{stem}.scales"
        if codec == "fast6_g1":
            w_arr, _ = self.load_raw_numpy(w_key)
            s_arr, _ = self.load_raw_numpy(s_key)
            return decode_fast6_g1_f32(w_arr, s_arr)
        if codec == "fast8":
            w_arr, _ = self.load_raw_numpy(w_key)
            s_arr, _ = self.load_raw_numpy(s_key)
            return decode_fast8_f32(w_arr, s_arr)
        arr, dt_str = self.load_raw_numpy(w_key)
        dt_str = str(dt_str)
        if dt_str == "BF16":
            return bf16_u16_to_f32(arr)
        if dt_str in ("F32", "F16"):
            return np.ascontiguousarray(arr, dtype=np.float32)
        raise ValueError(f"load_linear_f32 does not support dtype {dt_str!r} for {w_key!r}")

    def load_linear_bf16(self, prefix: str) -> mx.array:
        """Auto-detect `{prefix}` as `FAST6-G1`, `FAST8`, or raw `BF16`/`F32`/`F16` and return `[out, in]` `mx.bfloat16`."""
        stem = prefix[: -len(".weight")] if (not self.has_tensor(f"{prefix}.weight") and prefix.endswith(".weight")) else prefix
        codec = self.detect_linear_codec(stem)
        w_key = f"{stem}.weight"
        s_key = f"{stem}.scales"
        if codec == "fast6_g1":
            w_arr, _ = self.load_raw_numpy(w_key)
            s_arr, _ = self.load_raw_numpy(s_key)
            return decode_fast6_g1(w_arr, s_arr)
        if codec == "fast8":
            w_arr, _ = self.load_raw_numpy(w_key)
            s_arr, _ = self.load_raw_numpy(s_key)
            return decode_fast8(w_arr, s_arr)
        return self.load_bf16(w_key, as_f32=False)

    def _resolve_expert_prefix(self, layer_idx: int) -> str:
        direct = f"layers.{layer_idx}.experts"
        if self.has_tensor(f"{direct}.0.w1.weight") or self.has_tensor(f"{direct}.expert_h"):
            return direct
        pattern = str(self.params.get("hybrid_layer_pattern") or "")
        if pattern:
            remap = _parse_hybrid_moe_sublayer_map(pattern)
            if layer_idx in remap:
                mapped = f"layers.{remap[layer_idx]}.experts"
                if self.has_tensor(f"{mapped}.0.w1.weight") or self.has_tensor(f"{mapped}.expert_h"):
                    return mapped
        raise KeyError(f"No routed MoE experts found for layer_idx={layer_idx} in {self.model_dir}")

    def load_moe_experts(self, layer_idx: int, *, prefix: str | None = None) -> CompactMXFP4MoEWeights:
        """Load all routed `MXFP4` experts of `layer_idx` in compact packed `uint8` form (~1.5 GiB/MoE layer)."""
        exp_prefix = prefix if prefix is not None else self._resolve_expert_prefix(int(layer_idx))
        moe_cfg = self.params.get("moe") or {}
        if self.has_tensor(f"{exp_prefix}.expert_h"):
            eh_arr, _ = self.load_raw_numpy(f"{exp_prefix}.expert_h")
            num_experts = int(eh_arr.size)
        elif "num_experts" in moe_cfg:
            num_experts = int(moe_cfg["num_experts"])
        else:
            num_experts = 0
            while self.has_tensor(f"{exp_prefix}.{num_experts}.w1.weight"):
                num_experts += 1
        if num_experts <= 0:
            raise KeyError(f"No experts found under prefix {exp_prefix!r}")

        clamp_scale = float(self.params.get("squared_relu_tanh_clamp_scale", 16.0))
        latent_dim = int(moe_cfg["expert_latent_dim"]) if "expert_latent_dim" in moe_cfg else None

        # Group open descriptors per shard so loading 6,144 tensors from one shard uses 1 file descriptor!
        open_fds: dict[str, tuple[int, dict[str, Any], int]] = {}
        try:
            def _read_key(k: str) -> np.ndarray:
                sh_name = self.weight_map[k]
                entry = open_fds.get(sh_name)
                if entry is None:
                    sh_path, hdr, base_off = self._shard_header(sh_name)
                    fd = os.open(sh_path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
                    entry = (fd, hdr, base_off)
                    open_fds[sh_name] = entry
                fd, hdr, base_off = entry
                meta = hdr[k]
                np_dt = SAFETENSORS_RAW_DTYPE_MAP[str(meta["dtype"])]
                shape = tuple(int(x) for x in meta["shape"])
                off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                buf = _pread_exact(fd, base_off + off0, off1 - off0)
                return np.frombuffer(buf, dtype=np_dt).reshape(shape)

            def _read_scale_dict(sc_prefix: str) -> dict[str, np.ndarray]:
                out: dict[str, np.ndarray] = {}
                mode_key = f"{sc_prefix}.mode"
                if self.has_tensor(mode_key):
                    mode_arr = _read_key(mode_key)
                    out["mode"] = mode_arr
                    mode_val = int(mode_arr.reshape(-1)[0])
                    if mode_val == 0:
                        out["raw"] = _read_key(sc_prefix)
                    elif mode_val == 1:
                        out["lut"] = _read_key(f"{sc_prefix}.lut")
                        out["codes"] = _read_key(f"{sc_prefix}.codes")
                        out["esc_idx"] = _read_key(f"{sc_prefix}.esc_idx")
                        out["esc_val"] = _read_key(f"{sc_prefix}.esc_val")
                    elif mode_val == 2:
                        out["row_base"] = _read_key(f"{sc_prefix}.row_base")
                        out["codes"] = _read_key(f"{sc_prefix}.codes")
                        out["esc_idx"] = _read_key(f"{sc_prefix}.esc_idx")
                        out["esc_val"] = _read_key(f"{sc_prefix}.esc_val")
                    else:
                        raise ValueError(f"Unsupported MXFP4 scale mode {mode_val} at {sc_prefix}")
                elif self.has_tensor(sc_prefix):
                    out["mode"] = np.array([0], dtype=np.uint8)
                    out["raw"] = _read_key(sc_prefix)
                else:
                    raise KeyError(f"Missing MXFP4 scale stream {sc_prefix!r}")
                return out

            experts_list: list[tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]] = []
            for e in range(num_experts):
                ep = f"{exp_prefix}.{e}"
                w1_u8 = _read_key(f"{ep}.w1.weight")
                s1_dict = _read_scale_dict(f"{ep}.w1.weight_scale")
                w2_u8 = _read_key(f"{ep}.w2.weight")
                s2_dict = _read_scale_dict(f"{ep}.w2.weight_scale")
                experts_list.append((w1_u8, s1_dict, w2_u8, s2_dict))
        finally:
            for fd, _, _ in open_fds.values():
                os.close(fd)

        return CompactMXFP4MoEWeights(
            experts_list,
            latent_dim=latent_dim,
            clamp_scale=clamp_scale,
        )


__all__ = [
    "CompactMXFP4MoEWeights",
    "Mistral5PackLoader",
    "decode_fast6_g1",
    "decode_fast6_g1_f32",
    "decode_fast8",
    "decode_fast8_f32",
    "decode_mxfp4_expert",
    "decode_mxfp4_scales_u8",
    "encode_fast6_g1",
    "encode_fast8",
    "k_from_words",
    "mistral5_clamped_squared_relu",
    "words_for_k",
]
