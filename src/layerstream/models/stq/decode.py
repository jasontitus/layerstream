"""STQ trellis decode for sushi's DeepSeek-V4.1 STQ packs, in MLX (Metal; CUDA or array ops elsewhere), bit-exact with
the PyTorch spec (`dsv41/stq.py` at the dsv41-wide SOURCE_SHA256, itself bit-exact with sushi's host decode).

STQ is EXL3's trellis with new codebooks and a general rate n (halfwords per 256-weight tile, even, 16..128). Weight t's
16-bit codeword is the ring window ending at bit ((t+1)*n) >> 4 of the tile's n-halfword ring; a window w<16 masks it
to its low w bits; the codebook maps the codeword to fp16 ("halfSumScaled": the two f16 halves of a masked u32 are added
in f32, rounded to f16, times 4096 in f32, rounded to f16):
- spec1 / std1 (tabled hash-mask): v = hss((cw * mult) & mask), (mult, mask) = the table row of the bank's rate;
- pair1: ring slots 2j and 2j+1 both decode from the codeword of slot 2j+1: p = cw * mult, w[2j] = hss(p & mask0),
  w[2j+1] = hss(rotl32(p, rot) & mask1).
The decode is a 65536 (hash-mask) or 2x65536 (pair1) fp16 LUT indexed by the raw codeword (the window mask is folded
into the LUT) plus a per-weight ring-window extraction in a Metal kernel (one thread per weight); off Apple GPUs the
same extraction runs as array ops (decode_ops) or, with STQ_DECODE=cuda, as a CUDA kernel (decode_backend()).

The tables are copied from dsv41/stq.py (our own code); no sushi source is copied.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache

import mlx.core as mx
import numpy as np

_M32 = 0xFFFFFFFF
HSS_SCALE = 4096

PAIR1_W16_V1 = {  # n: (mult, rot, mask0, mask1)
    24: (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),
    26: (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),
    28: (0x7AA2BE15, 3, 0x8ED78C13, 0x8ECE8C03),
    30: (0x7B229E11, 3, 0x8ED78C13, 0x8ECE8C03),
    32: (0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),
    34: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
    36: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
    38: (0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE),
    40: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
    42: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    44: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    46: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    48: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    50: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    52: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    54: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    56: (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),
    58: (0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),
    60: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
    62: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
    64: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
}
_W15 = [
    (0x84D1CF89, 0x8FE08947),
    (0x84C1CF49, 0x8FE48A47),
    (0x84D1CFE9, 0x8FE08A47),
    (0x84D1CFC9, 0x8FF08B67),
    (0x84C1CF49, 0x8FE08B47),
    (0x84C1CF99, 0x8FA08B66),
    (0x862C1D37, 0x8FF28C50),
    (0x84641FB7, 0x8FA08C40),
    (0x846C1FA7, 0x8FE08C80),
    (0x844C1FD7, 0x8FFE8C98),
    (0x846C1FA7, 0x8FFE8D10),
    (0x845C1F77, 0x8FFA8E10),
    (0x843C1FA7, 0x8FFE8E40),
    (0x843C1FA7, 0x8FFE8E40),
    (0x842C1FC7, 0x8FFF8F00),
    (0x843C1FB7, 0x8FFE8F10),
    (0x84181FB5, 0x8FE08F80),
    (0x84081F75, 0x8FFA8F72),
    (0x84081F75, 0x8FD68FD0),
    (0x84241F27, 0x8FFC8FC0),
    (0x84081F73, 0x8FE08F80),
    (0x84081F75, 0x8FBE8FF0),
    (0x3FED4CEF, 0x8FE08FE0),
    (0x3FED4CEF, 0x8FC18FF2),
    (0x3FED4CEF, 0x8FF08FF0),
    (0x3FED4CEF, 0x8FE28FF0),
    (0x3FED4CEF, 0x8FE08FE0),
    (0x80081B7B, 0x8FF08FC8),
    (0x80081B7B, 0x8FF48FC0),
    (0x400036CB, 0x8F448FFF),
    (0x400036CB, 0x8FE48FFF),
    (0x400036CB, 0x8F448FF9),
    (0x8000387B, 0x8FE08FF7),
    (0x8000387B, 0x8FC08FEE),
    (0x80003779, 0x8FE88FFE),
    (0x80003779, 0x8FC88FFC),
    (0x80003779, 0x8FCA8FFC),
    (0x80003779, 0x8FCC8FFE),
    (0x80003879, 0x8FFC8FEF),
    (0x50003851, 0x8FF98FFF),
    (0xD0003751, 0x8FF98FFF),
    (0x50003851, 0x8FF98FF6),
    (0xD0003931, 0x8FF98FFF),
    (0xD0003931, 0x8FF98FFA),
    (0xD0003931, 0x8FF48FFA),
    (0x300031B1, 0x8FFB8FFC),
    (0x300031B1, 0x8FFA8FFE),
    (0x300031B1, 0x8FFB8FFC),
    (0xC00031F1, 0x8FFE8FFA),
    (0x400031F1, 0x8FFE8FFE),
    (0x400031F1, 0x8FFE8FFE),
    (0x40003931, 0x8FFC8FFC),
    (0x40003931, 0x8FFC8FFC),
    (0x40003931, 0x8FF88FFE),
    (0x40003931, 0x8FF88FFC),
    (0x80003811, 0x8FFC8FFC),
    (0x80003811, 0x8FFC8FFC),
]
_W16 = [
    (0x862D1C19, 0x8FEE8C30),
    (0x862D1D37, 0x8FEE8C30),
    (0x862D1D37, 0x8FFE8C10),
    (0x842F1F37, 0x8FFC8D10),
    (0x840F1F67, 0x8FFC8D10),
    (0x844F1F77, 0x8FFE8D40),
    (0x840D1F37, 0x8FFE8E10),
    (0x84091F33, 0x8FE88E00),
    (0x844D1F77, 0x8FE08E00),
    (0x843C1FA7, 0x8FFE8E40),
    (0x844C1F7F, 0x8FFC8F02),
    (0x841C1FB9, 0x8FE88F04),
    (0x842C1FC7, 0x8FFE8FD0),
    (0x83FC1FA3, 0x8FFE8FD0),
    (0x83FC1FA3, 0x8FFE8FC1),
    (0x83FC1FA3, 0x8FFE8FD0),
    (0x83FC1FA3, 0x8FEE8FC0),
    (0x84061F77, 0x8FD08F80),
    (0x84081F6F, 0x8FFE8FC0),
    (0x84081F25, 0x8FFE8FE0),
    (0x83F81F6F, 0x8FF48FC0),
]
SPEC1_W15 = {16 + 2 * i: r for i, r in enumerate(_W15)}
SPEC1_W16 = {24 + 2 * i: r for i, r in enumerate(_W16)}
STD1 = {n: (0x840C1F37, 0x8FFE8FD0) for n in range(24, 65, 2)}


@dataclass(frozen=True)
class Table:
    name: str
    codebook: str
    window: int | None  # pair1 decodes only at its window; hash-mask tables at any window 8..16
    digest: str
    rows: dict


TABLES = {
    t.name: t
    for t in (
        Table("pair1-w16-v1", "pair1", 16, "c089b4eb", PAIR1_W16_V1),
        Table("spec1-w15", "spec1", None, "37f72431", SPEC1_W15),
        Table("spec1-w16", "spec1", None, "753ffa03", SPEC1_W16),
        Table("std1", "std1", None, "c5dba171", STD1),
    )
}


def table_digest(t: Table) -> str:
    """sha256 over `<n>,<8-hex field>...\\n` per row in ascending n; first 8 hex digits (sushi digestOf)."""
    h = hashlib.sha256()
    for n in sorted(t.rows):
        h.update((str(n) + "".join(f",{v:08x}" for v in t.rows[n]) + "\n").encode())
    return h.hexdigest()[:8]


@dataclass(frozen=True)
class StqDecode:
    codebook: str
    window: int
    table: str

    @classmethod
    def from_block(cls, block: dict) -> "StqDecode":
        if block.get("format") != "stq":
            raise ValueError(f"not an STQ quant block: {block!r}")
        cb, win = block["codebook"], int(block.get("window", 16))
        t = TABLES.get(block.get("codebook_table"))
        if t is None:
            raise ValueError(f"unknown codebook table {block.get('codebook_table')!r}")
        if block.get("codebook_digest") != t.digest or table_digest(t) != t.digest:
            raise ValueError(
                f"codebook digest {block.get('codebook_digest')!r} != {t.digest} for {t.name}"
            )
        if t.codebook != cb:
            raise ValueError(f"table {t.name} is for {t.codebook}, block names {cb}")
        if not 8 <= win <= 16 or (t.window is not None and t.window != win):
            raise ValueError(f"table {t.name} cannot decode at window {win}")
        return cls(cb, win, t.name)

    def row(self, n: int):
        r = TABLES[self.table].rows.get(n)
        if r is None:
            raise ValueError(f"table {self.table} has no row for n={n}")
        return r

    @property
    def is_pair(self) -> bool:
        return self.codebook == "pair1"


def quant_from_config(config_path: str, which: str) -> StqDecode:
    with open(config_path) as f:
        return StqDecode.from_block(json.load(f)[which])


def check_rate(n: int):
    if n % 2 or not 16 <= n <= 128:
        raise ValueError(f"STQ rate needs an even n in 16..128 halfwords per tile, got {n}")


# ---- LUT (numpy, exact integer + IEEE float steps of the spec) ----
def _hss(u32: np.ndarray) -> np.ndarray:
    lo = (u32 & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = ((u32 >> 16) & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    s = (lo + hi).astype(np.float16)
    return (s.astype(np.float32) * np.float32(HSS_SCALE)).astype(np.float16)


@lru_cache(maxsize=None)
def lut_numpy(dec: StqDecode, n: int) -> np.ndarray:
    """fp16 [65536] (hash-mask) or [131072] (pair1: the w[2j] table, then the w[2j+1] table), by raw codeword."""
    check_rate(n)
    cw = np.arange(65536, dtype=np.uint64) & np.uint64((1 << dec.window) - 1)
    if dec.is_pair:
        mult, rot, m0, m1 = dec.row(n)
        p = (cw * np.uint64(mult)) & np.uint64(_M32)
        w0 = _hss(p & np.uint64(m0))
        rotl = ((p << np.uint64(rot)) | (p >> np.uint64(32 - rot))) & np.uint64(_M32)
        w1 = _hss(rotl & np.uint64(m1))
        return np.concatenate([w0, w1])
    mult, mask = dec.row(n)
    return _hss(((cw * np.uint64(mult)) & np.uint64(_M32)) & np.uint64(mask))


@lru_cache(maxsize=None)
def lut(dec: StqDecode, n: int) -> mx.array:
    return mx.array(lut_numpy(dec, n))


# ---- Metal decode & fused STQ-GEMM kernels ----
_METAL_COMMON_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline half stq_hss(uint u) {
    float lo = float(as_type<half>(ushort(u & 0xFFFFu)));
    float hi = float(as_type<half>(ushort(u >> 16)));
    half s = half(lo + hi);
    return half(float(s) * 4096.0f);
}

inline half stq_decode_elem(
    const threadgroup ushort* s_pack,
    uint r,
    uint c,
    uint N,
    uint WIN_MASK,
    uint MULT,
    uint ROT,
    uint MASK0,
    uint MASK1,
    bool is_pair
) {
    uint i = ((c & 7u) * 4u + ((r & 7u) >> 1)) * 8u + (r & 1u) + ((r >> 3) * 2u) + ((c >> 3) * 4u);
    uint src = is_pair ? (i | 1u) : i;
    uint end = ((src + 1u) * N) >> 4;
    uint ring_bits = 16u * N;
    uint start = end + ring_bits - 16u;
    if (start >= ring_bits) start -= ring_bits;
    uint q = start >> 4;
    uint rsh = 16u - (start & 15u);
    uint q1 = q + 1u;
    if (q1 >= N) q1 -= N;
    uint a = (uint)s_pack[q ^ 1u];
    uint b = (uint)s_pack[q1 ^ 1u];
    uint code = (((a << 16) | b) >> rsh) & WIN_MASK;
    uint p = code * MULT;
    uint u = is_pair ? ((i & 1u) ? (((p << ROT) | (p >> (32u - ROT))) & MASK1) : (p & MASK0))
                     : (p & MASK0);
    return stq_hss(u);
}
"""

# 64 threads per 16x16 tile: coalesced TG SRAM load (256 B), inline ALU codebook
# (eliminates 128-256 KiB random DRAM LUT gathers), strided TN_OFF/TN_FULL
# indexing (eliminates contiguous slice copies), and half4/float4 vector stores.
_DECODE_SRC = r"""
    uint TN = params[0];
    uint TN_FULL = params[1];
    uint TN_OFF = params[2];
    uint N = params[3];
    uint WIN_MASK = params[4];
    uint MULT = params[5];
    uint ROT = params[6];
    uint MASK0 = params[7];
    uint MASK1 = params[8];

    uint tid = thread_position_in_threadgroup.x; // 0..63
    uint tg_id = threadgroup_position_in_grid.x;
    uint t_row = tg_id / TN;
    uint t_col = tg_id - t_row * TN;

    threadgroup ushort s_pack[128];
    uint tile_base = (t_row * TN_FULL + (TN_OFF + t_col)) * N;
    for (uint k = tid; k < N; k += 64u) {
        s_pack[k] = (ushort)packed[tile_base + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r = tid >> 2;          // 0..15
    uint c0 = (tid & 3u) << 2;  // 0, 4, 8, 12
    half v0 = stq_decode_elem(s_pack, r, c0 + 0u, N, WIN_MASK, MULT, ROT, MASK0, MASK1, PAIR);
    half v1 = stq_decode_elem(s_pack, r, c0 + 1u, N, WIN_MASK, MULT, ROT, MASK0, MASK1, PAIR);
    half v2 = stq_decode_elem(s_pack, r, c0 + 2u, N, WIN_MASK, MULT, ROT, MASK0, MASK1, PAIR);
    half v3 = stq_decode_elem(s_pack, r, c0 + 3u, N, WIN_MASK, MULT, ROT, MASK0, MASK1, PAIR);

    uint out_idx = (t_row * 16u + r) * (TN * 16u) + (t_col * 16u + c0);
    device T_OUT* dst = out + out_idx;
    if (sizeof(T_OUT) == 2) {
        *((device half4*)dst) = half4(v0, v1, v2, v3);
    } else {
        *((device float4*)dst) = float4(float(v0), float(v1), float(v2), float(v3));
    }
"""

# Fused STQ-decode + simdgroup_float8x8 MMA (Forward & Transpose).
# Streams compressed 4-bit STQ tiles directly through 6656 B TG SRAM (< 8 KiB
# Apple7/8 occupancy cliff) with zero intermediate weight buffer in DRAM.
_STQ_MM_SRC = r"""
    uint M = params[0];
    uint TK = params[1];
    uint TN = params[2];
    uint N_RATE = params[3];
    uint WIN_MASK = params[4];
    uint MULT = params[5];
    uint ROT = params[6];
    uint MASK0 = params[7];
    uint MASK1 = params[8];

    uint K_DIM = TK * 16u;
    uint N_DIM = TN * 16u;
    uint OUT_COLS = TRANSPOSE ? K_DIM : N_DIM;
    uint IN_COLS  = TRANSPOSE ? N_DIM : K_DIM;
    uint T_OUT_TILES = TRANSPOSE ? TK : TN;
    uint T_RED_TILES = TRANSPOSE ? TN : TK;

    uint tid = thread_position_in_threadgroup.x; // 0..127
    uint sg_id = simdgroup_index_in_threadgroup; // 0..3
    uint m0 = threadgroup_position_in_grid.y * 32u;
    uint t_out0 = threadgroup_position_in_grid.x * 2u;
    uint col0 = t_out0 * 16u;

    threadgroup ushort s_pack[2][128];
    threadgroup half s_X[32][16];
    threadgroup half s_W[16][32];
    threadgroup float s_out[32][32];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 16u;
    bool has_t1 = (t_out0 + 1u) < T_OUT_TILES;

    for (uint t_red = 0u; t_red < T_RED_TILES; ++t_red) {
        if (tid < N_RATE) {
            uint idx0 = TRANSPOSE ? ((t_out0 * TN + t_red) * N_RATE + tid)
                                  : ((t_red * TN + t_out0) * N_RATE + tid);
            s_pack[0][tid] = (ushort)packed[idx0];
            if (has_t1) {
                uint idx1 = TRANSPOSE ? (((t_out0 + 1u) * TN + t_red) * N_RATE + tid)
                                      : ((t_red * TN + (t_out0 + 1u)) * N_RATE + tid);
                s_pack[1][tid] = (ushort)packed[idx1];
            }
        }

        uint x_col_base = t_red * 16u;
        uint xr = tid >> 2;          // 0..31
        uint xc = (tid & 3u) << 2;   // 0, 4, 8, 12
        uint gm = m0 + xr;
        if (gm < M) {
            const device half* xp = X + gm * IN_COLS + x_col_base + xc;
            half4 xv = *((const device half4*)xp);
            s_X[xr][xc + 0u] = xv.x;
            s_X[xr][xc + 1u] = xv.y;
            s_X[xr][xc + 2u] = xv.z;
            s_X[xr][xc + 3u] = xv.w;
        } else {
            s_X[xr][xc + 0u] = 0.0h;
            s_X[xr][xc + 1u] = 0.0h;
            s_X[xr][xc + 2u] = 0.0h;
            s_X[xr][xc + 3u] = 0.0h;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint r0 = tid >> 4;          // 0..7
        uint c0 = tid & 15u;         // 0..15
        uint r1 = r0 + 8u;           // 8..15

        half w00 = stq_decode_elem(s_pack[0], r0, c0, N_RATE, WIN_MASK, MULT, ROT, MASK0, MASK1, PAIR);
        half w01 = stq_decode_elem(s_pack[0], r1, c0, N_RATE, WIN_MASK, MULT, ROT, MASK0, MASK1, PAIR);
        if (TRANSPOSE) {
            s_W[c0][r0] = w00;
            s_W[c0][r1] = w01;
        } else {
            s_W[r0][c0] = w00;
            s_W[r1][c0] = w01;
        }

        if (has_t1) {
            half w10 = stq_decode_elem(s_pack[1], r0, c0, N_RATE, WIN_MASK, MULT, ROT, MASK0, MASK1, PAIR);
            half w11 = stq_decode_elem(s_pack[1], r1, c0, N_RATE, WIN_MASK, MULT, ROT, MASK0, MASK1, PAIR);
            if (TRANSPOSE) {
                s_W[c0][16u + r0] = w10;
                s_W[c0][16u + r1] = w11;
            } else {
                s_W[r0][16u + c0] = w10;
                s_W[r1][16u + c0] = w11;
            }
        } else {
            if (TRANSPOSE) {
                s_W[c0][16u + r0] = 0.0h;
                s_W[c0][16u + r1] = 0.0h;
            } else {
                s_W[r0][16u + c0] = 0.0h;
                s_W[r1][16u + c0] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &s_X[sg_m + 0u][kk], 16u);
            simdgroup_load(a1, &s_X[sg_m + 8u][kk], 16u);
            simdgroup_load(b0, &s_W[kk][sg_n + 0u], 32u);
            simdgroup_load(b1, &s_W[kk][sg_n + 8u], 32u);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &s_out[sg_m + 0u][sg_n + 0u], 32u);
    simdgroup_store(acc01, &s_out[sg_m + 0u][sg_n + 8u], 32u);
    simdgroup_store(acc10, &s_out[sg_m + 8u][sg_n + 0u], 32u);
    simdgroup_store(acc11, &s_out[sg_m + 8u][sg_n + 8u], 32u);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint orow = tid >> 2;          // 0..31
    uint ocol = (tid & 3u) << 3;   // 0, 8, 16, 24
    uint gm = m0 + orow;
    if (gm < M) {
        device float* yp = Y + gm * OUT_COLS + col0 + ocol;
        if (col0 + ocol + 7u < OUT_COLS) {
            *((device float4*)(yp + 0u)) = float4(
                s_out[orow][ocol + 0u], s_out[orow][ocol + 1u],
                s_out[orow][ocol + 2u], s_out[orow][ocol + 3u]
            );
            *((device float4*)(yp + 4u)) = float4(
                s_out[orow][ocol + 4u], s_out[orow][ocol + 5u],
                s_out[orow][ocol + 6u], s_out[orow][ocol + 7u]
            );
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                if (col0 + ocol + j < OUT_COLS) {
                    yp[j] = s_out[orow][ocol + j];
                }
            }
        }
    }
"""
_KERNEL = None
_MM_KERNEL = None

# The same per-weight ring-window extraction for MLX's CUDA backend (mx.fast.cuda_kernel: one thread per weight).
_DECODE_CUDA_SRC = r"""
    unsigned int idx = (unsigned int)cooperative_groups::this_grid().thread_rank();
    unsigned int TK = dims[0], TN = dims[1], N = dims[2];  // runtime, not template: one compile per PAIR, not per shape
    unsigned int K = TK * 16, NO = TN * 16;
    if (idx >= K * NO) return;
    unsigned int row = idx / NO, col = idx % NO;
    unsigned int r = row % 16, c = col % 16;
    unsigned int i = ((c % 8) * 4 + (r % 8) / 2) * 8 + (r % 2) + (r / 8) * 2 + (c / 8) * 4;
    unsigned int src = PAIR ? (i | 1u) : i;
    unsigned int end = ((src + 1) * N) >> 4;
    unsigned int ring_bits = 16 * N;
    unsigned int start = (end + ring_bits - 16) % ring_bits;
    unsigned int q = start / 16, rsh = 16 - (start % 16);
    unsigned int base = ((row / 16) * TN + (col / 16)) * N;
    unsigned int a = (unsigned int)(unsigned short)packed[base + (q ^ 1u)];
    unsigned int b = (unsigned int)(unsigned short)packed[base + (((q + 1) % N) ^ 1u)];
    unsigned int code = (((a << 16) | b) >> rsh) & 0xFFFFu;
    unsigned int sel = PAIR ? ((i & 1u) * 65536u) : 0u;
    out[idx] = lut[code + sel];
"""
_CUDA_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="stq_decode_vec4_alu",
            input_names=["packed", "params"],
            output_names=["out"],
            header=_METAL_COMMON_HEADER,
            source=_DECODE_SRC,
        )
    return _KERNEL


def _mm_kernel():
    global _MM_KERNEL
    if _MM_KERNEL is None:
        _MM_KERNEL = mx.fast.metal_kernel(
            name="stq_mm_fused",
            input_names=["X", "packed", "params"],
            output_names=["Y"],
            header=_METAL_COMMON_HEADER,
            source=_STQ_MM_SRC,
        )
    return _MM_KERNEL


@lru_cache(maxsize=256)
def _decode_params(tn: int, tn_full: int, tn_off: int, n: int, dec: StqDecode) -> mx.array:
    row = dec.row(n)
    if dec.is_pair:
        mult, rot, mask0, mask1 = row
    else:
        mult, mask0 = row
        rot, mask1 = 1, 0
    win_mask = (1 << dec.window) - 1
    return mx.array([tn, tn_full, tn_off, n, win_mask, mult, rot, mask0, mask1], dtype=mx.uint32)


@lru_cache(maxsize=256)
def _mm_params(m: int, tk: int, tn: int, n: int, dec: StqDecode) -> mx.array:
    row = dec.row(n)
    if dec.is_pair:
        mult, rot, mask0, mask1 = row
    else:
        mult, mask0 = row
        rot, mask1 = 1, 0
    win_mask = (1 << dec.window) - 1
    return mx.array([m, tk, tn, n, win_mask, mult, rot, mask0, mask1], dtype=mx.uint32)


def _cuda_kernel():
    global _CUDA_KERNEL
    if _CUDA_KERNEL is None:
        _CUDA_KERNEL = mx.fast.cuda_kernel(
            name="stq_decode_dense",
            input_names=["packed", "lut", "dims"],
            output_names=["out"],
            source=_DECODE_CUDA_SRC,
        )
    return _CUDA_KERNEL


def decode_backend() -> str:
    """'metal' on Apple GPUs (the kernel every Mac result was made with); 'cuda' on CUDA hosts (the kernel's shape is a
    runtime argument, so it compiles once per pair/hash mode; bit-exact on all spec fixtures on an RTX 4090); 'ops'
    (array ops, bit-exact on any backend) elsewhere or when STQ_DECODE=ops."""
    if mx.metal.is_available():
        return "metal"
    env = os.environ.get("STQ_DECODE")
    if env in ("ops", "cuda"):
        return env
    return "cuda" if (hasattr(mx, "cuda") and mx.cuda.is_available()) else "ops"


@lru_cache(maxsize=None)
def _ring_tables(n: int, pair: bool):
    """Per in-tile position (r, c), flattened r-major: the two ring halfwords a weight's codeword spans, the right
    shift that extracts it, and its LUT bank (pair1's odd slot reads the second table). Same index math as the kernels."""
    r = np.arange(16, dtype=np.int64)[:, None]
    c = np.arange(16, dtype=np.int64)[None, :]
    i = ((c % 8) * 4 + (r % 8) // 2) * 8 + (r % 2) + (r // 8) * 2 + (c // 8) * 4
    src = (i | 1) if pair else i
    end = ((src + 1) * n) >> 4
    start = (end + 16 * n - 16) % (16 * n)
    q, rsh = start // 16, 16 - start % 16
    sel = (i & 1) * 65536 if pair else np.zeros_like(i)
    u32 = lambda x: mx.array(np.ascontiguousarray(x).reshape(-1).astype(np.uint32))  # noqa: E731
    return u32(q ^ 1), u32(((q + 1) % n) ^ 1), u32(rsh), u32(sel)


def decode_ops(packed: mx.array, dec: StqDecode, max_elems: int = 1 << 24) -> mx.array:
    """decode() with MLX array ops only (no custom kernel): any backend. Tile rows go in chunks of <= max_elems weights
    so the uint32 temporaries stay small."""
    tk, tn, n = packed.shape
    ia, ib, rsh, sel = _ring_tables(n, bool(dec.is_pair))
    table = lut(dec, n)
    p = mx.view(packed, mx.uint16) if packed.dtype == mx.int16 else packed
    step = max(1, max_elems // (tn * 256))
    out = []
    for t0 in range(0, tk, step):
        blk = p[t0 : t0 + step].astype(mx.uint32)  # [tk', tn, n]
        a = mx.take(blk, ia, axis=2)  # [tk', tn, 256]
        b = mx.take(blk, ib, axis=2)
        code = mx.bitwise_and(mx.right_shift(mx.bitwise_or(mx.left_shift(a, 16), b), rsh), 0xFFFF)
        v = mx.take(table, code + sel)  # fp16 [tk', tn, 256]
        out.append(v.reshape(-1, tn, 16, 16).transpose(0, 2, 1, 3).reshape(-1, tn * 16))
    return out[0] if len(out) == 1 else mx.concatenate(out, axis=0)


def decode(
    packed: mx.array,
    dec: StqDecode,
    *,
    tn_off: int = 0,
    tn_count: int | None = None,
    out_dtype=mx.float16,
) -> mx.array:
    """M [in, out] fp16/fp32 (the decoded trellis in the rotated basis) from packed int16/uint16 [in/16, out/16, n]."""
    if packed.ndim != 3 or packed.dtype not in (mx.int16, mx.uint16):
        raise ValueError("STQ trellis must be int16/uint16 [in/16, out/16, n]")
    if out_dtype not in (mx.float16, mx.float32):
        raise ValueError(f"STQ decode out_dtype must be float16 or float32, got {out_dtype}")
    tk, tn_full, n = packed.shape
    check_rate(n)
    tn = tn_full - tn_off if tn_count is None else tn_count
    if tn_off < 0 or tn <= 0 or tn_off + tn > tn_full:
        raise ValueError(f"Invalid STQ tile slice tn_off={tn_off}, tn_count={tn} for tn_full={tn_full}")
    backend = decode_backend()
    if backend == "ops":
        src = packed if (tn_off == 0 and tn == tn_full) else packed[:, tn_off : tn_off + tn, :]
        m = decode_ops(src, dec)
        return m if out_dtype == mx.float16 else m.astype(out_dtype)
    if backend == "cuda":
        src = packed if (tn_off == 0 and tn == tn_full) else packed[:, tn_off : tn_off + tn, :]
        total = tk * 16 * tn * 16
        (m,) = _cuda_kernel()(
            inputs=[src, lut(dec, n), mx.array([tk, tn, n], dtype=mx.uint32)],
            template=[("PAIR", bool(dec.is_pair))],
            grid=(total, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(tk * 16, tn * 16)],
            output_dtypes=[mx.float16],
        )
        return m if out_dtype == mx.float16 else m.astype(out_dtype)
    params = _decode_params(tn, tn_full, tn_off, n, dec)
    (m,) = _kernel()(
        inputs=[packed, params],
        template=[("PAIR", bool(dec.is_pair)), ("T_OUT", out_dtype)],
        grid=(tk * tn * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(tk * 16, tn * 16)],
        output_dtypes=[out_dtype],
        stream=mx.gpu,
    )  # Metal kernel; bit-exact, so pinned even when the
    # default device is the CPU (the CPU-stream parity diagnostic)
    return m


def stq_mm(x: mx.array, packed: mx.array, dec: StqDecode, *, transpose: bool = False) -> mx.array:
    """Fused STQ-decode + GEMM in fp32 accumulation (fp16 inputs/weights) on Metal; falls back to decode+matmul elsewhere."""
    if packed.ndim != 3 or packed.dtype not in (mx.int16, mx.uint16):
        raise ValueError("STQ trellis must be int16/uint16 [in/16, out/16, n]")
    tk, tn, n = packed.shape
    check_rate(n)
    orig_shape = x.shape
    in_cols = orig_shape[-1]
    expected_in = (tn * 16) if transpose else (tk * 16)
    if in_cols != expected_in:
        raise ValueError(f"STQ matmul input dim {in_cols} != expected {expected_in} (transpose={transpose})")
    if decode_backend() != "metal":
        w = decode(packed, dec, out_dtype=mx.float32)
        return x.astype(mx.float32) @ (w.T if transpose else w)
    m_rows = x.size // in_cols
    out_cols = (tk * 16) if transpose else (tn * 16)
    if m_rows == 0:
        return mx.zeros((*orig_shape[:-1], out_cols), dtype=mx.float32)
    x2d = x.reshape(m_rows, in_cols).astype(mx.float16)
    out_tiles = tk if transpose else tn
    gx = ((out_tiles + 1) // 2) * 128
    gy = (m_rows + 31) // 32
    params = _mm_params(m_rows, tk, tn, n, dec)
    (y,) = _mm_kernel()(
        inputs=[x2d, packed, params],
        template=[("PAIR", bool(dec.is_pair)), ("TRANSPOSE", bool(transpose))],
        grid=(gx, gy, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_rows, out_cols)],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )
    return y.reshape(*orig_shape[:-1], out_cols)


# ---- Hadamard (normalized Sylvester H128 on 128-blocks of the last axis), fp32 ----
@lru_cache(maxsize=None)
def _h128(dtype=mx.float32) -> mx.array:
    h = np.ones((1, 1), dtype=np.float64)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return mx.array((h / math.sqrt(128)).astype(np.float32)).astype(dtype)


def hadamard128(x: mx.array) -> mx.array:
    s = x.shape
    if s[-1] % 128:
        raise ValueError("hadamard128 needs a last axis that is a multiple of 128")
    return (x.reshape(*s[:-1], s[-1] // 128, 128) @ _h128(x.dtype)).reshape(s)
