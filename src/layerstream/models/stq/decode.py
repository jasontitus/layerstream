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


# ---- decode kernel ----
_DECODE_SRC = r"""
    uint idx = thread_position_in_grid.x;
    uint K = TK * 16, NO = TN * 16;
    if (idx >= K * NO) return;
    uint row = idx / NO, col = idx % NO;
    uint r = row % 16, c = col % 16;
    uint i = ((c % 8) * 4 + (r % 8) / 2) * 8 + (r % 2) + (r / 8) * 2 + (c / 8) * 4;
    uint src = PAIR ? (i | 1u) : i;
    uint end = ((src + 1) * N) >> 4;
    uint ring_bits = 16 * N;
    uint start = (end + ring_bits - 16) % ring_bits;
    uint q = start / 16, rsh = 16 - (start % 16);
    uint base = ((row / 16) * TN + (col / 16)) * N;
    uint a = (uint)(ushort)packed[base + (q ^ 1u)];
    uint b = (uint)(ushort)packed[base + (((q + 1) % N) ^ 1u)];
    uint code = (((a << 16) | b) >> rsh) & 0xFFFFu;
    uint sel = PAIR ? ((i & 1u) * 65536u) : 0u;
    out[idx] = lut[code + sel];
"""
_KERNEL = None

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
            name="stq_decode_dense",
            input_names=["packed", "lut"],
            output_names=["out"],
            source=_DECODE_SRC,
        )
    return _KERNEL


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


def decode(packed: mx.array, dec: StqDecode) -> mx.array:
    """M [in, out] fp16 (the decoded trellis in the rotated basis) from packed int16/uint16 [in/16, out/16, n]."""
    if packed.ndim != 3 or packed.dtype not in (mx.int16, mx.uint16):
        raise ValueError("STQ trellis must be int16/uint16 [in/16, out/16, n]")
    tk, tn, n = packed.shape
    check_rate(n)
    total = tk * 16 * tn * 16
    backend = decode_backend()
    if backend == "ops":
        return decode_ops(packed, dec)
    if backend == "cuda":
        (m,) = _cuda_kernel()(
            inputs=[packed, lut(dec, n), mx.array([tk, tn, n], dtype=mx.uint32)],
            template=[("PAIR", bool(dec.is_pair))],
            grid=(total, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(tk * 16, tn * 16)],
            output_dtypes=[mx.float16],
        )
        return m
    (m,) = _kernel()(
        inputs=[packed, lut(dec, n)],
        template=[("TK", tk), ("TN", tn), ("N", n), ("PAIR", bool(dec.is_pair))],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(tk * 16, tn * 16)],
        output_dtypes=[mx.float16],
        stream=mx.gpu,
    )  # Metal kernel; bit-exact, so pinned even when the
    # default device is the CPU (the CPU-stream parity diagnostic)
    return m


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
