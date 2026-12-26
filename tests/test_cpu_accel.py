"""Zero-GPU unit, IEEE-754 0-bit-diff RNE, thread-safety, and SME2/AMX parity tests for `layerstream.cpu_accel`."""

from __future__ import annotations

import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from layerstream.cpu_accel import (
    BoundaryCachePrefetcher,
    cblas_lora_dw_accum_np,
    compile_cpu_accel,
    moe_counting_sort_prep_np,
    moe_expert_slots_np,
    neon_bf16_u16_to_f32,
    neon_dequantize_to_bf16_u16,
    neon_f32_to_bf16_u16,
    warm_file_pagecache,
)
from layerstream.quant_cache import (
    PackedBoundaryCache,
    dequantize_activation_block,
    quantize_activation_block,
)
from layerstream.shards import bf16_u16_to_f32, f32_to_bf16_u16


def test_compile_and_bf16_rne_zero_bit_diff_extremes():
    dylib = compile_cpu_accel()
    if sys.platform == "darwin":
        assert dylib is not None and dylib.is_file()

    # Construct exhaustive edge cases: ties-to-even, ties-to-odd, max finite -> +Inf, subnormals, -0.0, +/-Inf, +/-NaNs
    special_u32 = np.array(
        [
            0x00000000,  # +0.0
            0x80000000,  # -0.0
            0x3F808000,  # exact tie with even LSB (0) -> rounds down to 0x3F80
            0x3F818000,  # exact tie with odd LSB (1)  -> rounds up to 0x3F82
            0x3F807FFF,  # just below tie -> 0x3F80
            0x3F808001,  # just above tie -> 0x3F81
            0x7F7FFFFF,  # max finite float32 -> rounds to +Inf (0x7F80)
            0xFF7FFFFF,  # min finite float32 -> rounds to -Inf (0xFF80)
            0x7F800000,  # +Inf
            0xFF800000,  # -Inf
            0x7FC00001,  # +qNaN -> canonical 0x7FC0
            0xFFC00123,  # -qNaN -> canonical 0x7FC0
            0x7F800001,  # +sNaN -> canonical 0x7FC0
            0x00000001,  # smallest subnormal
        ],
        dtype=np.uint32,
    )
    special_f32 = special_u32.view(np.float32)

    rng = np.random.default_rng(20261219)
    # > 524,288 elements exercises multi-threaded GCD dispatch_apply + unaligned tail
    big_f32 = (rng.standard_normal(600_013) * 1000.0).astype(np.float32)
    combined = np.concatenate([special_f32, big_f32])

    ref_u16 = f32_to_bf16_u16(combined)
    got_u16 = neon_f32_to_bf16_u16(combined)
    assert np.array_equal(got_u16, ref_u16), f"First mismatch at {np.where(got_u16 != ref_u16)[0][:5]}"

    ref_back = bf16_u16_to_f32(ref_u16)
    got_back = neon_bf16_u16_to_f32(ref_u16)
    assert np.array_equal(got_back.view(np.uint32), ref_back.view(np.uint32))


@pytest.mark.parametrize("mode", ["fp8", "int4", "bf16"])
@pytest.mark.parametrize("shape", [(17, 4, 66), (515, 4, 130)])
def test_neon_dequantize_to_bf16_zero_bit_diff(mode: str, shape: tuple[int, ...]):
    """Verify NEON direct-to-BF16 unpacker matches Python FP32-bounce path with 0 differing bits."""
    rng = np.random.default_rng(42 + len(mode) + shape[0])
    arr = (rng.standard_normal(shape) * 45.0).astype(np.float32)
    arr[0, 0, 0] = 0.0
    raw, meta = quantize_activation_block(arr, mode=mode, group_size=32)

    ref_u16 = (
        np.frombuffer(raw, dtype=np.uint16, count=int(np.prod(shape))).reshape(shape)
        if mode == "bf16"
        else f32_to_bf16_u16(dequantize_activation_block(raw, meta))
    )
    got_u16 = neon_dequantize_to_bf16_u16(raw, meta)
    assert got_u16.shape == shape
    assert np.array_equal(got_u16, ref_u16), f"Bit mismatch in mode={mode} shape={shape}"

    # Also test legacy fp16 scale_dtype branch
    if mode in ("fp8", "int4"):
        ng = int(meta["num_groups"])
        gs = int(meta["group_size"])
        sc_f16 = (np.abs(rng.standard_normal(ng)) * 0.5 + 1e-3).astype(np.float16)
        if mode == "fp8":
            q_bytes = raw[ng * 2 :]
            raw16 = sc_f16.view(np.uint16).tobytes() + q_bytes
        else:
            zr_f16 = (rng.standard_normal(ng) * 0.2).astype(np.float16)
            p_bytes = raw[ng * 4 :]
            raw16 = sc_f16.view(np.uint16).tobytes() + zr_f16.view(np.uint16).tobytes() + p_bytes
        meta16 = {**meta, "scale_dtype": "fp16", "group_size": gs}
        ref16 = f32_to_bf16_u16(dequantize_activation_block(raw16, meta16))
        got16 = neon_dequantize_to_bf16_u16(raw16, meta16)
        assert np.array_equal(got16, ref16)


def test_packed_boundary_cache_threadsafe_neon_prefetch(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LAYERSTREAM_NEON_CODEC", "1")
    rng = np.random.default_rng(777)
    cache = PackedBoundaryCache(
        tmp_path / "lscache",
        binding={"model": "unit", "boundary": 20},
        cache_dtype="int4",
        group_size=32,
        stem_ram_cache_gb=0.01,
    )
    keys = [f"row_{i:03d}" for i in range(12)]
    refs: dict[str, np.ndarray] = {}
    for k in keys:
        x = (rng.standard_normal((41, 4, 64)) * 3.0).astype(np.float32)
        cache.put(k, x, flush=False)
        raw, meta = quantize_activation_block(x, mode="int4", group_size=32)
        refs[k] = f32_to_bf16_u16(dequantize_activation_block(raw, meta))
    cache.flush_index()

    with BoundaryCachePrefetcher(cache, keys) as pf:
        for k in keys:
            got = pf.next_u16(k)
            assert np.array_equal(got, refs[k])

    # Concurrent multi-thread stress over L1 cache & mmap table
    def _worker(idx: int) -> bool:
        for j in range(24):
            kk = keys[(idx + j) % len(keys)]
            if not np.array_equal(cache.get_bf16_u16(kk), refs[kk]):
                return False
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(_worker, range(4)))


def test_moe_counting_sort_routers_exact_parity():
    rng = np.random.default_rng(384)
    for n_exp in (64, 384, 1200):  # 1200 tests heap allocation fallback > 1024
        idx = rng.integers(-2, n_exp, size=(317, 6), dtype=np.int32)

        # 1. QMM _prep_indices parity
        se, tok_of, order, inv_order, valid = moe_counting_sort_prep_np(idx, n_exp)
        ref_valid = idx >= 0
        ref_flat = np.where(ref_valid, idx, 0).astype(np.uint32).reshape(-1)
        ref_order = np.argsort(ref_flat, kind="stable").astype(np.uint32)
        ref_inv = np.empty_like(ref_order)
        ref_inv[ref_order] = np.arange(ref_flat.size, dtype=np.uint32)
        assert np.array_equal(valid, ref_valid)
        assert np.array_equal(order, ref_order)
        assert np.array_equal(inv_order, ref_inv)
        assert np.array_equal(se, ref_flat[ref_order])
        assert np.array_equal(tok_of, ref_order // 6)

        # 2. STQ expert_slots parity
        slots = moe_expert_slots_np(idx, n_exp)
        t, j = np.nonzero(idx >= 0)
        e = idx[t, j]
        lex = np.lexsort((t, e))
        e_s, t_s, j_s = e[lex], t[lex], j[lex]
        b = np.searchsorted(e_s, np.arange(n_exp + 1))
        for k in range(n_exp):
            assert np.array_equal(slots[k][0], t_s[b[k] : b[k + 1]])
            assert np.array_equal(slots[k][1], j_s[b[k] : b[k + 1]])

    # Out-of-bounds expert ID must fail closed
    bad = np.array([[0, 64]], dtype=np.int32)
    with pytest.raises(ValueError):
        moe_counting_sort_prep_np(bad, 64)
    with pytest.raises(ValueError):
        moe_expert_slots_np(bad, 64)


def test_sme2_cblas_lora_dw_accum_and_pagecache_warm(tmp_path: Path):
    rng = np.random.default_rng(909)
    c_len, d_in, d_out, rank = 513, 256, 192, 16
    scale = 2.0
    a = (rng.standard_normal((d_in, rank)) * 0.05).astype(np.float32)
    b = (rng.standard_normal((rank, d_out)) * 0.05).astype(np.float32)
    x = (rng.standard_normal((c_len, d_in)) * 0.8).astype(np.float32)
    dy = (rng.standard_normal((c_len, d_out)) * 0.4).astype(np.float32)

    u = x @ a
    dy_b = dy @ b.T
    da_acc = np.zeros((d_in, rank), dtype=np.float32)
    db_acc = np.zeros((rank, d_out), dtype=np.float32)

    # Accumulate across two unequal chunks and verify exact match to full FP64 outer product
    for c0, c1 in ((0, 200), (200, c_len)):
        cblas_lora_dw_accum_np(x[c0:c1], u[c0:c1], dy[c0:c1], dy_b[c0:c1], scale, da_acc, db_acc)

    ref_da = (scale * (x.astype(np.float64).T @ dy_b.astype(np.float64))).astype(np.float32)
    ref_db = (scale * (u.astype(np.float64).T @ dy.astype(np.float64))).astype(np.float32)
    assert np.max(np.abs(da_acc - ref_da)) / max(1e-6, float(np.max(np.abs(ref_da)))) < 1e-5
    assert np.max(np.abs(db_acc - ref_db)) / max(1e-6, float(np.max(np.abs(ref_db)))) < 1e-5

    f_path = tmp_path / "dummy_shard.bin"
    f_path.write_bytes(struct.pack("<65536B", *([42] * 65536)))
    assert warm_file_pagecache(f_path) == 0
    # Directories and missing files must return negative error codes cleanly (Fixes HIGH-1)
    assert warm_file_pagecache(tmp_path) < 0
    assert warm_file_pagecache(tmp_path / "nonexistent.bin") < 0


def test_audit_hardening_bounds_unaligned_and_mach_probe():
    """Fixes CRITICAL-2, CRITICAL-3, HIGH-3, LOW-1, LOW-3: Validate malformed inputs, odd offsets, and Mach VM probe."""
    from layerstream.cpu_accel import fast_host_memory_gb

    if sys.platform == "darwin":
        probe = fast_host_memory_gb()
        assert probe is not None
        avail_gb, comp_gb = probe
        assert avail_gb > 0.1 and comp_gb >= 0.0

    # Odd-offset unaligned memoryview slicing (`[1:]`) must decode 0-bit-diff without C11 alignment UB (LOW-1)
    rng = np.random.default_rng(515)
    arr = (rng.standard_normal((9, 4, 33)) * 12.0).astype(np.float32)
    for mode in ("fp8", "int4", "bf16"):
        raw, meta = quantize_activation_block(arr, mode=mode, group_size=32)
        padded = b"\xFF" + raw
        odd_mv = memoryview(padded)[1:]
        got = neon_dequantize_to_bf16_u16(odd_mv, meta)
        ref = (
            np.frombuffer(raw, dtype=np.uint16, count=int(np.prod(arr.shape))).reshape(arr.shape)
            if mode == "bf16"
            else f32_to_bf16_u16(dequantize_activation_block(raw, meta))
        )
        assert np.array_equal(got, ref)

    # Negative / truncated metadata must fail closed with ValueError (CRITICAL-3)
    with pytest.raises(ValueError):
        neon_dequantize_to_bf16_u16(b"0" * 64, {"mode": "fp8", "shape": [10, 1], "group_size": 1, "num_groups": -1})
    with pytest.raises(ValueError):
        neon_dequantize_to_bf16_u16(b"0" * 64, {"mode": "int4", "shape": [-2, 4], "group_size": 32, "num_groups": 1})

    # Wrong dtype / non-contiguous / read-only / aliased accumulators must fail closed (CRITICAL-2)
    x = np.ones((8, 16), dtype=np.float32)
    z = np.ones((8, 4), dtype=np.float32)
    dy = np.ones((8, 16), dtype=np.float32)
    dy_b = np.ones((8, 4), dtype=np.float32)
    bad_f16 = np.zeros((16, 4), dtype=np.float16)
    ok_db = np.zeros((4, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="float32"):
        cblas_lora_dw_accum_np(x, z, dy, dy_b, 1.0, bad_f16, ok_db)
    bad_strided = np.zeros((4, 16), dtype=np.float32).T  # Fortran-contiguous, not C-contiguous
    with pytest.raises(ValueError, match="C-contiguous"):
        cblas_lora_dw_accum_np(x, z, dy, dy_b, 1.0, bad_strided, ok_db)
    ro_da = np.zeros((16, 4), dtype=np.float32)
    ro_da.setflags(write=False)
    with pytest.raises(ValueError, match="writeable"):
        cblas_lora_dw_accum_np(x, z, dy, dy_b, 1.0, ro_da, ok_db)
    same = np.zeros((8, 8), dtype=np.float32)
    x8 = np.ones((4, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="alias"):
        cblas_lora_dw_accum_np(x8, x8, x8, x8, 1.0, same, same)


def test_cross_platform_simd_lscache_quantizers_zero_bit_diff(monkeypatch):
    """Verify Linux AVX2 / macOS NEON C11 quantizers match pure NumPy reference bit-for-bit across all edge cases."""
    from layerstream.cpu_accel import (
        compile_cpu_accel,
        fast_host_memory_gb,
        is_neon_codec_enabled,
        neon_quantize_activation_block,
    )

    if sys.platform in ("darwin", "linux"):
        shlib = compile_cpu_accel()
        assert shlib is not None and shlib.is_file()
        probe = fast_host_memory_gb()
        assert probe is not None and probe[0] > 0.1 and probe[1] >= 0.0
        assert is_neon_codec_enabled() is True

    rng = np.random.default_rng(2027)
    for shape in ((17, 4, 66), (513, 1537), (64, 2048)):
        x = (rng.standard_normal(shape) * 140.0).astype(np.float32)
        flat = x.reshape(-1)
        flat[0] = np.nan
        flat[1] = np.inf
        flat[2] = -np.inf
        flat[3] = 0.0
        flat[4] = -0.0
        for mode in ("fp8", "int4", "bf16"):
            monkeypatch.setenv("LAYERSTREAM_NEON_CODEC", "0")
            assert is_neon_codec_enabled() is False
            ref_bytes, ref_meta = quantize_activation_block(x, mode=mode, group_size=32)

            monkeypatch.setenv("LAYERSTREAM_NEON_CODEC", "1")
            got_res = neon_quantize_activation_block(x, mode=mode, group_size=32)
            assert got_res is not None
            got_bytes, got_meta = got_res
            assert got_meta == ref_meta
            assert got_bytes == ref_bytes


