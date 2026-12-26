"""Unit tests for PackedBoundaryCache (Block-FP8/INT4/BF16), StemHostCache, GSQ-RCO, Hadamard-128, and MXFP4."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from layerstream.quant_cache import (
    PackedBoundaryCache,
    discover_caches,
    purge_cache_dir,
)
from layerstream.quants import (
    PackedWeightLRU,
    TensorSensitivitySpec,
    classify_tensor_sensitivity,
    decode_hadamard_scaled,
    dequantize_gsq_tensor,
    dequantize_mxfp4_np,
    hadamard128_np,
    quantize_gsq_tensor,
    solve_rco_bit_allocation,
)


def test_packed_boundary_cache_modes_and_binding(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((48, 128)).astype(np.float32) * 1.5
    binding = {"model_sha256": "abc123", "boundary_layer": 20, "hidden_size": 128}

    # 1. Bit-exact BF16 mode
    c_bf16 = PackedBoundaryCache(tmp_path / "c_bf16", binding, cache_dtype="bf16", stem_ram_cache_gb=0.0)
    c_bf16.put("k1", x, flush=True)
    rec_bf16 = c_bf16.get("k1", verify_checksum=True)
    # Re-caching rec_bf16 through BF16 is bitwise zero-drift
    c_bf16.put("k2", rec_bf16, flush=True)
    assert np.array_equal(c_bf16.get("k2", verify_checksum=True), rec_bf16)

    # 2. Block-FP8 mode (~1.88x smaller than BF16) with L1 StemHostCache hit tracking
    c_fp8 = PackedBoundaryCache(tmp_path / "c_fp8", binding, cache_dtype="fp8", stem_ram_cache_gb=0.01)
    c_fp8.put("k1", x, flush=True)
    rec_fp8 = c_fp8.get("k1", verify_checksum=True)
    rel_err = np.linalg.norm(rec_fp8 - x) / np.linalg.norm(x)
    assert rel_err < 0.012
    summary_fp8 = c_fp8.summary()
    assert summary_fp8["compression_ratio"] >= 1.85
    # Second read hits L1 StemHostCache!
    _ = c_fp8.get("k1")
    assert c_fp8.l1_cache.hits == 1

    # 3. Block-INT4 mode (3.2x smaller than BF16 at group_size=32)
    c_int4 = PackedBoundaryCache(tmp_path / "c_int4", binding, cache_dtype="int4")
    c_int4.put("k1", x, flush=True)
    rec_int4 = c_int4.get("k1", verify_checksum=True)
    assert (np.linalg.norm(rec_int4 - x) / np.linalg.norm(x)) < 0.09
    assert c_int4.summary()["compression_ratio"] >= 3.15

    # 4. Mismatched binding fails closed
    with pytest.raises(ValueError, match="different model/boundary binding"):
        PackedBoundaryCache(tmp_path / "c_fp8", {**binding, "boundary_layer": 24}, cache_dtype="fp8")

    # 5. Cache discovery and safe purge
    found = discover_caches(tmp_path)
    assert len(found) == 3
    purged = purge_cache_dir(tmp_path / "c_int4")
    assert purged["freed_bytes"] > 0
    assert len(discover_caches(tmp_path)) == 2


def test_gsq_rco_pareto_bit_allocator_and_quantizer() -> None:
    # Simulate a mixed MoE layer: sensitive attention/router vs huge routed experts
    tensors = [
        TensorSensitivitySpec("layers.20.self_attn.q_proj.weight", 4096 * 4096, *classify_tensor_sensitivity("q_proj")),
        TensorSensitivitySpec("layers.20.mlp.gate.weight", 4096 * 384, *classify_tensor_sensitivity("gate.weight")),
    ]
    for e in range(64):
        tensors.append(
            TensorSensitivitySpec(
                f"layers.20.mlp.experts.{e}.w1.weight",
                4096 * 2048,
                *classify_tensor_sensitivity(".experts.w1"),
            )
        )

    res = solve_rco_bit_allocation(tensors, target_bpw=2.75, group_size=32)
    assert res.achieved_bpw <= 2.75 + 1e-3
    # Router & attention receive strictly more bits than routed MoE experts!
    assert res.per_tensor_bits["layers.20.mlp.gate.weight"] >= 6
    assert res.per_tensor_bits["layers.20.self_attn.q_proj.weight"] >= 4
    assert res.per_tensor_bits["layers.20.mlp.experts.0.w1.weight"] in (2, 3)

    # GSQ Gumbel-Softmax grid refinement reconstructs cleanly
    w = np.random.default_rng(11).standard_normal((64, 128)).astype(np.float32) * 0.2
    q3 = quantize_gsq_tensor(w, bits=3, group_size=32, steps=6)
    w_hat = dequantize_gsq_tensor(q3)
    assert w_hat.shape == w.shape
    assert (np.linalg.norm(w_hat - w) / np.linalg.norm(w)) < 0.16


def test_hadamard128_stq_exl3_and_mxfp4_math() -> None:
    rng = np.random.default_rng(99)
    x = rng.standard_normal((8, 256)).astype(np.float32)
    # Normalized H128 is symmetric orthogonal: H128(H128(x)) == x
    xh = hadamard128_np(hadamard128_np(x))
    assert np.allclose(x, xh, atol=1e-5)

    w_inner = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
    suh = np.ones(128, dtype=np.float32) * 0.5
    svh = np.ones(128, dtype=np.float32) * 2.0
    w_eff = decode_hadamard_scaled(w_inner, suh, svh)
    assert w_eff.shape == (128, 128)
    assert np.isfinite(w_eff).all()

    # OCP MXFP4 (E2M1 nibbles + E8M0 exponent 127 = scale 1.0): nibble 0x2 = 1.0, 0x4 = 2.0 -> byte 0x42
    packed = np.full((4, 32), 0x42, dtype=np.uint8)  # 64 columns
    scales = np.full((4, 2), 127, dtype=np.uint8)    # 2^0 = 1.0
    dec = dequantize_mxfp4_np(packed, scales, group_size=32)
    assert dec.shape == (4, 64)
    assert np.allclose(dec[:, 0::2], 1.0)
    assert np.allclose(dec[:, 1::2], 2.0)

    lru = PackedWeightLRU(max_bytes=100)
    lru.put("a", np.zeros(10, dtype=np.float32), 60)
    lru.put("b", np.zeros(10, dtype=np.float32), 60)
    assert lru.get("a") is None
    assert lru.get("b") is not None
    assert lru.evictions == 1


def test_mixed_cache_dtype_l1_zero_ulp_determinism_concurrency_and_pingpong(tmp_path: Path) -> None:
    from layerstream.quant_cache import LayerPingPongBuffer, default_shared_cache_dir

    binding = {"model_sha256": "abc123def456", "boundary_layer": 6, "hidden_size": 64}
    rng = np.random.default_rng(314)
    arr1 = (rng.standard_normal((33, 64)) * 9.5).astype(np.float32)
    arr2 = (rng.standard_normal((19, 4, 64)) * 4.2).astype(np.float32)

    # 1. Mixed cache_dtype must fail closed in __init__ without corrupting index.json
    c_int4_dir = tmp_path / "mixed_check"
    with PackedBoundaryCache(c_int4_dir, binding, cache_dtype="int4") as c_w:
        c_w.put("row1", arr1, flush=True)
    idx_before = (c_int4_dir / "index.json").read_bytes()
    with pytest.raises(ValueError, match="cache_dtype"):
        PackedBoundaryCache(c_int4_dir, binding, cache_dtype="bf16")
    assert (c_int4_dir / "index.json").read_bytes() == idx_before

    # 2. Gate 4 Determinism: L1 miss (epoch 1) vs L1 hit (epoch 2) must be 0-ULP bit-identical!
    for mode in ("fp8", "int4", "bf16"):
        m_dir = tmp_path / f"det_{mode}"
        with PackedBoundaryCache(m_dir, binding, cache_dtype=mode, stem_ram_cache_gb=0.05) as c_det:
            c_det.put("k1", arr1, flush=True)
            # verify_entry must validate SHA-256 and bounds WITHOUT polluting StemHostCache
            c_det.verify_entry("k1")
            assert c_det.l1_cache.used_bytes == 0

            miss_out = c_det.get("k1", verify_checksum=False)
            assert c_det.l1_cache.hits == 0 and c_det.l1_cache.misses == 1
            hit_out = c_det.get("k1", verify_checksum=False)
            assert c_det.l1_cache.hits == 1
            assert np.array_equal(miss_out, hit_out)

    # 3. Multi-instance put/flush_index must merge cleanly without clobbering entries or pack offsets
    shared_dir = tmp_path / "multi_inst"
    c1 = PackedBoundaryCache(shared_dir, binding, cache_dtype="fp8")
    c2 = PackedBoundaryCache(shared_dir, binding, cache_dtype="fp8")
    try:
        c1.put("ka", arr1, flush=True)
        c2.put("kb", arr2, flush=True)
        with PackedBoundaryCache(shared_dir, binding, cache_dtype="fp8") as reader:
            assert reader.has("ka") and reader.has("kb")
            assert reader.get("ka", verify_checksum=True).shape == arr1.shape
            assert reader.get("kb", verify_checksum=True).shape == arr2.shape
    finally:
        c1.close()
        c2.close()
    assert c1._mmaps == {} and c2._mmaps == {}

    # 4. Truncated pack file must raise RuntimeError even when verify_checksum=False
    trunc_dir = tmp_path / "trunc_pack"
    with PackedBoundaryCache(trunc_dir, binding, cache_dtype="bf16", stem_ram_cache_gb=0.0) as ct:
        ct.put("kt", arr1, flush=True)
    p0 = trunc_dir / "pack_0000.bin"
    p0.write_bytes(p0.read_bytes()[:16])
    with PackedBoundaryCache(trunc_dir, binding, cache_dtype="bf16", stem_ram_cache_gb=0.0) as ct_bad:
        with pytest.raises(RuntimeError, match="Truncated boundary cache pack"):
            ct_bad.get("kt", verify_checksum=False)

    # 5. Distinct local paths with same basename get distinct default_shared_cache_dir, stable on same path
    m_a = tmp_path / "exp_a" / "model"
    m_b = tmp_path / "exp_b" / "model"
    m_a.mkdir(parents=True)
    m_b.mkdir(parents=True)
    d_a1 = default_shared_cache_dir(tmp_path, str(m_a), "deadbeef00112233", 6, "fp8")
    d_a2 = default_shared_cache_dir(tmp_path, str(m_a), "deadbeef00112233", 6, "fp8")
    d_b1 = default_shared_cache_dir(tmp_path, str(m_b), "deadbeef00112233", 6, "fp8")
    assert d_a1 == d_a2
    assert d_a1 != d_b1

    # 6. LayerPingPongBuffer flat-binary disk spill (2D and 3D HC) preserves exact uint16 & float32 values
    from layerstream.shards import bf16_u16_to_f32, f32_to_bf16_u16

    pp = LayerPingPongBuffer(tmp_path / "pp_spill", in_memory_max_bytes=64)
    try:
        pp.write("row/a", arr1)
        pp.write("row:b", arr2)
        assert pp._disk_mode is True
        assert np.array_equal(pp.read_u16("row/a"), f32_to_bf16_u16(arr1))
        assert np.array_equal(pp.read_u16("row:b"), f32_to_bf16_u16(arr2))
        assert np.array_equal(pp.read("row/a"), bf16_u16_to_f32(f32_to_bf16_u16(arr1)))
    finally:
        pp.cleanup()
    assert not (tmp_path / "pp_spill").exists()

