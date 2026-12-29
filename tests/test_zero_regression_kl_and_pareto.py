"""Unit tests for Zero-Regression SFT Top-K+Tail KL Anchor, Clean-Stock WiSE-FT Exporters,
7-Suite Decontamination Firewall, and Hard `regressions == 0` Pareto Promotion Gate."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import pytest
import numpy as np

from layerstream.cli import _build_run_config_from_args, build_parser
from layerstream.config import RunConfig
from layerstream.sft_kl_anchor import (
    SFTKLTopKStore,
    analytic_ce_plus_topk_kl_fwd_bwd_chunk_mlx,
    chunked_head_ce_kl_loss_and_grad,
    compute_sft_kl_context_sha16,
    extract_teacher_topk_mlx,
    mlx_weighted_ce_plus_topk_kl_chunk,
    supervised_shift_positions_and_targets,
)
from layerstream.trainer import _structural_signature
from layerstream.zero_regression_gate import (
    TaskOutcome,
    canonical_kernel_fingerprint,
    check_no_holdout_sentinel_in_ancestors,
    compute_mistral5_clean_stock_fold_scale,
    evaluate_zero_regression_pareto_gate,
    export_clean_stock_wiseft_ds1214_loop,
    export_clean_stock_wiseft_qwen4_lora,
    read_safetensors_as_f32,
    select_pareto_optimal_wiseft_alpha,
    verify_zero_regression_training_corpus,
    write_safetensors_preserving_dtype,
)


def test_config_and_cli_sft_kl_defaults_and_fail_closed(tmp_path: Path) -> None:
    cfg_default = RunConfig(model="m", data="d.jsonl", output_dir=str(tmp_path / "r0"))
    assert cfg_default.sft_kl_weight == 0.0
    assert cfg_default.sft_kl_topk == 64
    cfg_default.validate()

    # Structural signature untouched when sft_kl_weight == 0.0 (backward compatible with existing checkpoints)
    sig0 = _structural_signature(cfg_default, 20)
    assert "sft_kl_weight" not in sig0

    cfg_kl = RunConfig(
        model="m",
        data="d.jsonl",
        output_dir=str(tmp_path / "r1"),
        sft_kl_weight=0.12,
        sft_kl_topk=64,
    )
    cfg_kl.validate()
    sig1 = _structural_signature(cfg_kl, 20)
    assert sig1["sft_kl_weight"] == 0.12
    assert sig1["sft_kl_topk"] == 64

    # Fail closed on invalid combinations
    with pytest.raises(ValueError, match="sft_kl_weight > 0 requires MLX LoRA SFT"):
        RunConfig(
            model="m",
            data="d.jsonl",
            output_dir=str(tmp_path / "r2"),
            objective="dpo",
            sft_kl_weight=0.1,
        ).validate()

    with pytest.raises(ValueError, match="sft_kl_weight > 0 requires MLX LoRA SFT"):
        RunConfig(
            model="m",
            data="d.jsonl",
            output_dir=str(tmp_path / "r3"),
            train_full_suffix=True,
            sft_kl_weight=0.1,
        ).validate()

    # CLI flags parse cleanly
    parser = build_parser()
    ns = parser.parse_args([
        "train",
        "--model", "m",
        "--data", "d.jsonl",
        "--output", str(tmp_path / "cli_out"),
        "--sft-kl-weight", "0.15",
        "--sft-kl-topk", "32",
    ])
    built = _build_run_config_from_args(ns)
    assert built.sft_kl_weight == pytest.approx(0.15)
    assert built.sft_kl_topk == 32

    # `[P1-4]` CLI `--sft-kl-topk 0` must NOT silently coerce `0 -> 64`
    ns_zero = parser.parse_args([
        "train",
        "--model", "m",
        "--data", "d.jsonl",
        "--output", str(tmp_path / "cli_out_bad"),
        "--sft-kl-topk", "0",
    ])
    with pytest.raises(ValueError, match="sft_kl_topk"):
        _build_run_config_from_args(ns_zero)


def test_sft_kl_store_mask_isolation_and_readonly_fallback(tmp_path: Path) -> None:
    cache_dir = tmp_path / "shared_cache"
    run_dir = tmp_path / "run_out"
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    shard_p = model_dir / "model-00002.safetensors"
    shard_p.write_bytes(b"weights_v1" * 1024)

    ctx1 = compute_sft_kl_context_sha16(
        cache_binding={"b": 1},
        backend_name="mlx",
        boundary_layer=36,
        quant_mode="stq_4",
        rco_target_bpw=4.0,
        requested_topk=4,
        model_dir=model_dir,
        shard_filenames=["model-00002.safetensors"],
    )
    # Modifying shard contents must invalidate context_sha16 even if size matches
    shard_p.write_bytes(b"weights_v2" * 1024)
    ctx2 = compute_sft_kl_context_sha16(
        cache_binding={"b": 1},
        backend_name="mlx",
        boundary_layer=36,
        quant_mode="stq_4",
        rco_target_bpw=4.0,
        requested_topk=4,
        model_dir=model_dir,
        shard_filenames=["model-00002.safetensors"],
    )
    assert ctx1 != ctx2

    # 1-turn vs 2-turn labels sharing identical input_ids/cache_key must NOT collide (Trap B)
    labels_1t = [-100, 10, 20, 30, 40]
    labels_2t = [-100, -100, -100, 30, 40]
    sup_1t, _ = supervised_shift_positions_and_targets(labels_1t)
    sup_2t, _ = supervised_shift_positions_and_targets(labels_2t)

    store_rw = SFTKLTopKStore(
        cache_dir=cache_dir,
        run_out_dir=run_dir,
        context_sha16=ctx2,
        requested_topk=4,
        cache_writable=True,
    )
    idx_1t = np.array([[0, 1, 2, 3]] * len(sup_1t), dtype=np.int32)
    lp_1t = np.full((len(sup_1t), 4), -1.8, dtype=np.float32)
    p_written = store_rw.put("same_input_key", sup_1t, idx_1t, lp_1t, vocab_size=262144)
    assert str(cache_dir) in str(p_written)
    assert store_rw.has("same_input_key", sup_1t, vocab_size=262144)
    assert not store_rw.has("same_input_key", sup_2t, vocab_size=262144)

    # Read-only replica store reads 1t from shared_cache and writes 2t to local run_dir (Trap C)
    store_ro = SFTKLTopKStore(
        cache_dir=cache_dir,
        run_out_dir=run_dir,
        context_sha16=ctx2,
        requested_topk=4,
        cache_writable=False,
    )
    got_i, got_lp = store_ro.get("same_input_key", sup_1t, vocab_size=262144)
    np.testing.assert_array_equal(got_i, idx_1t)
    np.testing.assert_allclose(got_lp, lp_1t)

    idx_2t = np.array([[250000, 260000, 12, 7]] * len(sup_2t), dtype=np.int32)
    lp_2t = np.full((len(sup_2t), 4), -2.1, dtype=np.float32)
    p_ro = store_ro.put("same_input_key", sup_2t, idx_2t, lp_2t, vocab_size=262144)
    assert str(run_dir) in str(p_ro)

    # `[P2-4]` Duplicate vocabulary indices within a row must fail closed
    dup_idx = np.array([[5, 5, 12, 7]] * len(sup_2t), dtype=np.int32)
    with pytest.raises(ValueError, match="duplicate vocabulary indices"):
        store_ro.put("dup_key", sup_2t, dup_idx, lp_2t, vocab_size=262144)


def test_analytic_ce_plus_topk_kl_shift_invariance_and_finite_diff_numpy() -> None:
    """Verify exact analytic CE + Top-K+Tail KL gradient against finite differences across all clamp regimes on CPU."""
    rng = np.random.default_rng(2026)
    c_rows, vocab, topk, eps = 6, 24, 5, 1e-6
    t_logits = rng.normal(0.0, 1.5, size=(c_rows, vocab)).astype(np.float64)
    t_logits[2, :topk] = 35.0  # Teacher tail clamped (P_top > 1 - 1e-6)
    s_logits = rng.normal(0.0, 1.4, size=(c_rows, vocab)).astype(np.float64)
    s_logits[4, :topk] = 35.0  # Student tail clamped (S_top > 1 - 1e-6)

    t_lse = np.log(np.sum(np.exp(t_logits - t_logits.max(axis=-1, keepdims=True)), axis=-1, keepdims=True)) + t_logits.max(axis=-1, keepdims=True)
    top_idx = np.argsort(-t_logits, axis=-1)[:, :topk]
    top_lp = np.take_along_axis(t_logits, top_idx, axis=-1) - t_lse
    y = np.array([top_idx[0, 0], 23, top_idx[2, 1], 22, top_idx[4, 2], 21], dtype=np.int64)
    w_ce = np.array([0.05, 0.10, 0.20, 0.20, 0.25, 0.20], dtype=np.float64)
    kl_w = 0.20

    def _loss_np(z: np.ndarray) -> float:
        z_m = z.max(axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(z - z_m), axis=-1, keepdims=True)) + z_m
        ce = lse[:, 0] - z[np.arange(c_rows), y]
        p_t = np.exp(top_lp)
        p_t_top = p_t.sum(axis=-1)
        p_t_tail = np.maximum(1.0 - p_t_top, eps)
        s_lp = np.take_along_axis(z, top_idx, axis=-1) - lse
        q_top = np.exp(s_lp)
        q_tail = np.maximum(1.0 - q_top.sum(axis=-1), eps)
        kl = np.sum(p_t * (top_lp - s_lp), axis=-1) + p_t_tail * (np.log(p_t_tail) - np.log(q_tail))
        return float(np.sum(w_ce * ce + (w_ce * kl_w) * kl))

    # Analytic formula from sft_kl_anchor.py
    z_m = s_logits.max(axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(s_logits - z_m), axis=-1, keepdims=True)) + z_m
    q_all = np.exp(s_logits - lse)
    p_t = np.exp(top_lp)
    p_t_top = p_t.sum(axis=-1)
    p_t_tail = np.maximum(1.0 - p_t_top, eps)
    s_lp = np.take_along_axis(s_logits, top_idx, axis=-1) - lse
    q_top = np.exp(s_lp)
    s_top = q_top.sum(axis=-1)
    q_tail_raw = 1.0 - s_top
    q_tail = np.maximum(q_tail_raw, eps)
    alpha_tail = np.where(q_tail_raw > eps, p_t_tail / q_tail, 0.0)
    w_kl = w_ce * kl_w
    w_eff = (w_ce + w_kl * (p_t_top - alpha_tail * s_top))[:, None]
    g_analytic = w_eff * q_all
    g_analytic[np.arange(c_rows), y] -= w_ce
    np.add.at(
        g_analytic,
        (np.broadcast_to(np.arange(c_rows)[:, None], top_idx.shape), top_idx),
        w_kl[:, None] * (alpha_tail[:, None] * q_top - p_t),
    )

    np.testing.assert_allclose(g_analytic.sum(axis=-1), np.zeros(c_rows), atol=1e-12)
    h_fd = 1e-6
    g_fd = np.zeros_like(s_logits)
    for r in range(c_rows):
        for j in range(vocab):
            zp = s_logits.copy()
            zm = s_logits.copy()
            zp[r, j] += h_fd
            zm[r, j] -= h_fd
            g_fd[r, j] = (_loss_np(zp) - _loss_np(zm)) / (2.0 * h_fd)
    np.testing.assert_allclose(g_analytic, g_fd, rtol=1e-5, atol=1e-6)


def test_analytic_ce_plus_topk_kl_matches_autograd_across_all_clamp_regimes() -> None:
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)

    rng = np.random.default_rng(1234)
    c_rows, vocab, topk = 7, 48, 8

    # Row 0..2: normal tail; Row 3..4: teacher tail clamped (P_top > 1 - 1e-6);
    # Row 5..6: student tail clamped (S_top > 1 - 1e-6) + target inside vs outside top_idx!
    t_logits_np = rng.normal(0.0, 1.8, size=(c_rows, vocab)).astype(np.float32)
    t_logits_np[3, :topk] = 35.0
    t_logits_np[4, :topk] = 40.0

    s_logits_np = rng.normal(0.0, 1.6, size=(c_rows, vocab)).astype(np.float32)
    s_logits_np[5, :topk] = 35.0
    s_logits_np[6, :topk] = 38.0

    # Extract exact teacher topk via MLX helper
    import mlx.nn as nn

    id_head = lambda x: x
    top_idx_np, top_lp_np, v_sz = extract_teacher_topk_mlx(
        mx.array(t_logits_np, dtype=mx.float32),
        np.arange(c_rows, dtype=np.int32),
        id_head,
        requested_topk=topk,
        chunk_tokens=16,
    )
    assert v_sz == vocab
    assert top_idx_np.shape == (c_rows, topk)

    # Targets: mix of inside top_idx and outside top_idx
    y_np = np.array([
        int(top_idx_np[0, 0]),
        int((top_idx_np[1, 0] + 17) % vocab),
        int(top_idx_np[2, 3]),
        int(top_idx_np[3, 1]),
        47,
        int(top_idx_np[5, 2]),
        46,
    ], dtype=np.int32)
    # Non-uniform span-shares-style weights
    w_ce_np = np.array([0.04, 0.04, 0.05, 0.22, 0.22, 0.21, 0.22], dtype=np.float32)

    s_mx = mx.array(s_logits_np, dtype=mx.float32)
    y_mx = mx.array(y_np, dtype=mx.int32)
    w_mx = mx.array(w_ce_np, dtype=mx.float32)
    ti_mx = mx.array(top_idx_np, dtype=mx.int32)
    tl_mx = mx.array(top_lp_np, dtype=mx.float32)

    kl_weight = 0.18
    ce_sum, kl_sum, dlogits = analytic_ce_plus_topk_kl_fwd_bwd_chunk_mlx(
        s_mx, y_mx, w_mx, ti_mx, tl_mx, sft_kl_weight=kl_weight, out_dtype=mx.float32
    )
    mx.eval(ce_sum, kl_sum, dlogits)

    ref_loss, ref_grad = mx.value_and_grad(
        lambda z: mlx_weighted_ce_plus_topk_kl_chunk(
            z, y_mx, w_mx, ti_mx, tl_mx, sft_kl_weight=kl_weight
        )
    )(s_mx)
    mx.eval(ref_loss, ref_grad)

    assert float((ce_sum + kl_sum).item()) == pytest.approx(float(ref_loss.item()), rel=1e-6, abs=1e-6)
    dlogits_np = np.asarray(dlogits, dtype=np.float32)
    ref_grad_np = np.asarray(ref_grad, dtype=np.float32)
    np.testing.assert_allclose(dlogits_np, ref_grad_np, rtol=1e-5, atol=1e-5)

    # Shift-invariance (`sum_j dlogits[t, j] == 0`) on every single row across all clamp regimes!
    np.testing.assert_allclose(dlogits_np.sum(axis=-1), np.zeros((c_rows,), dtype=np.float32), atol=1e-5)

    # Also verify `chunked_head_ce_kl_loss_and_grad` multi-chunk parity on a frozen Linear head
    d_hid = 16
    head = nn.Linear(d_hid, vocab, bias=False)
    head.freeze()
    h_np = rng.normal(0.0, 0.5, size=(c_rows, d_hid)).astype(np.float32)
    h_mx = mx.array(h_np, dtype=mx.float32)
    t_idx2, t_lp2, _ = extract_teacher_topk_mlx(
        h_mx * 0.9, np.arange(c_rows, dtype=np.int32), head, requested_topk=topk, chunk_tokens=16
    )
    tot_v, ce_v, kl_v, dh = chunked_head_ce_kl_loss_and_grad(
        h_mx,
        y_np,
        w_ce_np,
        t_idx2,
        t_lp2,
        head,
        doc_weight=1.3,
        sft_kl_weight=kl_weight,
        chunk_tokens=16,
    )
    ref_h_loss, ref_h_grad = mx.value_and_grad(
        lambda h_arg: mlx_weighted_ce_plus_topk_kl_chunk(
            head(h_arg),
            y_mx,
            mx.array(w_ce_np * 1.3, dtype=mx.float32),
            mx.array(t_idx2, dtype=mx.int32),
            mx.array(t_lp2, dtype=mx.float32),
            sft_kl_weight=kl_weight,
        )
    )(h_mx)
    mx.eval(ref_h_loss, ref_h_grad)
    assert tot_v == pytest.approx(float(ref_h_loss.item()), rel=1e-5, abs=1e-5)
    np.testing.assert_allclose(np.asarray(dh), np.asarray(ref_h_grad), rtol=2e-4, atol=2e-4)

    # `[P0-1]` Also verify `nn.QuantizedLinear` (`generic else:` VJP branch in `chunked_head_ce_kl_loss_and_grad`)!
    d_q, vocab_q = 64, 64
    q_linear = nn.Linear(d_q, vocab_q, bias=False)
    q_head = q_linear.to_quantized(group_size=32, bits=4)
    q_head.freeze()
    hq_mx = mx.array(rng.normal(0.0, 0.4, size=(c_rows, d_q)).astype(np.float32))
    tq_idx, tq_lp, _ = extract_teacher_topk_mlx(
        hq_mx * 0.85, np.arange(c_rows, dtype=np.int32), q_head, requested_topk=topk, chunk_tokens=16
    )
    tot_q, _ce_q, _kl_q, dh_q = chunked_head_ce_kl_loss_and_grad(
        hq_mx,
        y_np,
        w_ce_np,
        tq_idx,
        tq_lp,
        q_head,
        doc_weight=1.1,
        sft_kl_weight=kl_weight,
        chunk_tokens=4,
    )
    ref_q_loss, ref_q_grad = mx.value_and_grad(
        lambda h_arg: mlx_weighted_ce_plus_topk_kl_chunk(
            q_head(h_arg),
            y_mx,
            mx.array(w_ce_np * 1.1, dtype=mx.float32),
            mx.array(tq_idx, dtype=mx.int32),
            mx.array(tq_lp, dtype=mx.float32),
            sft_kl_weight=kl_weight,
        )
    )(hq_mx)
    mx.eval(ref_q_loss, ref_q_grad)
    assert tot_q == pytest.approx(float(ref_q_loss.item()), rel=1e-5, abs=1e-5)
    np.testing.assert_allclose(np.asarray(dh_q), np.asarray(ref_q_grad), rtol=2e-4, atol=2e-4)


def test_clean_stock_wiseft_exporters_fix_alpha_squared_entry_bug(tmp_path: Path) -> None:
    # 1. Mistral 5 scale
    assert compute_mistral5_clean_stock_fold_scale(0.45, lora_rank=16, lora_alpha=32.0) == pytest.approx(0.90)

    # 2. Qwen4 --lora sushi_adapter
    q4_src = tmp_path / "qwen4_sushi_adapter"
    q4_src.mkdir()
    a0 = np.ones((4, 16), dtype=np.float32) * 2.0
    b0 = np.ones((8, 4), dtype=np.float32) * 3.0
    sha0 = write_safetensors_preserving_dtype(
        q4_src / "adapter.safetensors",
        {"blocks.36.attn.wq.lora_a": (a0, "F32"), "blocks.36.attn.wq.lora_b": (b0, "F32")},
    )
    (q4_src / "adapter_config.json").write_text(json.dumps({"adapter_sha256": sha0, "rank": 4}))

    q4_out = tmp_path / "qwen4_wiseft_025"
    rep_q4 = export_clean_stock_wiseft_qwen4_lora(q4_src, q4_out, alpha=0.25)
    assert rep_q4["ok"]
    t_q4, _ = read_safetensors_as_f32(q4_out / "adapter.safetensors")
    # Effective delta `(sqrt(0.25)*B) @ (sqrt(0.25)*A) == 0.25 * (B @ A)`!
    eff_ba = t_q4["blocks.36.attn.wq.lora_b"][0] @ t_q4["blocks.36.attn.wq.lora_a"][0]
    np.testing.assert_allclose(eff_ba, 0.25 * (b0 @ a0), rtol=1e-6)
    acfg_q4 = json.loads((q4_out / "adapter_config.json").read_text())
    assert acfg_q4["adapter_sha256"] == hashlib.sha256((q4_out / "adapter.safetensors").read_bytes()).hexdigest()

    # 3. DS1214 loop bundle: verify entry.b is UNCHANGED so `gm * ((concat @ a) @ b)` scales by `alpha` (NOT `alpha^2`!)
    ds_src = tmp_path / "ds_loop_src"
    (ds_src / "core").mkdir(parents=True)
    (ds_src / "coda").mkdir(parents=True)
    gs_raw = np.array([0.8], dtype=np.float32)
    gm_raw = np.array([0.5], dtype=np.float32)
    ea_raw = np.ones((8, 4), dtype=np.float32) * 0.25
    eb_raw = np.ones((4, 4), dtype=np.float32) * 0.75
    e_sha = write_safetensors_preserving_dtype(
        ds_src / "entry.safetensors",
        {
            "entry.p0.gs": (gs_raw, "F32"),
            "entry.p0.gm": (gm_raw, "F32"),
            "entry.p0.a": (ea_raw, "F32"),
            "entry.p0.b": (eb_raw, "F32"),
        },
    )
    c_sha = write_safetensors_preserving_dtype(
        ds_src / "core/adapter.safetensors",
        {"layers.24.wq_a.lora_a": (a0, "F32"), "layers.24.wq_a.lora_b": (b0, "F32")},
    )
    d_sha = write_safetensors_preserving_dtype(
        ds_src / "coda/adapter.safetensors",
        {"layers.36.wq_a.lora_a": (a0, "F32"), "layers.36.wq_a.lora_b": (b0, "F32")},
    )
    (ds_src / "core/adapter_config.json").write_text(json.dumps({"adapter_sha256": c_sha}))
    (ds_src / "coda/adapter_config.json").write_text(json.dumps({"adapter_sha256": d_sha}))
    (ds_src / "loop.json").write_text(json.dumps({
        "entry_sha256": e_sha,
        "adapters": {"core": {"adapter_sha256": c_sha}, "coda": {"adapter_sha256": d_sha}},
    }))

    ds_out = tmp_path / "ds_loop_w30"
    export_clean_stock_wiseft_ds1214_loop(ds_src, ds_out, alpha=0.30, delta_rms_match=False)
    et_w, _ = read_safetensors_as_f32(ds_out / "entry.safetensors")
    np.testing.assert_allclose(et_w["entry.p0.b"][0], eb_raw, rtol=1e-7)
    np.testing.assert_allclose(et_w["entry.p0.a"][0], ea_raw, rtol=1e-7)
    np.testing.assert_allclose(np.tanh(et_w["entry.p0.gs"][0]), 0.30 * np.tanh(gs_raw), rtol=1e-5)
    np.testing.assert_allclose(et_w["entry.p0.gm"][0], 0.30 * gm_raw, rtol=1e-6)


def test_decontamination_firewall_and_zero_regression_pareto_gate(tmp_path: Path) -> None:
    # 1. Sentinel check (Trap 4)
    sealed_dir = tmp_path / "holdout_suite"
    sealed_dir.mkdir()
    (sealed_dir / "DO_NOT_TRAIN_HOLDOUT.json").write_text("{}")
    bad_train = sealed_dir / "sub/train.jsonl"
    bad_train.parent.mkdir()
    bad_train.write_text("{}\n")
    with pytest.raises(ValueError, match="DO_NOT_TRAIN_HOLDOUT.json|sealed holdout"):
        check_no_holdout_sentinel_in_ancestors(bad_train)

    # 2. Protected suite firewall (min_protected_tasks, C++20 lambda in Metal, Metal 4 header in metal3_msl)
    suite_p = tmp_path / "protected_suite.jsonl"
    suite_rows = [
        {
            "task_id": f"sealed_kernel_{i:03d}",
            "prompt_messages": [
                {"role": "user", "content": f"Optimize unique_holdout_fn_{i:03d} on Apple Silicon:\n```metal\nkernel void unique_holdout_fn_{i:03d}(device float* x [[buffer(0)]]) {{}}\n```"}
            ],
        }
        for i in range(10)
    ]
    suite_p.write_text("".join(json.dumps(r) + "\n" for r in suite_rows))

    # Fails closed if min_protected_tasks=136 is enforced on a 10-task partial list (Trap 1)
    with pytest.raises(ValueError, match="refusing partial screen"):
        verify_zero_regression_training_corpus([], [suite_p], min_protected_tasks=136)

    clean_row = {
        "task_id": "synth_dsp_biquad_01",
        "domain": "metal3_msl",
        "messages": [
            {"role": "user", "content": "Write a 4-tap audio FIR kernel in Metal 3.1."},
            {"role": "assistant", "content": "```metal\nkernel void audio_fir4_step(device const float* u [[buffer(0)]], device float* y [[buffer(1)]], uint gid [[thread_position_in_grid]]) { y[gid] = u[gid] * 0.5f; }\n```"},
        ],
    }
    ok_rep = verify_zero_regression_training_corpus([clean_row], [suite_p], min_protected_tasks=10)
    assert ok_rep["ok"] and ok_rep["violations"] == 0

    # Block C++20 capture lambda in Metal shader (Trap 3)
    lambda_row = {
        "task_id": "bad_lambda_msl",
        "domain": "metal3_msl",
        "messages": [
            {"role": "user", "content": "Clamp velocities in Metal."},
            {"role": "assistant", "content": "```metal\nkernel void step_v(device float* v [[buffer(0)]], uint g [[thread_position_in_grid]]) { auto f = [&](float z) { return z; }; v[g] = f(v[g]); }\n```"},
        ],
    }
    with pytest.raises(ValueError, match="cpp20_capture_lambda_in_metal_shader"):
        verify_zero_regression_training_corpus([lambda_row], [suite_p], min_protected_tasks=10)

    # `[P1-3]` A 2-turn compiler-repair row whose Turn-1 `supervise=False` broken draft has a C++ lambda
    # passes output-hygiene when Turn 2 fixes it, BUT still fails closed if Turn-1 leaks a protected symbol!
    valid_2t_repair = {
        "task_id": "good_2t_repair",
        "domain": "metal3_msl",
        "messages": [
            {"role": "user", "content": "Optimize clamp_step in Metal 3.1."},
            {"role": "assistant", "supervise": False, "content": "```metal\nkernel void clamp_step(device float* v [[buffer(0)]], uint g [[thread_position_in_grid]]) { auto f = [&](float z) { return z; }; v[g] = f(v[g]); }\n```"},
            {"role": "user", "content": "error: lambda expressions are not supported in Metal"},
            {"role": "assistant", "supervise": True, "content": "```metal\nkernel void clamp_step(device float* v [[buffer(0)]], uint g [[thread_position_in_grid]]) { v[g] = clamp(v[g], -1.0f, 1.0f); }\n```"},
        ],
    }
    assert verify_zero_regression_training_corpus([valid_2t_repair], [suite_p], min_protected_tasks=10)["ok"]

    leaked_unsupervised_draft = {
        "task_id": "leak_in_draft",
        "domain": "metal3_msl",
        "messages": [
            {"role": "user", "content": "Optimize clamp_step in Metal 3.1."},
            {"role": "assistant", "supervise": False, "content": "```metal\nkernel void unique_holdout_fn_003(device float* x [[buffer(0)]]) {}\n```"},
            {"role": "user", "content": "Fix signature."},
            {"role": "assistant", "supervise": True, "content": "```metal\nkernel void clamp_step(device float* v [[buffer(0)]]) {}\n```"},
        ],
    }
    with pytest.raises(ValueError, match="protected_symbol_overlap"):
        verify_zero_regression_training_corpus([leaked_unsupervised_draft], [suite_p], min_protected_tasks=10)

    # 3. Hard `regressions == 0` Pareto WiSE-FT Promotion Gate
    sha_same = canonical_kernel_fingerprint("kernel void k(device float* x) { x[0] = 1.0f; } // fast", {"t": 128})
    sha_same_reformatted = canonical_kernel_fingerprint("kernel void k( device float* x )\n{\n  x[0] = 1.0f;\n}", {"t": 128})
    assert sha_same == sha_same_reformatted

    stock = {
        "t1": TaskOutcome("t1", "metal3", True, True, True, False, False, 1.18, sha_same, True, True, True, False, False, 1.25, sha_same),
        "t2": TaskOutcome("t2", "metal4", False, False, False, False, False, 0.0, "", True, False, False, False, False, 0.0, ""),
    }
    # Alpha 1.00 gains t2 (2.40x) ONLY by regressing t1 -> MUST BE REJECTED!
    cand_a100 = {
        "t1": TaskOutcome("t1", "metal3", False, False, False, False, False, 0.0, "", False, False, False, False, False, 0.0, ""),
        "t2": TaskOutcome("t2", "metal4", True, True, True, False, False, 2.40, "sha2", True, True, True, False, False, 2.40, "sha2"),
    }
    # Alpha 0.35 keeps t1 (even with minor raw jitter 1.13x on identical kernel SHA -> 0 phantom regression!) AND wins t2 (2.10x)!
    cand_a035 = {
        "t1": TaskOutcome("t1", "metal3", True, True, False, False, False, 1.13, sha_same_reformatted, True, True, True, False, False, 1.24, sha_same_reformatted),
        "t2": TaskOutcome("t2", "metal4", True, True, True, False, False, 2.10, "sha2", True, True, True, False, False, 2.10, "sha2"),
    }

    sel = select_pareto_optimal_wiseft_alpha(stock, {0.35: cand_a035, 1.00: cand_a100}, speedup_margin=1.15)
    assert sel["promoted"] is True
    assert sel["selected_alpha"] == pytest.approx(0.35)
    assert sel["alpha_reports"]["1.0000"]["passed_gate"] is False
    assert sel["alpha_reports"]["1.0000"]["hard_regressions_total"] == 2
    assert sel["alpha_reports"]["0.3500"]["passed_gate"] is True
    assert sel["alpha_reports"]["0.3500"]["hard_regressions_total"] == 0

    # If ONLY regressed candidates exist, fail closed to alpha=0.0 (Stock)!
    sel_fail = select_pareto_optimal_wiseft_alpha(stock, {1.00: cand_a100}, speedup_margin=1.15)
    assert sel_fail["promoted"] is False
    assert sel_fail["selected_alpha"] == 0.0
    assert sel_fail["fallback_to_stock"] is True


def test_pareto_gate_ci_bound_speed_drop_jitter_and_macro_fingerprint(tmp_path: Path) -> None:
    # 1. Non-inferiority requires LOWER 95% CI bound >= 0.97, never UPPER bound!
    stock = {
        "t1": TaskOutcome("t1", "metal3", True, True, True, False, False, 1.20, "sha_st", True, True, True, False, False, 1.20, "sha_st"),
    }
    cand_upper_only = {
        "t1": TaskOutcome(
            "t1", "metal3",
            True, True, False, False, False, 1.12, "sha_ca",
            True, True, False, False, False, 1.12, "sha_ca",
            k1_joint_abba_lower_95_ratio=0.91,
            k4_joint_abba_lower_95_ratio=0.91,
            k1_joint_abba_upper_95_ratio=1.02,
            k4_joint_abba_upper_95_ratio=1.02,
        ),
    }
    r_up = evaluate_zero_regression_pareto_gate(stock, cand_upper_only, speedup_margin=1.15, require_strict_win=False)
    assert r_up["passed_gate"] is False
    assert r_up["hard_regressions_total"] == 2

    cand_lower_ok = {
        "t1": TaskOutcome(
            "t1", "metal3",
            True, True, False, False, False, 1.12, "sha_ca",
            True, True, False, False, False, 1.12, "sha_ca",
            k1_joint_abba_lower_95_ratio=0.98,
            k4_joint_abba_lower_95_ratio=0.98,
        ),
    }
    r_lo = evaluate_zero_regression_pareto_gate(stock, cand_lower_ok, speedup_margin=1.15, require_strict_win=False)
    assert r_lo["passed_gate"] is True
    assert r_lo["hard_regressions_total"] == 0

    # 2. Large slowdown (3.0x -> 1.16x) is STILL a regression even above 1.15x margin!
    stock_fast = {
        "t1": TaskOutcome("t1", "metal4", True, True, True, False, False, 3.00, "sha_a", True, True, True, False, False, 3.00, "sha_a"),
    }
    cand_slow = {
        "t1": TaskOutcome("t1", "metal4", True, True, True, False, False, 1.16, "sha_b", True, True, True, False, False, 1.16, "sha_b"),
    }
    r_drop = evaluate_zero_regression_pareto_gate(stock_fast, cand_slow, speedup_margin=1.15, require_strict_win=False)
    assert r_drop["passed_gate"] is False
    assert r_drop["hard_regressions_total"] == 2

    # 3. 0-win +1e-4 jitter must NOT promote (requires > 1.02x geomean when 0 wins)
    cand_jitter = {
        "t1": TaskOutcome("t1", "metal4", True, True, True, False, False, 3.001, "sha_b", True, True, True, False, False, 3.001, "sha_b"),
    }
    r_jit = evaluate_zero_regression_pareto_gate(stock_fast, cand_jitter, speedup_margin=1.15, require_strict_win=True)
    assert r_jit["passed_gate"] is False

    # 4. Unfenced `code` field must be extracted as code and caught by decontamination firewall
    suite_p = tmp_path / "protected_unfenced.jsonl"
    suite_p.write_text("\n".join(
        json.dumps({"task_id": f"prot_{i}", "code": f"kernel void secret_prot_fn_{i:03d}(device float* p [[buffer(0)]]) {{ p[0] = {i}.0f; }}"})
        for i in range(12)
    ) + "\n")
    leaked_raw = {
        "task_id": "raw_leak",
        "domain": "metal3_msl",
        "code": "kernel void secret_prot_fn_003(device float* out_buf [[buffer(0)]], uint tid [[thread_position_in_grid]]) { out_buf[tid] = out_buf[tid] * 2.0f + 1.0f; }",
    }
    with pytest.raises(ValueError, match="protected_symbol_overlap|eval_guard_hit"):
        verify_zero_regression_training_corpus([leaked_raw], [suite_p], min_protected_tasks=10)

    # 5. C/Metal macro continuation lines with `#x` and `a##b` must NOT collide!
    k1 = "#define MK(a, b) \\\n  a##b = #a;\nkernel void f(device float* x) {}"
    k2 = "#define MK(a, b) \\\n  a##b = #b;\nkernel void f(device float* x) {}"
    assert canonical_kernel_fingerprint(k1) != canonical_kernel_fingerprint(k2)
