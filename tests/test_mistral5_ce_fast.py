from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest


def _mlx_gpu_available() -> bool:
    try:
        import mlx.core as mx

        return bool(hasattr(mx, "metal") and mx.metal.is_available())
    except Exception:
        return False


def _ref_eager_ce_loop(
    shift_h: Any,
    sup_idx: np.ndarray,
    y_sup: np.ndarray,
    tok_weights: np.ndarray,
    head_mod: Any,
    *,
    doc_weight: float = 1.0,
    step_ce: int = 256,
) -> tuple[float, Any]:
    """Exact copy of `_eager_layerwise_sft_step` lines 1553-1579 in `mistral5_backend.py`."""
    import mlx.core as mx
    import mlx.nn as nn

    grad_shift_f32 = mx.zeros(shift_h.shape, dtype=mx.float32)
    loss_acc = 0.0
    n_sup = int(len(sup_idx))
    doc_w_f = float(doc_weight)

    for c0 in range(0, n_sup, step_ce):
        c1 = min(n_sup, c0 + step_ce)
        idx_c = mx.array(sup_idx[c0:c1])
        y_c = mx.array(y_sup[c0:c1])
        w_c = mx.array(tok_weights[c0:c1], dtype=mx.float32)
        hc_in = mx.stop_gradient(mx.take(shift_h, idx_c, axis=0))
        mx.eval(hc_in)

        def _ce_fn(hc_arg: Any, _yc: Any = y_c, _wc: Any = w_c) -> Any:
            logits_fp32 = head_mod(hc_arg.astype(mx.bfloat16)).astype(mx.float32)
            ce_tok = nn.losses.cross_entropy(logits_fp32, _yc, reduction="none").astype(mx.float32)
            return mx.sum(ce_tok * _wc) * doc_w_f

        c_loss, g_hc = mx.value_and_grad(_ce_fn)(hc_in)
        grad_shift_f32 = grad_shift_f32.at[idx_c].add(g_hc.astype(mx.float32))
        mx.eval(c_loss, grad_shift_f32)
        loss_acc += float(c_loss.item())

    return loss_acc, grad_shift_f32


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize("vocab_size", [1031, 262144])
@pytest.mark.parametrize("c_rows", [1, 17, 256])
def test_ce_fused_fwd_bwd_and_nll_kernel_parity(vocab_size: int, c_rows: int) -> None:
    import mlx.core as mx
    import mlx.nn as nn

    from layerstream.models.mistral5_ce_fast import ce_fused_fwd_bwd_metal, ce_fused_nll_metal

    if vocab_size == 262144 and c_rows > 17:
        # Tested at C=1024 and C=2500 in dedicated large-vocab test below to keep matrix runtime crisp.
        pass

    rng = np.random.default_rng(1000 + vocab_size + c_rows)
    logits_np = (rng.standard_normal((c_rows, vocab_size)) * 1.5).astype(np.float32)
    targets_np = rng.integers(0, vocab_size, size=(c_rows,), dtype=np.int32)
    weights_np = rng.uniform(0.05, 2.5, size=(c_rows,)).astype(np.float32)

    logits_mx = mx.array(logits_np)
    targets_mx = mx.array(targets_np)
    weights_mx = mx.array(weights_np)

    def _ref_fn(x: Any) -> Any:
        ce = nn.losses.cross_entropy(x, targets_mx, reduction="none").astype(mx.float32)
        return mx.sum(ce * weights_mx)

    ref_loss_sum, ref_dlogits_f32 = mx.value_and_grad(_ref_fn)(logits_mx)
    ref_nll = nn.losses.cross_entropy(logits_mx, targets_mx, reduction="none").astype(mx.float32)

    got_nll_512 = ce_fused_nll_metal(logits_mx, targets_mx, tg_threads=512)
    got_nll_256 = ce_fused_nll_metal(logits_mx, targets_mx, tg_threads=256)
    loss_f32, dlogits_f32 = ce_fused_fwd_bwd_metal(
        logits_mx, targets_mx, weights_mx, out_bf16=False, tg_threads=512
    )
    loss_bf16_512, dlogits_bf16_512 = ce_fused_fwd_bwd_metal(
        logits_mx, targets_mx, weights_mx, out_bf16=True, tg_threads=512
    )
    loss_bf16_256, dlogits_bf16_256 = ce_fused_fwd_bwd_metal(
        logits_mx, targets_mx, weights_mx, out_bf16=True, tg_threads=256
    )

    mx.eval(
        ref_loss_sum,
        ref_dlogits_f32,
        ref_nll,
        got_nll_512,
        got_nll_256,
        loss_f32,
        dlogits_f32,
        loss_bf16_512,
        dlogits_bf16_512,
        loss_bf16_256,
        dlogits_bf16_256,
    )

    # TG=256 and TG=512 share the exact 16-simdgroup reduction tree -> bit-identical!
    assert bool(mx.array_equal(got_nll_512, got_nll_256).item())
    assert bool(mx.array_equal(loss_bf16_512, loss_bf16_256).item())
    assert bool(
        mx.array_equal(
            mx.view(dlogits_bf16_512, mx.uint16),
            mx.view(dlogits_bf16_256, mx.uint16),
        ).item()
    )

    ref_loss_val = float(ref_loss_sum.item())
    got_loss_val = float(mx.sum(loss_f32).item())
    rel_loss = abs(got_loss_val - ref_loss_val) / max(1e-12, abs(ref_loss_val))
    assert rel_loss < 1e-6, f"rel_loss={rel_loss} (got={got_loss_val}, ref={ref_loss_val})"

    np.testing.assert_allclose(np.asarray(got_nll_512), np.asarray(ref_nll), rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dlogits_f32), np.asarray(ref_dlogits_f32), rtol=1e-5, atol=1e-6)

    ref_dlogits_bf16 = ref_dlogits_f32.astype(mx.bfloat16)
    mx.eval(ref_dlogits_bf16)
    max_bf16_diff = float(
        mx.max(mx.abs(dlogits_bf16_512.astype(mx.float32) - ref_dlogits_bf16.astype(mx.float32))).item()
    )
    assert max_bf16_diff <= 2e-2


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize("vocab_size", [1031, 4096])
def test_ce_ignore_and_out_of_range_targets(vocab_size: int) -> None:
    import mlx.core as mx

    from layerstream.models.mistral5_ce_fast import ce_fused_fwd_bwd_metal, ce_fused_nll_metal

    rng = np.random.default_rng(77 + vocab_size)
    c_rows = 19
    logits_mx = mx.array((rng.standard_normal((c_rows, vocab_size)) * 3.0).astype(np.float32))
    targets_np = rng.integers(0, vocab_size, size=(c_rows,), dtype=np.int32)
    ignore_rows = [0, 3, 7, 12, 18]
    targets_np[0] = -100
    targets_np[3] = -1
    targets_np[7] = vocab_size
    targets_np[12] = vocab_size + 999
    targets_np[18] = -100
    targets_mx = mx.array(targets_np)
    weights_mx = mx.array(rng.uniform(0.2, 3.0, size=(c_rows,)).astype(np.float32))

    nll = ce_fused_nll_metal(logits_mx, targets_mx)
    loss_vec, dlogits_bf16 = ce_fused_fwd_bwd_metal(logits_mx, targets_mx, weights_mx, out_bf16=True)
    _, dlogits_f32 = ce_fused_fwd_bwd_metal(logits_mx, targets_mx, weights_mx, out_bf16=False)
    mx.eval(nll, loss_vec, dlogits_bf16, dlogits_f32)

    nll_np = np.asarray(nll)
    loss_np = np.asarray(loss_vec)
    dl_bf16_np = np.asarray(dlogits_bf16.astype(mx.float32))
    dl_f32_np = np.asarray(dlogits_f32)

    for r in ignore_rows:
        assert nll_np[r] == 0.0
        assert loss_np[r] == 0.0
        assert np.all(dl_bf16_np[r] == 0.0)
        assert np.all(dl_f32_np[r] == 0.0)

    active_rows = [r for r in range(c_rows) if r not in ignore_rows]
    nll_active = ce_fused_nll_metal(logits_mx[active_rows], targets_mx[active_rows])
    loss_active, dl_active = ce_fused_fwd_bwd_metal(
        logits_mx[active_rows], targets_mx[active_rows], weights_mx[active_rows], out_bf16=False
    )
    mx.eval(nll_active, loss_active, dl_active)
    tol = 0.0 if (vocab_size % 4 == 0) else 1e-6
    np.testing.assert_allclose(nll_np[active_rows], np.asarray(nll_active), rtol=tol, atol=tol)
    np.testing.assert_allclose(loss_np[active_rows], np.asarray(loss_active), rtol=tol, atol=tol)
    np.testing.assert_allclose(dl_f32_np[active_rows], np.asarray(dl_active), rtol=tol, atol=tol)


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize("c_rows", [1, 17, 256, 1024, 2500])
def test_fast_head_ce_loss_and_grad_odd_vocab_and_chunk_sizes(c_rows: int) -> None:
    import mlx.core as mx
    import mlx.nn as nn

    from layerstream.models.mistral5_ce_fast import fast_head_ce_loss_and_grad

    class _ArrayHead(nn.Module):
        def __init__(self, weight: Any):
            super().__init__()
            self.weight = weight
            self.freeze()

        def __call__(self, x: Any) -> Any:
            w = self.weight
            x_cast = x if x.dtype == w.dtype else x.astype(w.dtype)
            return (x_cast @ mx.transpose(w)).astype(mx.float32)

    rng = np.random.default_rng(4200 + c_rows)
    vocab_size = 1031
    d_model = 192
    seq_len = c_rows + 32

    w_bf16 = mx.array((rng.standard_normal((vocab_size, d_model)) * 0.04).astype(np.float32)).astype(
        mx.bfloat16
    )
    head_mod = _ArrayHead(w_bf16)
    shift_h = mx.array((rng.standard_normal((seq_len, d_model)) * 0.5).astype(np.float32))
    mx.eval(w_bf16, shift_h)

    sup_idx = np.sort(rng.choice(seq_len, size=c_rows, replace=False)).astype(np.int32)
    y_sup = rng.integers(0, vocab_size, size=(c_rows,), dtype=np.int32)
    raw_w = rng.uniform(0.1, 2.2, size=(c_rows,)).astype(np.float32)
    tok_weights = (raw_w / np.sum(raw_w)).astype(np.float32)
    doc_w = 0.625

    ref_loss, ref_grad = _ref_eager_ce_loop(
        shift_h, sup_idx, y_sup, tok_weights, head_mod, doc_weight=doc_w, step_ce=256
    )
    got_loss, got_grad = fast_head_ce_loss_and_grad(
        shift_h, sup_idx, y_sup, tok_weights, head_mod, doc_weight=doc_w, chunk_tokens=128
    )

    rel_loss = abs(got_loss - ref_loss) / max(1e-12, abs(ref_loss))
    max_grad_diff = float(np.max(np.abs(np.asarray(got_grad) - np.asarray(ref_grad))))
    assert rel_loss < 1e-6, f"c_rows={c_rows}: rel_loss={rel_loss}"
    assert max_grad_diff < 1e-5, f"c_rows={c_rows}: max_grad_diff={max_grad_diff}"


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize("c_rows", [1, 17, 1024, 2500])
def test_fast_head_ce_tekken_262k_vocab_parity(c_rows: int) -> None:
    """Exact parity on real Tekken 262,144 vocabulary across C = 1, 17, 1024, 2500."""
    import mlx.core as mx
    import mlx.nn as nn

    from layerstream.models.mistral5_ce_fast import fast_head_ce_loss_and_grad

    class _ArrayHead(nn.Module):
        def __init__(self, weight: Any):
            super().__init__()
            self.weight = weight
            self.freeze()

        def __call__(self, x: Any) -> Any:
            w = self.weight
            x_cast = x if x.dtype == w.dtype else x.astype(w.dtype)
            return (x_cast @ mx.transpose(w)).astype(mx.float32)

    vocab_size = 262144
    d_model = 128
    seq_len = c_rows + 16
    mx.random.seed(900 + c_rows)
    w_bf16 = (mx.random.normal((vocab_size, d_model)) * 0.04).astype(mx.bfloat16)
    shift_h = (mx.random.normal((seq_len, d_model)) * 0.5).astype(mx.float32)
    mx.eval(w_bf16, shift_h)

    head_mod = _ArrayHead(w_bf16)
    rng = np.random.default_rng(900 + c_rows)
    sup_idx = np.sort(rng.choice(seq_len, size=c_rows, replace=False)).astype(np.int32)
    y_sup = rng.integers(0, vocab_size, size=(c_rows,), dtype=np.int32)
    raw_w = rng.uniform(0.05, 1.75, size=(c_rows,)).astype(np.float32)
    tok_weights = (raw_w / np.sum(raw_w)).astype(np.float32)
    doc_w = 0.85

    ref_loss, ref_grad = _ref_eager_ce_loop(
        shift_h, sup_idx, y_sup, tok_weights, head_mod, doc_weight=doc_w, step_ce=256
    )
    got_loss, got_grad = fast_head_ce_loss_and_grad(
        shift_h, sup_idx, y_sup, tok_weights, head_mod, doc_weight=doc_w, chunk_tokens=256
    )

    rel_loss = abs(got_loss - ref_loss) / max(1e-12, abs(ref_loss))
    max_grad_diff = float(np.max(np.abs(np.asarray(got_grad) - np.asarray(ref_grad))))
    assert rel_loss < 1e-6, f"V=262144 C={c_rows}: rel_loss={rel_loss}"
    assert max_grad_diff < 1e-5, f"V=262144 C={c_rows}: max_grad_diff={max_grad_diff}"


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
def test_duplicate_non_monotonic_sup_idx_and_generic_callable_fallbacks() -> None:
    import mlx.core as mx
    import mlx.nn as nn

    from layerstream.models.mistral5_ce_fast import fast_head_ce_loss_and_grad

    rng = np.random.default_rng(31415)
    vocab_size = 1031
    d_model = 256
    seq_len = 40

    shift_h = mx.array((rng.standard_normal((seq_len, d_model)) * 0.5).astype(np.float32))
    # Deliberately non-monotonic with duplicate indices across chunk boundaries:
    sup_idx = np.array([15, 2, 15, 0, 33, 2, 19, 15, 7, 33, 1, 2], dtype=np.int32)
    y_sup = rng.integers(0, vocab_size, size=(len(sup_idx),), dtype=np.int32)
    tok_weights = rng.uniform(0.2, 2.0, size=(len(sup_idx),)).astype(np.float32)
    doc_w = 1.35

    # 1. Pure callable lambda fallback (no `.weight` attribute):
    w_raw = mx.array((rng.standard_normal((vocab_size, d_model)) * 0.05).astype(np.float32)).astype(
        mx.bfloat16
    )
    mx.eval(shift_h, w_raw)
    fn_head = lambda x: (x.astype(mx.bfloat16) @ mx.transpose(w_raw)).astype(mx.float32)  # noqa: E731

    ref_loss_fn, ref_grad_fn = _ref_eager_ce_loop(
        shift_h, sup_idx, y_sup, tok_weights, fn_head, doc_weight=doc_w, step_ce=5
    )
    got_loss_fn, got_grad_fn = fast_head_ce_loss_and_grad(
        shift_h, sup_idx, y_sup, tok_weights, fn_head, doc_weight=doc_w, chunk_tokens=5
    )
    assert abs(got_loss_fn - ref_loss_fn) / max(1e-12, abs(ref_loss_fn)) < 1e-6
    assert float(np.max(np.abs(np.asarray(got_grad_fn) - np.asarray(ref_grad_fn)))) < 1e-5

    # 2. `_Fast8HeadModule`-style quantized head (`int8` `.weight` + `float16` `.scales`):
    class _MockFast8Head(nn.Module):
        def __init__(self, w_i8: Any, sc_f16: Any):
            super().__init__()
            self.weight = w_i8
            self.scales = sc_f16
            self.freeze()

        def __call__(self, x: Any) -> Any:
            d = int(x.shape[-1])
            x2 = x.reshape(-1, d).astype(mx.float32)
            n_blocks = int(self.scales.shape[0])
            block_sz = d // n_blocks
            xb = x2.reshape(-1, n_blocks, block_sz)
            wb = self.weight.reshape(self.weight.shape[0], n_blocks, block_sz).astype(mx.float32)
            acc = mx.zeros((x2.shape[0], self.weight.shape[0]), dtype=mx.float32)
            sc_f32 = self.scales.astype(mx.float32)
            for b_i in range(n_blocks):
                part = xb[:, b_i, :] @ mx.transpose(wb[:, b_i, :])
                acc = acc + part * sc_f32[b_i : b_i + 1, :]
            return acc.reshape(*x.shape[:-1], self.weight.shape[0])

    w_i8 = mx.array(rng.integers(-64, 64, size=(vocab_size, d_model), dtype=np.int8))
    sc_f16 = mx.array((rng.uniform(0.005, 0.02, size=(d_model // 128, vocab_size))).astype(np.float16))
    fast8_head = _MockFast8Head(w_i8, sc_f16)
    mx.eval(w_i8, sc_f16)

    ref_loss_q, ref_grad_q = _ref_eager_ce_loop(
        shift_h, sup_idx, y_sup, tok_weights, fast8_head, doc_weight=doc_w, step_ce=5
    )
    got_loss_q, got_grad_q = fast_head_ce_loss_and_grad(
        shift_h, sup_idx, y_sup, tok_weights, fast8_head, doc_weight=doc_w, chunk_tokens=5
    )
    assert abs(got_loss_q - ref_loss_q) / max(1e-12, abs(ref_loss_q)) < 1e-6
    assert float(np.max(np.abs(np.asarray(got_grad_q) - np.asarray(ref_grad_q)))) < 1e-5


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
def test_fast_head_supervised_nll_sum_and_chunk_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx
    import mlx.nn as nn

    from layerstream.loss import mlx_chunked_supervised_nll_sum
    from layerstream.models.mistral5_ce_fast import (
        choose_ce_chunk_tokens,
        fast_head_supervised_nll_sum,
    )

    monkeypatch.delenv("LAYERSTREAM_FAST_CE_CHUNK", raising=False)
    assert choose_ce_chunk_tokens(256, vocab_size=262144) == 1024
    assert choose_ce_chunk_tokens(256, vocab_size=1031) == 256
    assert choose_ce_chunk_tokens(64, vocab_size=262144) == 64

    monkeypatch.setenv("LAYERSTREAM_FAST_CE_CHUNK", "2048")
    assert choose_ce_chunk_tokens(256, vocab_size=262144) == 2048
    monkeypatch.delenv("LAYERSTREAM_FAST_CE_CHUNK", raising=False)

    class _ArrayHead(nn.Module):
        def __init__(self, weight: Any):
            super().__init__()
            self.weight = weight
            self.freeze()

        def __call__(self, x: Any) -> Any:
            w = self.weight
            x_cast = x if x.dtype == w.dtype else x.astype(w.dtype)
            return (x_cast @ mx.transpose(w)).astype(mx.float32)

    rng = np.random.default_rng(2026)
    vocab_size = 1031
    d_model = 96
    seq_len = 85
    w_bf16 = mx.array((rng.standard_normal((vocab_size, d_model)) * 0.05).astype(np.float32)).astype(
        mx.bfloat16
    )
    head_mod = _ArrayHead(w_bf16)
    hidden = mx.array((rng.standard_normal((1, seq_len, d_model)) * 0.6).astype(np.float32))
    labels = rng.integers(0, vocab_size, size=(seq_len,), dtype=np.int32)
    labels[:12] = -100
    labels[40:50] = -100

    ref_matches: list[bool] = []
    ref_nll, ref_cnt = mlx_chunked_supervised_nll_sum(
        hidden,
        labels,
        lambda hc: head_mod(hc).astype(mx.float32),
        chunk_tokens=32,
        matches=ref_matches,
    )

    got_matches: list[bool] = []
    got_nll, got_cnt = fast_head_supervised_nll_sum(
        hidden,
        labels,
        head_mod,
        chunk_tokens=32,
        matches=got_matches,
    )
    mx.eval(ref_nll, got_nll)

    assert got_cnt == ref_cnt
    assert bool(got_matches and all(got_matches)) == bool(ref_matches and all(ref_matches))
    rel = abs(float(got_nll.item()) - float(ref_nll.item())) / max(1e-12, abs(float(ref_nll.item())))
    assert rel < 1e-6


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
@pytest.mark.parametrize("vocab_size", [1031, 4096])
@pytest.mark.parametrize("tg_threads", [512, 256])
def test_adversarial_nan_inf_zero_weight_and_all_neginf_rows(
    vocab_size: int, tg_threads: int
) -> None:
    """Verify [P0-1] and [P1-1]: NaN/+inf propagation, all--inf zeroing, and w_i==0 immunity."""
    import mlx.core as mx

    from layerstream.models.mistral5_ce_fast import ce_fused_fwd_bwd_metal, ce_fused_nll_metal

    rng = np.random.default_rng(880 + vocab_size + tg_threads)
    logits_np = (rng.standard_normal((8, vocab_size)) * 1.5).astype(np.float32)
    # Row 0: clean finite row
    # Row 1: single NaN inside vec4 region (col 5)
    logits_np[1, 5] = np.nan
    # Row 2: single NaN in odd tail (col vocab_size - 1)
    logits_np[2, vocab_size - 1] = np.nan
    # Row 3: single +inf (col 9) -> logits - max produces NaN in IEEE softmax
    logits_np[3, 9] = np.inf
    # Row 4: all -inf row -> must NOT contaminate dlogits with NaN (-inf - -inf)
    logits_np[4, :] = -np.inf
    # Row 5: w_i == 0.0f with +inf / -inf / NaN in logits -> early-exit 0.0 loss & 0.0 grad!
    logits_np[5, 0] = np.inf
    logits_np[5, 1] = -np.inf
    logits_np[5, 2] = np.nan
    # Row 6: finite row with w_i == NaN -> must propagate NaN!
    # Row 7: target logit is -inf while other logits are finite -> loss = +inf, finite grad!
    logits_np[7, 3] = -np.inf

    targets_np = np.array([2, 2, 2, 2, 2, 2, 2, 3], dtype=np.int32)
    weights_np = np.array([1.25, 1.0, 1.0, 1.0, 1.0, 0.0, np.nan, 0.5], dtype=np.float32)

    logits_mx = mx.array(logits_np)
    targets_mx = mx.array(targets_np)
    weights_mx = mx.array(weights_np)

    nll = ce_fused_nll_metal(logits_mx, targets_mx, tg_threads=tg_threads)
    loss_vec, dlogits_bf16 = ce_fused_fwd_bwd_metal(
        logits_mx, targets_mx, weights_mx, out_bf16=True, tg_threads=tg_threads
    )
    _, dlogits_f32 = ce_fused_fwd_bwd_metal(
        logits_mx, targets_mx, weights_mx, out_bf16=False, tg_threads=tg_threads
    )
    mx.eval(nll, loss_vec, dlogits_bf16, dlogits_f32)

    nll_np = np.asarray(nll)
    loss_np = np.asarray(loss_vec)
    dl_bf16_np = np.asarray(dlogits_bf16.astype(mx.float32))
    dl_f32_np = np.asarray(dlogits_f32)

    # Row 0: finite positive loss & finite grads summing to ~0
    assert np.isfinite(nll_np[0]) and nll_np[0] > 0.0
    assert np.isfinite(loss_np[0]) and loss_np[0] > 0.0
    assert np.all(np.isfinite(dl_f32_np[0]))
    assert abs(float(np.sum(dl_f32_np[0]))) < 1e-3

    # Rows 1, 2, 3: NaN / +inf in logits must propagate NaN (never silently 0.0!)
    for r in (1, 2, 3):
        assert np.isnan(nll_np[r]), f"row {r} nll should be NaN, got {nll_np[r]}"
        assert np.isnan(loss_np[r]), f"row {r} loss should be NaN, got {loss_np[r]}"
        assert np.all(np.isnan(dl_f32_np[r])), f"row {r} dlogits_f32 should be NaN"
        assert np.all(np.isnan(dl_bf16_np[r])), f"row {r} dlogits_bf16 should be NaN"

    # Row 4: all -inf -> clean 0.0 loss and 0.0 dlogits (no NaN contamination!)
    assert nll_np[4] == 0.0
    assert loss_np[4] == 0.0
    assert np.all(dl_f32_np[4] == 0.0)
    assert np.all(dl_bf16_np[4] == 0.0)

    # Row 5: w_i == 0.0 -> clean 0.0 loss and 0.0 dlogits despite inf/NaN logits
    assert loss_np[5] == 0.0
    assert np.all(dl_f32_np[5] == 0.0)
    assert np.all(dl_bf16_np[5] == 0.0)

    # Row 6: w_i == NaN -> NaN loss and NaN dlogits
    assert np.isnan(loss_np[6])
    assert np.all(np.isnan(dl_f32_np[6]))
    assert np.all(np.isnan(dl_bf16_np[6]))

    # Row 7: target logit == -inf with finite peers -> +inf loss, finite grad (-w_i at target)
    assert np.isposinf(nll_np[7])
    assert np.isposinf(loss_np[7])
    assert np.all(np.isfinite(dl_f32_np[7]))
    np.testing.assert_allclose(dl_f32_np[7, 3], -0.5, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU required")
def test_adversarial_unaligned_sliced_constant_buffer_and_head_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify [P1-2], [P2-3], and [P2-4]: non-16B sliced views, trainable rejection, and softcap heads."""
    import mlx.core as mx
    import mlx.nn as nn

    from layerstream.models.mistral5_ce_fast import (
        ce_fused_fwd_bwd_metal,
        ce_fused_nll_metal,
        fast_head_ce_loss_and_grad,
    )

    rng = np.random.default_rng(991)
    vocab_size = 1031
    # Small tensor (< 16 KiB) so MLX binds `const constant T*`, then slice at odd row 1
    # (`offset = 1031 * sizeof(T)`, NOT 16B or 8B aligned!)
    full_f32 = mx.array((rng.standard_normal((6, vocab_size)) * 1.2).astype(np.float32))
    full_bf16 = full_f32.astype(mx.bfloat16)
    mx.eval(full_f32, full_bf16)

    sub_f32 = full_f32[1:5]
    sub_bf16 = full_bf16[1:5]
    y_sub = mx.array([10, 511, 1029, 1030], dtype=mx.int32)
    w_sub = mx.array([0.5, 1.2, 0.8, 1.5], dtype=mx.float32)

    ref_nll_f32 = nn.losses.cross_entropy( mx.array(np.asarray(sub_f32)), y_sub, reduction="none")
    got_nll_f32 = ce_fused_nll_metal(sub_f32, y_sub)
    got_loss_f32, got_dl_f32 = ce_fused_fwd_bwd_metal(sub_f32, y_sub, w_sub, out_bf16=False)

    ref_nll_bf16 = nn.losses.cross_entropy(
        mx.array(np.asarray(sub_bf16.astype(mx.float32))), y_sub, reduction="none"
    )
    got_nll_bf16 = ce_fused_nll_metal(sub_bf16, y_sub)
    got_loss_bf16, got_dl_bf16 = ce_fused_fwd_bwd_metal(sub_bf16, y_sub, w_sub, out_bf16=True)
    mx.eval(ref_nll_f32, got_nll_f32, got_loss_f32, got_dl_f32, ref_nll_bf16, got_nll_bf16, got_loss_bf16, got_dl_bf16)

    np.testing.assert_allclose(np.asarray(got_nll_f32), np.asarray(ref_nll_f32), rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(np.asarray(got_nll_bf16), np.asarray(ref_nll_bf16), rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(got_loss_f32), np.asarray(ref_nll_f32) * np.asarray(w_sub), rtol=1e-6, atol=1e-5
    )

    # Verify ops fallback parity when Metal fastpath is disabled via env var:
    monkeypatch.setenv("LAYERSTREAM_DISABLE_FAST_CE_METAL", "1")
    ops_loss, ops_dl = ce_fused_fwd_bwd_metal(sub_f32, y_sub, w_sub, out_bf16=False)
    mx.eval(ops_loss, ops_dl)
    monkeypatch.delenv("LAYERSTREAM_DISABLE_FAST_CE_METAL", raising=False)
    np.testing.assert_allclose(np.asarray(ops_loss), np.asarray(got_loss_f32), rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(np.asarray(ops_dl), np.asarray(got_dl_f32), rtol=1e-5, atol=1e-6)

    # [P2-3] Trainable `nn.Linear` head must be rejected with ValueError:
    d_model = 64
    shift_h = mx.array((rng.standard_normal((10, d_model)) * 0.5).astype(np.float32))
    trainable_head = nn.Linear(d_model, vocab_size, bias=False)
    with pytest.raises(ValueError, match="frozen head_mod"):
        fast_head_ce_loss_and_grad(
            shift_h,
            np.array([0, 2, 4], dtype=np.int32),
            np.array([1, 2, 3], dtype=np.int32),
            np.array([0.3, 0.3, 0.4], dtype=np.float32),
            trainable_head,
        )

    # [P2-4] Shape validation on mismatched y_sup / tok_weights:
    frozen_linear = nn.Linear(d_model, vocab_size, bias=False)
    frozen_linear.freeze()
    with pytest.raises(ValueError, match="y_sup shape"):
        fast_head_ce_loss_and_grad(
            shift_h,
            np.array([0, 2, 4], dtype=np.int32),
            np.array([1, 2], dtype=np.int32),
            np.array([0.3, 0.3, 0.4], dtype=np.float32),
            frozen_linear,
        )
    with pytest.raises(ValueError, match="tok_weights shape"):
        fast_head_ce_loss_and_grad(
            shift_h,
            np.array([0, 2, 4], dtype=np.int32),
            np.array([1, 2, 3], dtype=np.int32),
            np.array([0.5, 0.5], dtype=np.float32),
            frozen_linear,
        )

    # [P2-3] Custom frozen module with only `.weight` AND non-linear forward transform (softcap)
    # must NOT be treated as a pure linear GEMM head:
    class _SoftcapHead(nn.Module):
        def __init__(self, weight: Any):
            super().__init__()
            self.weight = weight
            self.freeze()

        def __call__(self, x: Any) -> Any:
            raw = (x.astype(self.weight.dtype) @ mx.transpose(self.weight)).astype(mx.float32)
            return 5.0 * mx.tanh(raw / 5.0)

    w_sc = mx.array((rng.standard_normal((vocab_size, d_model)) * 0.8).astype(np.float32)).astype(
        mx.bfloat16
    )
    sc_head = _SoftcapHead(w_sc)
    mx.eval(shift_h, w_sc)
    sup_idx = np.array([1, 4, 7, 9], dtype=np.int32)
    y_sup = np.array([12, 345, 678, 1030], dtype=np.int32)
    tw = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)

    ref_sc_loss, ref_sc_grad = _ref_eager_ce_loop(shift_h, sup_idx, y_sup, tw, sc_head, doc_weight=1.0)
    got_sc_loss, got_sc_grad = fast_head_ce_loss_and_grad(
        shift_h, sup_idx, y_sup, tw, sc_head, doc_weight=1.0
    )
    assert abs(got_sc_loss - ref_sc_loss) / max(1e-12, abs(ref_sc_loss)) < 1e-6
    assert float(np.max(np.abs(np.asarray(got_sc_grad) - np.asarray(ref_sc_grad)))) < 1e-5


@pytest.mark.skipif(
    not _mlx_gpu_available() or os.environ.get("RUN_CE_BENCHMARK", "0") != "1",
    reason="Set RUN_CE_BENCHMARK=1 under gpu-lock.sh to run full 15,980 x 262,144 timing benchmark",
)
def test_benchmark_15980_x_262144_bf16_head() -> None:
    import time

    import mlx.core as mx
    import mlx.nn as nn

    from layerstream.loss import mlx_chunked_supervised_nll_sum
    from layerstream.models.mistral5_ce_fast import (
        fast_head_ce_loss_and_grad,
        fast_head_supervised_nll_sum,
    )

    class _ArrayHead(nn.Module):
        def __init__(self, weight: Any):
            super().__init__()
            self.weight = weight
            self.freeze()

        def __call__(self, x: Any) -> Any:
            w = self.weight
            x_cast = x if x.dtype == w.dtype else x.astype(w.dtype)
            return (x_cast @ mx.transpose(w)).astype(mx.float32)

    n_sup = 15980
    seq_len = 16384
    d_model = 3072
    vocab_size = 262144

    mx.random.seed(123)
    w_bf16 = (mx.random.normal((vocab_size, d_model)) * 0.02).astype(mx.bfloat16)
    shift_h = (mx.random.normal((seq_len - 1, d_model)) * 0.5).astype(mx.float32)
    mx.eval(w_bf16, shift_h)
    mx.synchronize()

    head_mod = _ArrayHead(w_bf16)
    rng = np.random.default_rng(123)
    sup_idx = np.sort(rng.choice(seq_len - 1, size=n_sup, replace=False)).astype(np.int32)
    y_sup = rng.integers(0, vocab_size, size=(n_sup,), dtype=np.int32)
    raw_w = rng.uniform(0.1, 1.5, size=(n_sup,)).astype(np.float32)
    tok_weights = (raw_w / np.sum(raw_w)).astype(np.float32)
    doc_w = 0.126

    # Warmup fast path (compiles Metal kernel)
    _, warm_g = fast_head_ce_loss_and_grad(
        shift_h, sup_idx[:256], y_sup[:256], tok_weights[:256], head_mod, doc_weight=doc_w
    )
    mx.eval(warm_g)
    mx.synchronize()
    del warm_g
    mx.clear_cache()

    t0 = time.perf_counter()
    fast_loss, fast_grad = fast_head_ce_loss_and_grad(
        shift_h, sup_idx, y_sup, tok_weights, head_mod, doc_weight=doc_w, chunk_tokens=256
    )
    mx.eval(fast_grad)
    mx.synchronize()
    t_fast = time.perf_counter() - t0

    mx.clear_cache()
    t1 = time.perf_counter()
    ref_loss, ref_grad = _ref_eager_ce_loop(
        shift_h, sup_idx, y_sup, tok_weights, head_mod, doc_weight=doc_w, step_ce=256
    )
    mx.eval(ref_grad)
    mx.synchronize()
    t_old = time.perf_counter() - t1

    rel_loss = abs(fast_loss - ref_loss) / max(1e-12, abs(ref_loss))
    max_grad_diff = float(mx.max(mx.abs(fast_grad - ref_grad)).item())

    # Also benchmark forward-only NLL (24-task validation path):
    labels_full = np.full((seq_len,), -100, dtype=np.int32)
    labels_full[sup_idx + 1] = y_sup
    hidden_3d = mx.concatenate([shift_h, mx.zeros((1, d_model), dtype=mx.float32)], axis=0).reshape(
        1, seq_len, d_model
    )
    mx.eval(hidden_3d)
    mx.synchronize()

    warm_nll, _ = fast_head_supervised_nll_sum(hidden_3d[:, :64, :], labels_full[:64], head_mod)
    mx.eval(warm_nll)
    mx.synchronize()

    t2 = time.perf_counter()
    fast_nll, _ = fast_head_supervised_nll_sum(hidden_3d, labels_full, head_mod, chunk_tokens=256)
    mx.eval(fast_nll)
    mx.synchronize()
    t_nll_fast = time.perf_counter() - t2

    t3 = time.perf_counter()
    old_nll, _ = mlx_chunked_supervised_nll_sum(
        hidden_3d, labels_full, lambda hc: head_mod(hc).astype(mx.float32), chunk_tokens=256
    )
    mx.eval(old_nll)
    mx.synchronize()
    t_nll_old = time.perf_counter() - t3

    rel_nll = abs(float(fast_nll.item()) - float(old_nll.item())) / max(1e-12, abs(float(old_nll.item())))
    print(
        f"\n[BENCH SFT 15980x262144] old={t_old:.3f}s fast={t_fast:.3f}s "
        f"speedup={t_old / max(1e-9, t_fast):.2f}x rel_loss={rel_loss:.3e} max_grad_diff={max_grad_diff:.3e}"
    )
    print(
        f"[BENCH NLL 15980x262144] old={t_nll_old:.3f}s fast={t_nll_fast:.3f}s "
        f"speedup={t_nll_old / max(1e-9, t_nll_fast):.2f}x rel_nll={rel_nll:.3e}"
    )
    assert rel_loss < 1e-6
    assert max_grad_diff < 1e-5
    assert rel_nll < 1e-6
