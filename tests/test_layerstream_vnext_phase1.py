"""Phase 1 contract tests: numerical kernels, identity migration, and real cached training."""

import base64
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

from layerstream import attribution, data, datasets, loss as scoring, trainer
from layerstream.backends.base import reference_adapter_digest, reference_row
from layerstream.cli import _build_run_config_from_args, build_parser
from layerstream.config import CacheConfig, EvalConfig, RunConfig
from layerstream.data import PreparedDataset, SimpleTokenizerAdapter, TokenizedExample, prepare_dataset, tokenize_records
from layerstream.datasets import matches_question_bank, pair_key, question_bank
from layerstream.evaluator import validation_subset
from layerstream.loss import DpoScoringSpec, extract_code_span_indices
from layerstream.quant_cache import PackedBoundaryCache, acquire_cache_lock, token_row_key
from layerstream.supervisor import JobSupervisor


def _ls_example(labels, mask=None, *, pair_id="a", chosen=True, think_end=(3,)):
    ids = [6 if i == -100 else i for i in labels]
    return TokenizedExample(f"{pair_id}-{chosen}", token_row_key(ids), pair_id, ids, labels, "prompt", "answer",
                      pair_id=pair_id, is_chosen=chosen, span_mask=mask, eos_ids=(0, 5), think_end_ids=think_end)


def _ls_fp64_pair(norm):
    # Explicit supervision gaps on chosen, inferred spans on rejected. Neither
    # the dense reference nor its VJP uses the production span partitioner.
    examples = (_ls_example([-100, 2, 3, 1, -100, 4, 3, 2, 0], [0, 1, 2, 3, 0, 1, 2, 3, 3]),
                _ls_example([-100, 2, 3, 2, 1, 0], chosen=False))
    tags = ([1, 2, 3, 1, 2, 3, 3], [1, 2, 3, 3, 3])
    rng = np.random.default_rng(913)
    logits, scores, anchors, jacobians = [], [], [], []
    for ex, spans in zip(examples, tags):
        x = rng.normal(size=(1, ex.seq_len, 7)).astype(np.float32)
        logits.append(x)
        y = np.asarray(ex.labels[1:])
        pos = np.flatnonzero(y != -100)
        active = x[0, pos].astype(np.float64)
        logp = active - np.logaddexp.reduce(active, axis=-1, keepdims=True)
        ce = -logp[np.arange(len(pos)), y[pos]]
        mean = np.full(len(pos), 1 / len(pos))
        span = np.array([(.15, .05, .80)[tag - 1] / spans.count(tag) for tag in spans])
        a = span if norm == "span" else mean
        w = np.ones_like(a) if norm == "sum" else a
        scores.append(-ce @ w)
        anchors.append(ce @ a)
        dce = np.exp(logp)
        dce[np.arange(len(pos)), y[pos]] -= 1
        jacobians.append((pos, dce, w, a))
    margin = .37 * ((scores[0] + 3.5) - (scores[1] + 2.1))
    objective = np.logaddexp(0., -margin) + .21 * anchors[0]
    k = .37 / (1. + np.exp(margin))
    grads = []
    for i, (pos, dce, w, a) in enumerate(jacobians):
        grad = np.zeros_like(logits[i], dtype=np.float64)
        grad[0, pos] = dce * (k * w + .21 * a if i == 0 else -k * w)[:, None]
        grads.append(grad)
    return examples, logits, scores, anchors, objective, margin, grads


@pytest.mark.parametrize("norm", ["sum", "mean", "span"])
@pytest.mark.parametrize("engine", ["torch", "mlx"])
def test_vnext_t01_dense_fp64_rpo_and_preclip_gradients(norm, engine):
    examples, logits, scores, anchors, objective, margin, grads = _ls_fp64_pair(norm)
    spec = scoring.DpoScoringSpec(beta=.37, norm=norm, nll_weight=.21)
    if engine == "torch":
        torch = pytest.importorskip("torch")
        xs = [torch.tensor(x, requires_grad=True) for x in logits]
        head = torch.nn.Identity()
        evaluate = scoring.torch_evaluate_row
    else:
        mx = pytest.importorskip("mlx.core")
        xs = [mx.array(x) for x in logits]
        head = lambda x: x
        evaluate = scoring.mlx_evaluate_row
    rows = [evaluate(x, ex, head, scoring_spec=spec, chunk_tokens=2) for x, ex in zip(xs, examples)]
    for i, row in enumerate(rows):
        assert row["dpo_score"] == pytest.approx(scores[i], abs=3e-6)
        assert row["dpo_anchor_nll"] == pytest.approx(anchors[i], abs=1e-6)
        assert row["nll_sum"] == pytest.approx(row["nll"] * examples[i].supervised_tokens, abs=1e-12)
    if engine == "torch":
        (c, anchor), (r, _) = [scoring.torch_dpo_scores(x, ex, head, spec, chunk_tokens=2)
                                for x, ex in zip(xs, examples)]
        loss, actual_margin = scoring.torch_dpo_pair_loss(spec, c, r, -3.5, -2.1, anchor)
        loss.backward()
        actual = loss.item()
        actual_grads = [x.grad.numpy() for x in xs]
    else:
        pair = scoring.compute_dpo_pair_loss_and_weights(
            spec, rows[0]["dpo_score"], rows[1]["dpo_score"], -3.5, -2.1, rows[0]["dpo_anchor_nll"])
        actual, actual_margin = pair.loss, pair.margin
        actual_grads = []
        for x, ex, scale, anchor in zip(xs, examples, (pair.chosen_ce, pair.rejected_ce), (pair.anchor_ce, 0.)):
            _, grad = scoring.mlx_weighted_ce_vjp(x, ex, head, spec, scale, anchor, chunk_tokens=2)
            actual_grads.append(np.asarray(grad))
    assert actual == pytest.approx(objective, abs=2e-6)
    assert actual_margin == pytest.approx(margin, abs=2e-6)
    for got, expected in zip(actual_grads, grads):
        np.testing.assert_allclose(got, expected, rtol=2e-5, atol=2e-7)


@pytest.mark.parametrize("margin,q", [(-1000., 1.), (0., .5), (1000., 0.)])
def test_vnext_t02_extreme_score_derivatives(margin, q):
    spec = scoring.DpoScoringSpec(beta=.25, nll_weight=.125)
    pair = scoring.compute_dpo_pair_loss_and_weights(spec, margin * 4, 0., 0., 0., 2.)
    assert pair.loss == pytest.approx(np.logaddexp(0., -margin) + .25, abs=1e-14)
    assert (pair.chosen_ce, pair.rejected_ce, pair.anchor_ce) == (.25 * q, -.25 * q, .125)
    torch = pytest.importorskip("torch")
    scores = torch.tensor([margin * 4, 0., 2.], dtype=torch.float64, requires_grad=True)
    loss, _ = scoring.torch_dpo_pair_loss(spec, scores[0], scores[1], 0., 0., scores[2])
    loss.backward()
    assert scores.grad.tolist() == [-.25 * q, .25 * q, .125]


def _ls_epoch_draws(units):
    from layerstream.optimizations import TokenBudgetScheduler

    # Draw the last unit of one epoch and both of the next, selecting an
    # epoch where the shuffle places the same pair on either side.
    for seed in range(32):
        sampler = TokenBudgetScheduler(units, seed=seed)
        sampler.next_step_microbatches(1, 1)
        (rows,), _ = sampler.next_step_microbatches(2, 3)
        if rows[0].pair_id == rows[2].pair_id:
            return rows
    raise AssertionError("no epoch-boundary repeat")


def _ls_units():
    return [[_ls_example([-100, 0], pair_id="a"), _ls_example([-100, 1], pair_id="a", chosen=False)],
            [_ls_example([-100, 1], pair_id="b"), _ls_example([-100, 0], pair_id="b", chosen=False)]]


def test_vnext_t03_actual_torch_step_pair_average_once(tmp_path):
    torch = pytest.importorskip("torch")
    from layerstream.backends.torch_backend import TorchStreamingBackend

    rows = _ls_epoch_draws(_ls_units())
    # Minimal CPU suffix: trainable 2x2 final projection and an identity head.
    # At zero logits dL/dW[:,0] is [-beta/2,beta/2] for A, negated for B.
    with PackedBoundaryCache(tmp_path, {"boundary_layer": 0}, cache_dtype="bf16") as cache:
        ctx = cache.bind_reference_context({"suffix": "two-token"})
        for ex in rows:
            cache.put(ex.cache_key, np.eye(2, dtype=np.float32))
            cache.set_ref_logprob(ex.cache_key, -np.log(2.), labels=ex.labels, ctx=ctx)
        for batch_size, accum in ((1, 3), (3, 1)):
            cfg = RunConfig("tiny", "rows", str(tmp_path), objective="dpo", backend="torch",
                            dpo_beta=.6, batch_size=batch_size, grad_accum_steps=accum, learning_rate=.1)
            backend = TorchStreamingBackend.__new__(TorchStreamingBackend)
            backend.device, backend.compute_dtype = torch.device("cpu"), torch.float32
            backend.backbone = torch.nn.Module()
            backend.backbone.layers = torch.nn.ModuleList()
            backend.backbone.norm = torch.nn.Linear(2, 2, bias=False, device="meta").to_empty(device="cpu")
            weight = backend.backbone.norm.weight
            weight.detach().zero_()
            backend.causal_lm = torch.nn.Module()
            backend.causal_lm.lm_head = torch.nn.Identity()
            backend.boundary_layer = 0
            backend.loop_core_range = backend._geometry = backend.workspace_entry = None
            backend.lora_modules = {}
            backend._lora_params, backend._entry_params = [weight], []
            backend.optimizer = torch.optim.SGD([weight], lr=.1)
            backend.configure_references(cfg, ctx)
            stats = backend.train_step(rows, cache, step=1, total_steps=2, config=cfg)
            sign = 1 if rows[0].pair_id == "a" else -1
            np.testing.assert_allclose(weight.grad.numpy(), sign * np.array([[-.1, 0.], [.1, 0.]]), atol=1e-7)
            assert stats["supervised_tokens"] == 6
            assert stats["loss"] == pytest.approx(np.log(2.), abs=1e-6)
            # Finite FP64 anchor objective, overflowing cotangent at the FP32
            # head. Clipping must not turn this into an optimizer update.
            before = weight.detach().clone()
            cfg.dpo_nll_weight = 1e40
            with pytest.raises(ValueError, match="finite gradient"):
                backend.train_step(rows, cache, step=2, total_steps=2, config=cfg)
            assert torch.equal(weight.detach(), before)


def test_vnext_t04_epoch_boundary_multiplicity_and_pair_exposures():

    rows = _ls_epoch_draws(_ls_units())
    pairs = scoring.ordered_pairs(rows)
    a, b = pair_key(*rows[:2]), pair_key(*rows[-2:])
    assert a != b
    assert [pair_key(c, r) for c, r in pairs] == [a, a, b]
    for invalid in (rows[:-1], rows[1:3], [rows[0], rows[-1]], [rows[0], rows[0]], []):
        with pytest.raises(ValueError):
            scoring.ordered_pairs(invalid)


@pytest.mark.parametrize("head_kind", ["mistral", "stq"])
def test_vnext_t05_mlx_backward_peak_and_checkpoint_parity(head_kind):
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    rng = np.random.default_rng(846)
    if head_kind == "mistral":
        from layerstream.models.mistral5_mlx import Mistral5Linear

        n, dim, vocab = 2048, 32, 4096
        head = Mistral5Linear(mx.array(rng.normal(0, .1, (vocab, dim)).astype(np.float32)), out_dtype=mx.float32)
    else:
        from layerstream.models.stq import STQLinear

        n, dim, vocab = 257, 128, 128
        cfg = dict(format="stq", codebook="pair1", codebook_table="pair1-w16-v1",
                   codebook_digest="c089b4eb", window=16)
        scale = mx.full((dim,), .25)
        head = STQLinear(mx.array(rng.integers(65536, size=(8, 8, 64), dtype=np.uint16)),
                         scale, scale, {"trunk_quant": cfg})
    x = mx.array(rng.normal(size=(1, n + 1, dim)).astype(np.float32))
    y = mx.array(rng.integers(vocab, size=n, dtype=np.int32))
    ex = _ls_example([-100] + y.tolist(), think_end=())
    spec = scoring.DpoScoringSpec(norm="mean", nll_weight=.2)
    mx.eval(x, y, head.parameters())
    # Run all peak measurements before creating the dense graph. Metal may
    # release dense temporaries asynchronously after its final command buffer.
    measurements = []
    for scale, anchor in ((.25, .2), (-.25, 0.)):
        for chunk in (16, 64):
            sizes = []

            def project(h):
                sizes.append(h.shape[0])
                return head(h)

            mx.synchronize()
            mx.reset_peak_memory()
            baseline = mx.get_active_memory()
            value, grad = scoring.mlx_weighted_ce_vjp(x, ex, project, spec, scale, anchor, chunk_tokens=chunk)
            mx.eval(value, grad)
            peak = mx.get_peak_memory() - baseline
            assert max(sizes) <= chunk
            if head_kind == "mistral":
                # Even one full FP32 vocabulary activation would breach this bound.
                assert 0 < peak < n * vocab * 4, (chunk, peak)
            measurements.append((scale + anchor, value, grad))

    def dense(h):
        return nn.losses.cross_entropy(head(h[0, :-1]), y, reduction="mean")

    ref_value, ref_grad = mx.value_and_grad(dense)(x)
    mx.eval(ref_value, ref_grad)
    for multiplier, value, grad in measurements:
        assert value.item() == pytest.approx(multiplier * ref_value.item(), abs=2e-5)
        np.testing.assert_allclose(np.asarray(grad), multiplier * np.asarray(ref_grad), rtol=.01, atol=2e-6)
    bad = mx.full((1, 2, dim), float("nan"))
    with pytest.raises(ValueError, match="finite"):
        scoring.mlx_evaluate_row(bad, _ls_example([-100, 1]), head, scoring_spec=spec, chunk_tokens=64)


def test_vnext_t05_nonfinite_pair_inputs_and_overflow():
    spec = scoring.DpoScoringSpec(beta=2., nll_weight=2.)
    for i in range(5):
        args = [0.] * 5
        args[i] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            scoring.compute_dpo_pair_loss_and_weights(spec, *args)
    for args in [(1e308, 0., 0., 0., 0.), (0., 0., 0., 0., 1e308)]:
        with pytest.raises(ValueError, match="finite"):
            scoring.compute_dpo_pair_loss_and_weights(spec, *args)


def test_vnext_t06_shifted_masks_direct_answers_and_empty_code():
    from layerstream.config import parse_span_shares

    labels = [-100, 4, 3, 2, 0]
    for mask in ([0, 1, 2, 3], [0, 1, 2, 3, 259], [0, 1, 2, -1, 3], [0, 0, 0, 0, 0],
                 [1, 1, 2, 3, 3], [0, 1, 2, 2.5, 3]):
        with pytest.raises(ValueError, match="span_mask"):
            scoring.shifted_span_tags(labels, mask)
    with pytest.raises(ValueError, match="supervised"):
        scoring.shifted_span_tags([1, -100, -100])
    with pytest.raises(ValueError):
        parse_span_shares("1e308,1e308,1")
    with pytest.raises(ValueError):
        scoring.normalized_span_shares((1e308, 1e308, 1.))
    with pytest.raises(ValueError, match="mass"):
        scoring.compute_fixed_share_token_weights([-100, 3], think_end_id=3, span_shares="1,0,0")
    pos, ids, weights, fixed = scoring.compute_fixed_share_token_weights(
        labels, think_end_id=3, span_mask_np=[0, 3, 3, 3, 3], span_shares=".1,.1,.8")
    assert not fixed and pos.tolist() == [0, 1, 2, 3] and ids.tolist() == labels[1:]
    np.testing.assert_allclose(weights, .25)
    extract = scoring.extract_code_span_indices
    assert extract([-100, 3], think_end_ids=(3,)) is None
    assert extract([-100, 0], eos_ids=(0,)) is None
    assert extract([-100, 1, 3, 0], [0, 1, 2, 3], eos_ids=(0,)) is None
    assert extract(labels, [0, 3, 3, 3, 3], (3,), (0,)).tolist() == [0, 1, 2]
    assert extract([-100, 1, 3, 6, -100, 2, 0], think_end_ids=(3,), eos_ids=(0,)).tolist() == [4]
    multi = [-100, 4, 3, 1, 2, 3, 1, 4, 0]
    assert extract(multi, think_end_ids=(3, 1), eos_ids=(0,)).tolist() == [6]
    assert scoring.shifted_span_tags(multi, think_end_ids=(3, 1)).tolist() == [1, 2, 2, 1, 2, 2, 3, 3]


@pytest.mark.parametrize("length", [0, 1, 63, 64, 65])
@pytest.mark.parametrize("engine", ["torch", "mlx"])
def test_vnext_t17_global_code_head_excludes_eos_and_template(length, engine):
    # Delimiter ends chunk 1; template token 5 and EOS 0 both have high CE.
    ex = _ls_example([-100] + [2] * 15 + [3, 5] + [1] * length + [0])
    x = np.zeros((1, ex.seq_len, 6), dtype=np.float32)
    x[0, :, 4] = 9.
    x[0, 17:17 + length, 4] = 0.
    x[0, 17:17 + length, 1] = 2.
    if length == 65:
        x[0, 17 + 64, 1] = -7.
    if engine == "torch":
        torch = pytest.importorskip("torch")
        hidden, evaluate = torch.tensor(x), scoring.torch_evaluate_row
    else:
        mx = pytest.importorskip("mlx.core")
        hidden, evaluate = mx.array(x), scoring.mlx_evaluate_row
    for chunk in (16, 64):
        row = evaluate(hidden, ex, lambda h: h, chunk_tokens=chunk)
        if not length:
            assert row["code_nll"] is row["code_head_nll"] is row["code_top1_miss"] is None
        else:
            expected = np.log(5 + np.exp(2.)) - 2
            assert row["code_head_nll"] == pytest.approx(expected, abs=5e-7)
            tail = np.log(5 + np.exp(-7.)) + 7
            assert row["code_nll"] == pytest.approx((64 * expected + tail) / 65 if length == 65 else expected,
                                                     abs=5e-7)
            assert row["code_top1_miss"] == pytest.approx(1 / 65 if length == 65 else 0.)


def _vnext_torch_backend(cfg, cache):
    torch = pytest.importorskip('torch')
    from layerstream.backends.torch_backend import TorchLoRALinear, TorchStreamingBackend

    # A pinned, real LoRA suffix with identity readout and uniform stock logits.
    # Only the HF checkpoint loader is bypassed; cache, forward and update are production code.
    b = TorchStreamingBackend.__new__(TorchStreamingBackend)
    b.device, b.compute_dtype = torch.device('cpu'), torch.float32
    b.boundary_layer, b.pinned_layer_ids = 0, {0}
    b.workspace_entry = b.loop_core_range = b.rotary_emb = None
    b.layer_sig_params = set()
    b.backbone = torch.nn.Module()
    with torch.random.fork_rng(devices=[]):
        layer = TorchLoRALinear(torch.nn.Linear(4, 4, bias=False), rank=2, alpha=2)
        head = torch.nn.Linear(4, 4, bias=False).requires_grad_(False)
        head.weight.copy_(torch.eye(4))
    layer.base_layer.weight.zero_()
    with torch.no_grad():
        layer.lora_A.copy_(torch.eye(4)[:2])
        layer.lora_B.copy_(torch.tensor([[0.5, -0.5], [0.25, 0.75], [-0.25, 0.5], [-0.75, 0.0]]))
    b.backbone.layers = torch.nn.ModuleList([layer])
    b.backbone.norm = torch.nn.Identity()
    b.causal_lm = torch.nn.Module()
    b.causal_lm.lm_head = head
    b.lora_modules = {'model.layers.0': layer}
    b._lora_params, b._entry_params = [layer.lora_A, layer.lora_B], []
    b.optimizer = torch.optim.SGD(b._lora_params, lr=0.125)
    b.reset_geometry_state(cfg)
    spec = DpoScoringSpec.from_config(cfg)
    ctx = cache.bind_reference_context({'backend': 'torch'}, dpo_norm=spec.norm, span_shares=spec.span_shares)
    b.configure_references(cfg, ctx)
    return b, layer, spec, ctx


def _vnext_torch_row(cache, pid, chosen, labels, tags):

    ids = [3 if y < 0 else y for y in labels]
    key = token_row_key(ids)
    states = np.eye(4, dtype=np.float32)[np.arange(len(ids)) % 4]
    cache.put(key, states)
    return TokenizedExample(f'{pid}:{chosen}', key, pid, ids, labels, 'prompt', 'answer', pid, chosen, tags)


@pytest.mark.parametrize('norm', ['sum', 'mean', 'span'])
def test_vnext_torch_t01_t03_t04_fp64_duplicate_draws(tmp_path, norm):
    torch = pytest.importorskip('torch')

    cfg = RunConfig('tiny', 'tiny', str(tmp_path), objective='dpo', backend='torch', dpo_beta=0.7,
                    dpo_nll_weight=0.35, dpo_norm=norm, span_shares='0.15,0.05,0.80',
                    max_grad_norm=100.0, grad_checkpoint=True, ce_chunk_tokens=2)
    with PackedBoundaryCache(tmp_path / 'cache', {'model': 'tiny'}, cache_dtype='bf16') as cache:
        a = [_vnext_torch_row(cache, 'a', True, [-100, 0, -100, 2, 1, 3], [0, 1, 0, 2, 3, 3]),
             _vnext_torch_row(cache, 'a', False, [-100, 1, 2, 0], [0, 1, 2, 3])]
        b = [_vnext_torch_row(cache, 'b', True, [-100, 1, 2, 1], [0, 1, 2, 3]),
             _vnext_torch_row(cache, 'b', False, [-100, 0, 2, 1, 1], [0, 1, 2, 3, 3])]
        batch = a + a + b
        for cfg.batch_size, cfg.grad_accum_steps in [(3, 1), (1, 3)]:
            backend, layer, spec, _ = _vnext_torch_backend(cfg, cache)
            wa, wb = (p.detach().double().requires_grad_() for p in backend._lora_params)
            rows = backend.evaluate_nll(batch, cache, chunk_tokens=2, scoring_spec=spec,
                                        track_questions=True, return_per_example=True)
            assert rows['questions'] == rows['row_nlls']
            deltas, anchors = [], []
            for ex, row in zip(batch, rows['row_nlls'], strict=True):
                x = torch.eye(4, dtype=torch.double)[torch.arange(ex.seq_len - 1) % 4]
                labels = torch.tensor(ex.labels[1:])
                active = labels != -100
                logits = (x @ wa.T @ wb.T)[active]
                ce = torch.nn.functional.cross_entropy(logits, labels[active], reduction='none')
                if norm == 'span':
                    anchor = 0.15 * ce[0] + 0.05 * ce[1] + 0.80 * ce[2:].mean()
                else:
                    anchor = ce.mean()
                score = -ce.sum() if norm == 'sum' else -anchor
                stock = -math.log(4) * (len(ce) if norm == 'sum' else 1)
                assert row['nll_sum'] == pytest.approx(ce.sum().item(), abs=5e-7)
                assert row['dpo_score'] == pytest.approx(score.item(), abs=5e-7)
                assert row['dpo_anchor_nll'] == pytest.approx(anchor.item(), abs=3e-7)
                assert row['code_nll'] == pytest.approx(ce[2:].mean().item(), abs=3e-7)
                deltas.append(score - stock)
                anchors.append(anchor)
            margins = torch.stack([cfg.dpo_beta * (deltas[i] - deltas[i + 1]) for i in (0, 2, 4)])
            expected = (torch.nn.functional.softplus(-margins) + cfg.dpo_nll_weight * torch.stack(anchors[::2])).mean()
            expected.backward()
            stats = backend.train_step(batch, cache, step=1, total_steps=2, config=cfg)
            assert stats['loss'] == pytest.approx(expected.item(), abs=5e-7)
            assert stats['reward_margin'] == pytest.approx(margins.mean().item(), abs=5e-7)
            assert stats['supervised_tokens'] == sum(ex.supervised_tokens for ex in batch)
            for p, dense in [(layer.lora_A, wa), (layer.lora_B, wb)]:
                torch.testing.assert_close(p.grad.double(), dense.grad, atol=2e-7, rtol=2e-6)


def test_vnext_torch_t13_rpo_gate_and_restore(tmp_path):
    torch = pytest.importorskip('torch')
    from layerstream.trainer import _compute_dpo_gate_loss
    from safetensors.torch import save_file

    cfg = RunConfig('tiny', 'tiny', str(tmp_path), objective='dpo', backend='torch', dpo_beta=1.0,
                    dpo_nll_weight=1.0, eigen_swa=True, eigen_swa_procrustes=False,
                    eigen_swa_lam_min=1.0, eigen_swa_lam_max=1.0, steps=2, eigen_swa_start_frac=0.0)
    with PackedBoundaryCache(tmp_path / 'cache', {'model': 'tiny'}, cache_dtype='bf16') as cache:
        b, layer, spec, ctx = _vnext_torch_backend(cfg, cache)
        batch = [_vnext_torch_row(cache, 'p', True, [-100, 0], [0, 3]),
                 _vnext_torch_row(cache, 'p', False, [-100, 1], [0, 3])]
        b.cache_reference_logprobs(batch, cache)
        donor = tmp_path / 'donor.safetensors'
        save_file({'model.layers.0.lora_A.weight': torch.eye(4)[:2],
                   'model.layers.0.lora_B.weight': torch.zeros(4, 2)}, str(donor))
        b.warmstart_weights(donor)
        snapshot = b.snapshot_trainable_weights()
        with torch.no_grad():
            layer.lora_B[:, 0].copy_(torch.tensor([-0.5, -1.5, 3.0, 0.0]))
        for step in (1, 2):
            b._geometry.update_ema_torch(b._named_trainable_params(), step=step)
        b.restore_trainable_weights(snapshot)

        def scores():
            rows = b.evaluate_nll(batch, cache, return_per_example=True, scoring_spec=spec)['row_nlls']
            return tuple(_compute_dpo_gate_loss(s, batch, rows, cache, ctx)
                         for s in (replace(spec, nll_weight=0.0), spec))

        raw = scores()
        assert raw == pytest.approx((math.log(2), math.log(2) + math.log(4)))
        assert b.apply_eigen_swa()['applied']
        candidate = scores()
        assert candidate[0] < raw[0] and candidate[1] > raw[1]
        b.restore_trainable_weights(snapshot)
        assert scores() == raw

        layer.lora_A.register_hook(lambda grad: torch.full_like(grad, float('nan')))
        with pytest.raises(ValueError, match='gradient norm'):
            b.train_step(batch, cache, step=1, total_steps=2, config=cfg)
        assert scores() == raw
        assert b.optimizer.param_groups[0]['lr'] == 0.125


@pytest.mark.parametrize('accepted', [False, True])
def test_vnext_t13_trainer_selects_and_exports_dpo_policy(tmp_path, monkeypatch, accepted):
    mx = pytest.importorskip('mlx.core')
    pytest.importorskip('mlx_lm')
    from layerstream.backends.mlx_backend import MLXStreamingBackend
    from test_eigen_swa_and_teleport import _write_tiny_qwen2_checkpoint

    model, out = tmp_path / 'tiny', tmp_path / 'run'
    _write_tiny_qwen2_checkpoint(model)
    train, val = tmp_path / 'train.jsonl', tmp_path / 'val.jsonl'
    # The trailing average learns the training preference more slowly than raw.
    # Reverse only the held-out preference to favor that same real candidate.
    yes, no = 'yes ' * 5, 'no ' * 5
    train.write_text('\n'.join(json.dumps(dict(prompt=f'Question {i}:', chosen=yes, rejected=no))
                               for i in range(4)))
    val.write_text(json.dumps(dict(prompt='Question 5:', chosen=no if accepted else yes,
                                   rejected=yes if accepted else no)))
    cfg = RunConfig(str(model), str(train), str(out), val_data=str(val), backend='mlx',
                    cache=CacheConfig(cache_dir=str(tmp_path / 'cache'), stem_ram_cache_gb=0),
                    objective='dpo', dpo_norm='mean', dpo_beta=.6, dpo_nll_weight=.3,
                    boundary_layer=2, quant_mode='bf16', steps=3, grad_accum_steps=1, batch_size=1,
                    lora_rank=4, lora_alpha=8., learning_rate=.002, eval=EvalConfig(eval_every_steps=1),
                    eigen_swa=True, eigen_swa_start_frac=0., eigen_swa_procrustes=False,
                    eigen_swa_lam_min=1., eigen_swa_lam_max=1., eigen_swa_val_gate=True)
    observed = {}
    apply = MLXStreamingBackend.apply_eigen_swa

    def weights(backend):
        return {f'model.layers.{idx}.{path}.{key}': np.asarray(getattr(mod, key)).copy()
                for idx, path, mod in backend._iter_lora_wrappers() for key in ('lora_a', 'lora_b')}

    def capture(backend):
        observed['backend'] = backend
        observed['raw'] = weights(backend)
        stats = apply(backend)
        observed['candidate'] = weights(backend)
        return stats

    monkeypatch.setattr(MLXStreamingBackend, 'apply_eigen_swa', capture)
    with mx.stream(mx.cpu):
        report = trainer.LayerStreamTrainer(cfg).run()['eval_report']['eigen_swa']
        assert report['applied'] and report['val_gated'] and report['gate_metric'] == 'dpo_loss'
        assert report['accepted'] is accepted
        assert report['delta_dpo_loss'] * (-1 if accepted else 1) > 0
        raw, candidate = observed['raw'], observed['candidate']
        assert any(not np.array_equal(raw[k], candidate[k]) for k in raw)

        def check(actual, expected):
            assert actual.keys() == expected.keys()
            for key, array in expected.items():
                np.testing.assert_array_equal(np.asarray(actual[key]), array, err_msg=key)

        selected = candidate if accepted else raw
        check(weights(observed['backend']), selected)
        check(mx.load(str(out / 'exported_adapters/mlx_adapter/adapters.safetensors')), selected)
        rejected = out / 'eigen_swa_candidate_adapters'
        if accepted:
            assert not rejected.exists()
        else:
            check(mx.load(str(rejected / 'mlx_adapter/adapters.safetensors')), candidate)


def _vnext_mlx_model(root, kind, mx, rng, *, vocab=128):
    """One real trainable suffix block, with the frozen prefix supplied by the BF16 cache."""
    from mlx.utils import tree_flatten
    from layerstream.backends import create_backend

    root.mkdir()

    def weight(shape):
        return mx.array(rng.normal(0, .08, shape).astype(np.float32))

    if kind == 'mistral5':
        from layerstream.models.mistral5_mlx import DictMistral5Loader

        raw = dict(dim=32, hidden_dim=64, n_heads=2, n_kv_heads=1, head_dim=16,
                   n_layers=2, hybrid_layer_pattern='M-', vocab_size=vocab)
        (root / 'params.json').write_text(json.dumps(raw))
        backend = create_backend('mlx', str(root))
        backend.loader = DictMistral5Loader({
            'layers.1.ffn_connection.reader.read_logit': mx.zeros((3,)),
            'layers.1.ffn_connection.writer.write_logit': mx.zeros((3,)),
            'layers.1.ffn_connection.writer.discount.retention_logit': mx.full((3,), 4.),
            'layers.1.ffn_norm.weight': mx.ones((32,)),
            'layers.1.ffn.ffn.w1.weight': weight((64, 32)),
            'layers.1.ffn.ffn.w2.weight': weight((32, 64)),
            'wide_residual_readout.read_logit': mx.zeros((3,)),
            'norm.weight': mx.ones((32,)), 'output.weight': weight((vocab, 32)),
        })
        return backend

    raw = dict(model_type='qwen2', hidden_size=32, intermediate_size=64,
               num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
               vocab_size=vocab, rms_norm_eps=1e-6, rope_theta=10000., tie_word_embeddings=False)
    if kind == 'stq':
        from layerstream.models.qwen4_moe_mlx import Model, ModelArgs

        block = dict(format='stq', codebook='pair1', codebook_table='pair1-w16-v1',
                     codebook_digest='c089b4eb', window=16)
        raw.update(model_type='qwen4_moe', hidden_size=128, head_dim=32,
                   num_attention_heads=4, num_key_value_heads=2, hc_count=4, hc_lowrank=32,
                   num_experts=2, num_experts_per_tok=1, moe_intermediate_size=128,
                   shared_expert_intermediate_size=128, layer_types=['full_attention'] * 2,
                   quantization={'group_size': 64, 'bits': 4}, expert_quant=block, trunk_quant=block)
    else:
        from mlx_lm.models.qwen2 import Model, ModelArgs

    (root / 'config.json').write_text(json.dumps(raw))
    native = Model(ModelArgs.from_dict(raw))
    tensors = {}
    for name, value in tree_flatten(native.parameters()):
        name = name.removeprefix('language_model.')
        if kind == 'stq' and ('.switch_mlp.' in name or name == 'lm_head.weight'):
            key = name.removesuffix('weight')
            banks = value.shape[:-2]
            out_dim, in_dim = value.shape[-2:]
            shape = (*banks, in_dim // 16, out_dim // 16, 64)
            tensors[key + 'trellis'] = mx.array(rng.integers(65536, size=shape, dtype=np.uint16))
            tensors[key + 'suh'] = mx.full((*banks, in_dim), .25)
            tensors[key + 'svh'] = mx.full((*banks, out_dim), .25)
        elif kind == 'stq' and name == 'model.embed_tokens.weight':
            packed = mx.quantize(weight(value.shape), group_size=64, bits=4)
            for part, array in zip(('weight', 'scales', 'biases'), packed, strict=True):
                tensors['model.embed_tokens.' + part] = array
        else:
            tensors[name] = weight(value.shape) if value.ndim > 1 else mx.ones_like(value)
    mx.save_safetensors(str(root / 'model.safetensors'), tensors)
    return create_backend('mlx', str(root))


def _vnext_mlx_pair(key, code_lengths):

    rows = []
    for i, n in enumerate(code_lengths):
        code = [40 + (j + 7 * i) % 20 for j in range(n)]
        ids = [1, ord(key), 34, 11, 12, 35, *code, 2]
        rows.append(TokenizedExample(
            f'{key}{i}', token_row_key(ids), key, ids, [-100, -100, *ids[2:]], key, 'answer',
            pair_id=key, is_chosen=i == 0, span_mask=[0, 0, 1, 1, 1, 2, *([3] * (n + 1))],
            eos_ids=(2,), think_end_ids=(35,),
        ))
    return rows


@pytest.mark.parametrize('kind', ['mistral5', 'stq'])
def test_vnext_t05_checkpointed_pair_backward_peak(tmp_path, monkeypatch, kind):
    mx = pytest.importorskip('mlx.core')
    pytest.importorskip('mlx_lm')
    rng = np.random.default_rng(847)
    # Keep the CE tile at 1M elements, with a full logits tensor larger
    # than the STQ suffix's own attention/VJP scratch space.
    model, vocab = tmp_path / kind, 65536
    backend = _vnext_mlx_model(model, kind, mx, rng, vocab=vocab)
    cfg = RunConfig(str(model), 'rows', str(tmp_path / 'out'), backend='mlx', objective='dpo',
                    boundary_layer=1, lora_rank=4, lora_alpha=8., grad_checkpoint=True,
                    dpo_norm='mean', dpo_nll_weight=.2, ce_chunk_tokens=16,
                    stq_resident_gb=.05 if kind == 'stq' else 0.)
    backend.setup_suffix(1, cfg)
    pair = _vnext_mlx_pair('A', (640, 576))
    with PackedBoundaryCache(tmp_path / 'cache', {'boundary_layer': 1}, cache_dtype='bf16') as cache:
        ctx = cache.bind_reference_context({'suffix': kind}, dpo_norm='mean')
        backend.configure_references(cfg, ctx)
        for ex in pair:
            cache.put(ex.cache_key, rng.normal(size=(ex.seq_len, backend.spec.boundary_width)).astype(np.float32))
        backend.cache_reference_logprobs(pair, cache, chunk_tokens=cfg.ce_chunk_tokens)

        # Count calls *inside* the checkpoint, not just requests to enable it.
        # Each length must reach scoring, replayed forward and backward recomputation.
        block = backend.container.blocks[0]
        inner = block.ffn if kind == 'mistral5' else block
        call = type(inner).__call__
        lengths = []

        def trace(self, x, *args, **kwargs):
            if self is inner:
                lengths.append(x.shape[1])
            return call(self, x, *args, **kwargs)

        monkeypatch.setattr(type(inner), '__call__', trace)
        head = backend.container.head
        project = type(head).__call__
        tiles = []
        def measure_tile(self, x, *args, **kwargs):
            if self is head:
                tiles.append(math.prod(x.shape[:-1]))
            return project(self, x, *args, **kwargs)
        monkeypatch.setattr(type(head), '__call__', measure_tile)
        mx.synchronize()
        mx.reset_peak_memory()
        baseline = mx.get_active_memory()
        stats = backend.train_step(pair, cache, step=1, total_steps=2, config=cfg)
        mx.eval(backend.container.parameters())
        mx.synchronize()
        peak = mx.get_peak_memory() - baseline
        assert 0 < stats['grad_norm'] < math.inf
        for ex in pair:
            assert lengths.count(ex.seq_len) >= 3, lengths
        assert max(tiles) <= cfg.ce_chunk_tokens
        assert sum(tiles) == 2 * sum(ex.supervised_tokens for ex in pair)
        # Even a single full FP32 logits tensor for the shorter branch cannot fit.
        assert 0 < peak < min(ex.supervised_tokens for ex in pair) * vocab * 4, peak


@pytest.mark.parametrize('kind', ['qwen2', 'mistral5', 'stq'])
def test_vnext_t03_t04_t05_mlx_real_pair_steps(tmp_path, kind, monkeypatch):
    """Observe the unclipped gradient as a unit-LR SGD delta, including epoch repeats."""
    mx = pytest.importorskip('mlx.core')
    pytest.importorskip('mlx_lm')
    import mlx.optimizers as optim
    from layerstream.trainer import _compute_dpo_gate_loss

    rng = np.random.default_rng(71)
    model = tmp_path / kind
    backend = _vnext_mlx_model(model, kind, mx, rng)
    cfg = RunConfig(str(model), 'rows', str(tmp_path / 'out'), backend='mlx',
                    objective='dpo', dpo_norm='span', dpo_beta=.4, dpo_nll_weight=.3,
                    boundary_layer=1, lora_rank=4, lora_alpha=8., max_grad_norm=1e5,
                    learning_rate=1., warmup_ratio=0., weight_decay=0., ce_chunk_tokens=16)
    backend.setup_suffix(1, cfg)
    initial = backend.snapshot_trainable_weights()
    a = _vnext_mlx_pair('A', (65, 19))
    b = _vnext_mlx_pair('B', (18, 42))
    spec = DpoScoringSpec.from_config(cfg)
    with PackedBoundaryCache(tmp_path / 'cache', {'boundary_layer': 1}, cache_dtype='bf16') as cache:
        ctx = cache.bind_reference_context({'suffix': kind}, dpo_norm='span')
        backend.configure_references(cfg, ctx)
        for ex in a + b:
            states = rng.normal(size=(ex.seq_len, backend.spec.boundary_width)).astype(np.float32)
            cache.put(ex.cache_key, states)
        backend.cache_reference_logprobs(a + b, cache, chunk_tokens=16)
        result = backend.evaluate_nll(a + b, cache, chunk_tokens=16, track_questions=True,
                                      return_per_example=True, scoring_spec=spec)
        rows = result['row_nlls']
        assert rows == result['questions']
        # Compare against an independent dense FP64 reduction; the last code token
        # and the template EOS must not leak into the global code-head metric.
        h = backend._forward_container(backend._get_cached_mx(cache, a[0].cache_key))
        logits = np.asarray(backend.container.head(h[0, 1:-1]).astype(mx.float32)).astype(np.float64)
        labels = np.asarray(a[0].labels[2:])
        ce = np.logaddexp.reduce(logits, axis=1) - logits[np.arange(labels.size), labels]
        anchor = .15 * ce[:3].mean() + .05 * ce[3] + .8 * ce[4:].mean()
        assert rows[0]['dpo_score'] == pytest.approx(-anchor, abs=2e-5)
        assert rows[0]['nll_sum'] == pytest.approx(ce.sum(), rel=4e-6)
        assert rows[0]['code_nll'] == pytest.approx(ce[4:-1].mean(), abs=2e-5)
        assert rows[0]['code_head_nll'] == pytest.approx(ce[4:68].mean(), abs=2e-5)
        assert rows[0]['code_top1_miss'] == pytest.approx((logits[4:-1].argmax(1) != labels[4:-1]).mean())
        gate_a = _compute_dpo_gate_loss(spec, a, rows[:2], cache, ctx)
        gate_b = _compute_dpo_gate_loss(spec, b, rows[2:], cache, ctx)
        # T13: worsening both answers can improve the margin, yet harm RPO.
        # In span mode, each anchor is exactly the negative preference score.
        candidate = [dict(row, dpo_score=row["dpo_score"] - delta,
                          dpo_anchor_nll=row["dpo_anchor_nll"] + delta)
                     for row, delta in zip(rows[:2], (0.5, 0.6), strict=True)]
        pure = replace(spec, nll_weight=0)
        assert _compute_dpo_gate_loss(pure, a, candidate, cache, ctx) < _compute_dpo_gate_loss(
            pure, a, rows[:2], cache, ctx
        )
        assert _compute_dpo_gate_loss(spec, a, candidate, cache, ctx) > gate_a

        def run(draws, **options):
            backend.restore_trainable_weights(initial)
            backend.lora_optimizer = optim.SGD(learning_rate=1.)
            stats = backend.train_step(draws, cache, step=1, total_steps=2, config=replace(cfg, **options))
            final = backend.snapshot_trainable_weights()
            grad = np.concatenate([np.asarray(initial[k] - final[k]).ravel() for k in sorted(initial)])
            assert stats['supervised_tokens'] == sum(ex.supervised_tokens for ex in draws)
            assert stats['grad_norm'] == pytest.approx(np.linalg.norm(grad), abs=2e-6, rel=1e-5)
            return stats['loss'], grad

        _, ga = run(a)
        _, gb = run(b)
        assert np.linalg.norm(ga - gb) > 1e-6
        for size, accum, chunk, ckpt in ((1, 3, 16, False), (3, 1, 64, True)):
            value, grad = run(a + a + b, batch_size=size, grad_accum_steps=accum,
                              ce_chunk_tokens=chunk, grad_checkpoint=ckpt)
            assert value == pytest.approx((2 * gate_a + gate_b) / 3, abs=2e-5)
            np.testing.assert_allclose(grad, (2 * ga + gb) / 3, atol=3e-6, rtol=.005)

        if kind == 'qwen2':
            # Rebuild with dropout so score, branch gradient and checkpoint
            # recomputation all have to use exactly the same adapter mask.
            cfg = replace(cfg, lora_dropout=.25)
            backend.setup_suffix(1, cfg)
            # Nonzero B makes dropout observable in the score as well as the VJP.
            wrappers = [mod for _, _, mod in backend._iter_lora_wrappers()]
            for mod in wrappers:
                mod.lora_b = mx.array(rng.normal(0, .08, mod.lora_b.shape).astype(np.float32))
            initial = backend.snapshot_trainable_weights()
            direct_loss, direct = run(a, grad_checkpoint=False)
            replay_loss, replayed = run(a, grad_checkpoint=True)
            assert replay_loss == pytest.approx(direct_loss, abs=2e-6)
            np.testing.assert_allclose(replayed, direct, atol=2e-6, rtol=.001)

            # Independent adapter calculation: identify branches by length, not
            # the production draw context, and freeze each mask across all calls.
            branches = {ex.seq_len: i for i, ex in enumerate(a)}
            masks = {}

            def fixed_adapter(self, x):
                y = self.base(x)
                draw = branches[x.shape[1]]
                site = (self.dropout_seed, draw)
                if site not in masks:
                    key = mx.random.key(hash((self.dropout_seed, 1, draw)) & 0x7FFFFFFFFFFFFFFF)
                    masks[site] = mx.random.bernoulli(.75, x.shape, key=key)
                h = mx.where(masks[site], x.astype(mx.float32) / .75, 0.)
                return y + (((h @ self.lora_a) @ self.lora_b) * self.scale).astype(y.dtype)

            with monkeypatch.context() as patch:
                patch.setattr(type(wrappers[0]), '__call__', fixed_adapter)
                fixed_loss, fixed = run(a, grad_checkpoint=False)
                assert replay_loss == pytest.approx(fixed_loss, abs=2e-6)
                np.testing.assert_allclose(replayed, fixed, atol=2e-6, rtol=.001)
            backend.container.eval()
            plain_loss, plain = run(a, grad_checkpoint=False)
            backend.container.train()
            assert abs(plain_loss - replay_loss) > 2e-6
            assert np.linalg.norm(plain - replayed) > 1e-5

        # A lazy donor miss must score the saved adapter, not the restored initial policy.
        donor = tmp_path / 'donor.safetensors'
        mx.save_safetensors(str(donor), backend.snapshot_trainable_weights(),
                            metadata={'layerstream.boundary_layer': '1'})
        expected = backend.evaluate_nll(a, cache, return_per_example=True, scoring_spec=spec)['row_nlls']
        donor_cfg = replace(cfg, dpo_ref_source='warmstart', warmstart_from=str(donor))
        donor_ctx = cache.bind_reference_context({'suffix': kind}, dpo_norm='span',
            dpo_ref_source='warmstart', ref_adapter_digest=reference_adapter_digest(donor_cfg))
        backend.configure_references(donor_cfg, donor_ctx)
        backend.restore_trainable_weights(initial)
        refs = backend.reference_scores(a, cache, chunk_tokens=16)
        assert refs == pytest.approx([r['dpo_score'] for r in expected], abs=2e-5)
        restored = backend.snapshot_trainable_weights()
        for name, value in initial.items():
            assert mx.array_equal(restored[name], value).item()

        # A finite score and margin can still produce an overflowing gradient norm.
        explosive = replace(cfg, dpo_beta=1e29, learning_rate=.125)
        backend.configure_references(explosive, ctx)
        before = backend.lora_optimizer.step.item()
        with pytest.raises(ValueError, match='[Ff]inite'):
            backend.train_step(a, cache, step=1, total_steps=2, config=explosive)
        assert backend.lora_optimizer.step.item() == before
        after = backend.snapshot_trainable_weights()
        for name, value in initial.items():
            assert mx.array_equal(after[name], value).item()


def test_vnext_t05_mistral_fast_training_ce_obeys_ceiling(monkeypatch):
    mx = pytest.importorskip('mlx.core')
    nn = pytest.importorskip('mlx.nn')
    from layerstream.models.mistral5_ce_fast import fast_head_ce_loss_and_grad

    monkeypatch.setenv('LAYERSTREAM_FAST_CE_CHUNK', '1024')
    sizes = []
    h = mx.sin(mx.arange(73 * 16, dtype=mx.float32)).reshape(73, 16)
    w = mx.cos(mx.arange(16 * 96, dtype=mx.float32)).reshape(16, 96)
    labels = np.arange(73, dtype=np.int32)
    weights = np.full(73, 1 / 73, np.float32)

    def project(tile):
        sizes.append(tile.shape[0])
        return tile @ w

    value, grad = fast_head_ce_loss_and_grad(
        h, labels, labels, weights, project, chunk_tokens=16, cast_input_bf16=False,
    )
    dense_value, dense_grad = mx.value_and_grad(
        lambda x: nn.losses.cross_entropy(x @ w, mx.array(labels), reduction='mean')
    )(h)
    assert max(sizes) <= 16
    assert value == pytest.approx(dense_value.item(), abs=2e-5)
    np.testing.assert_allclose(np.asarray(grad), np.asarray(dense_grad), atol=2e-6)


def _vnext_cache_open(path, **options):
    return PackedBoundaryCache(path, {"model_sha256": "tiny"}, cache_dtype="bf16", **options)


def _vnext_cache_seed(path, *, legacy=None):
    ids = [10, 11, 12, 13, 14]
    key = token_row_key(ids)
    states = np.arange(20, dtype=np.float32).reshape(5, 4)
    with _vnext_cache_open(path) as cache:
        cache.put(key, states, ref_logprob=legacy, flush=True)
    return key, [-100, *ids[1:]], states


def test_t07_reference_rebind_and_close_commit_every_dirty_context(tmp_path):
    key, labels, _ = _vnext_cache_seed(tmp_path)
    suffix = {"backend": "torch", "chunk": 16}
    cache = _vnext_cache_open(tmp_path)
    cache.set_ref_logprob(key, -999, labels=labels)
    summed = cache.bind_reference_context(suffix)
    with pytest.raises(FrozenInstanceError):
        summed.norm = "mean"
    assert cache.get_ref_logprob(key, labels=labels) is None
    cache.set_ref_logprob(key, -12, labels=labels)
    mean = cache.bind_reference_context(suffix, dpo_norm="mean")
    assert cache.get_ref_logprob(key, labels=labels) is None
    cache.set_ref_logprob(key, -3, labels=labels)
    span = cache.bind_reference_context(suffix, dpo_norm="span")
    mask = [0, 1, 2, 3, 3]
    assert cache.get_ref_logprob(key, labels=labels, span_mask=mask) is None
    cache.set_ref_logprob(key, -2, labels=labels, span_mask=mask)
    cache.bind_reference_context(suffix)
    assert cache.get_ref_logprob(key, labels=labels) == -12
    cache.set_ref_logprob(key, -3.25, labels=labels, ctx=mean)
    assert cache.get_ref_logprob(key, labels=labels) == -12
    assert cache.get_ref_logprob(key, labels=labels, span_mask=mask, ctx=span) == -2
    assert cache.close() == (True, None)
    with _vnext_cache_open(tmp_path) as reopened:
        assert reopened.get_ref_logprob(key, labels=labels) is None
        assert reopened.get_ref_logprob(key, labels=labels, ctx=summed) == -12
        assert reopened.get_ref_logprob(key, labels=labels, ctx=mean) == -3.25
        assert reopened.get_ref_logprob(key, labels=labels, span_mask=mask, ctx=span) == -2


def test_t08_reference_partition_and_donor_identity(tmp_path):
    key, labels, _ = _vnext_cache_seed(tmp_path)
    a, b = [0, 1, 2, 3, 3], [0, 1, 1, 2, 3]
    with _vnext_cache_open(tmp_path) as cache:
        cache.bind_reference_context({}, dpo_norm="span")
        cache.set_ref_logprob(key, -1, labels=labels, span_mask=a)
        assert cache.get_ref_logprob(key, labels=labels, span_mask=b) is None
        cache.set_ref_logprob(key, -2, labels=labels, span_mask=b)
        with pytest.raises(ValueError):
            cache.set_ref_logprob(key, -3, labels=labels, span_mask=[0, 1, 2, 3, 4])
        cache.bind_reference_context({}, dpo_norm="span", span_shares="1,1,1")
        assert cache.get_ref_logprob(key, labels=labels, span_mask=a) is None
        for digest, score in (("a" * 64, -4), ("b" * 64, -5)):
            cache.bind_reference_context({}, dpo_ref_source="warmstart", ref_adapter_digest=digest)
            assert cache.get_ref_logprob(key, labels=labels) is None
            cache.set_ref_logprob(key, score, labels=labels)
        cache.bind_reference_context({})
        assert cache.get_ref_logprob(key, labels=labels) is None
    with _vnext_cache_open(tmp_path) as cache:
        cache.bind_reference_context({}, dpo_norm="span", span_shares=(15, 5, 80))
        assert cache.get_ref_logprob(key, labels=labels, span_mask=a) == -1
        assert cache.get_ref_logprob(key, labels=labels, span_mask=b) == -2
        assert cache.get_ref_logprob(key, labels=labels, think_end_ids=(12,)) == -1
        assert cache.get_ref_logprob(key, labels=labels, think_end_ids=(13,)) == -2
        for digest, score in (("a" * 64, -4), ("b" * 64, -5)):
            cache.bind_reference_context({}, dpo_ref_source="warmstart", ref_adapter_digest=digest)
            assert cache.get_ref_logprob(key, labels=labels) == score


def test_t09_legacy_reference_index_and_nonfinite_rejection(tmp_path):
    key, labels, _ = _vnext_cache_seed(tmp_path, legacy=-77)
    short = [-100, -100, -100, 13, 14]
    index = tmp_path / "index.json"
    saved = json.loads(index.read_text())
    # Independent legacy producer: no v2 binding or LRU metadata.
    old_binding = hashlib.sha256(b'{"backend":"torch","suffix":{"shard":[12,34]}}').hexdigest()
    saved["bound_ref_logprobs"] = {old_binding: {
        f"{key}:{token_row_key(labels)}": 0.0,
        f"{key}:{token_row_key(short)}": float("nan"),
    }}
    index.write_text(json.dumps(saved))
    with _vnext_cache_open(tmp_path) as cache:
        assert cache.get_ref_logprob(key) == -77
        assert cache.get_ref_logprob(key, labels=labels) is None
        suffix = {"suffix": {"shard": [12, 34]}, "backend": "torch"}
        cache.bind_reference_context(suffix, dpo_norm="sum", dpo_ref_source="stock")
        assert cache.get_ref_logprob(key, labels=labels) == 0.0
        assert cache.get_ref_logprob(key, labels=short) is None
        for invalid in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="finite"):
                cache.set_ref_logprob(key, invalid, labels=labels)
            assert cache.get_ref_logprob(key, labels=labels) == 0.0
        cache.bind_reference_context(suffix, dpo_norm="mean")
        assert cache.get_ref_logprob(key, labels=labels) is None


def test_t10_locked_concurrent_reference_merge_and_flush_failure(tmp_path):
    key, labels, states = _vnext_cache_seed(tmp_path)
    short = [-100, -100, -100, 13, 14]
    ready = Barrier(2, timeout=5)

    def publish(target, score):
        with _vnext_cache_open(tmp_path, ref_binding={}) as writer:
            writer.set_ref_logprob(key, score, labels=target)
            ready.wait()
            return writer.flush_ref_logprobs()

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(publish, labels, -8)
        b = pool.submit(publish, short, -2)
        assert a.result().ok and b.result().ok
        reader = _vnext_cache_open(tmp_path, ref_binding={})
        assert reader.get_ref_logprob(key, labels=labels) == -8
        assert reader.get_ref_logprob(key, labels=short) == -2
        reader.set_ref_logprob(key, -4, labels=short)
        original = reader.index_path.read_bytes()
        with acquire_cache_lock(tmp_path, exclusive=True):
            failed = pool.submit(reader.flush_ref_logprobs, blocking=False).result(timeout=5)
            assert not failed.ok and failed.error
        with acquire_cache_lock(tmp_path, exclusive=False):
            failed = reader.close()
            assert not failed.ok and failed.error
        assert reader.index_path.read_bytes() == original
        assert reader.get_ref_logprob(key, labels=short) == -4
        assert reader.close().ok
    with _vnext_cache_open(tmp_path, ref_binding={}) as reopened:
        assert reopened.get_ref_logprob(key, labels=short) == -4
        np.testing.assert_array_equal(reopened.get(key, verify_checksum=True), states)


def test_t10_lru_and_tombstones_survive_stale_writer(tmp_path):
    key, labels, states = _vnext_cache_seed(tmp_path)
    short = [-100, -100, -100, 13, 14]
    with _vnext_cache_open(tmp_path, max_ref_contexts=2) as owner:
        a = owner.bind_reference_context({"suffix": "a"})
        owner.set_ref_logprob(key, -1, labels=labels)
        b = owner.bind_reference_context({"suffix": "b"})
        owner.set_ref_logprob(key, -2, labels=labels)
        assert owner.flush_ref_logprobs().ok
        with _vnext_cache_open(tmp_path, max_ref_contexts=2) as stale:
            assert stale.get_ref_logprob(key, labels=labels, ctx=b) == -2
            del b  # Permit LRU eviction once the owner rebinds.
            assert owner.get_ref_logprob(key, labels=labels, ctx=a) == -1
            c = owner.bind_reference_context({"suffix": "c"})
            owner.set_ref_logprob(key, -3, labels=labels)
            assert owner.flush_ref_logprobs().ok
            b = owner.bind_reference_context({"suffix": "b"})
            assert owner.get_ref_logprob(key, labels=labels, ctx=b) is None
            stale.set_ref_logprob(key, -4, labels=short, ctx=a)
            assert stale.flush_ref_logprobs().ok
            assert stale.get_ref_logprob(key, labels=labels, ctx=b) is None
            assert stale.get_ref_logprob(key, labels=labels, ctx=c) == -3
            owner.delete_reference_context(c)
            assert owner.flush_ref_logprobs().ok
            stale.flush_index()
    with _vnext_cache_open(tmp_path) as reopened:
        assert reopened.get_ref_logprob(key, labels=labels, ctx=a) == -1
        assert reopened.get_ref_logprob(key, labels=short, ctx=a) == -4
        assert reopened.get_ref_logprob(key, labels=labels, ctx=b) is None
        assert reopened.get_ref_logprob(key, labels=labels, ctx=c) is None
        np.testing.assert_array_equal(reopened.get(key, verify_checksum=True), states)


def test_t10_deferred_activation_writes_and_ref_flush_share_one_index(tmp_path):
    key, labels, states = _vnext_cache_seed(tmp_path)
    with _vnext_cache_open(tmp_path, ref_binding={}) as one, _vnext_cache_open(tmp_path) as two:
        one.put("first", states + 1)
        np.testing.assert_array_equal(two.get(key), states)
        two.put("second", states + 2)
        one.put("third", states + 3)
        one.set_ref_logprob(key, -1, labels=labels)
        assert one.flush_ref_logprobs().ok
        two.flush_index()
        np.testing.assert_array_equal(two.get("third", verify_checksum=True), states + 3)
    with _vnext_cache_open(tmp_path, ref_binding={}) as reopened:
        for i, name in enumerate(("first", "second", "third"), 1):
            np.testing.assert_array_equal(reopened.get(name, verify_checksum=True), states + i)
        assert reopened.get_ref_logprob(key, labels=labels) == -1


def test_t10_lru_protects_active_context_when_dirty_maps_exceed_cap(tmp_path):
    key, labels, _ = _vnext_cache_seed(tmp_path)
    with _vnext_cache_open(tmp_path, max_ref_contexts=2) as cache:
        a, b, c = [cache.bind_reference_context({"variant": i}) for i in range(3)]
        for context, value in ((c, -3), (a, -1), (b, -2)):
            cache.set_ref_logprob(key, value, labels=labels, ctx=context)
        with acquire_cache_lock(tmp_path, exclusive=False):
            assert not cache.flush_ref_logprobs().ok
        assert cache.get_ref_logprob(key, labels=labels) == -3
        assert cache.get_ref_logprob(key, labels=labels, ctx=a) == -1
        assert cache.get_ref_logprob(key, labels=labels, ctx=b) == -2
        assert cache.flush_ref_logprobs().ok
    with _vnext_cache_open(tmp_path) as reopened:
        assert reopened.get_ref_logprob(key, labels=labels, ctx=c) == -3
        assert reopened.get_ref_logprob(key, labels=labels, ctx=a) == -1
        assert reopened.get_ref_logprob(key, labels=labels, ctx=b) == -2


def test_t10_read_only_cache_runs_without_shared_writes(tmp_path):
    missing = tmp_path / "absent"
    with pytest.raises(FileNotFoundError):
        _vnext_cache_open(missing, require_cache=True)
    assert not missing.exists()
    key, labels, _ = _vnext_cache_seed(tmp_path)

    def snapshot():
        return {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.iterdir()}

    before = snapshot()
    with _vnext_cache_open(tmp_path, require_cache=True, ref_binding={}) as reader:
        reader.set_ref_logprob(key, -7, labels=labels)
        assert reader.flush_ref_logprobs().ok
        assert reader.get_ref_logprob(key, labels=labels) == -7
        with pytest.raises(PermissionError):
            reader.put("new", np.zeros((2, 4), dtype=np.float32), flush=True)
        with pytest.raises(PermissionError):
            reader.flush_index()
    assert snapshot() == before
    with _vnext_cache_open(tmp_path, ref_binding={}) as fresh:
        assert fresh.get_ref_logprob(key, labels=labels) is None


def _phase_pair(i):
    prompt = [1, i + 10]
    return [TokenizedExample(
        f'{i}/{choice}', token_row_key(prompt + [choice, 2]), str(i), prompt + [choice, 2],
        [-100, -100, choice, 2], f'Q{i}', str(choice), f'p{i}', choice == 3, [0, 0, 3, 3],
        eos_ids=(2,),
    ) for choice in (3, 4)]


@pytest.mark.parametrize('limit', [1, 3, 32, 33])
def test_t14_limits_are_pair_counts_and_reject_corrupt_banks(limit):
    examples = [ex for i in range(35) for ex in _phase_pair(i)]
    subset = validation_subset(examples, 'dpo', limit)
    assert subset == examples[:2 * limit]
    bank = question_bank(_phase_pair(50), subset)
    assert [q['pair_id'] for q in bank['rows']] == [f'p{i}' for i in range(limit)]
    assert not any(q['overlap'] for q in bank['rows'])
    assert question_bank(_phase_pair(0), subset)['rows'][0]['overlap']
    for invalid in ([], examples[:-1], examples + examples[:2], examples[1:]):
        with pytest.raises(ValueError):
            validation_subset(invalid, 'dpo', limit)


def test_t13_gate_requires_complete_unrounded_scores_and_labeled_refs(tmp_path):
    spec = DpoScoringSpec(beta=0.5, norm='mean', nll_weight=0.25)
    batch = _phase_pair(1) + _phase_pair(2)
    rows = [dict(dpo_score=-x, dpo_anchor_nll=x) for x in (1.00000004, 3.0, 2.0, 1.0)]
    with PackedBoundaryCache(tmp_path, {}) as cache:
        ctx = cache.bind_reference_context({}, dpo_norm='mean')
        for ex in batch:
            cache.put(ex.cache_key, np.zeros((4, 8), dtype=np.float32), ref_logprob=-1.0)
        gate = trainer._compute_dpo_gate_loss
        with pytest.raises(ValueError, match='reference'):
            gate(spec, batch, rows, cache, ctx)
        for ex in batch:
            cache.set_ref_logprob(ex.cache_key, 0.0, labels=ex.labels, ctx=ctx)
        expected = (np.logaddexp(0, -0.99999998) + np.logaddexp(0, 0.5) + 0.25 * 3.00000004) / 2
        assert gate(spec, batch, rows, cache, ctx) == pytest.approx(expected, abs=1e-14)
        for invalid in (rows[:-1], [*rows[:3], {}], [dict(rows[0], dpo_anchor_nll=math.inf), *rows[1:]]):
            with pytest.raises(ValueError):
                gate(spec, batch, invalid, cache, ctx)
        with pytest.raises(ValueError):
            gate(spec, batch[:-1], rows[:-1], cache, ctx)


def test_t11_t12_donor_extension_lazy_miss_and_three_measurements(tmp_path, monkeypatch):
    mx = pytest.importorskip('mlx.core')
    from test_eigen_swa_and_teleport import _write_tiny_qwen2_checkpoint
    from layerstream.attribution import _trace
    from layerstream.backends.mlx_backend import MLXStreamingBackend

    model = tmp_path / 'tiny'
    _write_tiny_qwen2_checkpoint(model)
    records = [json.dumps(dict(prompt=f'Prompt {i}:', chosen='true', rejected=f'false {i}')) for i in range(8)]
    train, val = tmp_path / 'train.jsonl', tmp_path / 'val.jsonl'
    train.write_text('\n'.join(records[:6]))
    val.write_text('\n'.join(records[6:]))
    cache_dir = tmp_path / 'shared'
    cfg = RunConfig(str(model), str(train), str(tmp_path / 'donor'), val_data=str(val), backend='mlx',
                    cache=CacheConfig(cache_dir=str(cache_dir), stem_ram_cache_gb=0),
                    objective='dpo', dpo_norm='mean', dpo_nll_weight=0.3, dpo_beta=0.6,
                    boundary_layer=2, quant_mode='bf16', steps=2, grad_accum_steps=1, batch_size=1,
                    lora_rank=4, learning_rate=0.002, eval=EvalConfig(eval_every_steps=1))
    trained = []
    configure = MLXStreamingBackend.configure_references

    def capture(self, config, ctx):
        configure(self, config, ctx)
        trained.append((self, ctx))

    monkeypatch.setattr(MLXStreamingBackend, 'configure_references', capture)
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        donor_run = trainer.LayerStreamTrainer(cfg).run()
        donor_dir = tmp_path / 'donor/checkpoints/step-000002'
        frozen = donor_run['eval_report']['builtin']['base']
        warm_dir = tmp_path / 'warm'
        warm = replace(cfg, output_dir=str(warm_dir), steps=1, warmstart_from=str(donor_dir),
                       dpo_ref_source='warmstart')
        first = trainer.LayerStreamTrainer(warm).run()
        state = json.loads((warm_dir / 'checkpoints/step-000001/state.json').read_text())
        digest = reference_adapter_digest(warm)
        assert digest == state['ref_adapter_digest'] == state['structural_signature']['ref_adapter_digest']
        assert digest != reference_adapter_digest(replace(warm, lora_alpha=2 * warm.lora_alpha))
        assert frozen == first['eval_report']['builtin']['base']
        assert all('row_key' in row and 'example_id' not in row for row in state['stock_t1_cache']['row_nlls'])
        assert frozen['nll'] > 1 and frozen['adapter_enabled'] is False
        baseline = _trace(warm_dir)['scores'][0]
        assert all(q['dpo_margin'] == pytest.approx(0, abs=1e-7) for q in baseline)
        assert [q['nll'] for q in baseline] == pytest.approx([q['nll'] for q in donor_run['latest_val']['questions']])
        assert any(abs(q['nll'] - row['nll']) > 1e-5 for q, row in zip(baseline, frozen['row_nlls'][::2]))
        resumed = trainer.LayerStreamTrainer(replace(warm, steps=7)).run(resume=True)
        assert resumed['eval_report']['builtin']['base'] == frozen
        trace = _trace(warm_dir)
        assert len(trace['updates']) == 7 and trace['baseline_kind'] == 'warmstart'
        events = [json.loads(line) for line in (warm_dir / 'events.jsonl').read_text().splitlines()]
        assert resumed['best_val_nll'] == min(e['dpo_loss'] for e in events if e['event'] == 'validation')
        assert [e['computed_rows'] for e in events if e['event'] == 'dpo_refs_cached'] == [6, 10]
        backend, ctx = trained[-1]
        assert ctx == trained[-2][1]
        dataset = prepare_dataset(train, SimpleTokenizerAdapter.load(model, 256), val_data_path=val, objective='dpo')
        examples = dataset.train + dataset.val
        binding = json.loads((cache_dir / 'binding.json').read_text())['binding']
        index = (cache_dir / 'index.json').read_bytes()
        with PackedBoundaryCache(cache_dir, binding, require_cache=True) as cache:
            def scores(b):
                return [r['dpo_score'] for r in b.evaluate_nll(
                    examples, cache, scoring_spec=DpoScoringSpec.from_config(warm), return_per_example=True,
                )['row_nlls']]

            original = scores(trained[0][0])
            policy = scores(backend)
            assert not np.allclose(original, policy)
            persisted = [cache.get_ref_logprob(ex.cache_key, **reference_row(ex, ctx)) for ex in examples]
            assert persisted == pytest.approx(original)
            # A new binding forces actual misses *while step-7 policy weights are resident*.
            lazy = cache.bind_reference_context({'new': True}, dpo_norm='mean', dpo_ref_source='warmstart',
                                                ref_adapter_digest=digest)
            backend.configure_references(warm, lazy)
            assert backend.reference_scores(examples, cache, chunk_tokens=16) == pytest.approx(original)
            assert scores(backend) == policy
        assert (cache_dir / 'index.json').read_bytes() == index
        control = replace(warm, output_dir=str(tmp_path / 'control'), require_cache=True, dpo_ref_source='stock')
        trainer.LayerStreamTrainer(control).run()
        other = _trace(tmp_path / 'control')['scores'][0]
        assert [q['nll'] for q in other] == [q['nll'] for q in baseline]
        assert any(abs(q['dpo_margin']) > 1e-6 for q in other)
        assert (cache_dir / 'index.json').read_bytes() == index
        metadata = [warm_dir / name for name in ('run_config.json', 'status.json')]
        saved = [p.read_bytes() for p in metadata]
        (donor_dir / 'adapters.safetensors').unlink()
        with pytest.raises(ValueError, match='structural config changed'):
            trainer.LayerStreamTrainer(replace(warm, steps=8)).run(resume=True)
        (donor_dir / 'trainable.safetensors').unlink()
        with pytest.raises(FileNotFoundError):
            trainer.resume_preflight(warm)
        assert [p.read_bytes() for p in metadata] == saved
    finally:
        mx.set_default_device(previous)


def _historical_run(tmp_path, objective, *, independent=False, version=1):
    """Execute one update and serialize the historical MLX and sampled-cache layouts."""
    mx = pytest.importorskip('mlx.core')
    from mlx.utils import tree_flatten
    from test_eigen_swa_and_teleport import _write_tiny_qwen2_checkpoint
    from layerstream.backends import create_backend
    from layerstream import __version__

    model = tmp_path / 'tiny'
    _write_tiny_qwen2_checkpoint(model)
    train = tmp_path / 'rows.jsonl'
    # The old tiny demo split supervised the very same row(s) it measured.
    # Independent validation, in contrast, cannot authenticate the training mask.
    prompts = ['a', 'b'] if objective == 'sft' and not independent else ['a']
    records = [dict(prompt=p, chosen='yes', rejected='no')
               if objective == 'dpo' else dict(prompt=p, completion='yes') for p in prompts]
    val = None
    if independent:
        val = tmp_path / 'held.jsonl'
        val.write_text(json.dumps(records[0]))
        records = [dict(prompt='a ', chosen='b yes', rejected='b no') if objective == 'dpo'
                   else dict(prompt='a ', completion='b yes')]
        original = tmp_path / 'original.jsonl'
        original.write_text(json.dumps(records[0]))
        train.symlink_to(original)
    else:
        train.write_text('\n'.join(map(json.dumps, records)))
    cache_dir = tmp_path / f'v{version}-cache'
    cfg = RunConfig(str(model), str(train), str(tmp_path), objective=objective, backend='mlx',
                    cache=CacheConfig(cache_dir=str(cache_dir)),
                    quant_mode='bf16', pin_suffix_layers=2, boundary_layer=2, dpo_beta=.625,
                    val_data=str(val) if val else None, lora_rank=4, steps=1, grad_accum_steps=1)
    cfg.save(tmp_path / 'run_config.json')
    (tmp_path / 'status.json').write_text('{"state":"stopped"}')
    backend = create_backend('mlx', str(model))
    backend.setup_suffix(2, cfg)
    tok = SimpleTokenizerAdapter.load(model, 256)
    # Independent v1 receipt: encode raw strings without any vNext split/renderer.
    rows = []
    for prompt in (p + '\n' for p in prompts):
        prefix = [tok.bos_token_id] + tok.encode(prompt)
        for answer in (('yes', 'no') if objective == 'dpo' else ('yes',)):
            targets = tok.encode(answer) + [tok.eos_token_id]
            rows.append([token_row_key(prefix + targets), [-100] * len(prefix) + targets])
    old = dict(objective=objective, boundary_layer=2, lora_rank=4, lora_alpha=32.,
               target_modules=sorted(cfg.target_modules), freeze_readout_layers=0,
               loop_core_span=None, delta_rms_match=True, train_full_suffix=False)
    binding = dict(model_sha256=backend.streamer.legacy_identity_sha256(2), boundary_layer=2,
                   hidden_size=64, backend_family='hf-causal-lm')
    import os
    flags = {f'LAYERSTREAM_{name}': os.getenv(f'LAYERSTREAM_{name}', '') for name in
             ('STQ_FUSED', 'FAST_ROUTING', 'FAST_GDP', 'FAST_MOE', 'FAST_CE')}
    context = [__version__, binding, 'mlx', cfg.model, 'bf16', cfg.rco_target_bpw, cfg.cache.cache_dtype,
               cfg.cache.group_size, cfg.ce_chunk_tokens, flags]
    key = hashlib.sha256(json.dumps(context, sort_keys=True).encode())
    for row in rows[:2]:
        key.update(json.dumps(row, separators=(',', ':')).encode())
    dataset = prepare_dataset(train, tok, objective=objective, legacy_v1=version == 1, val_data_path=val)
    assert [ex.labels for ex in dataset.val] == [r[1] for r in rows]
    shard = model / 'model.safetensors'
    st = shard.stat()
    contents = shard.read_bytes()
    sampled = [st.st_size, st.st_mtime_ns, hashlib.sha256(contents[:8192] + contents[-4096:]).hexdigest()[:24]]
    files = {shard.name: hashlib.sha256(contents).hexdigest()}
    policy = [2, backend.streamer.config, backend.streamer.weight_map, files]
    old['model_sha256'] = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    if version == 2:
        old['sig_version'] = 2
        if objective == 'dpo':
            old.update(dpo_beta=cfg.dpo_beta, dpo_norm=cfg.dpo_norm, dpo_nll_weight=cfg.dpo_nll_weight,
                       dpo_ref_source=cfg.dpo_ref_source)
        context.extend([2, datasets.METRICS, objective])
        if objective == 'dpo':
            context.extend([cfg.dpo_norm, DpoScoringSpec.from_config(cfg).span_shares])
        key = hashlib.sha256(json.dumps(context, sort_keys=True).encode())
        for ex in dataset.val:
            key.update(datasets.row_key(ex).encode())
    with PackedBoundaryCache(cache_dir, binding, cache_dtype=cfg.cache.cache_dtype) as cache:
        (cache_dir / 'source_files.json').write_text(json.dumps({shard.name: sampled}))
        backend.precache_prefix(dataset.train + dataset.val, cache, 2)
        if objective == 'dpo':
            backend.configure_references(cfg, cache.bind_reference_context(dict(binding=binding)))
            backend.cache_reference_logprobs(dataset.train, cache)
        def measure(step):
            metrics = backend.evaluate_nll(dataset.val, cache, adapter_enabled=bool(step),
                                           track_questions=objective == 'sft')
            return dict(event='validation', step=step, **metrics)
        events = [measure(0)]
        metrics = backend.train_step(dataset.train[:2 if objective == 'dpo' else 1], cache,
                                     step=1, total_steps=1, config=cfg, sampled_depth=2)
        events.extend([dict(event='train_step', step=1, row_ids=[ex.cache_key for ex in
                            dataset.train[:2 if objective == 'dpo' else 1]], **metrics), measure(1)])
    (tmp_path / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
    if objective == 'sft' and not independent:
        ids = [hashlib.sha256(f'{k}:{next(i for i, v in enumerate(y) if v != -100)}'.encode()).hexdigest()
               for k, y in rows]
        (tmp_path / 'questions.json').write_text(json.dumps(dict(
            id=hashlib.sha256(''.join(ids).encode()).hexdigest(), train_ids=[i[:24] for i in ids],
            rows=[dict(id=i, overlap=True) for i in ids])))
    ckpt = tmp_path / 'checkpoints/step-000001'
    ckpt.mkdir(parents=True)
    mx.save_safetensors(str(ckpt / 'trainable.safetensors'), dict(tree_flatten(backend.container.trainable_parameters())))
    opt = {f'{name}.{k}': v for name, obj in [('lora', backend.lora_optimizer), ('gate', backend.gate_optimizer),
                                               ('mixer', backend.mixer_optimizer)]
           for k, v in tree_flatten(obj.state) if isinstance(v, mx.array)}
    assert opt['lora.step'].item() == 1
    mx.save_safetensors(str(ckpt / 'optimizer.safetensors'), opt)
    inputs = '\n'.join(ex.cache_key for ex in dataset.train + dataset.val)
    state = dict(step=1, structural_signature=old, validation_key=key.hexdigest(),
                 rows_digest_sha256=hashlib.sha256(inputs.encode()).hexdigest())
    if version == 2:
        state['rows_digest_version'] = 1
    (ckpt / 'state.json').write_text(json.dumps(state))
    return cfg, ckpt, rows


def _fresh_cache(cfg):
    return replace(cfg, cache=replace(cfg.cache, cache_dir=str(Path(cfg.output_dir) / 'fresh-cache')))


@pytest.mark.parametrize('version', [1, 2])
def test_legacy_model_identity_requires_historical_full_content(tmp_path, version):
    import os

    cfg, ckpt, _ = _historical_run(tmp_path, 'looped_sft', version=version)
    state = ckpt / 'state.json'
    original = state.read_bytes()
    saved = json.loads(original)
    del saved['structural_signature']['model_sha256']
    state.write_text(json.dumps(saved))
    fresh = _fresh_cache(cfg)
    with pytest.raises(ValueError, match='historical model content.*--warmstart-from'):
        trainer.resume_preflight(fresh)
    state.write_bytes(original)
    historical = Path(cfg.cache.cache_dir)
    assert RunConfig.load_fields(tmp_path / 'run_config.json')['cache'].cache_dir == str(historical)
    with pytest.raises(ValueError, match='producer receipt'):
        trainer.resume_preflight(cfg)
    trainer.resume_preflight(fresh)

    shard = Path(cfg.model) / 'model.safetensors'
    st = shard.stat()
    with shard.open('r+b') as f:
        header_size = int.from_bytes(f.read(8), 'little')
        tensor = json.loads(f.read(header_size))['model.layers.2.self_attn.q_proj.weight']
        offset = 8 + header_size + tensor['data_offsets'][0]
        assert 8192 < offset < st.st_size - 4096
        f.seek(offset)
        byte = f.read(1)
        f.seek(offset)
        f.write(bytes([byte[0] ^ 1]))
    os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns))
    with pytest.raises(ValueError, match='model content changed.*--warmstart-from'):
        trainer.resume_preflight(fresh)


@pytest.mark.parametrize('objective', ['sft', 'looped_sft', 'dpo'])
def test_t25_legacy_resume_recovers_saved_beta_before_writing(tmp_path, objective):
    cfg, ckpt, rows = _historical_run(tmp_path, objective)
    cfg = _fresh_cache(cfg)
    requested = replace(cfg, boundary_layer=None, steps=2)
    _, sig, dataset, restored, *_ = trainer.resume_preflight(requested)
    assert requested.boundary_layer == sig['boundary_layer'] == 2
    assert any(k.startswith('dpo_') for k in sig) == (objective == 'dpo')
    assert [ex.labels for ex in dataset.train] == [r[1] for r in rows]
    assert restored.load_checkpoint(ckpt)['step'] == 1
    assert restored.lora_optimizer.state['step'].item() == 1
    files = [tmp_path / name for name in ('run_config.json', 'status.json')]
    original = [p.read_bytes() for p in files]
    bad = replace(cfg, dpo_beta=0.1) if objective == 'dpo' else replace(cfg, lora_rank=8)
    changes = [bad, replace(cfg, model='other'), replace(cfg, backend='torch'), replace(cfg, boundary_layer=1)]
    if objective == 'looped_sft':
        changes.append(replace(cfg, max_train_passes=6))
    for changed in changes:
        with pytest.raises(ValueError, match='structural config changed'):
            trainer.LayerStreamTrainer(changed).run(resume=True)
    weights = ckpt / 'trainable.safetensors'
    moved = weights.rename(tmp_path / 'missing')
    with pytest.raises(ValueError, match='Missing checkpoint weights'):
        trainer.LayerStreamTrainer(cfg).run(resume=True)
    assert [p.read_bytes() for p in files] == original
    moved.rename(weights)
    if objective == 'dpo':
        files[0].write_text('{"objective":"dpo"}')
        with pytest.raises(ValueError, match='dpo_beta'):
            trainer.resume_preflight(cfg)
        files[0].write_bytes(original[0])
    result = trainer.LayerStreamTrainer(requested).run(resume=True)
    assert result['step'] == 2
    mx = restored.mx
    next_ckpt = ckpt.parent / 'step-000002'
    assert mx.load(str(next_ckpt / 'optimizer.safetensors'))['lora.step'].item() == 2
    initial = mx.load(str(weights))
    updated = mx.load(str(next_ckpt / weights.name))
    assert any(not mx.array_equal(v, updated[k]).item() for k, v in initial.items())
    assert [e['step'] for line in (tmp_path / 'events.jsonl').read_text().splitlines()
            if (e := json.loads(line))['event'] == 'train_step'] == [1, 2]


@pytest.mark.parametrize('version', [1, 2])
@pytest.mark.parametrize('objective', ['sft', 'looped_sft', 'dpo'])
def test_legacy_same_inputs_changed_training_mask_requires_evidence(tmp_path, version, objective):
    other = tmp_path / 'older.jsonl'
    other.write_text(json.dumps(dict(prompt='a b ', chosen='yes', rejected='no') if objective == 'dpo'
                                else dict(prompt='a b ', completion='yes')))
    cfg, _, _ = _historical_run(tmp_path, objective, independent=True, version=version)
    cfg = _fresh_cache(cfg)
    files = [tmp_path / name for name in ('run_config.json', 'status.json')]
    before = [p.read_bytes() for p in files]
    tok = SimpleTokenizerAdapter.load(Path(cfg.model), 256)
    def rows():
        return prepare_dataset(cfg.data, tok, val_data_path=cfg.val_data, objective=objective,
                               legacy_v1=version == 1).train
    first = rows()
    with pytest.raises(ValueError, match='supervision.*--warmstart-from'):
        trainer.resume_preflight(cfg)
    if objective == 'looped_sft':
        # A complete independent receipt permits the original labels, not a
        # boundary change that leaves every input and validation token intact.
        (tmp_path / 'questions.json').write_text(json.dumps(question_bank(first, [])))
        trainer.resume_preflight(cfg)
    Path(cfg.data).unlink()
    Path(cfg.data).symlink_to(other)
    assert all(a.input_ids == b.input_ids and a.labels != b.labels for a, b in zip(first, rows(), strict=True))
    with pytest.raises(ValueError, match='supervision.*--warmstart-from'):
        trainer.LayerStreamTrainer(replace(cfg, steps=2)).run(resume=True)
    assert [p.read_bytes() for p in files] == before


def test_resume_requires_checkpoint_and_canonicalizes_span_shares(tmp_path):
    cfg = _cfg_dpo_run(tmp_path)
    cfg.dpo_norm, cfg.span_shares = 'span', '15,5,80'
    assert trainer._structural_signature(cfg, 1) == trainer._structural_signature(
        replace(cfg, span_shares='.15,.05,.80'), 1)
    root = Path(cfg.output_dir)
    config = cfg.save(root / 'run_config.json')
    status = root / 'status.json'
    status.write_text('{"state":"stopped"}\n')
    before = config.read_bytes(), status.read_bytes()
    for detached in (False, True):
        with pytest.raises(ValueError, match='readable checkpoint'):
            if detached:
                JobSupervisor(tmp_path).launch_run(cfg, resume=True)
            else:
                trainer.LayerStreamTrainer(cfg).run(resume=True)
        assert (config.read_bytes(), status.read_bytes()) == before


def test_resume_preflights_trained_checkpoint_components_before_publication(tmp_path):
    torch = pytest.importorskip('torch')
    from safetensors.torch import load_file, save_file
    from test_e2e_training_and_ui import _create_multishard_llama_checkpoint

    model = _create_multishard_llama_checkpoint(tmp_path / 'tiny')
    train, val = tmp_path / 'train.jsonl', tmp_path / 'val.jsonl'
    for path, prompt in ((train, 'train'), (val, 'held out')):
        path.write_text(json.dumps(dict(prompt=prompt, chosen='yes', rejected='no')))
    root = tmp_path / 'run'
    cfg = RunConfig(str(model), str(train), str(root), backend='torch', objective='dpo',
                    val_data=str(val), max_seq_len=64, boundary_layer=2, pin_suffix_layers=2,
                    lora_rank=4, quant_mode='bf16', steps=1, grad_accum_steps=1,
                    eigen_swa=True, rank_teleport=True,
                    cache=CacheConfig(cache_dir=str(tmp_path / 'cache'), stem_ram_cache_gb=0))
    trainer.LayerStreamTrainer(cfg).run()
    ckpt = root / 'checkpoints/step-000001'
    receipt = ckpt / 'state.json'
    state = json.loads(receipt.read_text())
    weights, opt, geom = (ckpt / name for name in ('adapter.safetensors', 'optimizer.pt', 'geometry_state.npz'))
    originals = {p: p.read_bytes() for p in (weights, opt, geom, receipt)}
    _, _, _, restored, *_ = trainer.resume_preflight(replace(cfg, steps=2))
    files = [root / name for name in ('run_config.json', 'status.json', 'events.jsonl')]
    before = [p.read_bytes() for p in files]

    def rejected(path, match, *, rehash=False):
        if rehash:
            state['checkpoint_components'] = restored._checkpoint_components(ckpt)
            receipt.write_text(json.dumps(state))
        with pytest.raises(ValueError, match=match):
            trainer.LayerStreamTrainer(replace(cfg, steps=2)).run(resume=True)
        assert [p.read_bytes() for p in files] == before
        path.write_bytes(originals[path])
        if rehash:
            receipt.write_bytes(originals[receipt])

    opt.unlink()
    rejected(opt, 'optimizer')
    geom.unlink()
    rejected(geom, 'geometry')
    opt.write_bytes(b'damaged')
    rejected(opt, 'optimizer')
    tensors = load_file(weights)
    key = next(iter(tensors))
    save_file({**tensors, key: tensors[key].double()}, weights)
    rejected(weights, 'dtype')

    # Removing the receipt cannot downgrade a current checkpoint to legacy checks.
    state.pop('checkpoint_components')
    receipt.write_text(json.dumps(state))
    rejected(receipt, 'manifest')

    # Historical layouts still require the optimizer, even without a manifest.
    receipt.write_text(json.dumps({'step': 1, 'structural_signature': {'sig_version': 2}}))
    opt.unlink()
    with pytest.raises(ValueError, match='optimizer'):
        restored.validate_checkpoint(ckpt)
    opt.write_bytes(originals[opt])
    saved = torch.load(opt, map_location='cpu', weights_only=True)
    slot = next(iter(saved['state'].values()))
    slot['exp_avg'] = slot['exp_avg'][:1]
    torch.save(saved, opt)
    with pytest.raises(ValueError, match='Invalid checkpoint optimizer'):
        restored.validate_checkpoint(ckpt)
    rejected(opt, 'Invalid checkpoint optimizer', rehash=True)
    with np.load(geom) as data:
        arrays = dict(data)
    key = next(k for k in arrays if k.startswith('ema::'))
    np.savez(geom, **{**arrays, key: arrays[key].astype(np.float64)})
    rejected(geom, 'Invalid checkpoint geometry', rehash=True)
    restored.load_checkpoint(ckpt)
    saved = torch.load(opt, map_location='cpu', weights_only=True)
    current = restored.optimizer.state_dict()['state']
    assert current.keys() == saved['state'].keys()
    for i, values in saved['state'].items():
        for name, tensor in values.items():
            assert torch.equal(current[i][name].cpu(), tensor)
    np.testing.assert_array_equal(restored._geometry.ema[key[5:]], arrays[key])


@pytest.mark.parametrize('kind', ['qwen2', 'mistral5'])
def test_mlx_checkpoint_requires_exact_adamw_tree(tmp_path, kind):
    mx = pytest.importorskip('mlx.core')
    pytest.importorskip('mlx_lm')
    from mlx.utils import tree_flatten

    rng = np.random.default_rng(117)
    model, ckpt = tmp_path / kind, tmp_path / 'checkpoints/step-000001'
    backend = _vnext_mlx_model(model, kind, mx, rng)
    cfg = RunConfig(str(model), 'rows', str(tmp_path / 'out'), backend='mlx', objective='dpo',
                    boundary_layer=1, lora_rank=4, lora_alpha=8., ce_chunk_tokens=16)
    backend.setup_suffix(1, cfg)
    fresh = {f'lora.{k}': mx.array(v) for k, v in tree_flatten(backend.lora_optimizer.state)}
    batch = _vnext_mlx_pair('A', (7, 9))
    with PackedBoundaryCache(tmp_path / 'cache', {'boundary_layer': 1}, cache_dtype='bf16') as cache:
        backend.configure_references(cfg, cache.bind_reference_context({'suffix': kind}))
        for ex in batch:
            cache.put(ex.cache_key, rng.normal(size=(ex.seq_len, backend.spec.boundary_width)).astype(np.float32))
        metrics = backend.train_step(batch, cache, step=1, total_steps=2, config=cfg)
        (tmp_path / 'events.jsonl').write_text(json.dumps(dict(event='train_step', step=1, **metrics)) + '\n')
        backend.save_checkpoint(ckpt, {'step': 1, 'structural_signature': {'sig_version': 3}})
        expected = {k: mx.array(v) for k, v in tree_flatten(backend.lora_optimizer.state)}
        mx.eval(expected)
        backend.train_step(batch, cache, step=2, total_steps=2, config=cfg)
    path = ckpt / 'optimizer.safetensors'
    original = path.read_bytes()
    path.unlink()
    with pytest.raises(ValueError, match='optimizer'):
        backend.validate_checkpoint(ckpt)
    path.write_bytes(original)
    # Historical writers saved the same flat tree, without a component receipt.
    (ckpt / 'state.json').write_text('{"step": 1}')
    values = mx.load(str(path))
    reset = {k: v for k, v in values.items() if not k.startswith('lora.')}
    mx.save_safetensors(str(tmp_path / 'reset.safetensors'), {**reset, **fresh})
    (tmp_path / 'reset.safetensors').replace(path)
    with pytest.raises(ValueError, match='lora.step'):
        backend.load_checkpoint(ckpt)
    assert backend.lora_optimizer.step.item() == 2
    del values[next(k for k in values if k.endswith('.v'))]
    mx.save_safetensors(str(tmp_path / 'broken.safetensors'), values)
    (tmp_path / 'broken.safetensors').replace(path)
    with pytest.raises(ValueError, match='optimizer'):
        backend.load_checkpoint(ckpt)
    assert backend.lora_optimizer.step.item() == 2
    path.write_bytes(original)
    backend.load_checkpoint(ckpt)
    actual = dict(tree_flatten(backend.lora_optimizer.state))
    assert expected.keys() == actual.keys()
    for name, value in expected.items():
        assert mx.array_equal(value, actual[name]).item(), name


def test_mlx_frozen_group_requires_recorded_eligibility(tmp_path):
    mx = pytest.importorskip('mlx.core')
    pytest.importorskip('mlx_lm')
    rng = np.random.default_rng(118)
    model, ckpt = tmp_path / 'qwen2', tmp_path / 'checkpoints/step-000001'
    backend = _vnext_mlx_model(model, 'qwen2', mx, rng)
    cfg = RunConfig(str(model), 'rows', str(tmp_path), backend='mlx', objective='looped_sft',
                    boundary_layer=1, lora_rank=4, freeze_lora_steps=1, ce_chunk_tokens=16)
    backend.setup_suffix(1, cfg)
    ex = _vnext_mlx_pair('A', (7, 9))[0]
    with PackedBoundaryCache(tmp_path / 'cache', {'boundary_layer': 1}, cache_dtype='bf16') as cache:
        cache.put(ex.cache_key, rng.normal(size=(ex.seq_len, backend.spec.boundary_width)).astype(np.float32))
        metrics = backend.train_step([ex], cache, step=1, total_steps=2, config=cfg, sampled_depth=2)
    backend.save_checkpoint(ckpt, {'step': 1, 'structural_signature': {'sig_version': 3}})
    journal = tmp_path / 'events.jsonl'
    with pytest.raises(ValueError, match='lora.step'):
        backend.validate_checkpoint(ckpt)
    event = dict(event='train_step', step=1, **metrics)
    journal.write_text(json.dumps(dict(event, eligible_update=False)) + '\n')
    backend.load_checkpoint(ckpt)
    assert backend.lora_optimizer.step.item() == 0
    assert backend.gate_optimizer.step.item() == backend.mixer_optimizer.step.item() == 1

    # Historical events recorded the actual LoRA rate before the eligibility flag.
    (ckpt / 'state.json').write_text('{"step": 1}')
    journal.write_text(json.dumps(event) + '\n')
    backend.load_checkpoint(ckpt)
    path = ckpt / 'optimizer.safetensors'
    values = mx.load(str(path))
    for group in ('gate', 'mixer'):
        reset = {k: v for k, v in values.items() if not k.startswith(group + '.')}
        reset[group + '.learning_rate'] = values[group + '.learning_rate']
        reset[group + '.step'] = mx.zeros_like(values[group + '.step'])
        mx.save_safetensors(str(tmp_path / 'reset.safetensors'), reset)
        (tmp_path / 'reset.safetensors').replace(path)
        with pytest.raises(ValueError, match=group + '.step'):
            backend.load_checkpoint(ckpt)


@pytest.mark.parametrize('objective', ['sft', 'dpo'])
def test_preflight_bank_and_scheduler_guard_before_publication(tmp_path, objective):
    pytest.importorskip('mlx.core')
    from test_eigen_swa_and_teleport import _write_tiny_qwen2_checkpoint

    model, run = tmp_path / 'model', tmp_path / 'runs' / 'learn'
    _write_tiny_qwen2_checkpoint(model)
    train, val = tmp_path / 'train.jsonl', tmp_path / 'held.jsonl'
    answer = dict(chosen='yes', rejected='no') if objective == 'dpo' else dict(completion='yes')
    train.write_text(json.dumps(dict(prompt='train', **answer)))
    val.write_text('\n'.join(json.dumps(dict(prompt=x, **answer)) for x in ['held', 'other']))
    cfg = RunConfig(str(model), str(train), str(run), objective=objective, val_data=str(val),
                    backend='mlx', boundary_layer=2, quant_mode='bf16', pin_suffix_layers=2,
                    eval=EvalConfig(max_eval_samples=1), steps=1, grad_accum_steps=1, lora_rank=4)
    trainer.LayerStreamTrainer(cfg).run()
    files = [run / name for name in ('run_config.json', 'status.json')]
    before = [p.read_bytes() for p in files]
    supervisor = JobSupervisor(tmp_path)
    def reject(match, **changes):
        with pytest.raises(ValueError, match=match):
            supervisor.launch_run(replace(cfg, steps=2, **changes), resume=True)
        assert [p.read_bytes() for p in files] == before
        assert not (run / 'worker.log').exists()

    reject('dimensions', eval=replace(cfg.eval, max_eval_samples=2))
    for name, value in dict(seed=12, batch_size=2, grad_accum_steps=2, ret_frac=.1,
                            pass_tokens=128, pack_bfd=True, long_row_tokens=80, long_row_max_passes=1).items():
        reject('structural config changed', **{name: value})
    path = run / 'questions.json'
    original = path.read_bytes()
    for field, value in [('overlap', True), ('id', 'bad')]:
        bank = json.loads(original)
        bank['rows'][0][field] = value
        path.write_text(json.dumps(bank))
        reject('question bank')
    path.write_bytes(original)
    journal = run / 'events.jsonl'
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    assert [e['eligible_update'] for e in events if e['event'] == 'train_step'] == [True]
    original = journal.read_bytes()
    ahead = dict(next(e for e in events if e['event'] == 'train_step'), step=2)
    journal.write_bytes(original + (json.dumps(ahead) + '\n').encode())
    reject('beyond the selected checkpoint')
    next(e for e in events if e['event'] == 'validation')['questions'].clear()
    journal.write_text(''.join(json.dumps(e) + '\n' for e in events))
    reject('per-question')
    journal.write_bytes(original)
    trainer.LayerStreamTrainer(replace(cfg, steps=2, freeze_lora_steps=2)).run(resume=True)
    updates = attribution._trace(run)['updates']
    assert updates[0][0] > 0 and updates[1][0] == 0


def test_looped_resume_binds_selection_controls_and_committed_step(tmp_path):
    pytest.importorskip('mlx.core')
    from test_eigen_swa_and_teleport import _write_tiny_qwen2_checkpoint

    model, train, run = tmp_path / 'model', tmp_path / 'rows.jsonl', tmp_path / 'run'
    _write_tiny_qwen2_checkpoint(model)
    train.write_text(json.dumps(dict(prompt='a', completion='yes')))
    cfg = RunConfig(str(model), str(train), str(run), objective='looped_sft', backend='mlx',
                    quant_mode='bf16', pin_suffix_layers=2, boundary_layer=2, steps=1,
                    grad_accum_steps=1, lora_rank=4, eval=EvalConfig(loop_eval_depths=[1, 2]))
    trainer.LayerStreamTrainer(cfg).run()
    _, sig, *_ = trainer.resume_preflight(replace(cfg, eval=replace(cfg.eval, loop_eval_depths=[2, 2, 1])))
    assert sig['primary_depth'] == 2
    files = [run / name for name in ('run_config.json', 'status.json', 'events.jsonl')]
    before = [p.read_bytes() for p in files]
    for name, value in dict(eval=replace(cfg.eval, loop_eval_depths=[1, 3]), anchor_dropout=.1,
                            partial_anchor_dropout=False, prog_margin_w=.1, prog_margin_d1=.1,
                            prog_margin_prev=.1).items():
        with pytest.raises(ValueError, match='structural config changed'):
            trainer.LayerStreamTrainer(replace(cfg, steps=2, **{name: value})).run(resume=True)
    assert [p.read_bytes() for p in files] == before
    journal = files[-1]
    before[-1] += b'{"event":"train_step","step":2}\n'
    journal.write_bytes(before[-1])
    with pytest.raises(ValueError, match='beyond the selected checkpoint'):
        trainer.LayerStreamTrainer(replace(cfg, steps=2)).run(resume=True)
    assert [p.read_bytes() for p in files] == before


def test_stq_execution_identity_tracks_resolved_decoder_and_fusion(tmp_path, monkeypatch):
    mx = pytest.importorskip('mlx.core')
    from layerstream.models import stq

    model = tmp_path / 'stq'
    backend = _vnext_mlx_model(model, 'stq', mx, np.random.default_rng(8))
    cfg = RunConfig(str(model), 'rows', str(tmp_path / 'run'), backend='mlx', boundary_layer=1, lora_rank=4)
    backend.setup_suffix(1, cfg)
    monkeypatch.setenv('LAYERSTREAM_STQ_FUSED', '1')
    monkeypatch.setattr(stq, 'decode_backend', lambda: 'metal')
    metal = trainer._execution_fingerprint(backend, cfg)
    assert metal['device'] == str(mx.default_device()) and metal['stq_fused']
    monkeypatch.setattr(stq, 'decode_backend', lambda: 'cuda')
    cuda = trainer._execution_fingerprint(backend, cfg)
    assert cuda['dispatch'] == metal['dispatch'] and not cuda['stq_fused']
    assert cuda['stq_decode'] == 'cuda' and metal['stq_decode'] == 'metal'
    monkeypatch.setattr(stq, 'decode_backend', lambda: 'metal')
    backend.container.head.cache_frozen_matrix()
    assert not trainer._execution_fingerprint(backend, cfg)['stq_fused']


def test_trainer_invalidates_historical_reference_and_dispatch(tmp_path, monkeypatch):
    pytest.importorskip('mlx.core')
    from test_eigen_swa_and_teleport import _write_tiny_qwen2_checkpoint
    from layerstream.backends import create_backend

    model, shared = tmp_path / 'model', tmp_path / 'shared'
    _write_tiny_qwen2_checkpoint(model)
    train, val = tmp_path / 'train.jsonl', tmp_path / 'val.jsonl'
    for path, prompt in ((train, 'train'), (val, 'held')):
        path.write_text(json.dumps(dict(prompt=prompt, chosen='yes', rejected='no')))
    cfg = RunConfig(str(model), str(train), str(tmp_path / 'producer'), backend='mlx', objective='dpo',
                    val_data=str(val), quant_mode='bf16', boundary_layer=2, steps=1, grad_accum_steps=1,
                    cache=CacheConfig(cache_dir=str(shared)), pin_suffix_layers=2, lora_rank=4)
    monkeypatch.setenv('LAYERSTREAM_STQ_FUSED', '0')
    trainer.LayerStreamTrainer(replace(cfg, cache_only=True)).run()
    b = create_backend('mlx', str(model))
    binding = dict(model_sha256=b.streamer.legacy_identity_sha256(2), boundary_layer=2,
                   hidden_size=b.spec.hidden_size, backend_family='hf-causal-lm')
    shard = model / 'model.safetensors'
    old = dict(binding=binding, backend='mlx', quant_mode=cfg.quant_mode, rco_target_bpw=cfg.rco_target_bpw,
               cache_dtype=cfg.cache.cache_dtype, group_size=cfg.cache.group_size, ce_chunk_tokens=cfg.ce_chunk_tokens,
               suffix_files={shard.name: [shard.stat().st_size, shard.stat().st_mtime_ns]})
    digest = hashlib.sha256(json.dumps(old, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    dataset = prepare_dataset(train, SimpleTokenizerAdapter.load(model, 256), val_data_path=val, objective='dpo')
    historical = {f'{ex.cache_key}:{token_row_key(ex.labels)}': -77. for ex in dataset.train + dataset.val}
    index = shared / 'index.json'
    payload = json.loads(index.read_text())
    payload['bound_ref_logprobs'] = {digest: historical}
    index.write_text(json.dumps(payload))

    def run(name, expected):
        root = tmp_path / name
        current = replace(cfg, output_dir=str(root))
        trainer.LayerStreamTrainer(current).run()
        events = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
        assert [e['computed_rows'] for e in events if e['event'] == 'dpo_refs_cached'] == [expected]
        assert any(e['event'] == 'stock_validation_reused' for e in events) == (expected == 0)
        return current

    first = run('fresh', 4)
    assert json.loads(index.read_text())['bound_ref_logprobs'][digest] == historical
    run('same', 0)
    for var in ('LAYERSTREAM_STQ_FUSED', 'LAYERSTREAM_FAST_CE_CHUNK'):
        with monkeypatch.context() as env:
            env.setenv(var, '1')
            with pytest.raises(ValueError, match='structural config changed'):
                trainer.resume_preflight(replace(first, steps=2))
            run(var, 4)


def test_pinned_precision_partitions_refs_stock_and_resume_with_shifted_ids(tmp_path):
    from test_e2e_training_and_ui import _create_multishard_llama_checkpoint
    from safetensors.torch import load_file, save_file

    model = _create_multishard_llama_checkpoint(tmp_path / 'tiny')
    train, val = tmp_path / 'train.jsonl', tmp_path / 'val.jsonl'
    pair = dict(prompt='question', chosen='yes', rejected='no')
    train.write_text(json.dumps(pair))
    val.write_text(json.dumps(dict(pair, prompt='held out')))
    cache = tmp_path / 'cache'

    def run(name, pins):
        root = tmp_path / name
        cfg = RunConfig(str(model), str(train), str(root), backend='torch', objective='dpo',
                        val_data=str(val), max_seq_len=64, lora_rank=4, boundary_layer=2,
                        quant_mode='nf4', pin_suffix_layers=pins, steps=1, grad_accum_steps=1,
                        cache=CacheConfig(cache_dir=str(cache), stem_ram_cache_gb=0))
        result = trainer.LayerStreamTrainer(cfg).run()
        events = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
        counts = [e['computed_rows'] for e in events if e['event'] == 'dpo_refs_cached']
        reused = [e['source'] for e in events if e['event'] == 'stock_validation_reused']
        return cfg, result, counts, reused

    cfg, first, counts, reused = run('one', 1)
    assert counts == [4] and not reused
    _, second, counts, reused = run('two', 2)
    assert second['precache']['newly_cached'] == 0 and counts == [4] and not reused
    assert len(list(cache.glob('stock_val_*.json'))) == 2
    val.write_text(json.dumps(dict(pair, prompt='x' * 100)) + '\n' + val.read_text())
    _, shifted, counts, reused = run('shifted', 1)
    assert counts == [0] and reused == ['disk']
    before = first['eval_report']['builtin']['base']['row_nlls']
    after = shifted['eval_report']['builtin']['base']['row_nlls']
    assert [r['example_id'] for r in after] == ['val_pair_1_chosen', 'val_pair_1_rejected']
    assert [r['dpo_score'] for r in after] == [r['dpo_score'] for r in before]

    root = Path(cfg.output_dir)
    files = [root / name for name in ('run_config.json', 'status.json')]
    saved = [f.read_bytes() for f in files]
    with pytest.raises(ValueError, match='structural config changed'):
        trainer.LayerStreamTrainer(replace(cfg, steps=2, pin_suffix_layers=2)).run(resume=True)
    path = root / 'checkpoints/step-000001/adapter.safetensors'
    weights = load_file(path)
    name = next(iter(weights))
    for broken in ({k: v for k, v in weights.items() if k != name}, {**weights, name: weights[name][:1]}):
        save_file(broken, path)
        with pytest.raises(ValueError, match='keys/shapes'):
            trainer.LayerStreamTrainer(replace(cfg, steps=2)).run(resume=True)
    save_file(weights, path)
    # Replace interior tensor bytes, preserving the old sampler's entire input.
    import os
    from layerstream.backends import create_backend

    backend = create_backend('torch', str(model))
    activation = backend.streamer.identity_sha256(2)
    policy = trainer._model_fingerprint(backend, 2, None)
    for number in (1, 2):
        shard = model / f'model-{number:05d}-of-00003.safetensors'
        st = shard.stat()
        offset = st.st_size // 2
        assert 8192 < offset < st.st_size - 4096
        with shard.open('r+b') as f:
            f.seek(offset)
            byte = f.read(1)
            f.seek(offset)
            f.write(bytes([byte[0] ^ 1]))
        os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns))
        if number == 1:
            assert backend.streamer.identity_sha256(2) != activation
        assert trainer._model_fingerprint(backend, 2, None) != policy
        with pytest.raises(ValueError, match='Local model weights changed'):
            trainer.LayerStreamTrainer(replace(cfg, steps=2)).run(resume=True)
        assert [f.read_bytes() for f in files] == saved
        with shard.open('r+b') as f:
            f.seek(offset)
            f.write(byte)
        os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns))


@pytest.mark.parametrize('size', [16 * 1024 * 1024 - 1, 16 * 1024 * 1024, 16 * 1024 * 1024 + 1])
def test_shard_same_stat_verification_at_memoization_boundary(tmp_path, monkeypatch, size):
    from layerstream import shards

    path = tmp_path / 'shard'
    with path.open('wb') as f:
        f.truncate(size)
    st = path.stat()
    reads = []
    original = hashlib.file_digest
    def count(f, *args, **kwargs):
        reads.append(f.name)
        return original(f, *args, **kwargs)
    monkeypatch.setattr(hashlib, 'file_digest', count)
    digest = shards._verify_shard(path, None, st)
    assert shards._verify_shard(path, digest, st) == digest
    if size > 16 * 1024 * 1024:
        assert len(reads) == 1
    else:
        assert len(reads) == 2
        version = shards._file_version(st)
        monkeypatch.setattr(shards, '_file_version', lambda _: version)
        with path.open('r+b') as f:
            f.seek(size // 2)
            f.write(b'x')
        with pytest.raises(ValueError, match='SHA-256'):
            shards._verify_shard(path, digest, st)


def test_vnext_cache_requires_authenticated_source_receipt_even_after_prefix_purge(tmp_path):
    from test_e2e_training_and_ui import _create_multishard_llama_checkpoint
    from layerstream import relay

    model = _create_multishard_llama_checkpoint(tmp_path / 'tiny')
    train = tmp_path / 'rows.jsonl'
    train.write_text(json.dumps(dict(prompt='hello', completion='world')))
    cache = tmp_path / 'boundaries'
    cfg = RunConfig(str(model), str(train), str(tmp_path / 'producer'), backend='torch',
                    boundary_layer=2, quant_mode='bf16', cache_only=True, steps=1, lora_rank=4,
                    max_seq_len=64, grad_accum_steps=1, cache=CacheConfig(cache_dir=str(cache), stem_ram_cache_gb=0))
    trainer.LayerStreamTrainer(cfg).run()
    marker = cache / 'source_files.json'
    receipt = json.loads(marker.read_text())
    assert receipt == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in model.glob('*.safetensors')}
    assert json.loads(relay.snapshot(cache)[1])['source_files'] == receipt
    consume = replace(cfg, cache_only=False, require_cache=True, output_dir=str(tmp_path / 'consumer'))
    index = (cache / 'index.json').read_bytes()
    marker.unlink()
    for run in (consume, replace(cfg, output_dir=str(tmp_path / 'writer'))):
        with pytest.raises(ValueError, match='Missing producer receipt'):
            trainer.LayerStreamTrainer(run).run()
        assert not marker.exists() and (cache / 'index.json').read_bytes() == index

    prefix = model / 'model-00001-of-00003.safetensors'
    prefix.unlink()
    forged = {**receipt, prefix.name: '0' * 64}
    marker.write_text(json.dumps(forged))
    with pytest.raises(ValueError, match='producer receipt'):
        trainer.LayerStreamTrainer(consume).run()
    # Updating the receipt checksum alone cannot change the prefix that produced these rows.
    binding = cache / 'binding.json'
    original = binding.read_bytes()
    changed = json.loads(original)
    changed['binding']['source_sha256'] = hashlib.sha256(json.dumps(forged, sort_keys=True).encode()).hexdigest()
    binding.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='purged prefix'):
        trainer.LayerStreamTrainer(consume).run()
    binding.write_bytes(original)
    marker.write_text(json.dumps(receipt))
    assert trainer.LayerStreamTrainer(consume).run()['precache']['newly_cached'] == 0


def test_t25_masks_roles_and_legacy_export_verification(tmp_path):
    cfg = RunConfig('local', 'd', str(tmp_path))
    ex = _phase_pair(1)[0]
    examples = [ex, replace(ex, span_mask=[0, 0, 2, 3]), replace(ex, is_chosen=False),
                replace(ex, labels=[-100, -100, 3, -100], span_mask=[0, 0, 3, 0])]
    assert len({trainer._validation_key(cfg, [e], {}, 'mlx') for e in examples}) == 4
    assert len({trainer._rows_digest(PreparedDataset([e], [], 0, 'dpo'), 2) for e in examples}) == 4
    from layerstream.datasets import digest
    sft = replace(ex, pair_id=None)
    assert matches_question_bank({'id': digest(digest(f'{sft.cache_key}:2'))}, [sft])
    assert not matches_question_bank(question_bank([], [sft]), [replace(examples[-1], pair_id=None)])


def _vn_tekken():
    from layerstream.mistral5_tekken import TEKKEN_V15_PATTERN, TekkenV15Tokenizer

    specials = [
        '<unk>', '<s>', '</s>', '[INST]', '[/INST]', '[SYSTEM_PROMPT]', '[/SYSTEM_PROMPT]',
        '[THINK]', '[/THINK]', '[MODEL_SETTINGS]', '[/MODEL_SETTINGS]', '[TOOL_CALLS]',
        '[ARGS]', '[TOOL_RESULTS]', '[/TOOL_RESULTS]', '[AVAILABLE_TOOLS]', '[/AVAILABLE_TOOLS]',
    ]
    return TekkenV15Tokenizer.from_dict({
        'config': dict(version='v15', default_num_special_tokens=len(specials),
                       default_vocab_size=len(specials) + 256, pattern=TEKKEN_V15_PATTERN),
        'special_tokens': [dict(rank=i, token_str=s, is_control='THINK' not in s)
                           for i, s in enumerate(specials)],
        'vocab': [dict(rank=i, token_bytes=base64.b64encode(bytes([i])).decode()) for i in range(256)],
    })


def _vn_answer_text(tok, row):
    positions = extract_code_span_indices(row.labels, row.span_mask, row.think_end_ids, row.eos_ids)
    return tok.decode([row.labels[i + 1] for i in positions])


def test_vnext_t15_tekken_final_only_with_history_and_tool_framing():
    tk = _vn_tekken()
    adapter = data.SimpleTokenizerAdapter(tk)
    history = [dict(role='user', content='task'),
               dict(role='assistant', content='old', reasoning_content='earlier', supervise=True),
               dict(role='user', content='repair')]
    chosen = history + [dict(role='assistant', content='fixed', supervise=False)]
    rejected = history + [dict(role='assistant', reasoning_content='attempt', content='bad')]
    rec = dict(chosen=chosen, rejected=rejected, reasoning_effort='low', tools=[{'type': 'function'}])
    rows, dropped = data.tokenize_records(adapter, 'dpo', 512, [rec], 'train')
    c, r = rows
    assert dropped == 0
    boundary = len(c.input_ids) - len(tk.encode('fixed')) - 1
    assert c.labels == [-100] * boundary + tk.encode('fixed', add_eos=True)
    assert c.input_ids[:boundary] == r.input_ids[:boundary]
    prefix = tk.decode(c.input_ids[:boundary])
    assert '[THINK]earlier[/THINK]old</s>' in prefix and '[AVAILABLE_TOOLS]' in prefix
    assert '"reasoning_effort":"low"' in prefix
    assert r.labels[:boundary] == [-100] * boundary
    assert r.labels[boundary] == tk.think_start_id
    assert _vn_answer_text(tk, c) == 'fixed' and _vn_answer_text(tk, r) == 'bad'
    # DPO must not mutate the historical or final SFT supervision directives.
    sft = tk.encode_chat_for_sft(chosen)
    assert tk.think_start_id in sft['labels'] and sft['labels'][-1] == -100
    assert data.tokenize_records(adapter, 'dpo', c.seq_len, [rec], 'train') == ([], 1)

    call = dict(function=dict(name='lookup', arguments={'x': 1}))
    tool = dict(role='assistant', content=None, tool_calls=[call])
    rec = dict(chosen=chosen, rejected=history + [tool])
    (_, tool_row), _ = data.tokenize_records(adapter, 'dpo', 512, [rec], 'train')
    assert tk.tool_calls_id in tool_row.labels and tk.args_id in tool_row.labels
    assert _vn_answer_text(tk, tool_row) == 'lookup{"x": 1}'

    # Same generic text, different rendered history. Both equal-length and longer
    # substitutions have to be caught before a preference can enter the bank.
    for name in ('search', 'longer_name'):
        other = dict(tool, tool_calls=[dict(function=dict(name=name, arguments={'x': 1}))])
        a = history + [tool, dict(role='tool', content='ok'), chosen[-1]]
        b = history + [other, dict(role='tool', content='ok'), rejected[-1]]
        with pytest.raises(ValueError, match='different prompts'):
            data.tokenize_records(adapter, 'dpo', 512, [dict(chosen=a, rejected=b)], 'val')


def test_vnext_t15_tekken_ambiguous_empty_and_length_capped_continuations():
    tk = _vn_tekken()
    user = dict(role='user', content='task')
    for text in ('', '  ', '<think></think>', '<think>x', '[THINK]x[THINK]y[/THINK][/THINK]',
                 '<think>x</think><think>y</think>answer'):
        with pytest.raises(ValueError):
            tk.encode_chat_for_dpo([user, dict(role='assistant', content=text)])
    with pytest.raises(ValueError, match='assistant'):
        tk.encode_chat_for_dpo([user, dict(role='assistant', content='old'), user])
    capped = [user, dict(role='assistant', content='', allow_empty=True)]
    record = dict(chosen=[user, dict(role='assistant', content='yes')], rejected=capped)
    (_, r), _ = data.tokenize_records(data.SimpleTokenizerAdapter(tk), 'dpo', 128, [record], 'row')
    assert r.supervised_tokens == 1 and r.labels[-1] == tk.eos_token_id
    assert extract_code_span_indices(r.labels, r.span_mask, r.think_end_ids, r.eos_ids) is None


@pytest.mark.parametrize('single_token', [False, True])
def test_vnext_t16_qwen4_native_prefill_and_delimiter_match_sft(tmp_path, single_token):
    from tokenizers import Tokenizer, models

    vocab = {chr(i): i for i in range(128)}
    raw = Tokenizer(models.BPE(vocab, []))
    raw.add_special_tokens(['<|im_start|>', '<|im_end|>', '<think>'] + (['</think>'] if single_token else []))
    raw.save(str(tmp_path / 'tokenizer.json'))
    (tmp_path / 'config.json').write_text(json.dumps(dict(model_type='qwen4_moe', vocab_size=256)))
    tok = data.SimpleTokenizerAdapter.load(tmp_path)
    history = [dict(role='user', content='task'), dict(role='assistant', content='old'),
               dict(role='user', content='fix')]
    conversations = [history + [dict(role='assistant', reasoning_content=reason, content=body)]
                     for reason, body in (('', 'yes'), ('why', 'no'))]
    dpo, _ = data.tokenize_records(tok, 'dpo', 512, [dict(chosen=conversations[0], rejected=conversations[1])], 'train')
    sft, _ = data.tokenize_records(tok, 'sft', 512, [dict(messages=c) for c in conversations], 'train')
    for row, ref, answer in zip(dpo, sft, ('yes', 'no'), strict=True):
        assert row.input_ids == ref.input_ids and row.labels == ref.labels
        assert row.think_end_ids == tuple(tok.encode('</think>'))
        assert (len(row.think_end_ids) == 1) == single_token
        start = row.seq_len - row.supervised_tokens
        assert row.input_ids[start - 1] == raw.token_to_id('<think>') and row.labels[start - 1] == -100
        assert row.labels[-1] == raw.token_to_id('<|im_end|>')
        eligible = extract_code_span_indices(row.labels, row.span_mask, row.think_end_ids, row.eos_ids)
        assert [row.labels[i + 1] for i in eligible] == tok.encode(answer)
    assert dpo[0].labels[-dpo[0].supervised_tokens:] == tok.encode('</think>yes') + [tok.eos_token_id]
    with pytest.raises(ValueError, match='Empty'):
        data.tokenize_records(tok, 'dpo', 512, [dict(prompt='q', chosen='ok', rejected='')], 'train')


def test_vnext_t16_native_deepseek_dpo_unsupported(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps(dict(
        model_type='deepseek_v41', num_hidden_layers=40, expert_quant=dict(format='stq'), vocab_size=256,
    )))
    tok = data.SimpleTokenizerAdapter.load(tmp_path, vocab_size_hint=256)
    with pytest.raises(ValueError, match='unsupported.*DeepSeek'):
        data.tokenize_records(tok, 'dpo', 128, [dict(prompt='q', chosen='yes', rejected='no')], 'row')
    with pytest.raises(ValueError, match='unsupported.*DeepSeek'):
        datasets.preview(tmp_path, '.', [], objective='dpo')


def test_vnext_data_semantic_pair_bank_and_incomplete_validation(tmp_path):
    tok = data.SimpleTokenizerAdapter.load(tmp_path)
    records = [dict(prompt='same', chosen='good', rejected=answer) for answer in ('bad', 'worse')]
    train, _ = data.tokenize_records(tok, 'dpo', 128, [dict(prompt='other', chosen='a', rejected='b')], 'train')
    val, _ = data.tokenize_records(tok, 'dpo', 128, records, 'val')
    bank = datasets.question_bank(train, val)
    assert bank['train_ids'] == [datasets.pair_key(*train)[:24]] and bank['train_count'] == 1
    a, b = bank['rows']
    assert a['id'] != b['id'] and a['id'] == datasets.pair_key(*val[:2])
    assert a['answer'] == b['answer'] == 'good' and b['pair_id'] == val[-1].pair_id
    assert not a['overlap'] and not b['overlap']
    replay = [replace(x, pair_id='renamed-' + x.pair_id, prompt_text='different preview') for x in val]
    assert datasets.matches_question_bank(bank, replay)
    assert all(r['overlap'] for r in datasets.question_bank(train + val[:2], replay)['rows'])
    for malformed in ([], val[:1], list(reversed(val[:2])), val[:2] * 2):
        with pytest.raises(ValueError):
            datasets.question_bank(train, malformed)
    r = val[-1]
    tags = [0 if y == -100 else 3 for y in r.labels]
    masks = [tags, tags[:-3] + [1, 2, 3]]
    assert len({datasets.row_key(replace(r, span_mask=m)) for m in masks}) == 2
    for altered in (replace(r, labels=r.labels[:-2] + [-100, r.labels[-1]]),
                    replace(r, renderer='other'), replace(r, eos_ids=()),
                    replace(r, input_ids=r.input_ids[:-1] + [77]), replace(r, span_mask=masks[1])):
        assert not datasets.matches_question_bank(bank, val[:-1] + [altered])
    assert datasets.row_key(r) != datasets.row_key(replace(r, is_chosen=True))


def test_vnext_data_no_dpo_train_fallback_and_legacy_sft_verification(tmp_path):
    tok = data.SimpleTokenizerAdapter.load(tmp_path)
    path = tmp_path / 'pairs.json'
    records = [dict(prompt=q, chosen='good', rejected='bad') for q in ('A', 'B')]
    path.write_text(json.dumps(records[:1]))
    one = data.prepare_dataset(path, tok, objective='dpo')
    assert len(one.train) == 2 and not one.val
    path.write_text(json.dumps(records))
    two = data.prepare_dataset(path, tok, objective='dpo')
    assert len(two.train) == len(two.val) == 2 and two.train[0].prompt_text != two.val[0].prompt_text
    assert not datasets.question_bank(two.train, two.val)['rows'][0]['overlap']
    held = tmp_path / 'held.json'
    held.write_text(json.dumps([dict(prompt='C', chosen='ok', rejected='x' * 256)]))
    explicit = data.prepare_dataset(path, tok, val_data_path=held, objective='dpo', max_seq_len=32)
    assert not explicit.val and explicit.dropped_overlong == 1

    (row,), _ = data.tokenize_records(tok, 'sft', 128, [dict(prompt='task', completion='ok')], 'row')
    first = row.seq_len - row.supervised_tokens
    legacy_row = hashlib.sha256(f'{row.cache_key}:{first}'.encode()).hexdigest()
    legacy = dict(id=hashlib.sha256(legacy_row.encode()).hexdigest())
    assert datasets.matches_question_bank(legacy, [row])
    assert not datasets.matches_question_bank(dict(legacy, version=2), [row])
    assert not datasets.matches_question_bank(dict(legacy, version=99), [row])
    current = datasets.question_bank([], [row])
    row.labels[-2] = -100
    assert not datasets.matches_question_bank(current, [row])


def _attr_pair_run(sup, name, *, baseline="warmstart", swap=False, infra_only=False):
    """Real tokenized pairs; journal one repeated pair, then a second comparison."""
    run = sup.runs_root / name
    run.mkdir()
    tokenizer = SimpleTokenizerAdapter.load(run)
    first = dict(prompt="train", chosen="yes", rejected="no")
    second = (dict(prompt="replacement", chosen="up", rejected="down") if swap else
              dict(prompt="train", chosen="yes", rejected="maybe"))
    train, _ = tokenize_records(tokenizer, "dpo", 64, [first, second], "row")
    val, _ = tokenize_records(tokenizer, "dpo", 64, [
        dict(prompt=f"validation {i}", chosen="yes", rejected="no") for i in range(4)
    ], "val")
    bank = question_bank(train, val)
    pairs = list(zip(train[::2], train[1::2], strict=True))
    keys = [pair_key(c, r) for c, r in pairs]
    if not swap:
        assert train[0].cache_key == train[2].cache_key and keys[0] != keys[1]
    previews = [
        dict(key=key, id=c.pair_id, prompt=c.prompt_text, answer=c.response_text, rejected=r.response_text)
        for key, (c, r) in zip(keys, pairs, strict=True)
    ]
    config = dict(data=name + ".jsonl", objective="dpo", warmstart_from="donor", seed=1)
    for filename, payload in [
        ("run_config.json", config), ("questions.json", dict(bank, baseline_kind="warmstart", baseline_policy_id="a"*64)),
        ("attribution.json", dict(bank=bank["id"], rows=previews)),
        ("status.json", dict(state="completed", step=2)),
    ]:
        (run / filename).write_text(json.dumps(payload))

    events = []
    for step in range(3):
        if step:
            draws = [step - 1] * (3 - step)
            events.append(dict(event="train_step", step=step, lr=0.01,
                               row_ids=[ex.cache_key for j in draws for ex in pairs[j]],
                               pair_keys=[keys[j] for j in draws]))
        scores = [dict(pair_id=c.pair_id, nll=5.0 - step, exact=False) for c in val[::2]]
        scores[0].update(code_head_nll=[1.0, 1.0000001, 1.0000003][step],
                         code_top1_miss=[0.3, 0.2, 0.4][step],
                         dpo_margin=[0.5, 0.25, 1.0 if swap else 0.75][step],
                         exec_pass=[True, None, False][step])
        # Never present at both endpoints. The other outlier has infrastructure
        # failures so must not enter a numerator, denominator, or exact flips.
        scores[1].update(code_head_nll=[None, 100.0, None][step], dpo_margin=[None, -20.0, None][step])
        scores[2].update(code_head_nll=20.0 - step, dpo_margin=step, exact=bool(step),
                         exec_pass=bool(step), infra_error=step > 0)
        scores[3].update(code_head_nll=2.0)
        if infra_only:
            for score in scores:
                score["infra_error"] = True
        event = dict(event="validation", step=step, questions=scores)
        if step == 0 and baseline is not None:
            event["baseline_kind"] = baseline
        events.append(event)
    for event in events:
        event["baseline_policy_id"] = "a" * 64
        if event["step"]:
            event["baseline_kind"] = "warmstart"
    (run / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    return run, keys


def test_attribution_matches_semantics_after_local_id_shift(tmp_path):
    sup = JobSupervisor(tmp_path)
    run, _ = _attr_pair_run(sup, 'before')
    peer, _ = _attr_pair_run(sup, 'after', swap=True)
    for directory, offset in [(run, 0), (peer, 1)]:
        bank_path = directory / 'questions.json'
        bank = json.loads(bank_path.read_text())
        for i, row in enumerate(bank['rows'], offset):
            row.update(pair_id=f'val_pair_{i}', example_id=f'val_pair_{i}_chosen')
        bank_path.write_text(json.dumps(bank))
        path = directory / 'events.jsonl'
        events = [json.loads(line) for line in path.read_text().splitlines()]
        for event in events:
            for q, local in zip(event.get('questions', []), bank['rows']):
                q.update(pair_id=local['pair_id'], example_id=local['example_id'])
        path.write_text(''.join(json.dumps(e) + '\n' for e in events))
    report = attribution.handle(sup, 'analyze', dict(run=run, peer=peer, metric='dpo_margin'))
    assert report['swap']['count'] == 1
    for field in ('example_id', 'pair_id'):
        first = events[0]['questions'][0]
        saved = first[field]
        first[field] = 'misaligned'
        path.write_text(''.join(json.dumps(e) + '\n' for e in events))
        with pytest.raises(ValueError, match='IDs'):
            attribution.handle(sup, 'analyze', dict(run=run, peer=peer, metric='dpo_margin'))
        first[field] = saved


def test_t18_metric_cli_uses_unrounded_matched_deltas(tmp_path, capsys):
    from layerstream.cli import main

    sup = JobSupervisor(tmp_path)
    run, (first, second) = _attr_pair_run(sup, "precision")
    assert main(["attribution", str(run), "--workspace", str(tmp_path), "--metric", "code_head_nll"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["metric"] == "code_head_nll" and result["matched_questions"] == 2
    worst, other = result["example_ranking"]["harmful"]
    assert [worst["key"], other["key"]] == [second, first]
    assert worst["marginal_metric_delta"] == pytest.approx(1e-7)
    assert other["marginal_metric_delta"] == pytest.approx(5e-8)
    assert worst["marginal_nll_delta"] == other["marginal_nll_delta"] == -1.0
    assert worst["exact_gains"] == 0 and result["items"][1]["unchanged"] == 0
    assert result["recommendations"][0]["key"] == second
    assert "code_head_nll" in result["recommendations"][0]["reason"]
    miss = attribution.handle(sup, "analyze", dict(run=run, metric="code_top1_miss"))
    assert miss["example_ranking"]["helpful"][0]["marginal_metric_delta"] == pytest.approx(-0.1)
    assert miss["example_ranking"]["harmful"][0]["marginal_metric_delta"] == pytest.approx(0.2)


def test_t18_sparse_exec_accounts_for_all_draws_and_skips_empty_intersections(tmp_path):
    sup = JobSupervisor(tmp_path)
    run, (first, second) = _attr_pair_run(sup, "sparse")
    result = attribution.handle(sup, "analyze", dict(run=run, metric="exec_pass"))
    assert result["items"][0]["regressed"][0]["steps"] == [(0, 2)]
    assert result["matched_questions"] == 1 and result["intervals"] == 1
    rows = result["example_ranking"]["harmful"]
    assert [(row["key"], row["exposures"]) for row in rows] == [(first, 2), (second, 1)]
    assert [row["marginal_metric_delta"] for row in rows] == pytest.approx([2 / 3, 1 / 3])
    bad, _ = _attr_pair_run(sup, "outage", infra_only=True)
    empty = attribution.handle(sup, "analyze", dict(run=bad, metric="exec_pass"))
    assert empty["example_ranking"]["unique_rows"] == empty["intervals"] == 0
    assert not empty["recommendations"] and all(q["delta"] is None for q in empty["items"])


@pytest.mark.parametrize("baseline", [None, "frozen"])
def test_t19_warmstart_requires_actual_step_zero_identity(tmp_path, baseline):
    run, _ = _attr_pair_run(JobSupervisor(tmp_path), "legacy", baseline=baseline)
    with pytest.raises(ValueError, match="warmstart"):
        attribution._trace(run)


def test_t19_dpo_margin_repeated_chosen_and_whole_pair_substitution(tmp_path):
    sup = JobSupervisor(tmp_path)
    run, (first, second) = _attr_pair_run(sup, "original")
    peer, (_, replacement) = _attr_pair_run(sup, "peer", swap=True)
    result = attribution.handle(sup, "analyze", dict(run=run, peer=peer, metric="dpo_margin"))
    ranking = result["example_ranking"]
    assert result["baseline_kind"] == "warmstart" and ranking["unique_rows"] == 2
    assert ranking["harmful"][0]["key"] == first and ranking["harmful"][0]["exposures"] == 2
    assert ranking["harmful"][0]["marginal_metric_delta"] == 0.25
    assert ranking["helpful"][0]["key"] == second
    assert ranking["helpful"][0]["marginal_metric_delta"] == -0.5
    assert result["previews"][second]["rejected"] == "maybe"
    swap = result["swap"]
    assert (swap["old"], swap["new"], swap["count"]) == (second, replacement, 1)
    assert swap["matched_questions"] == 1 and swap["delta"] == -0.25
    assert swap["example"]["rejected"] == "down"


def _cfg_dpo_run(root):
    model = root / "tiny-model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "llama", "num_hidden_layers": 2, "hidden_size": 8,
        "intermediate_size": 16, "num_attention_heads": 2, "vocab_size": 256,
    }))
    data = root / "pairs.jsonl"
    data.write_text('{"prompt":"1+1?","chosen":"2","rejected":"3"}\n')
    return RunConfig(model=str(model), data=str(data), output_dir=str(root / "runs" / "pair"),
                   objective="dpo", boundary_layer=1, lora_rank=2, steps=2, dpo_beta=0.35)


def _cfg_adapter(directory):
    from safetensors.numpy import save_file

    directory.mkdir(parents=True)
    save_file({"layers.1.self_attn.q_proj.lora_a": np.ones((8, 2), dtype=np.float32),
               "layers.1.self_attn.q_proj.lora_b": np.zeros((2, 8), dtype=np.float32)},
              str(directory / "adapters.safetensors"))
    return str(directory)


def test_t25_dpo_cli_yaml_and_explicit_defaults(tmp_path):
    parser = build_parser()
    cfg = _cfg_dpo_run(tmp_path)
    donor = _cfg_adapter(tmp_path / "donor")
    cfg.dpo_norm = "span"
    cfg.dpo_nll_weight = 0.4
    cfg.dpo_ref_source = "warmstart"
    cfg.warmstart_from = donor
    path = cfg.save(tmp_path / "options.yaml")
    yaml_args = ["train", "--config", str(path)]
    from_yaml = _build_run_config_from_args(parser.parse_args(yaml_args))
    from_cli = _build_run_config_from_args(parser.parse_args([
        "train", "--model", cfg.model, "--data", cfg.data, "--output", cfg.output_dir,
        "--steps", "2", "--boundary-layer", "1", "--lora-rank", "2", "--objective", "dpo",
        "--dpo-beta", "0.35", "--dpo-norm", "span", "--dpo-nll-weight", "0.4",
        "--dpo-ref-source", "warmstart", "--warmstart-from", donor,
    ]))
    assert from_cli == from_yaml == RunConfig.load(path)
    assert from_cli.span_shares == "0.15,0.05,0.80"
    assert RunConfig.load(from_cli.save(tmp_path / "worker.json")) == from_cli

    # Neither the donor nor the required cache directory is in the file yet.
    cfg.warmstart_from = None
    cfg.require_cache = True
    cfg.eval.compare_generations = True
    cfg.eval.eval_every_steps = 7
    cfg.save(path)
    args = yaml_args + ["--cache-dir", str(tmp_path / "cache")]
    with pytest.raises(ValueError, match="warmstart_from"):
        _build_run_config_from_args(parser.parse_args(args))
    merged = _build_run_config_from_args(parser.parse_args(args + ["--warmstart-from", donor]))
    assert merged.dpo_ref_source == "warmstart" and merged.warmstart_from == donor
    assert merged.cache.cache_dir == str(tmp_path / "cache") and merged.require_cache
    assert merged.eval.compare_generations and merged.eval.eval_every_steps == 7

    reset = _build_run_config_from_args(parser.parse_args(args + [
        "--dpo-beta", "0.1", "--dpo-norm", "sum", "--dpo-nll-weight", "0",
        "--dpo-ref-source", "stock", "--no-gen-compare",
    ]))
    assert (reset.dpo_beta, reset.dpo_norm, reset.dpo_nll_weight, reset.dpo_ref_source) == (0.1, "sum", 0, "stock")
    assert reset.span_shares is None and not reset.eval.compare_generations
    assert reset.eval.eval_every_steps == 7 and reset.lora_rank == 2


@pytest.mark.parametrize("key,value", [
    ("dpo_beta", 0), ("dpo_beta", -1), ("dpo_beta", True), ("dpo_beta", float("inf")),
    ("dpo_beta", float("nan")), ("dpo_nll_weight", -0.01), ("dpo_nll_weight", "0"),
    ("dpo_nll_weight", float("inf")), ("dpo_nll_weight", float("nan")),
    ("dpo_norm", "token"), ("dpo_ref_source", "latest"), ("span_shares", "1e308,1e308,1"),
    ("span_shares", [1, 2, 3]),
])
def test_t25_reject_invalid_scoring_config(tmp_path, key, value):
    cfg = _cfg_dpo_run(tmp_path)
    cfg.dpo_norm = "span"
    setattr(cfg, key, value)
    with pytest.raises(ValueError):
        cfg.validate()


def test_t25_reject_unsupported_dpo_routes(tmp_path):
    cfg = _cfg_dpo_run(tmp_path)
    cfg.dpo_ref_source = "warmstart"
    cfg.warmstart_from = _cfg_adapter(tmp_path / "donor")
    cfg.train_full_suffix = True
    with pytest.raises(ValueError, match="train_full_suffix"):
        cfg.validate()
    cfg.train_full_suffix = False
    cfg.model = "deepseek-v4.1-stq-1.75bpw"
    with pytest.raises(ValueError, match="unsupported.*DeepSeek.*STQ"):
        cfg.validate()


@pytest.mark.parametrize("command,detach", [
    ("train", False), ("train", True), ("resume", False), ("resume", True),
    ("worker", False), ("supervisor", True), ("remote", True),
])
def test_t25_rejected_resume_preserves_metadata(tmp_path, monkeypatch, command, detach):
    from layerstream.trainer import _structural_signature

    monkeypatch.chdir(tmp_path)
    if command == "train":
        run = tmp_path / "runs" / "original"
        run.mkdir(parents=True)
        cfg, _, _ = _historical_run(run, "dpo")
        trainer.resume_preflight(replace(_fresh_cache(cfg), steps=4))
    else:
        cfg = _cfg_dpo_run(tmp_path)
        run = Path(cfg.output_dir)
        checkpoint = run / "checkpoints" / "step-000001"
        _cfg_adapter(checkpoint)
        signature = _structural_signature(cfg, 1)
        cfg.lora_rank = 4
        (checkpoint / "state.json").write_text(json.dumps({"step": 1, "structural_signature": signature}))
    config_path = cfg.save(run / "run_config.json")
    status_path = run / "status.json"
    status_path.write_text('{"state":"stopped","step":1}\n')
    before = (config_path.read_bytes(), status_path.read_bytes())
    with pytest.raises(ValueError, match="structural config changed"):
        if command in ("supervisor", "remote"):
            cfg.steps = 4
            sup = JobSupervisor(tmp_path)
            if command == "remote":
                sup.start(cfg, node="other", resume=True)
            else:
                sup.launch_run(cfg, resume=True)
        else:
            if command == "train":
                argv = ["train", "--config", str(config_path), "--resume", "--dpo-beta", "0.1", "--steps", "4"]
            elif command == "worker":
                argv = ["worker", "--config", str(config_path), "--resume"]
            else:
                argv = ["resume", str(run), "--steps", "4"]
            if detach:
                argv.append("--detach")
            args = build_parser().parse_args(argv)
            args.func(args)
    assert (config_path.read_bytes(), status_path.read_bytes()) == before
    assert not (run / "worker.log").exists()


@pytest.mark.parametrize('operation', ['flush', 'close', 'index', 'put', 'update'])
def test_cache_directory_waiter_does_not_block_producer_io(tmp_path, monkeypatch, operation):
    from layerstream import quant_cache

    key, labels, states = _vnext_cache_seed(tmp_path)
    cache = _vnext_cache_open(tmp_path, ref_binding={})
    cache.set_ref_logprob(key, -4, labels=labels)
    waiting = Barrier(2, timeout=5)

    def rendezvous(*args, **kwargs):
        waiting.wait()
        return acquire_cache_lock(*args, **kwargs)

    # Pause the waiter exactly where it asks for the producer's directory
    # lock. Release the producer on timeout too, so an inversion can't hang CI.
    calls = {
        'flush': cache.flush_ref_logprobs,
        'close': cache.close,
        'index': cache.flush_index,
        'put': lambda: cache.put('added', states, flush=True),
        'update': lambda: cache.put(key, states, ref_logprob=-7, flush=True),
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        with acquire_cache_lock(tmp_path, exclusive=True, producer_scope=True):
            with monkeypatch.context() as patch:
                patch.setattr(quant_cache, 'acquire_cache_lock', rendezvous)
                pending = pool.submit(calls[operation])
                waiting.wait()
                assert pool.submit(cache.has, key).result(timeout=5)
        status = pending.result(timeout=5)
        if operation in ('flush', 'close'):
            assert status.ok
    assert cache.close().ok
    with _vnext_cache_open(tmp_path, ref_binding={}) as reopened:
        assert reopened.get_ref_logprob(key, labels=labels) == -4
        if operation == 'put':
            np.testing.assert_array_equal(reopened.get('added', verify_checksum=True), states)
        if operation == 'update':
            assert reopened.get_ref_logprob(key) == -7


@pytest.mark.parametrize('recreate', [False, True])
def test_deleted_reference_generation_rejects_stale_dirty_rows(tmp_path, recreate):
    key, labels, _ = _vnext_cache_seed(tmp_path)
    short = [-100, -100, -100, 13, 14]
    with _vnext_cache_open(tmp_path) as owner:
        prior = owner.bind_reference_context({'suffix': 'same'})
        owner.set_ref_logprob(key, -1, labels=labels)
        assert owner.flush_ref_logprobs().ok
        with _vnext_cache_open(tmp_path, ref_binding={'suffix': 'same'}) as stale:
            stale.set_ref_logprob(key, -2, labels=short)
            other = stale.bind_reference_context({'suffix': 'other'})
            stale.set_ref_logprob(key, -3, labels=labels)
            owner.delete_reference_context(prior)
            assert owner.flush_ref_logprobs().ok
            if recreate:
                owner.bind_reference_context({'suffix': 'same'})
                owner.set_ref_logprob(key, -5, labels=labels)
                assert owner.flush_ref_logprobs().ok
            status = stale.flush_ref_logprobs()
            assert not status.ok and 'stale' in status.error.lower()
            assert stale.get_ref_logprob(key, labels=short, ctx=prior) is None
            with pytest.raises(ValueError, match='Stale'):
                stale.set_ref_logprob(key, -9, labels=short, ctx=prior)
            assert stale.flush_ref_logprobs().ok  # unrelated edits survive conflict
    with _vnext_cache_open(tmp_path, ref_binding={'suffix': 'same'}) as reopened:
        assert reopened.get_ref_logprob(key, labels=labels) == (-5 if recreate else None)
        assert reopened.get_ref_logprob(key, labels=short) is None
        assert reopened.get_ref_logprob(key, labels=labels, ctx=other) == -3
        reopened.set_ref_logprob(key, -6, labels=short)
    with _vnext_cache_open(tmp_path, ref_binding={'suffix': 'same'}) as reopened:
        assert reopened.get_ref_logprob(key, labels=short) == -6


def test_explicit_live_reference_handle_pins_across_instances(tmp_path):
    key, labels, _ = _vnext_cache_seed(tmp_path)
    with _vnext_cache_open(tmp_path, max_ref_contexts=2) as reader:
        pinned = reader.bind_reference_context({'variant': 1})
        reader.set_ref_logprob(key, -1, labels=labels)
        reader.bind_reference_context({'variant': 2})
        reader.set_ref_logprob(key, -2, labels=labels)
        assert reader.flush_ref_logprobs().ok
        reader.bind_reference_context({'variant': 3})
        with _vnext_cache_open(tmp_path, max_ref_contexts=2, ref_binding={'variant': 3}) as writer:
            writer.set_ref_logprob(key, -3, labels=labels)
            assert writer.flush_ref_logprobs().ok
            assert writer.get_ref_logprob(key, labels=labels) == -3
            writer.bind_reference_context({'variant': 2})
            assert writer.get_ref_logprob(key, labels=labels) is None
        with _vnext_cache_open(tmp_path) as fresh:
            assert fresh.get_ref_logprob(key, labels=labels, ctx=pinned) == -1


def _vnext_publish_third_variant(path, key, labels):
    with _vnext_cache_open(path, max_ref_contexts=2, ref_binding={'variant': 3}) as writer:
        writer.set_ref_logprob(key, -3, labels=labels)


def test_live_reference_handle_pins_across_processes(tmp_path):
    from multiprocessing import get_context

    key, labels, _ = _vnext_cache_seed(tmp_path)
    with _vnext_cache_open(tmp_path) as seed:
        for i in (1, 2):
            seed.bind_reference_context({'variant': i})
            seed.set_ref_logprob(key, -i, labels=labels)

    with _vnext_cache_open(tmp_path, require_cache=True) as reader:
        pinned = reader.bind_reference_context({'variant': 1})
        reader.bind_reference_context({})
        # Spawn, not fork: the writer must not inherit handles or descriptors.
        process = get_context('spawn').Process(target=_vnext_publish_third_variant, args=(tmp_path, key, labels))
        process.start()
        try:
            process.join(timeout=15)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.kill()
                process.join()
        with _vnext_cache_open(tmp_path, require_cache=True) as fresh:
            assert fresh.get_ref_logprob(key, labels=labels, ctx=pinned) == -1
            for i, expected in ((2, None), (3, -3)):
                fresh.bind_reference_context({'variant': i})
                assert fresh.get_ref_logprob(key, labels=labels) == expected


def test_clean_reference_and_read_only_overlay_refresh_on_replacement(tmp_path):
    key, labels, _ = _vnext_cache_seed(tmp_path)
    short = [-100, -100, -100, 13, 14]
    binding = {'suffix': 'same'}
    with _vnext_cache_open(tmp_path) as owner:
        original = owner.bind_reference_context(binding)
        owner.set_ref_logprob(key, -1, labels=labels)
        assert owner.flush_ref_logprobs().ok
        with _vnext_cache_open(tmp_path, require_cache=True) as reader:
            old = reader.bind_reference_context(binding)
            assert reader.get_ref_logprob(key, labels=labels) == -1
            reader.set_ref_logprob(key, -2, labels=short)
            assert reader.get_ref_logprob(key, labels=short) == -2
            owner.set_ref_logprob(key, -3, labels=labels)
            assert owner.flush_ref_logprobs().ok
            assert reader.get_ref_logprob(key, labels=labels) == -3
            assert reader.get_ref_logprob(key, labels=short) == -2

            owner.delete_reference_context(original)
            assert owner.flush_ref_logprobs().ok
            owner.bind_reference_context(binding)
            owner.set_ref_logprob(key, -4, labels=labels)
            assert owner.flush_ref_logprobs().ok
            assert reader.get_ref_logprob(key, labels=labels) is None
            assert reader.get_ref_logprob(key, labels=short, ctx=old) is None
            with pytest.raises(ValueError, match='Stale'):
                reader.set_ref_logprob(key, -5, labels=short, ctx=old)
            reader.bind_reference_context(binding)
            assert reader.get_ref_logprob(key, labels=labels) == -4
            assert reader.get_ref_logprob(key, labels=short) is None


def test_clean_reference_read_persists_lru_on_close(tmp_path):
    key, labels, _ = _vnext_cache_seed(tmp_path)
    with _vnext_cache_open(tmp_path, max_ref_contexts=2) as cache:
        first = cache.bind_reference_context({'variant': 1})
        cache.set_ref_logprob(key, -1, labels=labels)
        cache.bind_reference_context({'variant': 2})
        cache.set_ref_logprob(key, -2, labels=labels)
    with _vnext_cache_open(tmp_path) as reader:
        assert reader.get_ref_logprob(key, labels=labels, ctx=first) == -1
    del first  # Recency, not a live pin, must decide which context survives.
    with _vnext_cache_open(tmp_path, max_ref_contexts=2, ref_binding={'variant': 3}) as writer:
        writer.set_ref_logprob(key, -3, labels=labels)
    with _vnext_cache_open(tmp_path) as fresh:
        for i, expected in ((1, -1), (2, None), (3, -3)):
            fresh.bind_reference_context({'variant': i})
            assert fresh.get_ref_logprob(key, labels=labels) == expected


def test_require_cache_shared_lock_never_creates_missing_file(tmp_path):
    _vnext_cache_seed(tmp_path)
    lock = tmp_path / '.writer.lock'
    lock.unlink()
    with pytest.raises(FileNotFoundError), trainer._cache_access(tmp_path, True):
        pytest.fail('shared readers must not enter without the producer lock')
    assert not lock.exists()


def _vnext_dsa_pack(root, mx):
    from layerstream.models.mistral5_mlx import Mistral5Params
    from test_mistral5_mlx_blocks import _populate_synthetic_layer_tensors

    root.mkdir()
    raw = dict(dim=32, hidden_dim=64, n_heads=2, n_kv_heads=1, head_dim=16, vocab_size=128,
               n_layers=5, hybrid_layer_pattern='*-**-',
               dsa=dict(n_heads=2, head_dim=16, topk=8, sharing='full,off,shared,shared,off'))
    (root / 'params.json').write_text(json.dumps(raw))
    params = Mistral5Params.from_dict(raw)
    rng = np.random.default_rng(128)
    tensors = {key: mx.array(rng.normal(0, .08, (128, 32)).astype(np.float32))
               for key in ('tok_embeddings.weight', 'output.weight')}
    tensors['norm.weight'] = mx.ones((32,))
    tensors['wide_residual_readout.read_logit'] = mx.zeros((3,))
    for i in range(params.n_layers):
        _populate_synthetic_layer_tensors(tensors, {}, params, i, rng, omit_shared_dsa_kv=True)
    mx.save_safetensors(str(root / 'consolidated.safetensors'), tensors)
    return params


@pytest.mark.parametrize('boundary', [0, 3, 4], ids=['suffix', 'crossing', 'prefix'])
def test_vnext_dsa_shared_kv_matches_unstreamed_layers(tmp_path, boundary):
    mx = pytest.importorskip('mlx.core')
    from layerstream.backends import create_backend
    from layerstream.models.mistral5_codecs import Mistral5PackLoader
    from layerstream.models.mistral5_mlx import build_mistral5_layer, init_wide_streams, readout_wide_streams
    from layerstream.shards import f32_to_bf16_u16

    model = tmp_path / 'model'
    params = _vnext_dsa_pack(model, mx)
    loader = Mistral5PackLoader(model)
    layers = [build_mistral5_layer(i, params, loader) for i in range(params.n_layers)]
    embedding = loader.load_linear_bf16('tok_embeddings')
    # Both the empty-picks sentinel and sparse indices must survive per-example replay.
    rows = _vnext_mlx_pair('A', (1, 9))
    backend = create_backend('mlx', str(model))
    cfg = RunConfig(str(model), 'data', str(tmp_path / 'out'), backend='mlx',
                    boundary_layer=boundary, lora_rank=0)
    binding = {'boundary_layer': boundary}
    cache_dir = tmp_path / 'cache'
    with PackedBoundaryCache(cache_dir, binding, cache_dtype='bf16') as cache:
        backend.precache_prefix(rows, cache, boundary)
    assert (cache_dir / 'dsa_kv_sidecar').exists() == (boundary == 3)
    with PackedBoundaryCache(cache_dir, binding, cache_dtype='bf16', require_cache=True) as cache:
        backend.precache_prefix(rows, cache, boundary)
        backend.setup_suffix(boundary, cfg)
        for ex in rows:
            h = init_wide_streams(mx.take(embedding, mx.array([ex.input_ids]), axis=0), params)
            shared = None
            for i, layer in enumerate(layers):
                if i == boundary:
                    # Apply only the expected activation round-trip; keep the original
                    # producer tuple alive independently of scratch and persisted KV.
                    bits = f32_to_bf16_u16(np.asarray(h))
                    np.testing.assert_array_equal(cache.get_bf16_u16(ex.cache_key), bits.reshape(ex.seq_len, -1))
                    h = mx.view(mx.array(bits), mx.bfloat16)
                h, shared = layer(h, shared_dsa=shared, return_shared_dsa=True)
            expected = readout_wide_streams(h, loader.load_bf16('norm.weight'), params)
            cached = backend._get_cached_mx(cache, ex.cache_key)
            for checkpoint in (False, True):
                got = backend._forward_container(cached, use_ckpt=checkpoint)
                assert mx.array_equal(got, expected).item()


def test_vnext_require_cache_rejects_missing_dsa_before_any_disk_write(tmp_path):
    mx = pytest.importorskip('mlx.core')
    model = tmp_path / 'model'
    _vnext_dsa_pack(model, mx)
    train = tmp_path / 'rows.jsonl'
    train.write_text('\n'.join(json.dumps(dict(prompt=p, completion='answer')) for p in ('a', 'bb')))
    root = tmp_path / 'cache'
    cfg = RunConfig(str(model), str(train), str(tmp_path / 'producer'), backend='mlx',
                    cache=CacheConfig(cache_dir=str(root), cache_dtype='bf16', stem_ram_cache_gb=0),
                    cache_only=True, boundary_layer=3, quant_mode='bf16', steps=1, lora_rank=2)
    trainer.LayerStreamTrainer(cfg).run()
    sidecar = next((root / 'dsa_kv_sidecar').glob('*.npz'))
    sidecar.unlink()

    def snapshot():
        return {p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                for p in (root, *root.rglob('*'))}

    before = snapshot()
    consume = replace(cfg, output_dir=str(tmp_path / 'consumer'), cache_only=False, require_cache=True)
    with pytest.raises(ValueError, match='Missing DSA sidecar'):
        trainer.LayerStreamTrainer(consume).run()
    assert snapshot() == before


@pytest.mark.parametrize('norm', ['sum', 'mean', 'span'])
@pytest.mark.parametrize('rpo,tile', [(0., 7), (.31, 17)])
def test_vnext_mlx_checkpointed_pair_matches_dense_autograd(tmp_path, norm, rpo, tile):
    mx = pytest.importorskip('mlx.core')
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_map

    rng = np.random.default_rng(910)
    model = tmp_path / 'model'
    backend = _vnext_mlx_model(model, 'mistral5', mx, rng)
    rows = _vnext_mlx_pair('A', (30, 14))
    cfg = RunConfig(str(model), 'rows', str(tmp_path / 'out'), backend='mlx', objective='dpo',
                    dpo_norm=norm, dpo_beta=.4, dpo_nll_weight=rpo, boundary_layer=1,
                    lora_rank=4, lora_alpha=8., ce_chunk_tokens=tile, grad_checkpoint=True)
    backend.setup_suffix(1, cfg)
    with PackedBoundaryCache(tmp_path / 'cache', {'boundary_layer': 1}, cache_dtype='bf16') as cache:
        ctx = cache.bind_reference_context({'suffix': 'dense-parity'}, dpo_norm=norm)
        backend.configure_references(cfg, ctx)
        for ex in rows:
            states = rng.normal(size=(ex.seq_len, backend.spec.boundary_width)).astype(np.float32)
            cache.put(ex.cache_key, states)
        rc, rr = backend.reference_scores(rows, cache, chunk_tokens=tile)
        # Perturb both LoRA factors so both have nonzero gradients at a non-stock policy.
        backend.container.update(tree_map(
            lambda a: mx.array(rng.normal(0, .08, a.shape).astype(np.float32)),
            backend.container.trainable_parameters(),
        ))
        inputs = [backend._get_cached_mx(cache, ex.cache_key) for ex in rows]

        def dense():
            scores, anchors = [], []
            for x, ex in zip(inputs, rows, strict=True):
                h = backend._forward_container(x, use_ckpt=False)
                logits = backend.container.head(h[0, 1:-1]).astype(mx.float32)
                ce = nn.losses.cross_entropy(logits, mx.array(ex.labels[2:]), reduction='none')
                anchor = (.15 * ce[:3].mean() + .05 * ce[3] + .8 * ce[4:].mean()
                          if norm == 'span' else ce.mean())
                anchors.append(anchor)
                scores.append(-ce.sum() if norm == 'sum' else -anchor)
            margin = cfg.dpo_beta * ((scores[0] - rc) - (scores[1] - rr))
            return mx.logaddexp(mx.array(0.), -margin) + rpo * anchors[0]

        expected_loss, expected = nn.value_and_grad(backend.container, dense)()
        mx.eval(expected_loss, expected)
        grads, _, loss, _ = backend._dpo_batch(rows, cache, cfg, 1)
        assert loss == pytest.approx(expected_loss.item(), abs=3e-5)
        actual = dict(tree_flatten(grads))
        reference = dict(tree_flatten(expected))
        assert reference and actual.keys() == reference.keys()
        for name, value in reference.items():
            target = np.asarray(value.astype(mx.float32))
            got = np.asarray(actual[name].astype(mx.float32))
            # The dense and tiled projections each round their VJP at the BF16 readout.
            assert np.linalg.norm(target) > 0
            assert np.linalg.norm(got - target) < .012 * np.linalg.norm(target), name


@pytest.mark.parametrize('kind', ['qwen2', 'mistral5'])
def test_gate3_mlx_warmstart_absolute_layers_and_precedence(tmp_path, kind):
    mx = pytest.importorskip('mlx.core')
    pytest.importorskip('mlx_lm')
    model = tmp_path / kind
    backend = _vnext_mlx_model(model, kind, mx, np.random.default_rng(73))
    cfg = RunConfig(str(model), 'rows', str(tmp_path / 'out'), backend='mlx',
                    boundary_layer=1, lora_rank=4, lora_alpha=8.)
    backend.setup_suffix(1, cfg)
    initial = backend.snapshot_trainable_weights()
    checkpoint = tmp_path / 'donor'
    backend.save_checkpoint(checkpoint, {'structural_signature': {'boundary_layer': 1}})
    relative = checkpoint / 'trainable.safetensors'
    # Both source layers match the target shape. Block 0 of this earlier suffix
    # belongs to absolute layer 0, never to target block 0 (absolute layer 1).
    weights = {key: mx.full(value.shape, 3, dtype=value.dtype) for key, value in initial.items()}
    weights.update({key.replace('blocks_group.blocks.0.', 'blocks_group.blocks.1.'): mx.full(value.shape, 7, dtype=value.dtype)
                    for key, value in initial.items()})
    direct = tmp_path / 'earlier.safetensors'
    mx.save_safetensors(str(direct), weights, metadata={'layerstream.boundary_layer': '0'})
    backend.warmstart_weights(direct)
    assert all(mx.all(v == 7).item() for v in backend.snapshot_trainable_weights().values())
    # A production checkpoint must carry the origin even when loaded by file.
    backend.warmstart_weights(relative)
    assert all(mx.array_equal(v, initial[k]).item() for k, v in backend.snapshot_trainable_weights().items())
    backend.warmstart_weights(direct)

    # A canonical checkpoint must win outright, not just for its overlapping keys.
    warm = replace(cfg, warmstart_from=str(checkpoint))
    canonical_digest = reference_adapter_digest(warm)
    mx.save_safetensors(str(relative), weights)
    assert reference_adapter_digest(warm) == canonical_digest
    backend.warmstart_weights(checkpoint)
    restored = backend.snapshot_trainable_weights()
    assert all(mx.array_equal(restored[k], v).item() for k, v in initial.items())
    with pytest.raises(ValueError, match='boundary'):
        backend.warmstart_weights(relative)
    mx.save_safetensors(str(relative), weights, metadata={'layerstream.boundary_layer': '0'})
    with pytest.raises(ValueError, match='Conflicting donor boundary'):
        backend.warmstart_weights(relative)
    # Reject a missing absolute layer even though the relative indices look right.
    mx.save_safetensors(str(direct), initial, metadata={'layerstream.boundary_layer': '0'})
    with pytest.raises(ValueError, match='Incomplete'):
        backend.warmstart_weights(direct)
    assert all(mx.array_equal(v, initial[k]).item() for k, v in backend.snapshot_trainable_weights().items())


def test_gate3_torch_donor_origin_bound_to_reference_and_policy(tmp_path):
    torch = pytest.importorskip('torch')
    from safetensors.torch import save_file
    donor = tmp_path / 'relative.safetensors'
    cfg = RunConfig('tiny', 'rows', str(tmp_path / 'out'), backend='torch', objective='dpo',
                    lora_rank=2, boundary_layer=12, dpo_ref_source='warmstart', warmstart_from=str(donor))
    weights = {f'blocks_group.blocks.{i}.lora_{factor}': torch.full(shape, float(10 + i))
               for i in range(3) for factor, shape in [('a', (4, 2)), ('b', (2, 4))]}
    save_file(weights, str(donor), metadata={'layerstream.boundary_layer': '10'})
    digest = reference_adapter_digest(cfg)
    assert digest != reference_adapter_digest(replace(cfg, boundary_layer=11))
    with PackedBoundaryCache(tmp_path / 'cache', {'model': 'tiny'}, cache_dtype='bf16') as cache:
        backend, layer, _, _ = _vnext_torch_backend(replace(cfg, dpo_ref_source='stock'), cache)
        backend.boundary_layer = 12
        backend.lora_modules = {'model.layers.12': layer}
        backend.warmstart_weights(donor)
        assert torch.all(layer.lora_A == 12) and torch.all(layer.lora_B == 12)
        ctx = cache.bind_reference_context({'suffix': 12}, dpo_norm=cfg.dpo_norm,
                                           dpo_ref_source='warmstart', ref_adapter_digest=digest)
        backend.configure_references(cfg, ctx)
        # Tensor bytes, shapes and names unchanged; only the effective assignment changed.
        save_file(weights, str(donor), metadata={'layerstream.boundary_layer': '11'})
        assert digest != reference_adapter_digest(cfg)
        missing = _vnext_torch_row(cache, 'p', True, [-100, 0], [0, 3])
        with pytest.raises(ValueError, match='donor changed'):
            backend.cache_reference_logprobs([missing], cache)
        assert cache.get_ref_logprob(missing.cache_key, **reference_row(missing, ctx)) is None
        assert torch.all(layer.lora_A == 12) and torch.all(layer.lora_B == 12)
        save_file({**weights, 'model.layers.12.lora_a': torch.zeros(4, 2)}, str(donor),
                  metadata={'layerstream.boundary_layer': '10'})
        with pytest.raises(ValueError, match='Ambiguous'):
            backend.warmstart_weights(donor)


@pytest.mark.parametrize('dropout', [0., .25])
def test_streamed_torch_dpo_replays_training_math_and_rng(tmp_path, dropout):
    torch = pytest.importorskip('torch')
    pytest.importorskip('accelerate')
    cfg = RunConfig('tiny', 'tiny', str(tmp_path), backend='torch', objective='dpo',
                    dpo_beta=.7, dpo_nll_weight=.3, grad_checkpoint=False,
                    lora_dropout=dropout, max_grad_norm=100., ce_chunk_tokens=3)
    with PackedBoundaryCache(tmp_path / 'cache', {'model': 'tiny'}, cache_dtype='bf16') as cache, \
            torch.random.fork_rng(devices=[]):
        batch = [_vnext_torch_row(cache, 'p', True, [-100, 0, 1, 2, 3, 2, 1], None),
                 _vnext_torch_row(cache, 'p', False, [-100, 1, 0, 3, 2, 0], None)]

        def run(streamed):
            b, layer, spec, _ = _vnext_torch_backend(cfg, cache)
            b.compute_dtype = torch.bfloat16
            b.causal_lm.lm_head.bfloat16()
            layer.dropout = torch.nn.Dropout(dropout)
            # Both projections have entries that round differently when fused in BF16.
            with torch.no_grad():
                layer.lora_A.add_(.113)
                layer.lora_B.add_(.097)
                layer.base_layer.bfloat16().weight.copy_(torch.eye(4) / 4)
            b.backbone.layers[0] = torch.nn.Sequential(layer)
            b.lora_modules = {'model.layers.0.0': layer}
            if streamed:
                b.pinned_layer_ids.clear()
                b.streamed_layer_store = {0: {'model.layers.0.0.weight': b._torch_to_bf16_u16(layer.base_layer.weight)}}
                b._evict_unpinned_layer(0)
            torch.random.default_generator.manual_seed(821)
            initial = torch.get_rng_state()
            b.evaluate_nll(batch, cache, scoring_spec=spec)
            assert torch.equal(initial, torch.get_rng_state())
            stats = b.train_step(batch, cache, step=1, total_steps=2, config=cfg)
            if streamed:
                assert layer.base_layer.weight.is_meta
            rng = torch.get_rng_state()
            assert torch.equal(initial, rng) == (dropout == 0.)
            return stats['loss'], stats['reward_margin'], [p.grad for p in b._lora_params], rng

        dense, replayed = run(False), run(True)
        assert replayed[:2] == pytest.approx(dense[:2], abs=1e-7)
        assert all(torch.count_nonzero(g) for g in dense[2])
        torch.testing.assert_close(replayed[2], dense[2], rtol=1e-6, atol=1e-7)
        assert torch.equal(replayed[3], dense[3])


@pytest.mark.parametrize('objective', ['sft', 'looped_sft', 'dpo'])
def test_torch_rejects_uncheckpointable_suffix(tmp_path, objective):
    cfg = RunConfig('tiny', 'tiny', str(tmp_path), backend='torch', objective=objective, train_full_suffix=True)
    with pytest.raises(ValueError, match='train_full_suffix'):
        cfg.validate()
    replace(cfg, backend='mlx').validate()


@pytest.mark.parametrize('field,value', [
    ('learning_rate', math.inf), ('learning_rate', -1), ('learning_rate', True),
    ('weight_decay', math.nan), ('weight_decay', -.1), ('max_grad_norm', math.nan),
    ('max_grad_norm', 0.), ('gate_lr_mult', math.inf), ('warmup_ratio', math.nan),
    ('warmup_ratio', 1.1), ('freeze_lora_steps', -1), ('steps', math.inf),
])
def test_optimizer_config_rejects_invalid_schedule(tmp_path, field, value):
    with pytest.raises(ValueError, match=field):
        RunConfig('tiny', 'tiny', str(tmp_path), **{field: value}).validate()


def test_torch_failed_dpo_step_preserves_adamw_and_policy(tmp_path):
    from copy import deepcopy

    torch = pytest.importorskip('torch')
    cfg = RunConfig('tiny', 'tiny', str(tmp_path), backend='torch', objective='dpo')
    with PackedBoundaryCache(tmp_path / 'cache', {'model': 'tiny'}, cache_dtype='bf16') as cache:
        b, layer, _, _ = _vnext_torch_backend(cfg, cache)
        batch = [_vnext_torch_row(cache, 'p', True, [-100, 0, 1], None),
                 _vnext_torch_row(cache, 'p', False, [-100, 1, 0], None)]
        b.optimizer = torch.optim.AdamW(b._lora_params, lr=cfg.learning_rate)
        b.train_step(batch, cache, step=1, total_steps=2, config=cfg)
        before = [p.detach().clone() for p in b._lora_params]
        saved = deepcopy(b.optimizer.state_dict())
        for options in ({'max_grad_norm': math.nan}, {'learning_rate': math.inf},
                        {'learning_rate': 1e30, 'gate_lr_mult': 1e10}, {}):
            if not options:
                layer.lora_A.register_hook(lambda g: torch.full_like(g, math.inf))
            with pytest.raises(ValueError, match='finite'):
                b.train_step(batch, cache, step=2, total_steps=2, config=replace(cfg, **options))
            torch.testing.assert_close(b._lora_params, before, atol=0, rtol=0)
            after = b.optimizer.state_dict()
            assert after['param_groups'] == saved['param_groups']
            torch.testing.assert_close(after['state'], saved['state'], atol=0, rtol=0)


@pytest.mark.parametrize('kind', ['qwen2', 'mistral5'])
def test_mlx_failed_dpo_step_preserves_adamw_and_policy(tmp_path, kind):
    mx = pytest.importorskip('mlx.core')
    pytest.importorskip('mlx_lm')
    from mlx.utils import tree_flatten

    rng = np.random.default_rng(571)
    model = tmp_path / kind
    b = _vnext_mlx_model(model, kind, mx, rng)
    cfg = RunConfig(str(model), 'rows', str(tmp_path / 'out'), backend='mlx', objective='dpo',
                    boundary_layer=1, lora_rank=4, lora_alpha=8., ce_chunk_tokens=16)
    b.setup_suffix(1, cfg)
    batch = _vnext_mlx_pair('A', (7, 9))
    with PackedBoundaryCache(tmp_path / 'cache', {'boundary_layer': 1}, cache_dtype='bf16') as cache:
        b.configure_references(cfg, cache.bind_reference_context({'suffix': kind}))
        for ex in batch:
            cache.put(ex.cache_key, rng.normal(size=(ex.seq_len, b.spec.boundary_width)).astype(np.float32))
        b.train_step(batch, cache, step=1, total_steps=2, config=cfg)

        def state():
            opts = [b.lora_optimizer]
            if kind == 'qwen2':
                opts.extend([b.gate_optimizer, b.mixer_optimizer])
            return dict(tree_flatten([b.snapshot_trainable_weights(), *(opt.state for opt in opts)]))

        before = state()
        for options in ({'max_grad_norm': math.nan}, {'learning_rate': math.inf},
                        {'learning_rate': 1e30, 'gate_lr_mult': 1e10}, {'dpo_nll_weight': 1e29}):
            with pytest.raises(ValueError, match='finite'):
                b.train_step(batch, cache, step=2, total_steps=2, config=replace(cfg, **options))
            after = state()
            assert before.keys() == after.keys()
            for key, value in before.items():
                assert mx.array_equal(value, after[key]).item(), key


def _native_qwen_pack(tmp_path, *, omit=None, merge=None):
    from tokenizers import Tokenizer, models

    chars = [chr(i) for i in range(128) if not (omit == '</think>' and i == ord('/'))]
    vocab = {char: i for i, char in enumerate(chars)}
    if merge:
        vocab[merge] = 128
    raw = Tokenizer(models.BPE(vocab, [tuple(merge)] if merge else []))
    raw.add_special_tokens([s for s in ('<|im_start|>', '<|im_end|>', '<think>') if s != omit])
    raw.save(str(tmp_path / 'tokenizer.json'))
    text = dict(model_type='qwen4_moe_text', vocab_size=256, hidden_size=32, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=16, hc_count=4, hc_lowrank=8,
                num_experts=2, num_experts_per_tok=1, moe_intermediate_size=32,
                shared_expert_intermediate_size=32, layer_types=['full_attention'] * 2)
    (tmp_path / 'config.json').write_text(json.dumps(dict(
        model_type='multimodal_wrapper', vocab_size=512, num_hidden_layers=3, text_config=text,
    )))
    return text


def test_native_wrapped_qwen_inline_reasoning_matches_structured_sft(tmp_path):
    from layerstream.config import resolve_model_spec

    _native_qwen_pack(tmp_path)
    path = tmp_path / 'preferences.jsonl'
    path.write_text(json.dumps(dict(prompt='task', chosen='<think>check</think>yes', rejected='no')))
    chosen, rejected = datasets.preview(tmp_path, '.', path, objective='dpo', split_validation=False).train
    tok = data.SimpleTokenizerAdapter.load(tmp_path)
    assert tok.model_type == resolve_model_spec(str(tmp_path)).model_type == 'qwen4_moe_text'
    chat = [dict(role='user', content='task'), dict(role='assistant', reasoning_content='check', content='yes')]
    (sft,), _ = data.tokenize_records(tok, 'sft', 512, [dict(messages=chat)], 'train')
    assert chosen.input_ids == sft.input_ids and chosen.labels == sft.labels
    assert chosen.prompt_text.endswith('<|im_start|>assistant\n<think>')
    assert chosen.response_text == 'check</think>yes'
    for ex, answer in ((chosen, 'yes'), (rejected, 'no'), (sft, 'yes')):
        positions = extract_code_span_indices(ex.labels, ex.span_mask, ex.think_end_ids, ex.eos_ids)
        assert [ex.labels[i + 1] for i in positions] == tok.encode(answer)
    for bad in (dict(content='<think>x</think>yes', reasoning_content='y'),
                dict(content='<think>x</think><think>y</think>yes'), dict(content='<think>x')):
        with pytest.raises(ValueError, match='Qwen4'):
            data.tokenize_records(tok, 'dpo', 512, [dict(
                chosen=[chat[0], dict(role='assistant', **bad)], rejected=chat,
            )], 'row')


def test_native_wrapped_qwen_backend_filters_vision_and_exports_unsupported_indexer(tmp_path):
    mx = pytest.importorskip('mlx.core')
    from mlx.utils import tree_flatten
    from layerstream.backends import create_backend
    from layerstream.models.qwen4_moe_mlx import DecoderLayer, Model, ModelArgs

    text = _native_qwen_pack(tmp_path)
    tensors = dict(tree_flatten(Model(ModelArgs.from_dict(text)).parameters()))
    tensors['model.visual.layers.1.proj.weight'] = mx.zeros((4, 4))
    tensors['model.visual.embed_tokens.weight'] = mx.zeros((8, 4))
    mx.save_safetensors(str(tmp_path / 'model.safetensors'), tensors)
    backend = create_backend('mlx', str(tmp_path))
    tok = SimpleTokenizerAdapter.load(tmp_path)
    assert backend.model_args.model_type == backend.spec.model_type == tok.model_type == 'qwen4_moe_text'
    assert backend.model_args.text_config['vocab_size'] == backend.spec.vocab_size == 256
    assert backend.model_args.text_config['num_hidden_layers'] == backend.spec.num_layers == 2
    assert backend.streamer.keys_for_non_layer('embed') == ['language_model.model.embed_tokens.weight']
    assert 'model.visual.layers.1.proj.weight' not in backend.streamer.keys_for_layer(1)
    cfg = RunConfig(str(tmp_path), 'data', str(tmp_path / 'run'), backend='mlx', boundary_layer=1,
                    lora_rank=4, target_modules=['index_qk_proj'])
    backend.setup_suffix(1, cfg)
    assert isinstance(backend.suffix_layers[1], DecoderLayer)
    report = _native_export_report(backend, cfg, compatible=False)
    assert report['targets'] == report['unsupported_sushi_targets'] == ['self_attn.indexer.index_qk_proj']


@pytest.mark.parametrize('params', [dict(hybrid_layer_pattern='M-', vocab_size=262144),
                                    dict(sushi_mistral5_pack={})])
def test_native_params_only_requires_working_tokenizer(tmp_path, params):
    from tokenizers import Tokenizer, models
    from layerstream.config import resolve_model_spec

    (tmp_path / 'params.json').write_text(json.dumps(params))
    spec = resolve_model_spec(str(tmp_path))
    assert spec.model_type == 'mistral5' and spec.vocab_size > 4096
    with pytest.raises(ValueError, match='Missing working tokenizer.*mistral5'):
        SimpleTokenizerAdapter.load(tmp_path, vocab_size_hint=128)
    compat = tmp_path / 'tokenizer-compat'
    compat.mkdir()
    for vocab in ({'t': 0}, {chr(i): i for i in range(128)}):
        Tokenizer(models.BPE(vocab, [])).save(str(compat / 'tokenizer.json'))
        with pytest.raises(ValueError, match='Missing working tokenizer.*mistral5.*vocabulary'):
            SimpleTokenizerAdapter.load(tmp_path)


def test_native_params_tokenizer_requires_controls_and_lossless_text(tmp_path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    size = 4608
    (tmp_path / 'params.json').write_text(json.dumps(dict(hybrid_layer_pattern='M-', vocab_size=size)))
    controls = {1: '<s>', 2: '</s>', 3: '[INST]', 4: '[/INST]', 17: '[SYSTEM_PROMPT]',
                18: '[/SYSTEM_PROMPT]', 34: '[THINK]', 35: '[/THINK]',
                36: '[MODEL_SETTINGS]', 37: '[/MODEL_SETTINGS]'}
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {controls.get(i, f'<reserved_{i}>'): i for i in range(size - len(alphabet))}
    vocab.update({token: i for i, token in enumerate(alphabet, start=len(vocab))})
    raw = Tokenizer(models.BPE(vocab, []))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.add_special_tokens([token for i, token in controls.items() if i != 35])
    path = str(tmp_path / 'tokenizer.json')
    raw.save(path)
    with pytest.raises(ValueError, match='Mistral 5 chat controls'):
        SimpleTokenizerAdapter.load(tmp_path)
    raw.add_special_tokens([controls[35]])
    raw.save(path)
    with pytest.raises(ValueError, match='round-trip'):
        SimpleTokenizerAdapter.load(tmp_path)
    raw.decoder = decoders.ByteLevel()
    raw.save(path)
    tok = SimpleTokenizerAdapter.load(tmp_path)
    text = 'if x > 3:\n    print("東京")'
    assert tok.model_type == 'mistral5' and tok.decode(tok.encode(text)) == text
    assert tok.encode('[/THINK]') == [35]


@pytest.mark.parametrize('missing', ['<|im_start|>', '<|im_end|>', '<think>', '</think>'])
def test_native_qwen_requires_all_chat_controls(tmp_path, missing):
    _native_qwen_pack(tmp_path, omit=missing)
    with pytest.raises(ValueError, match='Qwen4'):
        data.SimpleTokenizerAdapter.load(tmp_path)


@pytest.mark.parametrize('merge', ['x<', '>y'])
def test_native_no_code_fallback_across_a_merged_think_boundary(tmp_path, merge):
    _native_qwen_pack(tmp_path, merge=merge)
    tok = data.SimpleTokenizerAdapter.load(tmp_path)
    chat = [dict(role='user', content='task'), dict(role='assistant', reasoning_content='x', content='yes')]
    other = [chat[0], dict(role='assistant', content='no')]
    for objective, row in (('sft', dict(messages=chat)), ('dpo', dict(chosen=chat, rejected=other)),
                           ('sft', dict(prompt='task', completion='<think>x</think>yes', preserve_prompt=True))):
        with pytest.raises(ValueError, match='</think>'):
            data.tokenize_records(tok, objective, 512, [row], 'row')


def _native_export_report(backend, cfg, *, compatible):
    from layerstream.verify import inspect_export, seal_export

    run = Path(cfg.output_dir)
    root = run / 'exported_adapters'
    cfg.save(run / 'run_config.json')
    manifest = backend.export_adapters(root, cfg)
    seal_export(root, cfg, manifest)
    (run / 'export_manifest.json').write_text(json.dumps(manifest))
    meta = json.loads((root / 'sushi_adapter/adapter_config.json').read_text())
    report = inspect_export(run)
    assert report['factors_match'] and report['integrity'] == 'matched_export_sha256'
    assert meta['sushi_compatible'] is report['sushi_compatible'] is compatible
    assert meta['unsupported_sushi_targets'] == report['unsupported_sushi_targets']
    assert ('Sushi --lora' in report['deployment']) is compatible
    return report


@pytest.mark.parametrize('rank,compatible', [(128, True), (129, False)])
def test_native_sushi_verification_matches_export_capabilities(tmp_path, rank, compatible):
    mx = pytest.importorskip('mlx.core')
    from layerstream.backends import create_backend

    model = tmp_path / 'pack'
    _vnext_dsa_pack(model, mx)
    backend = create_backend('mlx', str(model))
    cfg = RunConfig(str(model), 'data', str(tmp_path / 'run'), backend='mlx', boundary_layer=4,
                    lora_rank=rank, target_modules=['w1'])
    backend.setup_suffix(4, cfg)
    report = _native_export_report(backend, cfg, compatible=compatible)
    assert report['model_type'] == 'mistral5' and report['rank'] == rank
    assert report['targets'] == ['ffn.ffn.w1'] and report['unsupported_sushi_targets'] == []
    if compatible:
        assert 'mistral5' in report['deployment']


@pytest.mark.parametrize('kind,target,compatible', [
    ('mistral5', 'attention.wq', True), ('llama', 'mlp.up_proj', True),
    ('deepseek_v41', 'mlp.up_proj', False),
])
def test_sushi_verification_architecture_routes(tmp_path, kind, target, compatible):
    from test_qwen4_sushi_lora import _build_qwen4_run_fixture
    from layerstream.verify import inspect_export

    run, model = _build_qwen4_run_fixture(JobSupervisor(tmp_path), model_type=kind, targets=[target])
    report = inspect_export(run, model_dir=model)
    assert report['sushi_compatible'] is compatible
    if compatible:
        assert 'Sushi --lora' in report['deployment'] and kind in report['deployment']
        assert 'Qwen4' not in report['deployment']
    else:
        assert 'Sushi --lora' not in report['deployment']


@pytest.mark.parametrize('freeze_first', [False, True])
def test_gate8_execution_windows_are_per_question(tmp_path, freeze_first):
    sup = JobSupervisor(tmp_path)
    run, (first, second) = _attr_pair_run(sup, 'interleaved')
    path = run / 'events.jsonl'
    events = [json.loads(line) for line in path.read_text().splitlines()]
    for event in events:
        step = event['step']
        if event['event'] == 'train_step':
            if freeze_first and step == 1:
                event['lr'] = 0.0
            continue
        a, b, c, d = event['questions']
        a.update(exec_pass=step != 2, infra_error=step == 1)
        b['exec_pass'] = True if step == 1 else None
        c.update(exec_pass=step == 1, infra_error=False)
        d['exec_pass'] = None if step == 1 else True
    path.write_text(''.join(json.dumps(e) + '\n' for e in events))
    result = attribution.handle(sup, 'analyze', dict(run=run, metric='exec_pass'))
    a, b, c, d = result['items']
    assert a['regressed'][0]['steps'] == [(0, 2)] and not b['regressed'] and not b['improved']
    assert c['regressed'][0]['steps'] == [(1, 2)] and c['unchanged'] == 0
    assert d['unchanged'] == 1 and result['intervals'] == (2 if freeze_first else 3)
    # A and D share one +1/2 window. C's two transitions must not enter that mean.
    ranking = result['example_ranking']
    harmful, = ranking['harmful']
    assert harmful['key'] == second and harmful['exposures'] == 1
    assert harmful['marginal_metric_delta'] == pytest.approx(1.5 if freeze_first else 1 + 1 / 6)
    if freeze_first:
        assert not ranking['helpful'] and ranking['unique_rows'] == 1
    else:
        helpful, = ranking['helpful']
        assert helpful['key'] == first and helpful['exposures'] == 2
        assert helpful['marginal_metric_delta'] == pytest.approx(-1 + 1 / 3)


def test_gate8_held_out_duplicates_use_semantic_pairs_only(tmp_path):
    tokenizer = SimpleTokenizerAdapter.load(tmp_path)
    record = dict(prompt='held', chosen='up', rejected='down')
    repeated, _ = tokenize_records(tokenizer, 'dpo', 64, [record, record], 'held')
    assert repeated[0].pair_id != repeated[2].pair_id
    with pytest.raises(ValueError, match='Duplicate'):
        validation_subset(repeated, 'dpo', 1)
    with pytest.raises(ValueError, match='Duplicate'):
        question_bank([], repeated)
    distinct, _ = tokenize_records(tokenizer, 'dpo', 64, [record, dict(record, rejected='other')], 'held')
    assert validation_subset(distinct, 'dpo', 2) == distinct
    bank = question_bank(repeated, _phase_pair(7))
    assert bank['train_count'] == 2 and bank['train_ids'][0] == bank['train_ids'][1]


@pytest.mark.parametrize('changed', ['bank_kind', 'step_zero', 'train_policy', 'later_policy'])
def test_gate8_rejects_inconsistent_baseline_before_resume(tmp_path, changed):
    run, _ = _attr_pair_run(JobSupervisor(tmp_path), 'changed')
    path = run / 'events.jsonl'
    bank_path = run / 'questions.json'
    bank = json.loads(bank_path.read_text())
    saved = dict(objective='dpo', baseline_kind='warmstart', baseline_policy_id=bank['baseline_policy_id'])
    events = [json.loads(line) for line in path.read_text().splitlines()]
    if changed == 'bank_kind':
        bank['baseline_kind'] = 'frozen'
        bank_path.write_text(json.dumps(bank))
    elif changed == 'step_zero':
        events[0]['stock_t1'] = True
    else:
        events[1 if changed == 'train_policy' else -1]['baseline_policy_id'] = 'b' * 64
    path.write_text(''.join(json.dumps(e) + '\n' for e in events))
    with pytest.raises(ValueError, match='baseline'):
        attribution._trace(run)
    with pytest.raises(ValueError, match='baseline'):
        attribution.validate_resume_trace(run, saved)


def test_gate8_policy_identity_is_independent_of_measured_scores(tmp_path):
    sup = JobSupervisor(tmp_path)
    run, _ = _attr_pair_run(sup, 'original')
    peer, _ = _attr_pair_run(sup, 'different_policy', swap=True)
    path = peer / 'events.jsonl'
    bank_path = peer / 'questions.json'
    bank = json.loads(bank_path.read_text())
    saved = dict(objective='dpo', baseline_kind='warmstart', baseline_policy_id=bank['baseline_policy_id'])
    bank['baseline_policy_id'] = 'b' * 64
    bank_path.write_text(json.dumps(bank))
    events = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text(''.join(json.dumps(dict(e, baseline_policy_id='b' * 64)) + '\n' for e in events))
    with pytest.raises(ValueError, match='baseline policy'):
        attribution.validate_resume_trace(peer, saved)
    with pytest.raises(ValueError, match='baseline policy'):
        attribution.handle(sup, 'analyze', dict(run=run, peer=peer, metric='dpo_margin'))


def test_gate8_unambiguous_frozen_trace_can_gain_a_policy_id_on_resume(tmp_path):
    run, _ = _attr_pair_run(JobSupervisor(tmp_path), 'legacy_frozen')
    cfg = run / 'run_config.json'
    cfg.write_text(json.dumps(dict(json.loads(cfg.read_text()), warmstart_from=None)))
    path = run / 'events.jsonl'
    bank_path = run / 'questions.json'
    bank = json.loads(bank_path.read_text())
    events = [json.loads(line) for line in path.read_text().splitlines()]
    for record in [bank, *events[:3]]:
        record.pop('baseline_kind', None)
        record.pop('baseline_policy_id')
    bank_path.write_text(json.dumps(bank))
    events[0]['stock_t1'] = True
    identity = dict(baseline_kind='frozen', baseline_policy_id='c' * 64)
    for event in events[3:]:
        event.update(identity)
    events.insert(3, dict(event='resumed_checkpoint', start_step=1, **identity))
    path.write_text(''.join(json.dumps(e) + '\n' for e in events))
    attribution.validate_resume_trace(run, dict(objective='dpo', **identity))
    assert attribution._trace(run)['baseline_policy_id'] == identity['baseline_policy_id']


def test_native_trial_staged_suffix_replays_authenticated_cache_without_writes(tmp_path, monkeypatch):
    import shutil

    from tokenizers import Tokenizer, models

    from layerstream import native_worker as worker
    from layerstream.native_hub import Broker
    from test_e2e_training_and_ui import _create_multishard_llama_checkpoint

    model = _create_multishard_llama_checkpoint(tmp_path / 'model')
    Tokenizer(models.BPE({chr(i): i for i in range(128)}, [])).save(str(model / 'tokenizer.json'))
    train, val = tmp_path / 'train.jsonl', tmp_path / 'val.jsonl'
    train.write_text(json.dumps(dict(prompt='one', completion='first')) + '\n')
    val.write_text(json.dumps(dict(prompt='two', completion='second')) + '\n')
    run = tmp_path / 'runs' / 'producer'
    cache = tmp_path / 'boundaries'
    cfg = RunConfig(str(model), str(train), str(run), val_data=str(val), backend='torch',
                    cache_only=True, boundary_layer=2, quant_mode='bf16', steps=1, lora_rank=4,
                    max_seq_len=64, cache=CacheConfig(cache_dir=str(cache), cache_dtype='bf16', stem_ram_cache_gb=0))
    trainer.LayerStreamTrainer(cfg).run()
    receipt = json.loads((cache / 'source_files.json').read_text())
    prefix = 'model-00001-of-00003.safetensors'
    (model / prefix).unlink()

    def snapshot(root):
        return {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in root.iterdir()}

    original = snapshot(cache)
    broker = Broker(tmp_path)
    token = broker.enroll('worker', kinds=['trial'], models=['tiny'])
    budget = 8 * worker.GIB
    trial = worker.submit_trial(broker, run, 'tiny', backend='cuda', memory_bytes=budget, include_weights=True)
    job = broker.claim(token, dict(version=1, name='worker', backend='cuda', platform='linux',
                                   kinds=['trial'], models=['tiny'], receive_models=['tiny'],
                                   memory_bytes=budget, disk_bytes=budget))
    assert job['id'] == trial
    inputs = {k: broker.input(token, trial, job['lease'], v['sha256']) for k, v in job['inputs'].items()}
    manifest = json.loads(inputs['manifest'].read_bytes())
    assert manifest['identity'] == json.loads((cache / 'binding.json').read_text())
    assert manifest['source_files'] == receipt
    assert receipt[prefix] not in {p.name for p in inputs.values()}

    work = tmp_path / 'worker'
    metadata = work / 'metadata'
    metadata.mkdir(parents=True)
    for name in ('config.json', 'model.safetensors.index.json', 'tokenizer.json'):
        shutil.copyfile(model / name, metadata / name)
    staged, inputs = worker._staged_model(metadata, inputs, job['spec'], work)
    assert {p.name for p in staged.glob('*.safetensors')} == set(receipt) - {prefix}

    for i, (name, rebind, error) in enumerate([
        (prefix, False, 'producer receipt'),
        (prefix, True, 'purged prefix'),
        ('model-00002-of-00003.safetensors', True, 'weights changed'),
    ]):
        bad = work / f'bad-{i}'
        bad.mkdir()
        forged = json.loads(inputs['manifest'].read_bytes())
        forged['source_files'][name] = '0' * 64
        if rebind:
            forged['identity']['binding']['source_sha256'] = trainer._sha(forged['source_files'])
        (bad / 'manifest').write_text(json.dumps(forged))
        with pytest.raises(ValueError, match=error):
            worker._replay(job, dict(inputs, manifest=bad / 'manifest'), bad, staged, 'cuda', budget)
        assert not (bad / 'result').exists()

    real_run = trainer.LayerStreamTrainer.run
    replica = work / 'cache'

    def replay(self):
        assert self.config.require_cache and (replica / '.writer.lock').is_file()
        assert json.loads((replica / 'source_files.json').read_text()) == receipt
        before = snapshot(replica)
        status = real_run(self)
        assert status['precache']['newly_cached'] == 0 and status['precache']['reused'] == 2
        assert snapshot(replica) == before
        return status

    monkeypatch.setattr(trainer.LayerStreamTrainer, 'run', replay)
    metrics = worker._replay(job, inputs, work, staged, 'cuda', budget)
    assert metrics['steps'] == 1 and math.isfinite(metrics['loss'])
    assert (work / 'adapter').stat().st_size > 0 and not (staged / prefix).exists()
    assert snapshot(cache) == original


def test_mistral5_blockwise_dpo_matches_dense_gradients(tmp_path):
    """Mistral 5 eager layerwise blockwise DPO backward matches dense value_and_grad (<1e-4)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from layerstream.backends.mistral5_backend import Mistral5StreamingBackend
    from layerstream.config import RunConfig
    from layerstream.data import TokenizedExample
    from layerstream.quant_cache import PackedBoundaryCache

    class _ToyWideBlock(nn.Module):
        def __init__(self, dim: int, seed: int):
            super().__init__()
            mx.random.seed(seed)
            self.w = mx.random.normal((dim, dim)).astype(mx.float32) * 0.25
            self.lora_a = mx.random.normal((dim, 2)).astype(mx.float32) * 0.2
            self.lora_b = mx.random.normal((2, dim)).astype(mx.float32) * 0.2
            self.freeze(keys=["w"], recurse=False)

        def __call__(self, x, shared_dsa=None, return_shared_dsa=False, use_ckpt=False):
            del shared_dsa, use_ckpt
            h = x + (x @ self.w + (x @ self.lora_a) @ self.lora_b) * 0.3
            return (h, None) if return_shared_dsa else h

    class _ToyEagerWideBlock(_ToyWideBlock):
        def eager_backward_from_input(self, h_in, cotangent, shared_dsa=None):
            del shared_dsa
            def _f(x_a, la, lb):
                return x_a + (x_a @ self.w + (x_a @ la) @ lb) * 0.3
            _, (gx, ga, gb) = mx.vjp(_f, [h_in, self.lora_a, self.lora_b], [cotangent.astype(mx.float32)])
            mx.eval(gx, ga, gb)
            return gx, {"lora_a": ga, "lora_b": gb}

    def _build_backend(use_eager_bwd: bool):
        dim, vocab = 8, 16
        b0 = _ToyWideBlock(dim, seed=11)
        b1 = _ToyEagerWideBlock(dim, seed=17) if use_eager_bwd else _ToyWideBlock(dim, seed=17)

        class _BG(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = [b0, b1]

        class _Head(nn.Module):
            def __init__(self):
                super().__init__()
                mx.random.seed(23)
                self.w = mx.random.normal((dim, vocab)).astype(mx.float32) * 0.3
                self.freeze(recurse=False)
            def __call__(self, x):
                return x @ self.w

        class _Container(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks_group = _BG()
                self.head = _Head()
                self.head.freeze()
            @property
            def blocks(self):
                return self.blocks_group.blocks

        be = object.__new__(Mistral5StreamingBackend)
        be.mx = mx
        be.container = _Container()
        be.think_end_id = 5
        be.spec = type("S", (), {"hc_streams": 3, "hidden_size": dim})()
        be._call_readout_wide_streams = lambda st: mx.mean(st, axis=2)
        be._forward_single_layer = lambda blk, st, dsa_state=None: (blk(st), None)
        be._load_cached_wide_streams = lambda cache, key, prefetcher=None: mx.array(
            np.asarray(cache._toy[key], dtype=np.float32)
        )
        be._load_dsa_sidecar = lambda cache, key: None
        return be

    rng = np.random.default_rng(7)
    x_c = rng.standard_normal((1, 8, 3, 8)).astype(np.float32)
    x_r = rng.standard_normal((1, 10, 3, 8)).astype(np.float32)
    ec = TokenizedExample(
        example_id="c0", group_id="g0", input_ids=[1, 2, 3, 4, 5, 6, 7, 8],
        labels=[-100, -100, 3, 4, 5, 6, 7, 2], span_mask=[0, 0, 1, 1, 2, 3, 3, 3],
        prompt_text="p", response_text="c", cache_key="kc", pair_id="p0", is_chosen=True,
    )
    er = TokenizedExample(
        example_id="r0", group_id="g0", input_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        labels=[-100, -100, 3, 4, 4, 5, 6, 7, 8, 2], span_mask=[0, 0, 1, 1, 1, 2, 3, 3, 3, 3],
        prompt_text="p", response_text="r", cache_key="kr", pair_id="p0", is_chosen=False,
    )
    cfg = RunConfig(
        model="toy", data="d", output_dir=str(tmp_path), backend="mlx", objective="dpo",
        dpo_beta=0.05, dpo_norm="span", span_shares="0.15,0.05,0.80", dpo_nll_weight=0.12,
        ce_chunk_tokens=3, grad_checkpoint=False,
    )
    cache = PackedBoundaryCache(tmp_path / "cache", binding={"toy": True}, cache_dtype="bf16")
    cache._toy = {"kc": x_c, "kr": x_r}

    # Dense reference (blockwise=None)
    be_dense = _build_backend(use_eager_bwd=False)
    be_dense.reference_scores = lambda exs, c, chunk_tokens=256: (-1.2, -1.7)
    g_dense, n_d, loss_d, tok_d = be_dense._dpo_batch([ec, er], cache, cfg, step=1, blockwise=None)

    # Eager blockwise covering both single-block mx.vjp and eager_backward_from_input
    be_bw = _build_backend(use_eager_bwd=True)
    be_bw.reference_scores = lambda exs, c, chunk_tokens=256: (-1.2, -1.7)
    g_bw, n_b, loss_b, tok_b = be_bw._dpo_batch(
        [ec, er], cache, cfg, step=1, blockwise=be_bw._loss_and_grad_blockwise
    )

    assert n_d == n_b == 1 and tok_d == tok_b
    assert abs(loss_d - loss_b) < 1e-5
    d_flat = dict(tree_flatten(g_dense))
    b_flat = dict(tree_flatten(g_bw))
    assert d_flat.keys() == b_flat.keys() and len(d_flat) == 4
    for k in d_flat:
        diff = float(mx.max(mx.abs(d_flat[k] - b_flat[k])).item())
        assert diff < 1e-4, f"Mismatch on {k}: max_abs_diff={diff}"
