"""Memory-bounded Chunked Cross-Entropy, DPO, and Looped Top-K+Tail KL losses for PyTorch & MLX.

Eliminates the multi-gigabyte `[Batch, Seq, Vocab]` logit bottleneck by:
1. Filtering strictly to active supervised positions (`labels != -100`) BEFORE running `lm_head`.
2. Computing `lm_head` + `cross_entropy` in `ce_chunk_tokens` slices (default 256 tokens, `<150 MB`
   even on 152k-262k vocab models), with activation checkpointing on PyTorch and optional
   `cut_cross_entropy` fast-path on CUDA.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import DEFAULT_DPO_SPAN_SHARES, RunConfig, parse_span_shares
from .data import IGNORE_INDEX, TokenizedExample


def normalized_span_shares(
    span_shares: str | tuple[float, float, float] | None = None,
) -> tuple[float, float, float]:
    """Canonical shares for scoring and cache identity, in think/delimiter/answer order."""
    if span_shares is None:
        span_shares = DEFAULT_DPO_SPAN_SHARES
    if isinstance(span_shares, str):
        span_shares = parse_span_shares(span_shares)
    if not isinstance(span_shares, (tuple, list)) or len(span_shares) != 3 or any(
        isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) or s < 0
        for s in span_shares
    ):
        raise ValueError("span_shares must contain three finite, non-negative weights")
    mass = sum(span_shares)
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("span_shares must have finite, positive total mass")
    a, b, c = span_shares
    return a / mass, b / mass, c / mass


@dataclass(frozen=True)
class DpoScoringSpec:
    beta: float = 0.1
    norm: str = "sum"
    nll_weight: float = 0.0
    span_shares: tuple[float, float, float] | None = None
    ref_source: str = "stock"

    def __post_init__(self) -> None:
        for name, val in (("dpo_beta", self.beta), ("dpo_nll_weight", self.nll_weight)):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite number")
        if self.beta <= 0:
            raise ValueError("dpo_beta must be > 0")
        if self.nll_weight < 0:
            raise ValueError("dpo_nll_weight must be >= 0")
        if self.norm not in ("sum", "mean", "span"):
            raise ValueError("dpo_norm must be sum, mean or span")
        if self.ref_source not in ("stock", "warmstart"):
            raise ValueError("dpo_ref_source must be stock or warmstart")
        shares = normalized_span_shares(self.span_shares) if self.norm == "span" else None
        object.__setattr__(self, "span_shares", shares)

    @classmethod
    def from_config(cls, cfg: RunConfig) -> DpoScoringSpec:
        return cls(cfg.dpo_beta, cfg.dpo_norm, cfg.dpo_nll_weight, cfg.span_shares, cfg.dpo_ref_source)


def ordered_pairs(rows: Sequence[TokenizedExample]) -> list[tuple[TokenizedExample, TokenizedExample]]:
    """Validate each adjacent draw, never coalescing repetitions across an epoch boundary."""
    if not rows or len(rows) % 2:
        raise ValueError("DPO requires complete chosen/rejected pairs")
    pairs = []
    for i in range(0, len(rows), 2):
        c, r = rows[i], rows[i + 1]
        if not c.pair_id or c.pair_id != r.pair_id or not c.is_chosen or r.is_chosen:
            raise ValueError(f"Invalid ordered DPO pair at row {i}")
        if not c.supervised_tokens or not r.supervised_tokens:
            raise ValueError("DPO requires supervised targets on both sides of every pair")
        pairs.append((c, r))
    return pairs


@dataclass(frozen=True)
class DpoPairLoss:
    loss: float
    margin: float
    chosen_ce: float
    rejected_ce: float
    anchor_ce: float


def compute_dpo_pair_loss_and_weights(
    spec: DpoScoringSpec,
    chosen_score: float,
    rejected_score: float,
    ref_chosen: float,
    ref_rejected: float,
    chosen_anchor: float,
) -> DpoPairLoss:
    """Loss and positive-NLL cotangents for ONE draw, before pair averaging."""
    scores = (chosen_score, rejected_score, ref_chosen, ref_rejected, chosen_anchor)
    if any(s is None or not math.isfinite(s) for s in scores):
        raise ValueError("Missing or non-finite DPO score, reference or anchor")
    margin = spec.beta * ((chosen_score - ref_chosen) - (rejected_score - ref_rejected))
    if not math.isfinite(margin):
        raise ValueError("Non-finite DPO margin")
    z = math.exp(-abs(margin))
    loss = max(-margin, 0.0) + math.log1p(z) + spec.nll_weight * chosen_anchor
    if not math.isfinite(loss):
        raise ValueError("Non-finite DPO loss")
    q = (z if margin >= 0 else 1.0) / (1.0 + z)
    return DpoPairLoss(loss, margin, spec.beta * q, -spec.beta * q, spec.nll_weight)


@dataclass(frozen=True)
class _Targets:
    """Only supervised rows, aligned to the *predicting* hidden states."""
    positions: np.ndarray
    ids: np.ndarray
    tags: np.ndarray
    answer_start: int

    def code_offsets(self, eos_ids: Sequence[int]) -> np.ndarray:
        eligible = self.tags == 3
        eligible[:self.answer_start] = False
        if len(eos_ids):
            eligible &= ~np.isin(self.ids, eos_ids)
        return np.flatnonzero(eligible)

    def span_weights(self, shares: tuple[float, float, float]) -> np.ndarray | None:
        counts = np.bincount(self.tags, minlength=4)
        if not counts[2]:
            return None  # Direct answer, no think delimiter: uniform token mean.
        mass = sum(s for s, n in zip(shares, counts[1:]) if n)
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError("Active span_shares must have finite, positive mass")
        per_tag = np.array([0.0, *(s / mass / n if n else 0.0 for s, n in zip(shares, counts[1:]))])
        return per_tag[self.tags]


def _targets(
    labels: Any, span_mask: Any = None, think_end_ids: Sequence[int] = (),
) -> _Targets:
    lbl = np.asarray(labels).reshape(-1)
    pos = np.flatnonzero(lbl[1:] != IGNORE_INDEX).astype(np.int32)
    ids = lbl[1:][pos].astype(np.int32, copy=False)
    if span_mask is not None:
        mask = np.asarray(span_mask).reshape(-1)
        if len(mask) != len(lbl):
            raise ValueError("span_mask length must match labels")
        if (mask.dtype.kind not in "iu" or np.any(mask < 0) or np.any(mask > 3)
                or np.any((mask == 0) != (lbl == IGNORE_INDEX))):
            raise ValueError("Invalid span_mask: ignored labels require 0; supervised labels require 1, 2 or 3")
        return _Targets(pos, ids, mask[1:][pos].astype(np.int8, copy=False), 0)

    # Inferred spans are local to contiguous assistant turns. Match a token
    # sequence, not a set of IDs; a marker may never straddle a masked gap.
    tags = np.full(len(ids), 3, dtype=np.int8)
    breaks = np.flatnonzero(np.diff(pos) > 1) + 1
    width = len(think_end_ids)
    if width:
        lo = 0
        for hi in (*breaks, len(ids)):
            if hi - lo >= width:
                turn = ids[lo:hi]
                if width == 1:
                    starts = np.flatnonzero(turn == think_end_ids[0])
                else:
                    windows = np.lib.stride_tricks.sliding_window_view(turn, width)
                    starts = np.flatnonzero(np.all(windows == think_end_ids, axis=1))
                if starts.size:
                    tags[lo:lo + starts[-1]] = 1
                    for start in starts:
                        tags[lo + start:lo + start + width] = 2
            lo = hi
    return _Targets(pos, ids, tags, int(breaks[-1]) if breaks.size else 0)


def _supervised_targets(labels: Any, span_mask: Any, think_end_ids: Sequence[int]) -> _Targets:
    targets = _targets(labels, span_mask, think_end_ids)
    if not targets.ids.size:
        raise ValueError("No supervised targets after causal shift")
    return targets


def shifted_span_tags(labels: Any, span_mask: Any = None, think_end_ids: Sequence[int] = ()) -> np.ndarray:
    """Effective 1/2/3 partition used in both training and reference identity."""
    return _supervised_targets(labels, span_mask, think_end_ids).tags


def extract_code_span_indices(
    labels: Any, span_mask: Any = None, think_end_ids: Sequence[int] = (), eos_ids: Sequence[int] = (),
) -> np.ndarray | None:
    """Causal logit positions for annotated code, or the last inferred answer, excluding template IDs."""
    targets = _targets(labels, span_mask, think_end_ids)
    offsets = targets.code_offsets(eos_ids)
    return targets.positions[offsets] if offsets.size else None


def compute_fixed_share_token_weights(
    labels_np: Any, *, think_end_id: int = 35,
    span_shares: str | tuple[float, float, float] | None = None,
    span_mask_np: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """SFT's shifted indices, targets, normalized FP32 weights and fixed-share indicator."""
    targets = _targets(labels_np, span_mask_np, (think_end_id,))
    shares = normalized_span_shares(span_shares) if span_shares is not None else None
    weights = targets.span_weights(shares) if shares is not None else None
    if weights is not None:
        return targets.positions, targets.ids, weights.astype(np.float32), True
    n = len(targets.ids)
    return targets.positions, targets.ids, np.full(n, 1.0 / max(n, 1), dtype=np.float32), False


@dataclass(frozen=True)
class _Row:
    targets: _Targets
    spec: DpoScoringSpec | None
    span_weights: np.ndarray | None

    @classmethod
    def prepare(cls, ex: TokenizedExample, spec: DpoScoringSpec | None) -> _Row:
        t = _supervised_targets(ex.labels, getattr(ex, "span_mask", None), getattr(ex, "think_end_ids", ()))
        weights = t.span_weights(spec.span_shares) if spec and spec.span_shares else None
        return cls(t, spec, weights)

    def metrics(self, ex: TokenizedExample, ce: np.ndarray, hits: np.ndarray | None) -> dict[str, Any]:
        if not np.isfinite(ce).all():
            raise ValueError("Non-finite supervised cross entropy")
        n = len(ce)
        total = float(ce.sum(dtype=np.float64))
        mean = total / n
        score = anchor = None
        if self.spec:
            anchor = mean if self.span_weights is None else float(ce @ self.span_weights)
            score = -total if self.spec.norm == "sum" else -anchor
        result = dict(nll=mean, nll_sum=total, supervised_tokens=n, dpo_score=score, dpo_anchor_nll=anchor)
        if hits is not None:
            code = self.targets.code_offsets(getattr(ex, "eos_ids", ()))
            result.update(
                example_id=getattr(ex, "example_id", ex.cache_key), cache_key=ex.cache_key,
                exact=bool(hits.all()),
                code_nll=float(ce[code].mean(dtype=np.float64)) if code.size else None,
                code_head_nll=float(ce[code[:64]].mean(dtype=np.float64)) if code.size else None,
                code_top1_miss=float(np.mean(~hits[code])) if code.size else None,
            )
        return result

    def chunks(self, chunk_tokens: int):
        if chunk_tokens <= 0:
            raise ValueError("chunk_tokens must be positive")
        return range(0, len(self.targets.ids), chunk_tokens)

# ---------------------------------------------------------------------------
# PyTorch Losses (CUDA / MPS / CPU)
# ---------------------------------------------------------------------------


def torch_chunked_supervised_nll_sum(
    hidden_states: Any,
    labels: Any,
    lm_head: Any,
    *,
    chunk_tokens: int = 256,
    use_checkpoint: bool = True,
    matches: list[bool] | None = None,
) -> tuple[Any, int]:
    """Return `(total_nll_sum_fp32, num_supervised_tokens)` without materializing full `[B, S, V]` logits."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    shift_h = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    shift_y = labels[:, 1:].reshape(-1)
    active = shift_y != IGNORE_INDEX
    n_sup = int(active.sum().item())
    if n_sup == 0:
        zero = (shift_h.sum() * 0.0).to(torch.float32)
        return zero, 0

    h_sup = shift_h[active]
    y_sup = shift_y[active]
    weight = lm_head.weight
    bias = getattr(lm_head, "bias", None)

    def _chunk_ce(h_c: Any, y_c: Any, w: Any, b: Any) -> Any:
        logits = F.linear(h_c, w, b).float()
        if matches is not None:
            matches.append(bool((logits.argmax(-1) == y_c).all().item()))
        return F.cross_entropy(logits, y_c, reduction="sum")

    total = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    requires_grad = torch.is_grad_enabled() and (h_sup.requires_grad or weight.requires_grad)
    step = max(16, int(chunk_tokens))
    for start in range(0, n_sup, step):
        end = min(n_sup, start + step)
        hc = h_sup[start:end]
        yc = y_sup[start:end]
        if use_checkpoint and requires_grad:
            part = checkpoint(_chunk_ce, hc, yc, weight, bias, use_reentrant=False)
        else:
            part = _chunk_ce(hc, yc, weight, bias)
        total = total + part
    return total, n_sup


def torch_chunked_ce_loss(
    hidden_states: Any,
    labels: Any,
    lm_head: Any,
    *,
    chunk_tokens: int = 256,
    use_checkpoint: bool = True,
) -> tuple[Any, int]:
    """Mean per-supervised-token NLL loss in PyTorch."""
    total_nll, n_sup = torch_chunked_supervised_nll_sum(
        hidden_states,
        labels,
        lm_head,
        chunk_tokens=chunk_tokens,
        use_checkpoint=use_checkpoint,
    )
    if n_sup == 0:
        return total_nll, 0
    return total_nll / float(n_sup), n_sup


def _torch_row_ce(
    hidden: Any, row: _Row, head: Any, chunk_tokens: int, *, inference: bool,
) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    pos = torch.as_tensor(row.targets.positions, device=hidden.device, dtype=torch.long)
    targets = torch.as_tensor(row.targets.ids, dtype=torch.long, device=hidden.device)
    hits = torch.empty_like(targets, dtype=torch.bool) if inference else None

    def chunk_ce(h: Any, y: Any) -> Any:
        return F.cross_entropy(head(h).float(), y, reduction="none")

    parts = []
    starts = row.chunks(chunk_tokens)
    # One gather and split give one concatenation and scatter in backward.
    chunks = hidden[0].index_select(0, pos).split(chunk_tokens)
    for lo, h in zip(starts, chunks, strict=True):
        sl = slice(lo, lo + chunk_tokens)
        y = targets[sl]
        if inference:
            logits = head(h).float()
            hits[sl] = logits.argmax(-1) == y
            parts.append(F.cross_entropy(logits, y, reduction="none"))
            del logits
        else:
            parts.append(checkpoint(chunk_ce, h, y, use_reentrant=False))
    return (parts[0] if len(parts) == 1 else torch.cat(parts)), hits


def torch_evaluate_row(
    hidden: Any, ex: TokenizedExample, head: Any, *, chunk_tokens: int = 256,
    scoring_spec: DpoScoringSpec | None = None,
) -> dict[str, Any]:
    import torch

    row = _Row.prepare(ex, scoring_spec)
    with torch.no_grad():
        ce, hits = _torch_row_ce(hidden, row, head, chunk_tokens, inference=True)
    return row.metrics(ex, ce.cpu().numpy(), hits.cpu().numpy())


def torch_dpo_scores(
    hidden: Any, ex: TokenizedExample, head: Any, spec: DpoScoringSpec, *, chunk_tokens: int = 256,
) -> tuple[Any, Any]:
    """Differentiable preference score and chosen NLL anchor, reducing only O(tokens) values."""
    row = _Row.prepare(ex, spec)
    ce, _ = _torch_row_ce(hidden, row, head, chunk_tokens, inference=False)
    if ce.device.type != "mps":
        ce = ce.double()
    if spec.norm == "sum":
        total = ce.sum()
        return -total, total / len(ce)
    anchor = ce.mean() if row.span_weights is None else ce @ ce.new_tensor(row.span_weights)
    return -anchor, anchor


def torch_dpo_pair_loss(
    spec: DpoScoringSpec, chosen_score: Any, rejected_score: Any,
    ref_chosen: float, ref_rejected: float, chosen_anchor: Any,
) -> tuple[Any, float]:
    """Attach the same first-order scalar VJP used by the two-pass MLX update."""
    import torch

    c, r, a = torch.stack((chosen_score, rejected_score, chosen_anchor)).detach().tolist()
    pair = compute_dpo_pair_loss_and_weights(spec, c, r, ref_chosen, ref_rejected, a)
    loss = (pair.loss + pair.chosen_ce * (c - chosen_score)
            + pair.rejected_ce * (r - rejected_score) + pair.anchor_ce * (chosen_anchor - a))
    return loss, pair.margin


def torch_topk_tail_kl(
    student_hidden: Any,
    teacher_hidden: Any,
    labels: Any,
    lm_head: Any,
    *,
    window: int = 256,
    topk: int = 128,
) -> Any:
    """Sparse Top-K + clamped tail bucket KL(teacher || student) for looped-depth `T=1` anchoring."""
    import torch
    import torch.nn.functional as F

    shift_s = student_hidden[:, :-1, :].reshape(-1, student_hidden.shape[-1])
    shift_t = teacher_hidden[:, :-1, :].detach().reshape(-1, teacher_hidden.shape[-1])
    shift_y = labels[:, 1:].reshape(-1)
    active = shift_y != IGNORE_INDEX
    if not bool(active.any()):
        return (shift_s.sum() * 0.0).float()

    s_sup = shift_s[active][-window:]
    t_sup = shift_t[active][-window:]
    t_logits = F.linear(t_sup, lm_head.weight, getattr(lm_head, "bias", None)).float()
    s_logits = F.linear(s_sup, lm_head.weight, getattr(lm_head, "bias", None)).float()

    k = min(int(topk), t_logits.shape[-1] - 1)
    if k <= 0:
        t_logp = F.log_softmax(t_logits, dim=-1)
        s_logp = F.log_softmax(s_logits, dim=-1)
        return (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1).mean()

    t_logp_all = F.log_softmax(t_logits, dim=-1)
    s_logp_all = F.log_softmax(s_logits, dim=-1)
    top_t_logp, top_idx = torch.topk(t_logp_all, k=k, dim=-1)
    top_s_logp = torch.gather(s_logp_all, dim=-1, index=top_idx)

    top_t_p = top_t_logp.exp()
    top_s_p = top_s_logp.exp()
    # Clamp tail bucket >= 1e-6 to avoid float32 catastrophic cancellation (CHANGELOG A11)
    tail_t_p = torch.clamp(1.0 - top_t_p.sum(dim=-1), min=1e-6)
    tail_s_p = torch.clamp(1.0 - top_s_p.sum(dim=-1), min=1e-6)

    kl_top = (top_t_p * (top_t_logp - top_s_logp)).sum(dim=-1)
    kl_tail = tail_t_p * (tail_t_p.log() - tail_s_p.log())
    return (kl_top + kl_tail).mean()


# ---------------------------------------------------------------------------
# Apple Silicon MLX Losses
# ---------------------------------------------------------------------------


def mlx_evaluate_row(
    hidden: Any, ex: TokenizedExample, head: Any, *, chunk_tokens: int = 256,
    scoring_spec: DpoScoringSpec | None = None, score_only: bool = False,
) -> dict[str, Any]:
    """Bounded inference: force each chunk before dispatching another vocabulary projection."""
    import mlx.core as mx
    import mlx.nn as nn

    from .models.mistral5_ce_fast import ce_fused_nll_metal

    row = _Row.prepare(ex, scoring_spec)
    t = row.targets
    ce = np.empty(len(t.ids), np.float32)
    hits = None if score_only else np.empty(len(t.ids), bool)
    fast = mx.default_device().type == mx.DeviceType.gpu and hasattr(mx, "metal") and mx.metal.is_available()
    h = mx.stop_gradient(hidden[0])
    for lo in row.chunks(chunk_tokens):
        sl = slice(lo, lo + chunk_tokens)
        y = mx.array(t.ids[sl])
        logits = head(mx.take(h, mx.array(t.positions[sl]), axis=0))
        if t.ids[sl].min() < 0 or t.ids[sl].max() >= logits.shape[-1]:
            raise ValueError("Supervised token outside head vocabulary")
        if fast:
            nll = ce_fused_nll_metal(logits, y)
            # The fast kernel treats all-minus-infinity as an ignored row.
            nll = mx.where(mx.isfinite(mx.max(logits, axis=-1)), nll, float("nan"))
        else:
            nll = nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="none")
        if hits is not None:
            correct = mx.argmax(logits, axis=-1) == y
            mx.eval(nll, correct)
            hits[sl] = np.asarray(correct)
        ce[sl] = np.asarray(nll)
        del logits, nll
    return row.metrics(ex, ce, hits)


def mlx_weighted_ce_vjp(
    hidden: Any, ex: TokenizedExample, head: Any, spec: DpoScoringSpec,
    score_ce: float, anchor_ce: float = 0.0, *, chunk_tokens: int = 256,
) -> tuple[Any, Any]:
    """Eager frozen-head VJP. Finish each tile's backward before projecting the next."""
    import mlx.core as mx
    import mlx.nn as nn

    from .models.mistral5_ce_fast import fused_weighted_ce_sum

    row = _Row.prepare(ex, spec)
    t = row.targets
    n = len(t.ids)
    if row.span_weights is not None:
        weights = ((score_ce + anchor_ce) * row.span_weights).astype(np.float32)
    else:
        value = (score_ce if spec.norm == "sum" else score_ce / n) + anchor_ce / n
        weights = np.full(n, value, np.float32)
    if not np.isfinite(weights).all():
        raise ValueError("Non-finite DPO CE weights")

    fast = mx.default_device().type == mx.DeviceType.gpu and hasattr(mx, "metal") and mx.metal.is_available()

    def chunk_ce(x, y, w):
        logits = head(x)
        if fast:
            return fused_weighted_ce_sum(logits, y, w)
        return mx.sum(nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="none") * w)

    # A single lazy checkpointed graph can still queue all vocabulary-sized
    # temporaries at once. Only the O(tokens * hidden_dim) cotangent survives.
    tile_vjp = mx.value_and_grad(chunk_ce)
    indices = mx.array(t.positions)
    parts = []
    total = mx.array(0.0, dtype=mx.float32)
    for lo in row.chunks(chunk_tokens):
        sl = slice(lo, lo + chunk_tokens)
        x = mx.take(hidden[0], indices[sl], axis=0)
        value, grad = tile_vjp(x, mx.array(t.ids[sl]), mx.array(weights[sl]))
        total = total + value
        mx.eval(total, grad)
        parts.append(grad)
    active = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
    dh = mx.zeros_like(hidden[0]).at[indices].add(active)
    mx.eval(dh)
    return total, dh[None]


def mlx_chunked_supervised_nll_sum(
    hidden_states: Any,
    labels_np: Any,
    head_proj_fn: Any,
    *,
    chunk_tokens: int = 256,
    matches: list[bool] | None = None,
) -> tuple[Any, int]:
    """Return `(total_nll_sum_fp32_mx, num_supervised_tokens)` in MLX without full vocab materialization."""
    import mlx.core as mx
    import mlx.nn as nn

    lbl = np.asarray(labels_np).reshape(-1)
    shift_y = lbl[1:]
    sup_indices = np.flatnonzero(shift_y != IGNORE_INDEX)
    n_sup = int(len(sup_indices))
    if n_sup == 0:
        return mx.sum(hidden_states) * 0.0, 0

    shift_h = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    total = mx.array(0.0, dtype=mx.float32)
    step = max(16, int(chunk_tokens))
    for start in range(0, n_sup, step):
        end = min(n_sup, start + step)
        idx_chunk = mx.array(sup_indices[start:end].astype(np.int32))
        y_chunk = mx.array(shift_y[sup_indices[start:end]].astype(np.int32))
        h_chunk = mx.take(shift_h, idx_chunk, axis=0)
        logits = head_proj_fn(h_chunk).astype(mx.float32)
        if matches is not None:
            matches.append(bool(mx.all(mx.argmax(logits, axis=-1) == y_chunk).item()))
        total = total + mx.sum(nn.losses.cross_entropy(logits, y_chunk, reduction="none"))
    return total, n_sup


def mlx_chunked_ce_loss(
    hidden_states: Any,
    labels_np: Any,
    head_proj_fn: Any,
    *,
    chunk_tokens: int = 256,
) -> tuple[Any, int]:
    """Mean per-supervised-token NLL loss in MLX."""
    total, n_sup = mlx_chunked_supervised_nll_sum(
        hidden_states, labels_np, head_proj_fn, chunk_tokens=chunk_tokens
    )
    if n_sup == 0:
        return total, 0
    return total / float(n_sup), n_sup
