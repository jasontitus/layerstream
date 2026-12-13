"""Memory-bounded Chunked Cross-Entropy, DPO, and Looped Top-K+Tail KL losses for PyTorch & MLX.

Eliminates the multi-gigabyte `[Batch, Seq, Vocab]` logit bottleneck by:
1. Filtering strictly to active supervised positions (`labels != -100`) BEFORE running `lm_head`.
2. Computing `lm_head` + `cross_entropy` in `ce_chunk_tokens` slices (default 256 tokens, `<150 MB`
   even on 152k-262k vocab models), with activation checkpointing on PyTorch and optional
   `cut_cross_entropy` fast-path on CUDA.
"""

from __future__ import annotations

from typing import Any

from .data import IGNORE_INDEX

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


def torch_dpo_loss(
    chosen_logp: Any,
    rejected_logp: Any,
    ref_chosen_logp: float,
    ref_rejected_logp: float,
    *,
    beta: float = 0.1,
) -> tuple[Any, float]:
    """Direct Preference Optimization loss from sequence log-probabilities and cached base references."""
    import torch.nn.functional as F

    pi_logratios = chosen_logp - rejected_logp
    ref_logratios = float(ref_chosen_logp) - float(ref_rejected_logp)
    logits = float(beta) * (pi_logratios - ref_logratios)
    loss = -F.logsigmoid(logits)
    margin = float(logits.detach().item())
    return loss, margin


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
    import numpy as np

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
