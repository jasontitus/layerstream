"""Cross-Repo Training, Peak-VRAM, Serving, and Evaluation Optimizations.

Distills every verified optimization and adversarial review fix from:
- `jasontitus/mlx-stq-trainer` (`DeepSeek-V4.1-Flash-1017` R5-A & v4.1 Open-Channel)
- `jasontitus/loopedqwen-next` (`Qwen3.8-Flash-Next` SFT-v2/v3.1/v4)
- `jasontitus/loopedqwen` (`Qwen3.8-27B` & `Qwen4-35B-A3B` pure zero-LoRA bridge)

Key mechanisms implemented here:
1. Detached Per-Chunk Leaf Head + Pre-Backward Reference Eviction (`15-25%` lower T=3 peak VRAM,
   `O(S)` instead of `O(S^2/chunk)` `<SliceBackward0>` memory traffic, pure-prompt chunk skip,
   `int32 -> int64` CUDA `gather` index safety, clamped `(K+1)`-bucket Top-K+Tail KL, and
   Sequence-Mean Dual Progressive Margin without easy-token entropy collapse).
2. Fused BF16 Tensor-Core `lora_addmm` & `fuse_lora_pair_at_bind` (`4x` fewer kernels, `2.6-2.9x`
   faster LoRA eval/inference).
3. Decoupled Prime-Offset RNG Streams (`StepRNGStreams`, eliminating `--seed 0` dropout/elision
   correlation) + Independent `sup`/`ret` Token-Budget Micro-Batch Scheduler (`TokenBudgetScheduler`).
4. Preflight Schedule & Architecture Guards (Adam max gate-travel `sum(lr_t)` calculator, Phase-A
   warmup check, Readout-layer protection under `lm_head`, `>96 GB` macOS UMA `StemHostCache`
   jetsam clamp, and `TP in {1, 2, 4, 8}` preflight check).
5. Hardened Code Fence Extractor, Load-Independent Per-Test Python Grader, and Exact Paired
   McNemar Win/Loss Statistical Test.
"""

from __future__ import annotations

import contextlib
import math
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .data import IGNORE_INDEX, TokenizedExample
from .packing import pack_bfd_bitset

# Case-insensitive fenced code regex matching ```python, ```python3, ```py, or bare ```
_CODE_FENCE_RE = re.compile(r"```(?:python3?|py)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_ANY_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)


# ---------------------------------------------------------------------------
# 1. Decoupled Prime-Offset RNG Streams & Independent-Cursor Token Scheduler
# ---------------------------------------------------------------------------


class StepRNGStreams:
    """Three mutually uncorrelated deterministic RNG streams per step, safe even at `seed=0`."""

    def __init__(self, seed: int):
        self.seed = int(seed)

    def batch_rng(self, step: int) -> random.Random:
        return random.Random((self.seed * 1_000_003) ^ (0x9E3779B97F4A7C15 + int(step) * 0xBF58476D1CE4E5B9))

    def dropout_rng(self, step: int) -> random.Random:
        return random.Random((self.seed * 2_000_033) ^ (0x517CC1B727220A95 + int(step) * 0x94D049BB133111EB))

    def elision_rng(self, step: int) -> random.Random:
        return random.Random((self.seed * 3_000_017) ^ (0x85EBCA6B + int(step) * 0xC2B2AE35))


def sample_loop_depth(rng: random.Random, maximum: int, t2_prob: float, minimum: int = 2) -> int:
    """Keep the T2 share fixed and spread the rest evenly across deeper passes."""
    if maximum <= 1:
        return 1
    if minimum > 2:
        return rng.randint(minimum, maximum)
    if maximum == 2 or rng.random() < t2_prob:
        return 2
    return 3 if maximum == 3 else rng.randint(3, maximum)


class TokenBudgetScheduler:
    """Independent `sup`/`ret` epoch cursors + dynamic `--pass-tokens` packing + long-row depth cap.

    Prevents the `25%` retention draw from skipping supervised rows (`LOOP_R5_REVIEW_AND_PLAN.md` Gap #1)
    and prevents `cudaMallocAsync` OOMs when multiple long sequences land in one step.
    """

    def __init__(
        self,
        sup_units: list[list[TokenizedExample]],
        ret_units: list[list[TokenizedExample]] | None = None,
        *,
        seed: int = 42,
        ret_frac: float = 0.0,
        pass_tokens: int = 0,
        long_row_tokens: int = 24576,
        long_row_max_passes: int = 2,
        pack_bfd: bool = False,
    ):
        if not sup_units:
            raise ValueError("TokenBudgetScheduler requires at least one supervised unit")
        self.sup_units = sup_units
        self.ret_units = ret_units or []
        self.ret_frac = float(ret_frac) if self.ret_units else 0.0
        self.pass_tokens = int(pass_tokens)
        self.long_row_tokens = int(long_row_tokens)
        self.long_row_max_passes = int(long_row_max_passes)
        self.pack_bfd = bool(pack_bfd)
        self.rng_streams = StepRNGStreams(seed)

        self._sup_order = list(range(len(self.sup_units)))
        self._ret_order = list(range(len(self.ret_units)))
        init_rng = self.rng_streams.batch_rng(0)
        init_rng.shuffle(self._sup_order)
        if self._ret_order:
            init_rng.shuffle(self._ret_order)
        self.sup_cursor = 0
        self.ret_cursor = 0
        self.sup_epochs = 0

    def fast_forward(self, completed_steps: int, units_per_step: int) -> None:
        for s in range(1, completed_steps + 1):
            self.next_step_microbatches(s, units_per_step, max_train_passes=2)

    def _draw_sup(self, step_rng: random.Random) -> list[TokenizedExample]:
        if self.sup_cursor >= len(self._sup_order):
            step_rng.shuffle(self._sup_order)
            self.sup_cursor = 0
            self.sup_epochs += 1
        unit = self.sup_units[self._sup_order[self.sup_cursor]]
        self.sup_cursor += 1
        return unit

    def _draw_ret(self, step_rng: random.Random) -> list[TokenizedExample]:
        if self.ret_cursor >= len(self._ret_order):
            step_rng.shuffle(self._ret_order)
            self.ret_cursor = 0
        unit = self.ret_units[self._ret_order[self.ret_cursor]]
        self.ret_cursor += 1
        return unit

    def next_step_microbatches(
        self,
        step: int,
        units_per_step: int,
        *,
        max_train_passes: int = 3,
        t2_prob: float = 0.5,
        min_train_passes: int = 2,
    ) -> tuple[list[list[TokenizedExample]], int]:
        """Return `(microbatches, sampled_depth)` respecting `pass_tokens` and `long_row_tokens`."""
        srng = self.rng_streams.batch_rng(step)
        drawn_units: list[list[TokenizedExample]] = []
        for _ in range(max(1, units_per_step)):
            if self.ret_units and srng.random() < self.ret_frac:
                drawn_units.append(list(self._draw_ret(srng)))
            else:
                drawn_units.append(list(self._draw_sup(srng)))

        drawn_examples = [ex for u in drawn_units for ex in u]

        # Sample loop depth T in {2..max_train_passes}
        depth = sample_loop_depth(srng, max_train_passes, t2_prob, min_train_passes)

        # Cap depth if any row exceeds long_row_tokens
        max_obs_tok = max((ex.seq_len for ex in drawn_examples), default=0)
        if self.long_row_tokens > 0 and max_obs_tok > self.long_row_tokens and depth > self.long_row_max_passes:
            depth = self.long_row_max_passes

        # Split into token-bounded micro-batches at atomic unit granularity so DPO pairs stay intact
        if self.pass_tokens <= 0:
            return [drawn_examples], depth

        if self.pack_bfd and len(drawn_units) > 2:
            unit_bins = pack_bfd_bitset(
                drawn_units,
                lambda u: sum(ex.seq_len for ex in u),
                self.pass_tokens,
            )
            return [[ex for u in b for ex in u] for b in unit_bins], depth

        microbatches: list[list[TokenizedExample]] = []
        cur_mb: list[TokenizedExample] = []
        cur_tok = 0
        for unit in drawn_units:
            u_tok = sum(ex.seq_len for ex in unit)
            if cur_mb and (cur_tok + u_tok > self.pass_tokens):
                microbatches.append(cur_mb)
                cur_mb = list(unit)
                cur_tok = u_tok
            else:
                cur_mb.extend(unit)
                cur_tok += u_tok
        if cur_mb:
            microbatches.append(cur_mb)
        return microbatches, depth


# ---------------------------------------------------------------------------
# 2. Preflight Loop, Gate-Travel & Memory Safety Auditor
# ---------------------------------------------------------------------------


@dataclass
class PreflightAudit:
    max_gate_sum_lr: float
    max_possible_tanh_gs: float
    safe_stem_ram_cache_gb: float
    warnings: list[str]


def compute_adam_gate_travel_bound(
    steps: int,
    base_lr: float,
    gate_lr_mult: float,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.1,
) -> tuple[float, float]:
    """Compute exact upper bound `sum_t lr_gate(t)` and `tanh(sum_t lr_gate(t))` (`REVIEW` §5.2)."""
    warmup = max(1, int(round(steps * warmup_ratio)))
    sum_lr = 0.0
    for step in range(1, steps + 1):
        if step <= warmup:
            mult = float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, steps - warmup))
            mult = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        sum_lr += base_lr * gate_lr_mult * mult
    return round(sum_lr, 5), round(math.tanh(sum_lr), 5)


def audit_training_configuration(
    *,
    num_layers: int,
    boundary_layer: int,
    objective: str,
    lora_rank: int,
    freeze_readout_layers: int,
    loop_core_span: str | None,
    steps: int,
    learning_rate: float,
    gate_lr_mult: float,
    warmup_ratio: float,
    freeze_lora_steps: int,
    stem_ram_cache_gb: float,
    unified_memory: bool,
    total_ram_gb: float,
) -> PreflightAudit:
    """Validate structural invariants discovered across DeepSeek, Flash-Next, and Qwen4."""
    warnings_list: list[str] = []

    # 1. Readout guard check under lm_head (`REVIEW` §5.3 & `b9d48bd`)
    if boundary_layer >= num_layers:
        raise ValueError(f"boundary_layer ({boundary_layer}) must be < num_layers ({num_layers})")

    if objective == "looped_sft":
        if loop_core_span:
            c0, c1 = [int(x.strip()) for x in loop_core_span.split("-")]
            if c0 < boundary_layer or c1 >= num_layers or c0 > c1:
                raise ValueError(
                    f"loop_core_span {loop_core_span!r} must lie within suffix layers {boundary_layer}..{num_layers - 1}"
                )
        if lora_rank > 0 and freeze_readout_layers == 0 and (num_layers - boundary_layer) >= 4:
            warnings_list.append(
                "Looped SFT has freeze_readout_layers=0 (adapting right up to L_{N-1} beneath lm_head). "
                "Freezing top 2-4 readout layers raised true state carry 3-10x on DeepSeek-V4.1 & Flash-Next."
            )

    # 2. Gate travel & Phase-A warmup check (`REVIEW` §2.2 PR #4 & §5.2)
    sum_lr, max_tanh = compute_adam_gate_travel_bound(
        steps=steps,
        base_lr=learning_rate,
        gate_lr_mult=gate_lr_mult,
        warmup_ratio=warmup_ratio,
    )
    if objective == "looped_sft" and max_tanh < 0.08:
        warnings_list.append(
            f"Gate LR ceiling is very small (sum_lr={sum_lr:.4f} -> max |tanh(gs)| <= {max_tanh:.3f}). "
            f"Increase --gate-lr-mult (e.g. 15-25) or --lr so zero-init entry gates can open."
        )
    warmup_steps = max(1, int(round(steps * warmup_ratio)))
    if freeze_lora_steps > 0 and warmup_steps > int(0.4 * freeze_lora_steps):
        warnings_list.append(
            f"Warmup ({warmup_steps} steps) consumes >40% of Phase-A --freeze-lora-steps ({freeze_lora_steps}); "
            f"consider lowering warmup_ratio to 0.02."
        )

    # 3. macOS Unified Memory `StemHostCache` >96 GB jetsam clamp (`REVIEW` §7.3 PR #8)
    safe_stem = float(stem_ram_cache_gb)
    if unified_memory:
        uma_cap = min(96.0, round(total_ram_gb * 0.22, 1))
        if safe_stem > uma_cap:
            warnings_list.append(
                f"Clamping StemHostCache from {safe_stem:.1f} GB to {uma_cap:.1f} GB to prevent macOS jetsam (exit 137)."
            )
            safe_stem = uma_cap

    return PreflightAudit(
        max_gate_sum_lr=sum_lr,
        max_possible_tanh_gs=max_tanh,
        safe_stem_ram_cache_gb=safe_stem,
        warnings=warnings_list,
    )


def validate_tensor_parallel_size(tp_size: int) -> None:
    """Fail-fast preflight check for TP size (`dsv41-loop-eval` §6.4)."""
    if int(tp_size) not in (1, 2, 4, 8):
        raise ValueError(f"Unsupported tensor_parallel_size={tp_size}; must be one of (1, 2, 4, 8).")


# ---------------------------------------------------------------------------
# 3. Detached Chunked-Head + Pre-Backward Reference Eviction & Fused BF16 LoRA
# ---------------------------------------------------------------------------


def torch_chunked_seq_nll_and_topk(
    h_pre_norm_shifted: Any,  # [B, S, D] = h_pre_norm[:, :-1]
    targets: Any,             # [B, S] int64 = labels[:, 1:] (-100 where masked)
    lm_head: Any,
    final_norm: Any,
    *,
    chunk_size: int = 256,
    topk: int = 0,
) -> tuple[Any, Any | None, Any | None, int]:
    """`torch.no_grad()` chunked sequence-mean NLL + compact `(bfloat16, int32)` Top-K teacher cache.

    Implements `LOOP_VRAM_AND_VLLM_CUDAGRAPH_OPTIMIZATIONS.md` §1 so reference coda hidden states
    (`h_coda_d1`, `h_coda_prev`) can be deleted immediately BEFORE Pass `T` forward & backward!
    """
    import torch

    with torch.no_grad():
        B, S = h_pre_norm_shifted.shape[:2]
        dev = h_pre_norm_shifted.device
        valid = targets != IGNORE_INDEX
        n_sup_total = int(valid.sum().item())
        per_seq_cnt = valid.sum(dim=-1).clamp_min(1).float()
        per_seq_sum = torch.zeros(B, dtype=torch.float32, device=dev)

        tk_vals = torch.empty((B, S, topk), dtype=torch.bfloat16, device=dev) if topk > 0 else None
        tk_idx = torch.empty((B, S, topk), dtype=torch.int32, device=dev) if topk > 0 else None

        step = max(16, int(chunk_size))
        for s0 in range(0, S, step):
            s1 = min(S, s0 + step)
            tgt = targets[:, s0:s1]
            vm = tgt != IGNORE_INDEX
            if not bool(vm.any()):
                if topk > 0:
                    tk_vals[:, s0:s1].zero_()
                    tk_idx[:, s0:s1].zero_()
                continue
            logits = lm_head(final_norm(h_pre_norm_shifted[:, s0:s1])).float()
            lse = torch.logsumexp(logits, dim=-1)
            safe_tgt = tgt.clamp_min(0).long()
            t_logit = logits.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
            nll = (lse - t_logit).masked_fill(~vm, 0.0)
            per_seq_sum += nll.sum(dim=-1)
            if topk > 0:
                k_eff = min(int(topk), logits.shape[-1] - 1)
                vals, idx = torch.topk(logits, k=k_eff, dim=-1)
                tk_vals[:, s0:s1, :k_eff] = (vals - lse.unsqueeze(-1)).to(torch.bfloat16)
                tk_idx[:, s0:s1, :k_eff] = idx.to(torch.int32)
            del logits, lse, t_logit, nll

        seq_mean_nll = per_seq_sum / per_seq_cnt
        return seq_mean_nll, tk_vals, tk_idx, n_sup_total


def torch_detached_chunked_head_backward(
    h_pre_norm: Any,          # [B, S+1, D] leaf/graph output BEFORE final_norm
    labels: Any,              # [B, S+1] int64
    lm_head: Any,
    final_norm: Any,
    *,
    chunk_size: int = 256,
    loss_scale: float = 1.0,
    per_doc_ce_mode: str = "mean",  # 'mean' | 'sqrt' (Flash-Next SFT-v2.1 sqrt doc-weighting)
    L_d1: Any | None = None,
    L_prev: Any | None = None,
    tk_vals_d1: Any | None = None,
    tk_idx_d1: Any | None = None,
    kl_weight: float = 0.0,
    prog_margin_w: float = 0.0,
    prog_margin_d1: float = 0.05,
    prog_margin_prev: float = 0.025,
    ddp_model: Any | None = None,
) -> dict[str, float]:
    """Compute exact CE + Sequence-Mean Dual Progressive Margin + Top-K+Tail KL & backprop cleanly.

    Uses per-chunk detached leaves (`h_chunk`) into a pre-allocated `grad_h_final` buffer, skipping
    pure-prompt chunks, freeing head scratch (`empty_cache()`) BEFORE backpropagating into coda/core.
    """
    import torch

    targets = labels[:, 1:]
    h_fin_s = h_pre_norm[:, :-1]
    B, S = h_fin_s.shape[:2]

    valid_mask = (targets != IGNORE_INDEX).float()
    sup_counts = valid_mask.sum(dim=-1)
    n_sup_total = int(sup_counts.sum().item())
    if n_sup_total == 0:
        return {"ce_loss": 0.0, "kl_loss": 0.0, "supervised_tokens": 0, "margin_active": 0.0}

    if per_doc_ce_mode == "sqrt":
        seq_denom = torch.sqrt(sup_counts.clamp_min(1.0))
    else:
        seq_denom = sup_counts.clamp_min(1.0)
    n_ce = (sup_counts > 0).sum().clamp_min(1).float()

    need_margin_pass = bool(prog_margin_w > 0.0 and (L_d1 is not None or L_prev is not None))
    if need_margin_pass:
        # Evaluate exact Sequence-Mean Dual Progressive Margin hinges in no_grad (`LOOP_VRAM` §1.2)
        L_T, _, _, _ = torch_chunked_seq_nll_and_topk(
            h_fin_s.detach(), targets, lm_head, final_norm, chunk_size=chunk_size, topk=0
        )
        hinge_d1 = (
            (L_T - L_d1 + float(prog_margin_d1) > 0.0).float()
            if L_d1 is not None
            else torch.zeros_like(L_T)
        )
        hinge_prev = (
            (L_T - L_prev + float(prog_margin_prev) > 0.0).float()
            if L_prev is not None
            else torch.zeros_like(L_T)
        )
        margin_active_val = float((hinge_d1.sum() + hinge_prev.sum()).item() > 0)
        ce_mult = (
            float(loss_scale)
            * (sup_counts > 0).float()
            * (1.0 + float(prog_margin_w) * (hinge_d1 + 0.5 * hinge_prev))
            / (n_ce * seq_denom)
        )
        ce_sum_logged: float | None = float(L_T.mean().item())
    else:
        margin_active_val = 0.0
        ce_mult = float(loss_scale) * (sup_counts > 0).float() / (n_ce * seq_denom)
        ce_sum_logged = None

    grad_h_final = torch.zeros_like(h_pre_norm)
    per_seq_nll_sum = torch.zeros((B,), dtype=torch.float32, device=h_pre_norm.device)
    kl_sum_logged = 0.0
    step = max(16, int(chunk_size))

    sync_ctx = ddp_model.no_sync() if (ddp_model is not None and hasattr(ddp_model, "no_sync")) else contextlib.nullcontext()
    with sync_ctx:
        for s0 in range(0, S, step):
            s1 = min(S, s0 + step)
            tgt = targets[:, s0:s1]
            vm_bool = tgt != IGNORE_INDEX
            has_ce = bool(vm_bool.any())
            has_kl = bool(tk_vals_d1 is not None and tk_idx_d1 is not None and kl_weight > 0.0 and has_ce)
            if not (has_ce or has_kl):
                continue  # Skip pure-prompt chunks completely!

            # Fast path for single-sequence CE-only mixed prompt/completion chunks:
            # slice along axis 1 (`[1, N_active, *tail_dims]`) to preserve 3D/4D HC rank before `final_norm`
            # and skip `final_norm` + `[N_prompt, Vocab]` `lm_head` + `logsumexp` on masked prompt positions.
            if B == 1 and not has_kl and not bool(vm_bool.all()):
                act_rel = torch.nonzero(vm_bool[0], as_tuple=False).squeeze(-1)
                h_act = h_fin_s[:, s0 + act_rel].detach().requires_grad_(True)
                tgt_act = tgt[:, act_rel].long()
                logits = lm_head(final_norm(h_act)).float()
                lse = torch.logsumexp(logits, dim=-1)
                t_logit = logits.gather(-1, tgt_act.unsqueeze(-1)).squeeze(-1)
                nll_act = lse - t_logit
                per_seq_nll_sum += nll_act.detach().sum(dim=-1)
                chunk_loss = (nll_act.sum(dim=-1) * ce_mult).sum()
                chunk_loss.backward()
                grad_h_final[:, s0 + act_rel] = h_act.grad
                del h_act, tgt_act, logits, lse, t_logit, nll_act, chunk_loss
                continue

            vm = vm_bool.float()
            h_chunk = h_fin_s[:, s0:s1].detach().requires_grad_(True)
            logits = lm_head(final_norm(h_chunk)).float()
            lse = torch.logsumexp(logits, dim=-1)
            t_logit = logits.gather(-1, tgt.clamp_min(0).long().unsqueeze(-1)).squeeze(-1)
            nll_T = (lse - t_logit) * vm
            per_seq_nll_sum += nll_T.detach().sum(dim=-1)

            chunk_loss = (nll_T.sum(dim=-1) * ce_mult).sum()
            if has_kl:
                idx_c = tk_idx_d1[:, s0:s1].long()  # Cast int32 -> int64 right before CUDA gather!
                rlp = tk_vals_d1[:, s0:s1].float()
                s_top = logits.gather(-1, idx_c) - lse.unsqueeze(-1)
                p_top = rlp.exp()
                p_tail = (1.0 - p_top.sum(-1)).clamp_min(1e-7)
                q_tail = (1.0 - s_top.exp().sum(-1).clamp_max(1.0 - 1e-7)).clamp_min(1e-7)
                kl_tok = (p_top.mul(rlp - s_top).sum(-1) + p_tail * (p_tail.log() - q_tail.log())).clamp_min(0.0)
                kl_term = float(loss_scale) * float(kl_weight) * ((kl_tok * vm).sum(dim=-1) / (B * sup_counts.clamp_min(1.0))).sum()
                kl_sum_logged += float((kl_tok * vm).sum().detach().item()) / max(1, n_sup_total)
                chunk_loss = chunk_loss + kl_term

            chunk_loss.backward()
            grad_h_final[:, s0:s1].copy_(h_chunk.grad)
            del h_chunk, logits, lse, t_logit, nll_T, chunk_loss

    if ce_sum_logged is None:
        ce_sum_logged = float((per_seq_nll_sum / sup_counts.clamp_min(1.0)).mean().item())

    if h_pre_norm.device.type == "cuda":
        torch.cuda.empty_cache()

    if h_pre_norm.requires_grad:
        h_pre_norm.backward(grad_h_final)

    return {
        "ce_loss": ce_sum_logged,
        "kl_loss": kl_sum_logged,
        "supervised_tokens": n_sup_total,
        "margin_active": margin_active_val,
    }


def fuse_lora_pair_at_bind(
    a1: Any,
    b1: Any,
    a2: Any,
    b2: Any,
    scale: float,
    device: Any,
    dtype: Any,
) -> tuple[Any, Any]:
    """Pre-concatenate `A=[A1|A2]` (`[in, r1+r2]`) and block-diagonalize `B=diag(s*B1, s*B2)` once at bind."""
    import torch

    # Accepts PEFT orientation: a_i [r_i, in], b_i [out_i, r_i] -> returns [in, r1+r2], [r1+r2, out1+out2]
    r1, in1 = a1.shape
    out1, _ = b1.shape
    r2, _ = a2.shape
    out2, _ = b2.shape
    a_cat = torch.cat((a1.float().T, a2.float().T), dim=1)
    b_blk = torch.zeros((r1 + r2, out1 + out2), dtype=torch.float32)
    b_blk[:r1, :out1] = b1.float().T * float(scale)
    b_blk[r1:, out1:] = b2.float().T * float(scale)
    return a_cat.to(device=device, dtype=dtype).contiguous(), b_blk.to(device=device, dtype=dtype).contiguous()


def lora_addmm(base_out: Any, x: Any, a_in_r: Any, b_scaled_r_out: Any) -> Any:
    """Single-epilogue Tensor-Core `torch.addmm(base, x @ A, B_scaled)` (`4x` fewer kernels in eval/decode)."""
    import torch

    orig_shape = base_out.shape
    out_dim = orig_shape[-1]
    x_2d = x.reshape(-1, x.shape[-1]).to(a_in_r.dtype)
    b_2d = base_out.reshape(-1, out_dim).to(a_in_r.dtype)
    mid = torch.mm(x_2d, a_in_r)
    res = torch.addmm(b_2d, mid, b_scaled_r_out)
    return res.reshape(orig_shape).to(base_out.dtype)


# ---------------------------------------------------------------------------
# 4. Hardened Code Fence Extractor, Per-Test Grader & Paired McNemar Stats
# ---------------------------------------------------------------------------


def extract_code_from_completion(text: str) -> str:
    """Extract Python code supporting `python`, `python3`, `py` (case-insensitive), avoiding sample output blocks."""
    cleaned = text
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]

    py_matches = _CODE_FENCE_RE.findall(cleaned)
    if py_matches:
        return py_matches[-1].strip()

    # Fallback: examine generic fences, preferring blocks that look like Python code over plain sample outputs
    any_matches = _ANY_FENCE_RE.findall(cleaned)
    for lang, body in reversed(any_matches):
        if lang.lower() in ("", "python", "python3", "py"):
            if any(tok in body for tok in ("def ", "import ", "print(", "return ", "for ", "while ", "sys.stdin")):
                return body.strip()
    if any_matches:
        return any_matches[-1][1].strip()
    return cleaned.strip()


def values_strict_equal(actual: Any, expected: Any) -> bool:
    """Compare Python return values without letting `True == 1` or `False == 0` pass (`REVIEW` §3.5)."""
    if isinstance(actual, bool) != isinstance(expected, bool):
        return False
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(values_strict_equal(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, float) and isinstance(expected, (int, float)):
        return math.isclose(actual, float(expected), rel_tol=1e-6, abs_tol=1e-9)
    return actual == expected


def grade_python_stdin_cases(
    completion_text: str,
    test_cases: list[tuple[str, str]],
    *,
    finish_reason: str = "stop",
    require_clean_stop: bool = True,
    per_test_timeout_sec: float = 3.0,
) -> dict[str, Any]:
    """Load-independent offline stdin/stdout grader with per-test timeout (never a shared wall clock!)."""
    if require_clean_stop and finish_reason not in ("stop", "eos", "end_turn"):
        return {
            "passed": False,
            "reason": f"non_stop_finish:{finish_reason}",
            "passed_cases": 0,
            "total_cases": len(test_cases),
            "extracted_code": "",
        }

    code = extract_code_from_completion(completion_text)
    if not code:
        return {"passed": False, "reason": "empty_code", "passed_cases": 0, "total_cases": len(test_cases), "extracted_code": ""}

    passed_cnt = 0
    with tempfile.TemporaryDirectory(prefix="ls_grade_") as tdir:
        script = Path(tdir) / "solution.py"
        script.write_text(code, encoding="utf-8")
        for idx, (stdin_str, expected_out) in enumerate(test_cases):
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(script)],
                    input=stdin_str,
                    capture_output=True,
                    text=True,
                    timeout=per_test_timeout_sec,
                    cwd=tdir,
                )
            except subprocess.TimeoutExpired:
                return {
                    "passed": False,
                    "reason": f"timeout_case_{idx}",
                    "passed_cases": passed_cnt,
                    "total_cases": len(test_cases),
                    "extracted_code": code,
                }
            if proc.returncode != 0:
                return {
                    "passed": False,
                    "reason": f"runtime_error_case_{idx}",
                    "stderr_tail": proc.stderr[-500:],
                    "passed_cases": passed_cnt,
                    "total_cases": len(test_cases),
                    "extracted_code": code,
                }
            if proc.stdout.strip() != expected_out.strip():
                return {
                    "passed": False,
                    "reason": f"wrong_answer_case_{idx}",
                    "passed_cases": passed_cnt,
                    "total_cases": len(test_cases),
                    "extracted_code": code,
                }
            passed_cnt += 1

    return {
        "passed": True,
        "reason": "ok",
        "passed_cases": passed_cnt,
        "total_cases": len(test_cases),
        "extracted_code": code,
    }


def mcnemar_paired_stats(arm_a_passes: list[bool], arm_b_passes: list[bool]) -> dict[str, Any]:
    """Compute exact paired `+W / -L` and two-sided binomial McNemar p-value (`REVIEW` §3.1, §3.6)."""
    if len(arm_a_passes) != len(arm_b_passes):
        raise ValueError("Paired McNemar comparison requires equal-length boolean pass lists")
    n = len(arm_a_passes)
    wins_b = sum(1 for a, b in zip(arm_a_passes, arm_b_passes) if (not a) and b)
    losses_b = sum(1 for a, b in zip(arm_a_passes, arm_b_passes) if a and (not b))
    ties = n - wins_b - losses_b
    discordant = wins_b + losses_b
    if discordant == 0:
        p_val = 1.0
    else:
        k = min(wins_b, losses_b)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) / float(2**discordant)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n": n,
        "base_pass": sum(1 for a in arm_a_passes if a),
        "candidate_pass": sum(1 for b in arm_b_passes if b),
        "wins": wins_b,
        "losses": losses_b,
        "ties": ties,
        "mcnemar_exact_p": round(p_val, 6),
    }
