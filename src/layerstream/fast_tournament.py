"""Hypothesis-driven Fast Cached-Boundary Tournament primitives for LayerStream vNext.

Implements:
1. Stratified 12-language / repair-aware trial subsampling (`stratified_trial_rows`) so short
   8-to-16-step cached-boundary trials always cover every domain, language, and multi-turn repair slice.
2. Fail-closed Matched Dev-Probe Protocol validation (`validate_matched_eval_protocol`) preventing
   backend (`deepinfra` vs `local-sushi`), quantization pack, memory-budget, `max_tokens`, or
   asymmetric `reasoning_budget_tokens` confounders between Stock controls and candidate adapters.
3. Exact upper-bound sequential Dev-Probe elimination (`should_eliminate_arm`) for `--stop-if-eliminated`,
   guaranteeing zero false eliminations while cutting losing Dev-Probe evaluations early.
4. Natural clause-boundary `</think>` hazard prefill probe positions (`natural_clause_stop_positions`)
   for rapid on-distribution `<think>` spin diagnostics without arbitrary mid-identifier slicing.
"""
from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class EvalProtocolSpec:
    arm_name: str
    backend: str
    model_id: str
    max_tokens: int
    temperature: float = 0.0
    memory_budget_gb: int | None = None
    reasoning_effort: str | None = "medium"
    reasoning_budget_tokens: int | None = None

    def comparability_tuple(self) -> tuple[Any, ...]:
        return (
            self.backend,
            self.model_id,
            int(self.max_tokens),
            round(float(self.temperature), 6),
            self.memory_budget_gb,
            self.reasoning_effort,
            self.reasoning_budget_tokens,
        )


def validate_matched_eval_protocol(
    control: EvalProtocolSpec,
    candidates: Sequence[EvalProtocolSpec],
    *,
    forbid_reasoning_budget_prosthetic: bool = True,
) -> None:
    """Fail closed if any candidate differs from `control` in engine, pack, decode budget, or `<think>` cap.

    Adversarial Finding #2: Comparing a remote API baseline (without `reasoning_budget_tokens`) against
    local `Sushi` adapters *with* `reasoning_budget_tokens` confounds engine quantization with external
    `</think>` budget intervention and masks true `<think>` length-spin cures.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if forbid_reasoning_budget_prosthetic and control.reasoning_budget_tokens is not None:
        raise ValueError(
            f"control {control.arm_name!r} sets reasoning_budget_tokens={control.reasoning_budget_tokens}; "
            "disable external reasoning_budget_tokens during Dev-Probe anti-stall evaluation."
        )
    ref = control.comparability_tuple()
    for cand in candidates:
        if forbid_reasoning_budget_prosthetic and cand.reasoning_budget_tokens is not None:
            raise ValueError(
                f"candidate {cand.arm_name!r} sets reasoning_budget_tokens={cand.reasoning_budget_tokens}; "
                "disable external reasoning_budget_tokens during Dev-Probe anti-stall evaluation."
            )
        got = cand.comparability_tuple()
        if got != ref:
            diffs = []
            fields = (
                "backend",
                "model_id",
                "max_tokens",
                "temperature",
                "memory_budget_gb",
                "reasoning_effort",
                "reasoning_budget_tokens",
            )
            for fname, rv, gv in zip(fields, ref, got):
                if rv != gv:
                    diffs.append(f"{fname}: control={rv!r} vs {cand.arm_name}={gv!r}")
            raise ValueError(
                f"Unmatched Dev-Probe evaluation protocol between control {control.arm_name!r} "
                f"and {cand.arm_name!r}: " + "; ".join(diffs)
            )


def stratified_trial_rows(
    rows: Sequence[Mapping[str, Any]],
    n_examples: int,
    *,
    key_fields: Sequence[str] = ("domain", "language", "is_repair"),
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Select `n_examples` rows with round-robin representation across every `(domain, language, is_repair)` stratum.

    Ensures an 8-step (`16`-example) or 16-step (`32`-example) fast cached-boundary trial never starves
    minority languages (e.g. Zig, Safe Rust, Apple10 Metal-4, ARM64 ASM) or multi-turn repair traces.
    """
    if n_examples <= 0:
        raise ValueError(f"n_examples must be positive, got {n_examples}")
    if not rows:
        raise ValueError("rows must be non-empty")

    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = tuple(r.get(f, "") for f in key_fields)
        buckets[key].append(dict(r))

    rng = random.Random(seed)
    strata = sorted(buckets.keys(), key=lambda k: tuple(str(x) for x in k))
    for k in strata:
        rng.shuffle(buckets[k])

    # Order strata per round by largest-remainder weight so proportional representation holds when n_examples >= len(strata),
    # while still guaranteeing 1-per-stratum coverage first up to min(n_examples, len(strata)).
    ordered_strata = sorted(strata, key=lambda k: (-len(buckets[k]), tuple(str(x) for x in k)))
    cursors = {k: 0 for k in ordered_strata}
    picked: list[dict[str, Any]] = []

    # Pass 1: At least one from each distinct stratum (largest strata first if n_examples < len(strata)).
    for k in ordered_strata:
        if len(picked) >= min(n_examples, len(rows)):
            break
        if cursors[k] < len(buckets[k]):
            picked.append(buckets[k][cursors[k]])
            cursors[k] += 1

    # Pass 2: Proportional Hamilton / D'Hondt fill across remaining capacity.
    total_avail = len(rows)
    while len(picked) < min(n_examples, total_avail):
        candidates = [k for k in ordered_strata if cursors[k] < len(buckets[k])]
        if not candidates:
            break
        best_k = max(
            candidates,
            key=lambda k: (len(buckets[k]) / (cursors[k] + 1), -cursors[k]),
        )
        picked.append(buckets[best_k][cursors[best_k]])
        cursors[best_k] += 1

    rng.shuffle(picked)
    return picked


@dataclass(frozen=True)
class EliminationDecision:
    eliminate: bool
    current_passed: int
    optimistic_max_passed: int
    best_reference_passed: int
    reason: str


def should_eliminate_arm(
    best_reference_passed: int,
    partial_passes: Sequence[bool],
    total_tasks: int,
    *,
    margin: int = 0,
) -> EliminationDecision:
    """Exact upper-bound sequential elimination rule (`--stop-if-eliminated`).

    Even if the candidate passes 100% of the remaining ungraded Dev-Probe tasks, if its optimistic ceiling
    `current_passed + remaining_tasks < best_reference_passed - margin` (strictly `<` when `margin == 0`),
    it is mathematically impossible for this arm to tie or beat the current tournament leader.
    Guarantees zero false eliminations.
    """
    if total_tasks <= 0 or len(partial_passes) > total_tasks:
        raise ValueError(f"Invalid partial progress {len(partial_passes)}/{total_tasks}")
    cur = sum(1 for x in partial_passes if x)
    rem = total_tasks - len(partial_passes)
    opt_max = cur + rem
    threshold = int(best_reference_passed) - int(margin)
    if opt_max < threshold:
        return EliminationDecision(
            eliminate=True,
            current_passed=cur,
            optimistic_max_passed=opt_max,
            best_reference_passed=int(best_reference_passed),
            reason=(
                f"optimistic ceiling {opt_max}/{total_tasks} ({cur} passed + {rem} remaining) "
                f"< leader {best_reference_passed}/{total_tasks} (margin={margin})"
            ),
        )
    return EliminationDecision(
        eliminate=False,
        current_passed=cur,
        optimistic_max_passed=opt_max,
        best_reference_passed=int(best_reference_passed),
        reason=f"still viable: ceiling {opt_max}/{total_tasks} >= {threshold}/{total_tasks}",
    )


_CLAUSE_END_RE = re.compile(r"(?:\.\s*\n|\n\n|;\n|!\s*\n|\?\s*\n)")


def natural_clause_stop_positions(
    think_text: str,
    token_char_ends: Sequence[int],
    *,
    target_tokens: Sequence[int] = (2048, 4096, 8192),
    window_tokens: int = 192,
) -> list[int]:
    """Snap target token depths to the nearest natural sentence/paragraph boundary inside `<think>`.

    Used by the on-distribution `</think>` hazard prefill probe so `log P(</think> | prefix)` is never
    evaluated mid-identifier or mid-equation where `</think>` probability is trivially ~0 for every model.
    """
    n_tok = len(token_char_ends)
    if n_tok == 0:
        return []
    clause_chars = [m.end() for m in _CLAUSE_END_RE.finditer(think_text)]
    out: list[int] = []
    for tgt in target_tokens:
        if tgt <= 0 or tgt >= n_tok:
            continue
        lo = max(1, int(tgt) - int(window_tokens))
        hi = min(n_tok - 1, int(tgt) + int(window_tokens))
        lo_ch = token_char_ends[lo - 1]
        hi_ch = token_char_ends[hi]
        in_win = [ch for ch in clause_chars if lo_ch <= ch <= hi_ch]
        if not in_win:
            pos = int(tgt)
        else:
            tgt_ch = token_char_ends[int(tgt)]
            best_ch = min(in_win, key=lambda ch: abs(ch - tgt_ch))
            # Find token index whose char end is closest to best_ch within [lo, hi]
            pos = min(range(lo, hi + 1), key=lambda ti: abs(token_char_ends[ti] - best_ch))
        if pos not in out:
            out.append(pos)
    return sorted(out)


def summarize_flip_table(
    stock_outcomes: Mapping[str, Mapping[str, Any]],
    arm_outcomes: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Compute exact per-task pass/fail flips and `<think>` length-spin cures against Stock control."""
    report: dict[str, dict[str, Any]] = {}
    tids = sorted(stock_outcomes.keys())
    for arm_name, outcomes in arm_outcomes.items():
        wins, regressions, spin_cures, new_spins = [], [], [], []
        for tid in tids:
            st = stock_outcomes[tid]
            ca = outcomes.get(tid, {})
            st_pass = bool(st.get("passed"))
            ca_pass = bool(ca.get("passed"))
            st_spin = bool(st.get("hit_length_spin") or st.get("finish_reason") == "length")
            ca_spin = bool(ca.get("hit_length_spin") or ca.get("finish_reason") == "length")
            if ca_pass and not st_pass:
                wins.append(tid)
            elif st_pass and not ca_pass:
                regressions.append(tid)
            if st_spin and not ca_spin:
                spin_cures.append(tid)
            elif ca_spin and not st_spin:
                new_spins.append(tid)
        report[arm_name] = {
            "passed": sum(1 for tid in tids if outcomes.get(tid, {}).get("passed")),
            "total": len(tids),
            "net_pass_delta": len(wins) - len(regressions),
            "wins_vs_stock": wins,
            "regressions_vs_stock": regressions,
            "length_spins_cured": spin_cures,
            "new_length_spins": new_spins,
        }
    return report
