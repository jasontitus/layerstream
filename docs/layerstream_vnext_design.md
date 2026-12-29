# LayerStream vNext Design v2 — Audit-Hardened Execution-Aligned Preference & Attribution Loop

**Status:** v2 (Revised to resolve **all 9 P0, 12 P1, and 5 P2** findings from Astra 6.3 adversarial design review `astra_design_review.md`)  
**Scope:** Strictly backward-compatible upgrade to `layerstream` across MLX (`mistral5`, `mlx_backend`), PyTorch (`torch_backend`), `quant_cache`, `loss`, `data`, `mistral5_tekken`, `trainer`, `attribution`, `cli`, and `supervisor`.  
**Isolation Contract:** All code edits, adversarial reviews, and pytest suites execute strictly inside `/tmp/layerstream_vnext_ws` with `PYTHONPATH=/tmp/layerstream_vnext_ws/src`. Zero edits are made to `/Users/jasontitus/experiments/layerstream/src` while active runs (`task-20924`, `task-20999`, `task-20878`, `task-20831`) are executing.

> [!NOTE]
> **Phase 1 Implementation Status (Landed):** Phase 1 has passed Astra 6.3 Stage I sign-off (`0 P0 / 0 P1 / 0 P2`, `11/11` resolved) and merged into `src/layerstream/` with `232` passing pytest checks. Key live additions and findings:
> - **Shipped Phase 1:** Shared `DpoScoringSpec` (`--dpo-beta`, `--dpo-norm {sum,mean,span}`, `--dpo-nll-weight`, `--dpo-ref-source {stock,warmstart}`), pair-native Tekken & Qwen4 rendering, per-row `code_nll` / `code_head_nll` / `code_top1_miss` / `dpo_margin` validation & attribution (`--metric`), warm-start attribution (`baseline_kind: warmstart`), and disk-cached stock validation reuse (`stock_validation_reused`).
> - **`Mistral 5` Eager Layerwise Blockwise DPO Backward (`5.0×` RAM Cut):** Added `_dpo_readout_vjp` and `_loss_and_grad_blockwise` in `mistral5_backend.py` plus `mx.clear_cache()` in `mlx_backend.py`, cutting peak RAM from **`85.7 GB → 17.09 GB`** on a `64 GB Apple M2 Max` with `< 1e-4` gradient parity against dense replay.
> - **Empirical `dpo_norm="span"` Beta Calibration:** Under per-token `span`/`mean` normalization (log-probs `O(1)` instead of `~500`-token sums), `--dpo-beta 0.05` is `~40×` too small (`avg_margin +0.0078 → +0.0096` over 24 steps). Properly scaled **`--dpo-beta 1.2..1.5 --dpo-nll-weight 0.25..0.50`** drove strong monotonic margin separation (`Mistral 5` `v2`: `dpo_loss 0.71247 → 0.63756`, `avg_margin +0.2327 → +0.3831`, `ane_mil` `code_head_nll` down **`-37%` to `-45%`**).

---

## 0. Complete Implementation Inventory (Resolves `P2.1`)

| File | Responsibility |
|---|---|
| `src/layerstream/loss.py` | Shared `DpoScoringSpec`, causal-shifted span extraction, bounded-memory MLX chunked weighted CE/log-prob helper, exact softplus RPO derivatives |
| `src/layerstream/config.py` | `DpoScoringSpec`-backed `RunConfig` fields + strict cross-field validation (`validate()`) |
| `src/layerstream/cli.py` | Merge explicit CLI overrides over YAML inside `_build_run_config_from_args` *before* validation; Phase 1 flags; resume preflight before mutating disk metadata |
| `src/layerstream/supervisor.py` | Ensure detached launch does not overwrite `run_config.json`/`status.json` before resume preflight passes |
| `src/layerstream/quant_cache.py` | `PackedBoundaryCache` rebind-safe `_run_refs`, immutable ref-context handle, legacy `stock/sum` binding compatibility, dirty-flush lifecycle & lock safety |
| `src/layerstream/mistral5_tekken.py` | Explicit `encode_chat_for_dpo` (historical assistant turns `supervise=False`, final continuation `supervise=True`, identical prompt token IDs) |
| `src/layerstream/data.py` | Pair-native DPO rendering (Tekken + Qwen4 native chat), strict DeepSeek-V4.1 STQ DPO rejection (`P1.6`), complete-pair validation slicing |
| `src/layerstream/backends/base.py` | Common scoring & unrounded per-example evaluation contract across all backends |
| `src/layerstream/backends/mistral5_backend.py` | Two-pass/checkpointed bounded-memory DPO (`sum`/`mean`/`span` + RPO anchor), immutable donor ref scoring, shared per-example evaluation (`nll`, `nll_sum`, `supervised_tokens`, `dpo_score`, `code_nll`, `code_head_nll`, `code_top1_miss`) |
| `src/layerstream/backends/mlx_backend.py` | Same shared DPO/RPO and per-example evaluation contract (`P0.4`, `P0.5`, `P1.1–P1.3`) |
| `src/layerstream/backends/torch_backend.py` | Same shared DPO/RPO and per-example evaluation contract (`P0.4`, `P1.1–P1.3`) |
| `src/layerstream/trainer.py` | Three independent measurement identities, versioned `_structural_signature`, immutable donor verification, pair-native validation/Eigen-SWA gate, `pair_key` event tracking, versioned provenance |
| `src/layerstream/attribution.py` | Unlock `objective in ("sft", "dpo")` and `warmstart_from` (requiring `baseline_kind=="warmstart"`), pair-native exposures, `--metric` in `add_commands`, harmful-positive sign convention |
| `src/layerstream/datasets.py` | Full-mask semantic provenance digest & complete-pair DPO validation bank creation |
| `src/layerstream/models/mistral5_ce_fast.py` | Respect explicit chunk ceilings for the fast training CE path |
| `src/layerstream/evaluator.py` | Complete, semantically unique held-out preference pairs and pair-count limits |
| `src/layerstream/verify.py` | Versioned validation receipts and shared Sushi export capability checks |
| `src/layerstream/peft_check.py` | Check PEFT exports against the recorded validation bank |
| `src/layerstream/native_worker.py` | Native execution and validation identity |
| `tests/test_layerstream_vnext_phase1.py`, `tests/test_stock_val_disk_cache.py` | Regression coverage for checkpoint, scoring, cache, rendering and trace contracts |
| `src/layerstream/miner.py` *(Phase 2)* | First-class on-policy `failures`/`speedup`/`hybrid` mining with tokenizer-exact trimming & zero-spend guard |
| `src/layerstream/probe.py` *(Phase 2)* | 4-outcome (`shallow_dpo`, `deep_dpo`, `prompt_contract_plus_speedup_lora`, `inconclusive`) capacity probe |

---

## 1. Contract 1 — One Unified Scoring Specification (`DpoScoringSpec`, Resolves `P0.5`, `P1.1`, `P1.2`, `P1.3`, `P2.2`, `P2.4`)

### 1.1 Exact Config, CLI & Validation Rules
Add to `RunConfig` (`src/layerstream/config.py`):
- `dpo_beta: float = 0.1` — must be finite and `> 0.0`.
- `dpo_norm: str = "sum"` — `"sum" | "mean" | "span"`. Default `"sum"` preserves legacy runs.
- `dpo_nll_weight: float = 0.0` — finite and `>= 0.0`.
- `dpo_ref_source: str = "stock"` — `"stock" | "warmstart"`. Default `"stock"`.
- Default `span_shares`: when `dpo_norm == "span"` and `span_shares is None`, resolve explicitly to `"0.15,0.05,0.80"` (`think,delim,code`) — never silently fall back to uniform weights (`P1.3`).
- `parse_span_shares`: validate each element is finite, `>= 0`, and that `sum(shares)` is finite and `> 0` (rejecting overflow like `1e308,1e308,1`).
- Fail closed in `RunConfig.validate()`:
  - `dpo_ref_source == "warmstart"` without `warmstart_from` → `ValueError`.
  - `dpo_ref_source == "warmstart"` with `train_full_suffix=True` → `ValueError` (disabling LoRA cannot restore mutated full-suffix weights).
  - `objective == "dpo"` with DeepSeek-V4.1 STQ native route → `ValueError` explicitly stating unsupported (`P1.6`).

CLI override merge (`P2.2`):
- Inside `_build_run_config_from_args` (`src/layerstream/cli.py`), merge explicitly supplied CLI destinations over loaded YAML **before** running cross-field `RunConfig.validate()`. Preserve explicit reversions to defaults (`0.0`, `"sum"`, `"stock"`, verifier-off).
- Expose `--dpo-norm`, `--dpo-nll-weight`, `--dpo-ref-source` on `sp_train` alongside `--dpo-beta`.

### 1.2 Exact Objective, Anchor & Gradient Scaling (`P1.1`, `P1.2`)
For each ordered preference-pair occurrence $i$ with supervised tokens $t \in \mathcal{S}$:
- **Normalized preference weights $w_t$:**
  - `sum`: $w_t = 1$ (unnormalized sum: $s_\theta = -\sum_{t \in \mathcal{S}} \mathrm{CE}_t$).
  - `mean`: $w_t = 1 / |\mathcal{S}|$ ($s_\theta = -\frac{1}{|\mathcal{S}|}\sum_{t \in \mathcal{S}} \mathrm{CE}_t$).
  - `span`: validated shifted span weights from `compute_fixed_share_token_weights` normalized so $\sum_{t \in \mathcal{S}} w_t = 1$ ($s_\theta = -\sum_{t \in \mathcal{S}} w_t \mathrm{CE}_t$). Reject zero-supervision rows, misaligned `span_mask` lengths, invalid tag values (no silent clipping!), or nonfinite active mass (`P1.3`). Only use uniform mean fallback when a valid mask explicitly has no think delimiter.
  - Note on semantics (`P2.4`): `0.80` allocates 80% of *normalized token weight* when all spans are active; it is not a guarantee on parameter-gradient share.
- **RPO chosen-NLL anchor weights $a_t$ (explicitly matched across train/val/gate!):**
  - In `sum` and `mean` modes: **token-mean NLL** ($a_t = 1 / |\mathcal{S}_c|$), preventing length-exploding chosen anchors in `sum` mode.
  - In `span` mode: **span-weighted mean NLL** ($a_t = w_{c,t}$ with $\sum a_t = 1$).
  - Total anchor loss: $\mathcal{A}_c = \sum_{t \in \mathcal{S}_c} a_t \mathrm{CE}_{c,t}$.
- **Margin & loss (numerically stable `softplus(-m)`):**
  $$m_i = \beta \Big[ (s_{\theta,c,i} - s_{\text{ref},c,i}) - (s_{\theta,r,i} - s_{\text{ref},r,i}) \Big]$$
  $$\mathcal{L}_i = \operatorname{softplus}(-m_i) + \lambda_{\text{nll}} \mathcal{A}_{c,i}$$
- **Exact analytic score/CE derivatives (let $q_i = \sigma(-m_i)$):**
  - Chosen CE multiplier: $\beta q_i w_{c,t} + \lambda_{\text{nll}} a_{c,t}$
  - Rejected CE multiplier: $-\beta q_i w_{r,t}$
  - Divide accumulated gradients by actual **ordered pair occurrence count** $P$ **exactly once** (never double-divide by `grad_accum_steps`, and never collapse duplicate pairs `[A, A, B]` via `dict[pair_id]` — preserve occurrence list order and multiplicity! `P1.2`).
- Reject nonfinite scores, losses, margins, reference log-probs, and gradient norms **before** optimizer mutation on all three backends (`P1.3`).

### 1.3 Bounded Backward Memory on MLX (`P0.5`)
Neither `mistral5_backend.py` nor `mlx_backend.py` may run a single uncheckpointed `nn.value_and_grad` over concatenated or uncheckpointed `[seq, vocab]` chunks:
- Use **two-pass scalar-cotangent backward** (or per-chunk `mx.checkpoint` with hard chunk ceiling `<= ce_chunk_tokens`, never promoting `256 -> 1024` during training!):
  1. Pass 1 (`stop_gradient` / inference chunk loop, bounded `[<= chunk_tokens, vocab]`): compute exact scalar `(s_c, s_r, anchor_c)`, margin `m`, `q = sigmoid(-m)`, loss `L`.
  2. Validate finiteness of `s_c, s_r, anchor_c, m, L`.
  3. Pass 2: compute `value_and_grad` separately for chosen (using multiplier `beta * q * w_c + lam * a_c`) and rejected (using multiplier `-beta * q * w_r`), checkpointing each head+weighted-CE chunk and preserving shared-DSA state semantics.
  4. Accumulate into `acc_grads` across all ordered pair occurrences, then divide by `P` once and clip.
- Expose a clean shared helper in `src/layerstream/loss.py` (`compute_dpo_pair_loss_and_weights`) so MLX, Mistral 5, and Torch share identical math and tolerances against an FP64 reference.

---

## 2. Contract 2 — Immutable Reference Identity & Rebind-Safe `PackedBoundaryCache` (Resolves `P0.1`, `P0.2`, `P1.4`, `P1.5`)

### 2.1 Rebind-Safe Namespace & Span-Aware Row Identity (`P0.1`, `P1.4`)
In `src/layerstream/quant_cache.py`:
- Key `_run_refs` by **`(binding_key, cache_key, row_sig)`** (using an explicit `"__unbound__"` key when unbound), synchronized under `_io_lock`.
- Return an immutable `ReferenceContextHandle` from `bind_reference_context(...)` carrying `(binding_key, norm, span_shares, ref_source, ref_adapter_digest)` and accept `ctx=` on `get_ref_logprob` / `set_ref_logprob`.
- Preserve dirty bound maps across context switches (never discard pending writes when rebinding!).
- Include effective shifted span-weight digest (SHA-256 of `(norm, normalized_span_shares, shifted_span_tags)`) inside `row_sig` when `dpo_norm == "span"` so identical token IDs/labels with different span masks never collide.
- **Backward compatibility (`P1.4`):**
  - For `dpo_norm == "sum"` and `dpo_ref_source == "stock"`, the storage layer retains the legacy canonical SHA-256 for an **identical binding payload**. This does not guarantee a trainer cache hit. The trainer now binds full model contents, materialized precision and arithmetic dispatch. It deliberately invalidates historical references missing or disagreeing with that evidence, even for labeled `stock/sum` rows. Recompute those scores under the current binding; never copy them into the new namespace. Rebuild activation caches without authenticated producer receipts.
  - For any non-legacy combination (`dpo_norm != "sum"` or `dpo_ref_source != "stock"`), hash an explicit versioned v2 binding payload including `dpo_norm`, `span_shares`, `dpo_ref_source`, and `ref_adapter_digest`.
  - **Never** promote unlabeled `CacheEntryMeta.ref_logprob` into DPO reference lookup.

### 2.2 Immutable Warmstart Donor Identity (`P0.2`)
In `src/layerstream/trainer.py` + backends:
- When `dpo_ref_source == "warmstart"`:
  1. Compute `ref_adapter_digest` (SHA-256 of the donor adapter's sorted tensor names, shapes, dtypes, and bytes + effective scaling `alpha/rank`) *before* training starts.
  2. Persist `ref_adapter_digest` and donor path in checkpoint `state.json` and `_structural_signature`.
  3. On fresh runs, precompute **all** scheduled train + val references from the donor right after `warmstart_weights(...)` and *before* step 1.
  4. On **resume** or any lazy cache miss: verify the original donor file still exists and matches `ref_adapter_digest` (fail closed if missing or modified!). Load donor weights into an isolated reference scoring path (or save/restore current trainable LoRA parameters cleanly around the read-only scoring call) so newly scheduled rows on resume are **always** scored by the immutable original donor — **never** by step-N policy weights!
  5. Disable `dpo_ref_source == "warmstart"` with `train_full_suffix=True` (enforced in `validate()`).

### 2.3 Reference Persistence, Eviction & Locking Lifecycle (`P1.5`)
In `src/layerstream/quant_cache.py`:
- Track `max_ref_contexts: int = 8` (LRU eviction of oldest *non-dirty, non-active* bound reference context maps only — **never** evict activation entries when expiring ref metadata).
- Record tombstones for deleted context keys so locked atomic index merges preserve concurrent writers' additions *and* respect explicit deletions (preventing resurrection).
- Flush dirty references explicitly on `close()` and return structured flush status `(ok: bool, error: str | None)`.
- When `require_cache=True` (read-only shared cache), never mutate shared index metadata on disk — store any missing run-local refs in memory or run-local sidecar under `output_dir`.

---

## 3. Contract 3 — Three Independent Measurement Identities, Eigen-SWA Parity & Safe Resume Migration (Resolves `P0.3`, `P0.4`, `P0.6`, `P2.3`)

### 3.1 Strictly Separate Three Measurement Identities (`P0.3`)
| Identity | Adapter State | Stored Namespace | Allowed Consumers |
|---|---|---|---|
| **Frozen stock validation** | `adapter_enabled=False` | `stock_t1_cache` / stock disk cache | Stock baseline comparison, loop-depth baseline |
| **Step-0 attribution baseline** | Initial policy (`True` if `warmstart_from`, else `False`) | `events.jsonl` step-0 validation with `baseline_kind: "warmstart" \| "frozen"` | `attribution.py` delta origin |
| **DPO reference score** | Stock or immutable donor per `dpo_ref_source` | `PackedBoundaryCache` bound ref context | DPO margin computation only |

- Restrict the ref-to-stock-NLL shortcut **strictly** to proven `dpo_ref_source == "stock"` AND `dpo_norm == "sum"` AND when no extra per-question metrics (`code_nll`/`code_head_nll`/`code_top1_miss`) are missing.
- Never write warmstart step-0 scores into `stock_t1_cache` or stock disk caches.

### 3.2 Unified Unrounded Per-Example Contract & Full-Objective Eigen-SWA Gate (`P0.4`)
Across `mistral5_backend.py`, `mlx_backend.py`, and `torch_backend.py`, `evaluate_nll(..., return_per_example=True, scoring_spec=...)` returns exact unrounded dicts per example:
- `nll`: float (mean CE over supervised tokens)
- `nll_sum`: float (unrounded sum of CE over supervised tokens)
- `supervised_tokens`: int
- `dpo_score`: float | None (exact weighted log-prob matching `dpo_norm` & `span_shares`)
- `dpo_anchor_nll`: float | None (exact chosen-anchor NLL matching §1.2)
- `code_nll`: float | None (mean CE over eligible code tokens, excluding EOS/template-only)
- `code_head_nll`: float | None (mean CE over first 64 eligible code tokens **globally**, not per chunk)
- `code_top1_miss`: float | None (fraction of eligible code tokens with `argmax != label`)
- `exact`: bool (existing field preserved)

Update `_compute_dpo_gate_loss` in `trainer.py`:
- Match training's exact full pair-mean RPO objective:
  $$\frac{1}{P} \sum_{i=1}^{P} \Big[ \operatorname{softplus}(-m_i) + \lambda_{\text{nll}} \mathcal{A}_{c,i} \Big]$$
- Require `dpo_score` and `dpo_anchor_nll` directly from `evaluate_nll` (never reconstruct from rounded mean NLL, never index missing `nll_sum` on Mistral, never fall back to unlabeled refs!).
- Fail closed (`raise ValueError` or skip candidate with loud rejection) on missing references, incomplete pairs, or nonfinite gate loss — never silently substitute ordinary NLL for a requested DPO gate.

### 3.3 Versioned `_structural_signature` & Safe Resume Migration (`P0.6`)
In `src/layerstream/trainer.py`, `cli.py`, `supervisor.py`:
- Version 3 binds model, tokenizer, resolved suffix geometry, effective precision and baseline policy. Exact v1/v2 migration requires a historical `structural_signature.model_sha256` covering the boundary, model configuration, tensor map and full SHA-256 of every shard. Sampled source receipts and metadata-only cache keys cannot establish this identity. Use a fresh `--cache-dir` for an obsolete sampled cache.
- Supervision is independent of signature version. `rows_digest_version: 2` binds both splits, labels, spans and pair roles. Version 1 (also the default when missing) binds only inputs, so every training row must be independently accounted for in order: matching v2 question-bank `train_ids` for all rows or ordered DPO pairs, unversioned first-target IDs for contiguous unweighted non-Tekken-chat SFT suffixes only, or a verified validation preview of the entire single example or single preference pair without span masks. Partial coverage, unrelated validation labels and file timestamps are insufficient. Without trustworthy historical model and supervision evidence, use `--warmstart-from`, not `--resume`.
- **Do NOT add DPO-only fields (`dpo_beta`, `dpo_norm`, `dpo_nll_weight`, `dpo_ref_source`, `ref_adapter_digest`) to SFT or `looped_sft` signatures.**
- For legacy unversioned DPO checkpoints: canonicalize expected signature with historical `dpo_beta` recovered from trusted saved `run_config.json` (never blindly assuming `0.1`!) and legacy defaults `dpo_norm="sum"`, `dpo_nll_weight=0.0`, `dpo_ref_source="stock"`.
- Perform resume parity preflight **before** overwriting `run_config.json` or `status.json` in `cmd_resume` and detached `supervisor` launch so a rejected incompatible resume leaves existing run metadata untouched.
- Version validation payload & provenance digests (`P2.3`) to include full labels, effective span masks, pair roles, renderer/tokenizer version, and requested metric schema.

---

## 4. Contract 4 — Pair-Native Data, Continuation Supervision & Critical-Span Attribution (Resolves `P0.7`, `P0.8`, `P1.6`, `P1.7`, `P1.8`, `P1.9`)

### 4.1 Explicit DPO Rendering (`P0.8`, `P1.6`)
- **`mistral5_tekken.py`:** Add `encode_chat_for_dpo(messages, ...)`:
  - Forces ALL historical assistant turns to `supervise=False`.
  - Forces the final chosen/rejected assistant continuation to `supervise=True`.
  - Requires nonempty meaningful final target (reject EOS-only/empty final turns unless explicitly tagged `allow_empty=True` for length-cap failures).
  - Verifies **rendered prompt token IDs and supervision boundary index are identical** between chosen and rejected.
  - Preserves existing multi-turn SFT behavior untouched.
- **`data.py`:**
  - Wire native Qwen4 chat formatting into DPO branches identically to SFT (preserving `<think>` prefill masking and `</think>` boundaries).
  - Reject DeepSeek-V4.1 STQ native DPO loudly with clear error message until its separate external trainer implements DPO.

### 4.2 Centralized Causal-Shifted Span Extraction (`P1.7`)
In `src/layerstream/loss.py`:
- One shared function `extract_code_span_indices(labels, span_mask=None, think_end_ids=(), eos_ids=())`:
  - Validated explicit `span_mask` takes precedence (reject misaligned length or invalid tags).
  - Fallback when no `span_mask`: locate the **last** think-end marker within the final supervised turn; if no think-end marker exists, use substantive supervised answer tokens.
  - **Exclude EOS and template-only tokens** from `code_nll`, `code_head_nll`, and `code_top1_miss`.
  - `code_head_nll` selects the first 64 eligible code tokens **globally** across the sequence (independent of `ce_chunk_tokens`).
  - Empty code span returns `None` (never `0.0`).

### 4.3 Pair-Safe Validation & Selection (`P1.8`)
- Slice DPO `val_subset` by **complete ordered pairs** before applying `max_eval_samples` (never leave an orphan chosen/rejected row).
- On DPO runs, use full pair-mean RPO loss (never rejected-inclusive ordinary NLL!) for `best_val_nll` / `best_step` / early stopping.
- Reject empty, overlapping, or incomplete DPO validation banks for attribution/gating.

### 4.4 Pair-Native Attribution & `--metric` (`P0.7`, `P1.9`)
- Emit ordered `pair_keys` (semantic SHA-256 of `(chosen_ids, chosen_labels, chosen_span, rejected_ids, rejected_labels, rejected_span)`) in `events.jsonl` `train_step` events alongside legacy `row_ids`.
- Build DPO validation question banks with complete pairs, `pair_id`, and `baseline_kind` (`"warmstart"` vs `"frozen"`).
- Unlock `attribution._trace(run)`:
  - Accept `objective in ("sft", "dpo")`.
  - Allow `warmstart_from` **only** when step-0 validation recorded `"baseline_kind": "warmstart"`.
  - Still reject legacy warmstart runs missing step-0 warmstart baseline.
- Add `--metric {nll,code_head_nll,code_top1_miss,dpo_margin,exec_pass}` to `attribution.add_commands` (`src/layerstream/attribution.py`), `_rank`, `_marginal_examples`, `_match`, recommendations, and CLI output:
  - Harmful-positive convention:
    $$d_{a,b,q} = \begin{cases} M_{b,q} - M_{a,q} & \text{lower is better (`nll`, `code_head_nll`, `code_top1_miss`)} \\ M_{a,q} - M_{b,q} & \text{higher is better (`dpo_margin`, `exec_pass`)} \end{cases}$$
  - Average over matched valid non-`infra_error` questions present at *both* endpoints (skip empty intersections; never substitute `0.0`).
  - Rank on unrounded floats; preserve legacy `marginal_nll_delta` unchanged alongside `marginal_metric_delta`.
  - Update `_match()` so replacing one DPO pair (changing two sequence keys but one `pair_key`) is accepted cleanly.

---

## 5. Phase 2 Contract (Deferred Until Phase 1 Passes Adversarial Code Review)

All remaining operational findings from Astra 6.3 are formally captured here for Phase 2 (`src/layerstream/miner.py`, `src/layerstream/probe.py`, live verifier hook):
- **`P0.9` Safe Verifier & Zero-Spend Endpoint Guard:** `shell=False` trusted argv contract (never interpolate model output), resource-limited execution without credentials/network, process-group kill on timeout, bounded stdout/stderr/memory, strict local-only endpoint default requiring explicit `--allow-paid-cloud`.
- **`P1.10` Live Policy-Sync Verification:** Require exact rendered prompt IDs, policy/checkpoint digest, adapter-load acknowledgment, strict JSONL schema validation (`ok`/`infra_error` bools, no string `"false"`), duplicate/missing ID rejection as `infra_error=True`.
- **`P1.11` Tokenizer-Exact Mining:** Canonical immutable prompt prefix, verify gold under same verifier, tokenizer-exact middle-of-reasoning trimming preserving code bytes, explicit exclusion counters for irreducibly overlong rows, downstream tokenization round-trip check.
- **`P1.12` Unbiased Speedup Mining & 4-Outcome Probe:** Speedup mode requires `k >= 2`, finite ratio `> 1`, matched workload/hardware, repeated measurements, per-prompt pair cap; `probe` adds explicit **`inconclusive`** outcome with quantitative thresholds and `P2.5` preflight separation of cold-prep vs train vs verify wall times.

---

## 6. Phase 1 Mandatory Test Matrix (Covers `T01–T19`, `T25`, + 8 Existing Regression Suites)

Inside `/tmp/layerstream_vnext_ws` (`PYTHONPATH=/tmp/layerstream_vnext_ws/src`):
1. New `tests/test_layerstream_vnext_phase1.py`:
   - `T01–T02`: FP64 numerical parity for `sum`/`mean`/`span` + RPO anchor, extreme margins `-1000/0/+1000`, analytic score derivatives.
   - `T03–T04`: Equivalent pair draws across `batch_size`/`grad_accum` (no double division), duplicate pair multiplicity `[A, A, B]`.
   - `T05`: MLX backward chunked-memory/checkpointing parity across chunk sizes (`ce_chunk_tokens=16,64`) + nonfinite rejection.
   - `T06`: Missing/malformed/all-ignored/EOS-only/empty-code masks, overflowing `span_shares` (`1e308,1e308,1`).
   - `T07–T09`: Cache rebind `sum -> mean -> span -> sum` with dirty maps, same IDs with different span masks, legacy unlabeled vs labeled stock/sum refs, zero/nonfinite refs.
   - `T10–T11`: Reference-context LRU cap (no activation eviction), concurrent locked atomic merge + tombstones, warmstart resume immutable donor scoring.
   - `T12–T14`: Independent stock/warmstart/ref identities, Eigen-SWA full-objective RPO gate rejecting anchor regression across Mistral/MLX/Torch, complete-pair val slicing (`1, 3, 32, 33`).
   - `T15–T17`: Tekken `encode_chat_for_dpo` (historical reasoning + direct chosen answer), Qwen4 DPO native rendering, DeepSeek STQ DPO rejection, `code_head_nll` global first-64 (`len=0,1,63,64,65` across chunk boundaries, excluding EOS).
   - `T18–T19`: `attribution.py` DPO + warmstart (`baseline_kind="warmstart"` vs legacy rejection), harmful-positive `--metric`, missing/`infra_error` exclusion, repeated chosen with distinct rejected pair attribution, pair substitution `_match`.
   - `T25`: YAML-only / CLI-only / explicit default overrides merged before `validate()`, versioned `_structural_signature` keeping SFT/`looped_sft`/legacy DPO resumes intact, failed resume leaving `run_config.json`/`status.json` untouched.
2. All 8 required existing regression suites:
   - `tests/test_stock_val_disk_cache.py`
   - `tests/test_attribution.py`
   - `tests/test_zero_regression_kl_and_pareto.py`
   - `tests/test_qwen4_sushi_lora.py`
   - `tests/test_dpo_references.py`
   - `tests/test_eigen_swa_and_teleport.py`
   - `tests/test_mistral5_tekken.py`
   - `tests/test_e2e_training_and_ui.py`
