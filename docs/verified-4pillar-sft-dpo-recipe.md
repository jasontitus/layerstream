# Verified 4-Pillar SFT + Warmstart DPO Recipe & Executable Trace Purification

End-to-end engineering playbook for fine-tuning and evaluating reasoning-capable MoE models — **`Mistral 5 Nano (95B-A7B)`** (`beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi`), **`Qwen4-35B-A3B`** (`beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw`), and **`DeepSeek-V4.1-Flash-1214`** (`552B-A32B`, `beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw`) — across four hardware-optimization pillars (`Metal 4.0 MPP / Metal 4.1 NAX`, `Modern & Embedded CPU X-Ray`, `Apple Neural Engine CoreML MIL`, and `ANE / Universal Hybrid ObjC-ARC + IOSurface`) at **`$0.00` cloud spend** on local Apple Silicon (`128 GB Apple M5 Max`, `128 GB Mac Studio M1 Ultra`, `64 GB Apple M2 Max`, `24 GB Apple M4 Pro Mac mini`, `8 GB Apple M1 Mac mini`).

---

## 1. Fail-Closed Pre-Train Executable Trace Audit & Purification (`scripts/audit_and_purify_traces.py`)

Before caching or training any supervised SFT or DPO dataset, validate every row against real compilers, AST checks, tokenizer span masks, and the 8-suite decontamination firewall:

```bash
# Audit one or more JSONL datasets (with live remote Xcode 27.3 Metal 3.1 / 4.0 / 4.1 compilation)
.venv/bin/python scripts/audit_and_purify_traces.py \
  --audit data/mistral5_unified_4p_v2_k48_s1.jsonl \
  --metal-host 192.168.71.52

# Rebuild the model-agnostic canonical verified trace vault non-destructively
.venv/bin/python scripts/audit_and_purify_traces.py \
  --build-canonical-vault \
  --metal-host 192.168.71.52
```

### What the Gate Enforces & Repairs Non-Destructively

1. **Corrupt Stringified Prompt Unwrapping:** Detects and repairs legacy trace rows whose user prompt or `prompt_spec` accidentally serialized a Python list (`"[{'role': 'system', ...}]"`) via AST prefix parsing, then asserts `0` occurrences across `prompt`, `prompt_spec`, `messages[*].content`, and `prompt_messages[*].content`.
2. **Live Target-Toolchain Compilation:**
   - **Metal (`xcrun -sdk macosx metal` on Xcode `27.3`, `128 GB Apple M5 Max`):** Compiles every `` ```metal `` block against `-std=metal3.1`, `-std=metal4.0` (`MetalPerformancePrimitives`), or `-std=metal4.1` (`M5 NAX` `cooperative_tensor`), quarantining broken shaders into `quarantined_broken_traces.jsonl`.
   - **C / C++20 (`clang` / `clang++`):** Re-fences C++20 kernels mislabeled as `` ```c `` to `` ```cpp ``, prepends missing `<stdint.h>` / `<stddef.h>` headers when fixed-width integer types appear without standard includes, and compiles standalone translational units.
   - **Objective-C / IOSurface Hybrid (`clang -fobjc-arc`):** Verifies Objective-C ARC syntax and framework headers (`Foundation`, `Metal`, `CoreML`, `IOSurface`).
   - **CoreML MIL (`ast.parse` + `ComputeUnit` Normalization):** Rejects channel-last `mb.linear` anti-patterns in `[1, C, 1, S]` ANE traces and normalizes `ct.convert(...)` calls to pass `compute_units=ct.ComputeUnit.CPU_AND_NE`.
3. **Multi-Turn Repair Deduplication Without Prefix Collapse:** Deduplicates on the SHA-256 of the **full non-assistant prompt transcript** rather than `user[:200]`, preserving multi-turn compiler-repair trajectories that share an initial user problem statement.
4. **8-Suite Sealed-Holdout Firewall:** Blocks any overlap (`task_id`, `group_id`, `id`, or `200`-char user prompt prefix) against all 8 sealed suites (`148` sealed task IDs, `135` prompt prefixes) and held-out validation banks (`val16_kbench_4pillar.jsonl`, `val10_dpo_4pillar.jsonl`).

---

## 2. The Four-Part Reasoning-Preserving Multi-Pillar Training Recipe

When fine-tuning reasoning-first models (`[THINK]...[/THINK]` on `Mistral 5 Nano (95B-A7B)` or `<think>...</think>` on `Qwen4-35B-A3B` and `DeepSeek-V4.1-Flash-1214`), four mechanisms work together to lift verified-fast code quality without degrading chain-of-thought reasoning or output fence formatting:

1. **Post-Think Code-Only Loss (`--span-shares 0.0,0.0,1.0`):**
   Places `100%` of supervised loss weight on the final answer/code span after `[/THINK]` / `</think>`, keeping the model's native reasoning distribution intact while sharpening target hardware idioms (`mpp::tensor_ops::matmul2d`, `[1, C, 1, S]` `mb.conv`, `QEMU` Cortex-A53/A76/RV32IMC inner loops).
2. **Readout Layer Freezing (`--freeze-readout-layers 2`):**
   Freezes the final 2 transformer blocks (`blocks.70` and `blocks.71` on 72-layer `Mistral 5 Nano (95B-A7B)`; top 2 blocks on `Qwen4-35B-A3B`) right beneath `lm_head`. This eliminates early-EOS fence truncation (`Missing ```json`) and readout token-head drift, and is verified post-export by asserting `0` adapter keys in the frozen readout blocks.
3. **Stage-1 Unified 4-Pillar Real-Trace SFT → Native Attribution → Stage-2 Warmstart 4-Pillar DPO:**
   - **Stage 1 (`scripts/run_mistral5_unified_4p_v2_m5.py`, `scripts/run_qwen4_unified_4p_v2_studio.py`):** Trains `rank=32, alpha=64` across 100% compiler-verified real traces (`K=48, pin=24` on `Mistral 5 Nano (95B-A7B)` at `128 GB Apple M5 Max`; `K=24, pin=16` on `Qwen4-35B-A3B` at `128 GB Mac Studio M1 Ultra`) with `--eval-every 4..8`, then runs `layerstream attribution <run_dir> --metric code_head_nll` to evict any harmful rows (`marginal_metric_delta > 0`).
   - **Stage 2 (`scripts/run_mistral5_unified_4p_v2_dpo_s2_m5.py`):** Warmstarts DPO directly on top of the Stage-1 checkpoint (`--warmstart-from <stage1>/checkpoints/step-000087 --dpo-ref-source warmstart --dpo-norm span --span-shares 0.0,0.0,1.0 --dpo-beta 1.2 --dpo-nll-weight 0.25 --lr 8e-6`) reusing the warm `.lscache` (`FP8`), followed by native attribution across `dpo_margin`, `code_head_nll`, and `nll`.
4. **Matched Evaluation Budget & `Sushi` Disk-Cache Hygiene (`--prefix-cache-disk off`):**
   - **Matched `reasoning_budget_tokens`:** Always match `reasoning_budget_tokens` (`2048` on `val_m4_20` and `Hardest-5`) and `max_tokens` (`12288`) identically across Stock and Trained arms (`fast_tournament.validate_matched_eval_protocol`) so `<think>` / `[THINK]` budgets never truncate code fences artificially.
   - **Disable `Sushi` SSD KV/Prefix-Cache Thrashing (`--prefix-cache-disk off`):** `Sushi 1.11.2+` enables on-disk SSD KV/prefix caching by default. During multi-rollout (`k=4`) and multi-suite evaluations, always pass **`--prefix-cache-disk off`** (now automatic in `layerstream`'s `deployment.py`, `sushi_session.py`, and `evaluator.py` launch commands) while retaining fast unified-RAM prefix caching (`--prefix-cache-mem 64GB` or `128GB`, or `--prefix-cache-mem off` to disable all prefix caching).

---

## 3. Reference Pipeline Scripts

| Script | Purpose |
| :--- | :--- |
| [`scripts/audit_and_purify_traces.py`](../scripts/audit_and_purify_traces.py) | Fail-closed pre-train compiler/AST/prompt/8-suite decontamination auditor and `canonical_verified_traces_v2` builder |
| [`scripts/run_mistral5_real_kbench_m4_m5.py`](../scripts/run_mistral5_real_kbench_m4_m5.py) | Real-`kbench` Metal 4.0 MPP / Metal 4.1 NAX / Metal 3 Stage-1 SFT + attribution (`Mistral 5 Nano (95B-A7B)` on `128 GB Apple M5 Max`) |
| [`scripts/run_mistral5_unified_4p_v2_m5.py`](../scripts/run_mistral5_unified_4p_v2_m5.py) | Unified 4-pillar compiler-verified Stage-1 SFT + attribution + matched-budget (`rb=2048`) fail-fast screen (`Mistral 5 Nano (95B-A7B)`) |
| [`scripts/run_mistral5_unified_4p_v2_dpo_s2_m5.py`](../scripts/run_mistral5_unified_4p_v2_dpo_s2_m5.py) | Stage-2 warmstart 4-pillar DPO (`--dpo-ref-source warmstart`) + `dpo_margin`/`code_head_nll` attribution + fail-fast screen (`Mistral 5 Nano (95B-A7B)`) |
| [`scripts/eval_mistral5_dpo_holdout_screen.py`](../scripts/eval_mistral5_dpo_holdout_screen.py) | Parallel `128 GB Apple M5 Max` + `64 GB Apple M2 Max` holdout screener with flock-serialized `8 GB Apple M1 Mac mini` ANE scoring |
| [`scripts/run_qwen4_unified_4p_v2_studio.py`](../scripts/run_qwen4_unified_4p_v2_studio.py) | Unified 4-pillar compiler-verified Stage-1 SFT (`K=24, pin=16, freeze_readout=2`) for `Qwen4-35B-A3B` on `128 GB Mac Studio (M1 Ultra)` |
