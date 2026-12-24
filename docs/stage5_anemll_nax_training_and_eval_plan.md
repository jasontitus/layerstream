# Stage-5 Training & 5-Suite Evaluation Plan: Metal 4 NAX `i8_step2`, `Apple7` (`M1`) Physics, & Hybrid GPU/ANE Techniques

## 1. Objective & Scope (`$0.00` Local Apple Silicon Only)

Integrate the cleanroom, hardware-verified optimization traces inspired by **`Anemll/anemll-forge` (`v0.2.5`, `qwen4-35B`)** and **`Sushi 2.0.0-preview1`** into **Stage-5** incremental fine-tuning and head-to-head evaluation for both domain adapters:

1. **`Mistral 5 Nano (95B-A7B)`** — trained and evaluated locally on **`64 GB Apple M2 Max`** (`LayerStream` `K=57` `Block-FP8` `.lscache`, `L57..69` 130-tensor suffix LoRA + `--freeze-readout-layers 2`, folded into `Sushi 2.0.0-preview1` pack).
2. **`DeepSeek-V4.1-Flash-1214`** — trained and evaluated locally on **`128 GB Apple M5 Max`** (`B20` frozen-prefix cache, `core` `L24..35` + `coda` `L36..37`, `rank=16`, `20/20` RAM-pinned QMM banks + `MLX 0.34.0.dev20261223+0450a95` NAX wheel, served on `Sushi 2.0.0-preview1` `engine cooler`, `nax on`).

All preparation, training, and scoring run **100% locally (`$0.00` cloud spend)** while keeping the **`128 GB Mac Studio M1 Ultra`** completely untouched (`0` jobs).

---

## 2. Cleanroom Training Pack & Sealed 5th Holdout Suite

### 2.1 Training Corpus (`data/xray_anemll_nax_apple7_train_ir.jsonl` & `data/xray_anemll_nax_apple7_train_messages.jsonl`)
- **`12` hardware-verified `xray.ir.v1` tasks (`24` message rows: `12` 1-turn SFT + `12` 2-turn `metal-xray` / `cpu-xray` forensics speed-upgrade traces):**
  1. `trn_m40_i8_step2_dense_proj` (`metal4_mpp_msl`, `apple9_10_metal4_0`): Dual-accumulator `INT8 × INT8 → INT32` `matmul2d` (`i8_step2`, `64×64×128` per TG over `8 KiB` `sW`) with `0`-ULP group-`128` scale folding.
  2. `trn_m40_i8_moe_gateup_swiglu` (`metal4_mpp_msl`, `apple9_10_metal4_0`): Combined `Gate + Up` `64×128` `INT8` tile + dual-tile `i8_step2` + zero-extra-SRAM aliased `SwiGLU` epilogue.
  3. `trn_m31_q4_mma1024_superblock` (`metal3_msl`, `all_apple_silicon`): Coalesced simdgroup `Q4_0` group-`32` GEMV using IEEE-754 FP16 magic-bias nibble unpack (`as_type<half2>(q | 0x6400u) - 1032.0h`).
  4. `trn_m31_apple7_lut4k_sign_select` (`metal3_msl`, `apple7_m1_g13`): Shrinking `8,192 B` pre-signed codebook LUTs to `2,048 B` (`<= 4 KiB` `Apple7` M1 constant-cache ceiling) + native AGX FP16 sign modifier `select(mag, -mag, bool4(...))`.
  5. `trn_m31_fused_reg_conv1d_silu_delta` (`metal3_msl`, `all_apple_silicon`): Hoisting 4-tap causal `Conv1D + SiLU` into registers inside the Gated DeltaNet state recurrence (`0` intermediate `conv_out` DRAM round-trips).
  6. `trn_m31_fwht_1bit_popcount_shortlist` (`metal3_msl`, `all_apple_silicon`): `HEAD1B` 4-bit-plane `uint4` vector `popcount` draft-head shortlist with `2 KiB` TG bit-plane staging + 8-lane `simd_shuffle_xor`.
  7. `trn_m31_det_sorted_topk_blocks` (`metal3_msl`, `all_apple_silicon`): Row-cooperative Top-8 sparse block selection with ascending post-sort (`0`-ULP deterministic summation without `atomic_fetch_add` race drift).
  8. `trn_m31_indirect_margin_dispatch_gate` (`metal3_msl`, `all_apple_silicon`): 256-thread `packed_half4` Top-2 logit margin tournament writing `{0, 0, 0}` to `MTLDispatchThreadgroupsIndirectArguments` on confidence fail.
  9. `trn_m31_ane_safe_numerics_deltanorm` (`metal3_msl`, `all_apple_silicon`): Max-prescaled subnormal-safe `RMSNorm` + hoisted overflow-safe `softplus` + near-zero-accurate `tanh`-form `SiLU`.
  10. `trn_cpu_c11_neon_f32_to_f16_planar_pack` (`c11`, `arm64_neon_amx`): `4×4` ARM64 NEON register transpose (`vcvt_f16_f32` + `vtrn1/2_u16` + `vtrn1/2_u32`) into 64B-aligned ANE `[1, C, 1, T]` planes.
  11. `trn_cpu_rust_safe_bin4plane_shortlist` (`rust_safe`, `portable_cpu`): `#![forbid(unsafe_code)]` interleaved `[u64; 4]` `chunks_exact(8)` `count_ones()` shortlist scorer.
  12. `trn_cpu_c11_sym_i8_group128_quant` (`c11`, `arm64_neon_amx`): 4-way unrolled NEON `vabsq`/`vmaxvq` + `vcvtnq_s32_f32` (`fcvtns` exact round-to-even) group-`128` `INT8` quantizer.

- **Optional `k=12` On-Policy Trace Expansion (Before Launching Stage-5):**
  - After Stage-4 finishes on `128 GB Apple M5 Max`, run `metal-xray optimize --k 12 --turns 2` and `cpu-xray optimize --k 8 --turns 2` across `36` non-holdout cleanroom seed variants (`16` Metal 4.0/4.1 NAX `INT8`/FP16 variants scored on `M5 Max`, `12` `Apple7`-portable Metal 3.1 variants cross-checked on **`8 GB Apple M1 Mac mini`** + **`24 GB Apple M4 Pro Mac mini`**, and `8` ARM64 NEON / Safe-Rust helpers) to expand the Stage-5 fresh trace pool from `24` seed traces to `~96–120` on-policy verified traces.

### 2.2 Disjoint Sealed 5th Holdout Suite (`benchmarks/holdout_anemll_nax_apple7_12/`)
- **`12` strictly disjoint tasks** (`4` Metal 4.0 MPP/NAX, `5` Metal 3.1 cross-generation/`Apple7`, `3` ARM64 CPU in `C11`, `Safe Rust`, `C++20`), protected by `DO_NOT_TRAIN_HOLDOUT.json` and permanently registered in `SEALED_EVAL_IDS` (both `task_id` and primary kernel/function symbols).
- **5-Suite Fail-Closed Decontamination Firewall (`>= 120` unique protected holdout IDs, `59,893+` protected code 8-grams):**
  - Every Stage-5 training row is checked against `dev40` (`40`), `val_m4_20` (`20`), `val_m3_36` (`36`), `cpu_xray_holdout_12` (`12`), **and** `holdout_anemll_nax_apple7_12` (`12`) (`<= 0.25` 8-gram overlap vs. `holdout_anemll_nax_apple7_12`, `<= 0.40` vs. all 120+ holdouts).

---

## 3. Stage-5 Training Recipes (Anti-Forgetting Replay + Pure-NumPy `F32` SVD `WiSE-FT`)

To prevent catastrophic forgetting of existing Metal 3.1, Metal 4.1 NAX, and multi-language CPU skills while teaching the new idioms, Stage-5 uses a **`35%` fresh NAX/Apple7/ANE-safe pack + `65%` stratified Stage-Next / Stage-4 replay mix** (or `50% / 50%` once expanded via `k=12` on-policy rollouts) with a gentle cosine LR and `F32` SVD `WiSE-FT`:

| Parameter | `Mistral 5 Nano (95B-A7B)` (`64 GB Apple M2 Max`) | `DeepSeek-V4.1-Flash-1214` (`128 GB Apple M5 Max`) |
| --- | --- | --- |
| **Warm-Start Checkpoint** | `Mistral 5 Nano (95B-A7B)` Stage-Next `WiSE-FT` LoRA (`L57..69`, `130` tensors; untainted) | `DeepSeek-V4.1-Flash-1214` Stage-4 `step-000112` `WiSE-FT` (`core` `L24..35` + `coda` `L36..37`, `rank=16`; `Stage-3` hard-blocked) |
| **Prefix Cache Reuse** | Reuses existing `<slug>_K57_fp8_<sha10>` `.lscache` (`0.0s` prefix stream for replay rows; `~6–8 min` delta stream for new rows) | Reuses `entries_s4` `B20` states + pre-encodes only new Stage-5 rows into `entries_s5` (`~4–6 min`) |
| **Runtime Acceleration** | `LayerStream` `K=57`, `--freeze-readout-layers 2`, `--batch-size 1 --grad-accum 4` (`~24.4 GiB` peak) | `20/20` RAM-pinned QMM banks + `MLX 0.34.0.dev20261223+0450a95` (`Xcode 27.3` Metal 4 NAX) + `EXL3_FAST_ROUTING=1` |
| **Steps & Learning Rate** | `36` optimizer steps (`144` micro-steps), `lr = 8.0e-6` cosine | `32` optimizer steps (`+32` -> `step-000144`), `lr = 1.0e-5`, `lam_kl = 0.06` `T=1` KL anchor |
| **Tokenizer / Supervision** | `TekkenV15Tokenizer` Fixed-Share Span Loss (`75% high / 25% low` train, `100% high` val; Turn-1 drafts `supervise=False`) | `TurnEncoder` `B20` (`reasoning_effort` matched, `code` boost `1.45`, Turn-1 drafts unsupervised) |
| **Post-Train Interpolation** | Pure-NumPy `F32` SVD `WiSE-FT` (`α = 0.65` Stage-5 / `0.35` Stage-Next) -> `fold_lora_into_sushi_pack(..., lora_scale=2.0)` | Pure-NumPy `F32` SVD `WiSE-FT` (`α = 0.60` Stage-5 / `0.40` Stage-4) on both `core` & `coda` -> `Sushi 2.0.0-preview1` export |
| **Projected Wall Time** | **`~35–45 min`** on `64 GB Apple M2 Max` | **`~1.4–1.8 hr`** on `128 GB Apple M5 Max` |

---

## 4. Matched 4-Way / 5-Suite Evaluation Matrix (`Sushi 2.0.0-preview1`, `$0.00` Local)

Every evaluation compares **Stock Baseline** vs. **Stage-Next / Stage-4** vs. **Stage-5** under identical generation budgets (`k = 1 -> 2 -> 4 -> 8` + 1-turn compiler/forensics repair on `sample 0`, `max_tokens = 6144`, `reasoning_budget_tokens = 2048`, single `Sushi 2.0.0-preview1` boot per arm with `--no-vision --prefix-cache-disk off`):

1. **`holdout_anemll_nax_apple7_12` (`12` new tasks — primary Stage-5 delta suite):**
   - `4` Metal 4.0 `INT8`/FP16 `matmul2d` tasks scored under exclusive GPU lock on **`24 GB Apple M4 Pro Mac mini`** (portable `Apple9` Metal 4.0) and **`128 GB Apple M5 Max`** (`Apple10` 40c NAX).
   - `5` Metal 3.1 tasks (`Q6` magic-bias unpack, `Apple7` `<= 4 KiB` VQ palette + `select` sign flip, GPU-chained speculative verify indirect gate, `3`-stream `mHC + RMSNorm`, `KV8` group-`16` GQA FlashDecoding) scored on **both** **`8 GB Apple M1 Mac mini` (`Apple7`)** and **`24 GB Apple M4 Pro Mac mini` (`Apple9`)** to prove zero cross-generation regression!
   - `3` CPU tasks (`C11` NEON planar unpack, `Safe Rust` `#![forbid(unsafe_code)]` `KV8` group-16 quantizer, `C++20` NEON top-2 logit margin gate) scored via 5-round Palindromic ABBA on **`24 GB Apple M4 Pro Mac mini`** and **`8 GB Apple M1 Mac mini`**.
2. **`val_m4_20` (`20` held-out Metal 4.0 / M5 NAX tasks):** Scored on idle **`128 GB Apple M5 Max`** (`--margin 1.15`) to confirm non-regression + INT8/cooperative-tensor gains.
3. **`cpu_xray_holdout_12` (`12` held-out 5-language CPU tasks):** Scored on idle **`24 GB Apple M4 Pro Mac mini`** to confirm non-regression across `C11`, `Safe Rust`, `C++20`, `Zig`, and `Python`.
4. **`kbench dev40` (`40` held-out Metal 3.1 tasks):** Scored uncontended on **`64 GB Apple M2 Max`** (after `Sushi` shutdown, `--margin 1.1463`) as the shared cross-model anchor benchmark.

---

## 5. Execution Commands (When Current Stage-4 & Stage-Next Runs Complete)

```bash
# 1. Emit & verify 5-suite decontamination + Stage-5 train/val JSONLs for both adapters (offline, $0):
./.venv/bin/python scripts/build_anemll_nax_apple7_trace_and_eval_pack.py \
  --emit --historical-holdout-dir "$HOLDOUT_SUITES_DIR"

./.venv/bin/python scripts/prepare_stage5_anemll_nax_both_adapters.py \
  --preflight-only \
  --historical-holdout-dir "$HOLDOUT_SUITES_DIR" \
  --replay-mistral-jsonl "$STAGE_NEXT_MISTRAL_TRAIN_JSONL" \
  --replay-ds1214-jsonl "$STAGE4_DS1214_TRAIN_JSONL"
```
