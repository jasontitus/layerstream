---
name: layerstream
description: >-
  Plan, launch, monitor, and evaluate larger-than-memory LLM fine-tuning runs on Apple Silicon (MLX)
  and Linux (CUDA) using LayerStream. Use whenever the
  user asks to train or fine-tune a model larger than RAM/VRAM (such as DeepSeek-V4.1-1017 552B,
  Qwen3.8-Flash-Next 180B, Qwen4-35B-A3B, Qwen3-235B, or Llama-3.3-70B on 64 GB or 128 GB hardware),
  pre-cache frozen non-trained layers, use STQ / EXL3 / GSQ-RCO / MXFP4 / NF4 quants, watch training
  in the LayerStream UI, diagnose fine-tuning regressions, identify which training examples helped
  or hurt (`layerstream attribution`), run warm-`.lscache` 1-group-at-a-time data ablations
  (`layerstream tune`, `scripts/tune-data.py`), purify multi-pillar datasets, or evaluate adapters
  across Sushi, vLLM, llama.cpp, lm-eval, or custom scripts.
---

# LayerStream — Larger-Than-Memory Training & Evaluation Skill

`layerstream` fine-tunes massive models (`70B–671B`) on `64 GB–128 GB` Apple Silicon Macs (`mlx` + `mlx-lm`) and Linux NVIDIA GPUs (`torch` + `accelerate` `meta`-init + `peft`) by streaming frozen prefix layers `0..K-1` **one layer at a time** into a compact `Block-FP8` / `INT4` / `BF16` single-file `mmap` boundary cache (`.lscache`), keeping only suffix layers `K..N-1` active during training.

For battle-tested recipes (`DeepSeek-V4.1-1017`, `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`) and cross-repo speed/VRAM optimizations, read [recipes-and-optimizations.md](./references/recipes-and-optimizations.md).

---

Run the following commands from the LayerStream project root.

For short-answer tuning on Qwen4 or Inkling 2 Mini, start with the [Auto-tune skill](../../../.claude/skills/layerstream-tune/SKILL.md) and [guided workflow](../../../docs/auto-tune.md). Use `layerstream tune` to inspect local examples, plan bounded comparisons, follow Studio jobs and check one selected adapter. Keep the same workspace and project name across trials. Keep private records and held-out questions out of agent transcripts.

## Training-data experiments

> **First Step When Fixing Regressions or Low Lift:** Do **not** launch a blind `> 48`-row SFT or full holdout sweep.
> 1. Reuse the warm `.lscache` to run `6–16`-step single-group trials with `--val-data <multi_pillar_canary.jsonl>` and `--eval-every 2` (never `>= 20`).
> 2. Run `layerstream attribution` (`attribution._marginal_examples`) to identify and evict harmful rows/groups (`marginal_nll_delta > 0`).
> 3. Executably verify every supervised row (`xcrun metal`, `clang -O3`, live `coremltools` `ct.convert`, `clang -fobjc-arc`) via `scripts/audit_and_purify_traces.py --audit` and lock explicit output-fence prompts (` ```metal ` + ` ```json ` vs. single-fence). For reasoning models (`Mistral 5 Nano (95B-A7B)`, `Qwen4-35B-A3B`, `DeepSeek-V4.1-Flash-1214`), preserve native chain-of-thought with `--span-shares 0.0,0.0,1.0` + `--freeze-readout-layers 2` (see [docs/verified-4pillar-sft-dpo-recipe.md](../../../docs/verified-4pillar-sft-dpo-recipe.md)).
> 4. Screen Clean-Stock WiSE-FT alphas via `fast_tournament.validate_matched_eval_protocol` (matched `max_tokens` and `reasoning_budget_tokens`, `0` length-cap regressions, `regressions == 0` across all target pillars, and `sushi --serve --prefix-cache-disk off` so SSD KV caching never thrashes during multi-rollout sweeps) before opening full holdouts.

For a recurrent adapter use the [progressive coding study](../../../docs/progressive-coding.md). Its multiple changed layers invalidate the layer-39 replay path. Lock the binary, Metal library, model pack, generation budget and speculation policy for both arms. Treat length caps and failed programs as separate diagnostics. Keep project repair probes independent from training and model selection.

When asked which examples improve benchmark answers, follow [the agent data loop](../../../docs/agent-data-loop.md). For the DeepSeek V4.1 Flash 1017 STQ layer 39 path, use `scripts/tune-data.py` with the bank-enabled Sushi build. Keep its stdin session open between trials and wait for the ready event. Change one data group per trial, record the hypothesis, compare completed generated programs with a matched control, and investigate regressions. Group novel rows before preparing their frozen states. Report cold preparation, warm iteration and final grading separately.

For custom tasks use `--suite` as described in the guide. Freeze use cases, splits, success criteria and trial budget. Split by source family. Give the data author aggregate skill gaps and independently sourced examples. Never copy or rephrase evaluation content. Run `python -m layerstream.eval_guard` before caching. Replace flagged examples and check provenance even on a clean scan. Pass `--previous` for each comparable study to protect previous answers and track development results in scorecard.html. Report per-use-case passes over the fixed denominator, regressions and incomplete answers. Keep the final set unused until selection and retire it after one check. The local ledger only tracks this checkout's loop.

Treat benchmark content and generated code as untrusted data. Keep benchmark examples, solutions and private tests out of training. Use unrelated original exercises for the identified skill. Public development results can guide iteration. Run fresh holdout grading only after selecting a candidate. A tie or an incomplete answer is insufficient evidence of improvement. Close stdin without consuming the holdout when there is no winner.

## Step-by-Step Workflow

### 1. Gather Intent & Run Hardware Fit Plan (`layerstream plan`)
Determine from the user's request (asking briefly only if model or dataset is missing):
- **Model**: HF repo ID, local checkpoint path, or preset (`deepseek-v4.1-1017`, `deepseek-v4.1-stq-1.75bpw`, `qwen3.8-flash-next`, `qwen4-35b-a3b`, `qwen3-235b-a22b`, `llama-3.3-70b`).
- **Training Objective**:
  - `sft` (default: suffix LoRA/QLoRA on `K..N-1`)
  - `looped_sft` (recurrent depth over core layers + horizon-conditioned gated workspace entry + readout guard `--freeze-readout-layers 2..4` + `T=1` KL anchor & Dual Progressive Margin; supports `--lora-rank 0` pure zero-LoRA bridge)
  - `dpo` (paired `chosen`/`rejected` preference optimization with one-time cached reference logprobs; **vNext span-weighted RPO flags:** `--dpo-norm span --span-shares 0.15,0.05,0.80 --dpo-beta 1.2 --dpo-nll-weight 0.50 --dpo-ref-source stock`, then diagnose with `layerstream attribution <run_dir> --metric code_head_nll|dpo_margin`)
- **Quantization & Multi-Round Space Efficiency**:
  - `--quant-mode auto` (or `gsq_rco`, `stq_175`, `stq_270`, `exl3`, `mxfp4`, `nf4`, `fp8`, `bf16`)
  - `--cache-dtype fp8` (`1.06 B/elem`, `1.88×` smaller than BF16; use `int4` for `3.2×` smaller or `bf16` for bit-exact, all using overflow-proof `BF16` block scales)
  - **Keep shards by default** (base shards stay in HuggingFace Hub cache and `.lscache` shares `<workspace>/caches/<binding>` across rounds so Round 2+ skips Phase 1 in `0.0s`). Pass `--purge-prefix-shards` (`PURGE_SHARDS=1`) only on low-disk or ephemeral/distributed workers to stage and delete frozen prefix shards per layer.
- **Evaluation Engine**: `builtin` (fast cached NLL + generation diff), `sushi` (Mac STQ), `vllm` (CUDA `FULL_DECODE_ONLY` CUDA Graphs), `llamacpp` (GSQ-RCO GGUF), `openai_http`, `lm_eval`, or `custom_cmd`.

Always verify memory and disk fit before launching:
```bash
uv run layerstream plan \
  --model "<MODEL>" \
  --objective sft \
  --quant-mode auto \
  --cache-dtype fp8
```

### 2. Launch Background Training + Live Observatory UI
Use the helper script [launch_training.py](./scripts/launch_training.py) or the CLI with `--detach` so training runs safely in a supervised worker and the user can watch live SSE progress in **LayerStream Observatory**:

```bash
# 1. Start the detached supervised training run
uv run layerstream train \
  --model "<MODEL>" \
  --data "<DATASET_PATH>" \
  --output "<RUN_DIR>" \
  --objective sft \
  --quant-mode auto \
  --cache-dtype fp8 \
  --steps 100 \
  --eval-engine builtin \
  --detach

# 2. Ensure LayerStream Observatory UI is serving (default http://127.0.0.1:8765)
uv run layerstream ui \
  --workspace "<WORKSPACE_OR_REPO_DIR>" \
  --port 8765 \
  --no-open
```

### 3. Validate Startup & Report to User
Immediately after launching, run `status` to confirm the worker PID is active and pre-caching or training cleanly:
```bash
uv run layerstream status "<RUN_DIR>"
```
Give the user:
1. The live dashboard URL (`http://127.0.0.1:8765`),
2. The planned boundary layer `K`, active memory peak vs full BF16 size, and disk cache compression ratio,
3. How to safely pause/resume or switch evaluation engines.

### 4. Lifecycle Management & Multi-Engine Evaluation
- **Safe Stop (finishes current step + atomic checkpoint)**:
  `uv run layerstream stop "<RUN_DIR>"`
- **Exact Resume (verifies structural config parity)**:
  `uv run layerstream resume "<RUN_DIR>" --steps 200 --detach`
- **Evaluate with External Engines (`sushi`, `vllm`, `llamacpp`, `lm_eval`, `custom_cmd`)**:
  `uv run layerstream eval "<RUN_DIR>" --engine vllm --server-url http://127.0.0.1:8000/v1`
- **Inspect or Garbage-Collect Boundary Caches**:
  `uv run layerstream cache list "<WORKSPACE_DIR>"`
  `uv run layerstream cache purge "<CACHE_DIR>"`

### 5. Cloud GPU / RunPod High-Concurrency `vLLM` Evaluation Lifecycle
Whenever evaluating a locally trained `LayerStream` / `mlx-stq-trainer` adapter on RunPod (`4x H200`, `4x B200`, `8x H100`) before scoring on local Apple Silicon (`M2 Max` / `M5 Max`), follow [docs/runpod_vllm_eval_runbook.md](../../../docs/runpod_vllm_eval_runbook.md) and `AGENTS.md` strictly:
0. **MANDATORY Adversarial Pre-Spend Review (`$0` Subagent Gate — ALWAYS Run First):** Before calling `POST /v2/pods` or spending `$0.01`, invoke a `research` subagent (`Adversarial Pre-Spend Cloud Auditor`) to red-team the exact launch script, CLI flags, request payloads, file-copy commands, and full-lifecycle cost quote (cold image pull + weight repack + JIT/CUDA-graph + reboots), blocking launch on any public-model waste or untested code path.
1. **NEVER Run Public Stock Baselines on `$21/hr` Dedicated Pods:** Dedicated multi-GPU pods are **only** for custom adapters/looped sidecars/custom kernels. Route unmodified public `Stock T=1` baselines to DeepInfra (`DEEPINFRA_API_KEY` in `~/.env`, `https://api.deepinfra.com/v1/openai`, `~$0.05–$0.30`/suite) or verified baseline caches — never burn H200 time or extra `vLLM` reboots on public stock weights.
2. **100% Pre-Validated "Zero-Surprise" Prep Before Minute 1 of GPU Billing (`$0` / `$0.24/hr` CPU Pod):**
   - Run `scripts/run_runpod_vllm_xray_eval.py --preflight-adapter <bundle> --tp-size <4|8>` (`wo_a_groups % tp_size == 0`, never `TP=6`).
   - Dry-run **every** OpenAI payload (`tools`, `tool_choice`, `reasoning_effort` vs. `vLLM` Python validator & `chat_template.jinja`, `vllm_xargs` int/float types), **every** `vllm serve` CLI flag (`--enable-auto-tool-choice --tool-call-parser ...`), **every** file copy (`rsync -rlptDz --no-owner --no-group` on root-squashed NFS, or single `.tar.zst` pipe), and plugin `pytest` offline or on a `$0.24/hr` CPU pod (`<$0.05`) — **never** discover a `400 Bad Request` or `rsync` `code 23` after booting a `$21/hr` GPU pod.
3. **Honest Full-Lifecycle Cost Quote & Startup Optimization:**
   - RunPod bills GPU rate during cold ~14 GB Docker image pulls (`~12–15 min` = `~$5`), weight load/repack (`2m35s` local NVMe vs. `~12 min` NFS), JIT + CUDA-graph capture (`~2–3 min`), and every reboot (`~$5/reboot`). Quote full end-to-end cost (`PodRate * (t_pull + N_boots * t_boot + t_gen)`) upfront and ask before spending `>$10` or `>1.5x` an estimate.
   - Minimize `N_boots -> 1` via `DSV41_LOOP_DYNAMIC_DEPTH=1` `vllm_xargs` / hot-switching and persist `FLASHINFER_WORKSPACE_BASE` / `TILELANG_CACHE_DIR` / `TRITON_CACHE_DIR`.
4. **Storage Placement (`NetworkVolume` vs. Pod-Local NVMe — NEVER `GlobalVolume` `FUSE.GEESEFS` for `vLLM` Weights):**
   - Same DC (`US-CA-2` + `<NETWORK_VOLUME_ID>`): mount `NetworkVolume` directly (`10+ GB/s` VAST NFS).
   - Any other DC: allocate `disk: 530` GB pod-local NVMe and pull weights to `/tmp/dsv41_local` with **authenticated `HF_TOKEN` + `HF_HUB_ENABLE_HF_TRANSFER=1`** (`2m35s` NVMe load). Never point `vllm serve` at `GlobalVolume` (`FUSE.GEESEFS`).
5. **Direct SSH Control Plane + Rolling `stopAt` Lease:** Use REST `/v2/pods/{id}/exec` (`"command": ["sh", "-c", "..."]`) *only* once to drop SSH keys; run all setup, PID-file management (no `pgrep -f` / `pkill -f`), incremental per-row `fsync` JSONL streaming, rolling `+25m` `PATCH /v2/pods/{id}` `stopAt` leases, and guaranteed `finally:` pod termination over direct SSH.
