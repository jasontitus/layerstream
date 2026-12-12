---
name: layerstream
description: >-
  Plan, launch, monitor, and evaluate larger-than-memory LLM fine-tuning runs on Apple Silicon (MLX)
  and Linux (CUDA) using LayerStream (/Users/jasontitus/experiments/layerstream). Use whenever the
  user asks to train or fine-tune a model larger than RAM/VRAM (such as DeepSeek-V4.1-1017 552B,
  Qwen3.8-Flash-Next 180B, Qwen4-35B-A3B, Qwen3-235B, or Llama-3.3-70B on 64 GB or 128 GB hardware),
  pre-cache frozen non-trained layers, use STQ / EXL3 / GSQ-RCO / MXFP4 / NF4 quants, watch training
  in the LayerStream UI, or evaluate adapters across Sushi, vLLM, llama.cpp, lm-eval, or custom scripts.
---

# LayerStream — Larger-Than-Memory Training & Evaluation Skill

`layerstream` (`/Users/jasontitus/experiments/layerstream`) fine-tunes massive models (`70B–671B`) on `64 GB–128 GB` Apple Silicon Macs (`mlx` + `mlx-lm`) and Linux NVIDIA GPUs (`torch` + `accelerate` `meta`-init + `peft`) by streaming frozen prefix layers `0..K-1` **one layer at a time** into a compact `Block-FP8` / `INT4` / `BF16` single-file `mmap` boundary cache (`.lscache`), keeping only suffix layers `K..N-1` active during training.

For battle-tested recipes (`DeepSeek-V4.1-1017`, `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`) and cross-repo speed/VRAM optimizations, read [recipes-and-optimizations.md](./references/recipes-and-optimizations.md).

---

## Step-by-Step Workflow

### 1. Gather Intent & Run Hardware Fit Plan (`layerstream plan`)
Determine from the user's request (asking briefly only if model or dataset is missing):
- **Model**: HF repo ID, local checkpoint path, or preset (`deepseek-v4.1-1017`, `deepseek-v4.1-stq-1.75bpw`, `qwen3.8-flash-next`, `qwen4-35b-a3b`, `qwen3-235b-a22b`, `llama-3.3-70b`).
- **Training Objective**:
  - `sft` (default: suffix LoRA/QLoRA on `K..N-1`)
  - `looped_sft` (recurrent depth over core layers + horizon-conditioned gated workspace entry + readout guard `--freeze-readout-layers 2..4` + `T=1` KL anchor & Dual Progressive Margin; supports `--lora-rank 0` pure zero-LoRA bridge)
  - `dpo` (paired `chosen`/`rejected` preference optimization with one-time cached reference logprobs)
- **Quantization & Multi-Round Space Efficiency**:
  - `--quant-mode auto` (or `gsq_rco`, `stq_175`, `stq_270`, `exl3`, `mxfp4`, `nf4`, `fp8`, `bf16`)
  - `--cache-dtype fp8` (`1.06 B/elem`, `1.88×` smaller than BF16; use `int4` for `3.2×` smaller or `bf16` for bit-exact, all using overflow-proof `BF16` block scales)
  - **Keep shards by default** (base shards stay in HuggingFace Hub cache and `.lscache` shares `<workspace>/caches/<binding>` across rounds so Round 2+ skips Phase 1 in `0.0s`). Pass `--purge-prefix-shards` (`PURGE_SHARDS=1`) only on low-disk or ephemeral/distributed workers to stage and delete frozen prefix shards per layer.
- **Evaluation Engine**: `builtin` (fast cached NLL + generation diff), `sushi` (Mac STQ), `vllm` (CUDA `FULL_DECODE_ONLY` CUDA Graphs), `llamacpp` (GSQ-RCO GGUF), `openai_http`, `lm_eval`, or `custom_cmd`.

Always verify memory and disk fit before launching:
```bash
uv run --directory /Users/jasontitus/experiments/layerstream layerstream plan \
  --model "<MODEL>" \
  --objective sft \
  --quant-mode auto \
  --cache-dtype fp8
```

### 2. Launch Background Training + Live Observatory UI
Use the helper script [launch_training.py](./scripts/launch_training.py) or the CLI with `--detach` so training runs safely in a supervised worker and the user can watch live SSE progress in **LayerStream Observatory**:

```bash
# 1. Start the detached supervised training run
uv run --directory /Users/jasontitus/experiments/layerstream layerstream train \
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
uv run --directory /Users/jasontitus/experiments/layerstream layerstream ui \
  --workspace "<WORKSPACE_OR_REPO_DIR>" \
  --port 8765 \
  --no-open
```

### 3. Validate Startup & Report to User
Immediately after launching, run `status` to confirm the worker PID is active and pre-caching or training cleanly:
```bash
uv run --directory /Users/jasontitus/experiments/layerstream layerstream status "<RUN_DIR>"
```
Give the user:
1. The live dashboard URL (`http://127.0.0.1:8765`),
2. The planned boundary layer `K`, active memory peak vs full BF16 size, and disk cache compression ratio,
3. How to safely pause/resume or switch evaluation engines.

### 4. Lifecycle Management & Multi-Engine Evaluation
- **Safe Stop (finishes current step + atomic checkpoint)**:
  `uv run --directory /Users/jasontitus/experiments/layerstream layerstream stop "<RUN_DIR>"`
- **Exact Resume (verifies structural config parity)**:
  `uv run --directory /Users/jasontitus/experiments/layerstream layerstream resume "<RUN_DIR>" --steps 200 --detach`
- **Evaluate with External Engines (`sushi`, `vllm`, `llamacpp`, `lm_eval`, `custom_cmd`)**:
  `uv run --directory /Users/jasontitus/experiments/layerstream layerstream eval "<RUN_DIR>" --engine vllm --server-url http://127.0.0.1:8000/v1`
- **Inspect or Garbage-Collect Boundary Caches**:
  `uv run --directory /Users/jasontitus/experiments/layerstream layerstream cache list "<WORKSPACE_DIR>"`
  `uv run --directory /Users/jasontitus/experiments/layerstream layerstream cache purge "<CACHE_DIR>"`
