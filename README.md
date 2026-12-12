# LayerStream

**Fine-tune models larger than device memory (`70B–671B`, including `DeepSeek-V4.1-Flash-1017 552B`, `Qwen3.8-Flash-Next 180B`, `Qwen4-35B-A3B`, `Qwen3-235B`, and `Llama-3.3-70B`) on `64 GB–128 GB` Apple Silicon Macs (`MLX`) and Linux NVIDIA GPUs (`CUDA`)** through space-efficient frozen-prefix pre-caching, ultra-low-bit quantization (`GSQ-RCO`, `STQ`, `EXL3`, `MXFP4`, `NF4`), a live Web Observatory UI, an Antigravity agent skill, and pluggable multi-engine evaluation (`builtin`, `sushi`, `vllm`, `llamacpp`, `openai_http`, `lm_eval`, `custom_cmd`).

---

## Why LayerStream?

1. **Stream Frozen Layers Once, Train Resident Suffix Fast:**
   - **Phase 1 (One-Time Layer-Major Pre-Cache):** Streams `embed_tokens` and frozen prefix layers `0 .. K-1` **one layer at a time** directly from HuggingFace `.safetensors` shard byte offsets (`0` duplicate split files on disk, automatic `POSIX_FADV_DONTNEED` OS page-cache eviction so Docker/RunPod cgroups never OOM, and optional `--purge-prefix-shards` to delete frozen weight shards once cached).
   - **Space-Efficient Single-File Packed Cache (`.lscache`):** Packs unpadded variable-length boundary activations into `mmap` shards using **Group-32 Block-FP8 (`1.06 B/elem`, `~1.9×` smaller than BF16)**, **Block-INT4 (`0.56 B/elem`, `~3.6×` smaller)**, or **Bit-Exact BF16 (`2.0 B/elem`, `0.000e+00` drift)**, backed by an L1 **`StemHostCache`** RAM LRU (`5–8×` faster multi-epoch reads, auto-clamped `<= 96 GB` on macOS UMA).
   - **Phase 2 (Fast Suffix / Recurrent Looped Training):** Layers `0 .. K-1` and offloaded lookup banks (`189 GB` Engram / `51 GB` PLE) stay completely out of RAM/VRAM (`0 GB` on `meta`). Only suffix layers `K .. N-1` + `norm` + `lm_head` run—with **Two-Tier Suffix Pinning** when even the suffix exceeds `64 GB`!

2. **Ultra-Low-Bit Quantization (`GSQ-RCO`, `STQ`, `EXL3`, `MXFP4`, `NF4`):**
   - Built-in **Riemannian/Lagrangian Constrained Bit-Budget Solver (`GSQ-RCO`)** assigns higher bit-widths (`6–8 bit`) to sensitive attention/router/shared-expert projections and `2–3 bit` Gumbel-Softmax refined grids to routed MoE experts / dense FFN blocks to hit an exact `64 GB` or `128 GB` budget (executing natively via mixed-bit `nn.QuantizedLinear` `{2,3,4,6,8}` on Apple Metal!).
   - Also supports **`STQ` (`1.75 / 2.7 bpw` `sushi` Hadamard-128 packs)**, **`EXL3` (`2.0–3.0 bpw` trellis + Hadamard)**, **OCP `MXFP4`**, and **`NF4`**.

3. **Distills Every Hard-Won Speed & Memory Optimization From `DeepSeek-V4.1`, `Qwen3.8-Flash-Next`, and `Qwen4-35B`:**
   - **Detached Per-Chunk Leaf Head + Pre-Backward Reference Eviction (`15–25%` Lower `T=3` Peak VRAM):** Evaluates Pass-0 (`d=1`) and Pass-`T-1` NLL & `(bfloat16, int32)` Top-K logits in `no_grad` and deletes reference hidden states *before* Pass-`T` autograd; skips pure-prompt chunks; avoids `<SliceBackward0>` $O(S^2)$ allocations; clamps `(K+1)`-bucket tail KL; and evaluates **Sequence-Mean Dual Progressive Margin** without easy-token entropy collapse.
   - **`final_states_multi` + `stock_t1_cache` (`2–4×` Faster Validation):** Caches Stock `T=1` validation NLL once at Step 0 and shares the adapted pass chain across `T=2, 3` while measuring true `anchor_only` **`state_gain_t2`**.
   - **Fused BF16 Tensor-Core `lora_addmm` + Dual-Projection Concatenation (`4×` Fewer Eval/Decode Kernels):** Pre-folds `B * (alpha / r)` into `BF16` during eval/decode and exports `fused_pairs_bf16.safetensors` alongside **100% standard HuggingFace `peft/`**, **`mlx_adapter/`**, and **`sushi_adapter/`**.
   - **Horizon-Conditioned `(pass_idx, rem_idx)` Recurrence, Readout Protection, & Zero-LoRA Bridge (`--lora-rank 0`):** Supports `Qwen4-35B` pure zero-LoRA workspace-entry bridges (`~24 MB`), Phase-A `--freeze-lora-steps`, frozen readout guards (`L38..39` / `L40..47`), `--per-doc-ce sqrt`, decoupled prime-offset RNG streams (safe at `seed=0`), independent `sup`/`ret` cursors, and `--pass-tokens` micro-batching.

---

## Installation

### Apple Silicon Mac (`macOS arm64`, installs `mlx` + `mlx-lm` automatically)
```bash
cd /Users/jasontitus/experiments/layerstream
uv sync
```

### Linux NVIDIA CUDA (installs `torch`, `transformers`, `accelerate`, `peft` automatically)
```bash
uv sync --extra cuda
```

*(To install both MLX and PyTorch on macOS for cross-backend testing: `uv sync --extra torch`.)*

---

## Quickstart

### 1. Launch the Live Web Studio (**LayerStream Observatory**)
```bash
uv run layerstream ui --port 8765
```
Open `http://127.0.0.1:8765` to simulate `64 GB` vs `128 GB` memory plans across flagship presets, inspect dataset token supervision boundaries, launch background jobs, watch real-time SSE loss/validation/throughput charts, garbage-collect caches, and trigger multi-engine evaluations.

### 2. Check Fit & Memory Plan From CLI (`64 GB` or `128 GB`)
```bash
# Plan DeepSeek-V4.1-Flash-1017 (552B MoE) on a 64 GB machine:
uv run layerstream plan --model deepseek-v4.1-1017 --target-memory-gb 64 --quant-mode gsq_rco --cache-dtype fp8

# Plan Looped-Depth DeepSeek-V4.1 STQ-1.75bpw on a 128 GB Mac:
uv run layerstream plan --model deepseek-v4.1-stq-1.75bpw --target-memory-gb 128 --objective looped_sft
```

### 3. Train, Safe-Stop, Resume & Evaluate Across Engines
```bash
# Train suffix LoRA SFT (auto-plans boundary layer K and quant mode)
uv run layerstream train \
  --model Qwen/Qwen3-32B \
  --data examples/train.jsonl \
  --output runs/qwen3-pilot \
  --objective sft \
  --cache-dtype fp8 \
  --steps 100 \
  --detach

# Check live progress or request a graceful post-step checkpoint & stop
uv run layerstream status runs/qwen3-pilot
uv run layerstream stop runs/qwen3-pilot
uv run layerstream resume runs/qwen3-pilot --steps 200 --detach

# Evaluate the exported adapter with Sushi, vLLM (FULL_DECODE_ONLY CUDA Graphs), llama.cpp, or lm-eval
uv run layerstream eval runs/qwen3-pilot --engine builtin
uv run layerstream eval runs/qwen3-pilot --engine vllm --server-url http://127.0.0.1:8000/v1
uv run layerstream eval runs/qwen3-pilot --engine sushi --server-url http://127.0.0.1:8000/v1
```

---

## Antigravity Agent Skill

LayerStream includes a ready-to-use agent skill in [`.agents/skills/layerstream/SKILL.md`](.agents/skills/layerstream/SKILL.md) (also installed globally at `~/.agents/skills/layerstream/SKILL.md`). Ask your agent in natural language:
> *"Start training DeepSeek-V4.1-1017 on `my_traces.jsonl` for a 64 GB budget using looped SFT, open the LayerStream UI so I can watch it, and evaluate with Sushi."*
