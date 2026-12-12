# LayerStream

**Fine-tune models larger than device memory (`26B–975B`, including `DeepSeek-V4.1-Flash-1017 552B`, `Qwen4-35B-A3B`, `Inkling-975B`, `Inkling-2-Mini`, `Qwen3.8-Flash-Next 180B`, and `Llama-3.3-70B`) on `24 GB–128 GB` Apple Silicon Macs (`MLX`) and Linux NVIDIA GPUs (`CUDA`)** through space-efficient frozen-prefix pre-caching, ultra-low-bit quantization (`GSQ-RCO`, `STQ`, `EXL3`, `MXFP4`, `NF4`, `FP8`), a live Web Observatory UI, an Antigravity agent skill, and pluggable multi-engine evaluation (`builtin`, `sushi`, `vllm`, `llamacpp`, `openai_http`, `lm_eval`, `custom_cmd`).

---

## Copy-Paste One-Liners (Start Training + Open Live UI Immediately)

> **Multi-Round Ready by Default:** Base `.safetensors` shards stay cached in your shared HuggingFace Hub cache and frozen-prefix activations (`.lscache`) automatically share `./caches/<model>_K<k>_<dtype>_<hash>/` across runs—so **Round 2+ skips Phase 1 pre-caching in `0.0s`** (or pre-caches only newly added dataset rows). Set `PURGE_SHARDS=1` (`--purge-prefix-shards`) on ephemeral or distributed nodes when you want frozen prefix shards deleted from an isolated staging folder as each layer finishes streaming.

### 1. Instant 30-Second Smoke Run + Live UI (Works on Any `24 GB+` M5 MacBook or Linux GPU)
```bash
gh repo clone jasontitus/layerstream && cd layerstream && ./scripts/quickstart.sh
```

### 2. `24 GB` M5 MacBook — Fine-Tune Oversized Models Across Multiple Rounds
```bash
# Qwen4-35B-A3B Looped-Depth SFT (~15.0 GB active on a 24 GB M5 MacBook):
gh repo clone jasontitus/layerstream && cd layerstream && \
  MODEL="Qwen/Qwen4-35B-A3B-FP8" DATA="examples/sft_sample.jsonl" OBJECTIVE="looped_sft" STEPS=100 ./scripts/quickstart.sh

# Round 2 on the same machine (reuses shards + ./caches/* in 0.0s, jumps straight to Phase 2 training!):
MODEL="Qwen/Qwen4-35B-A3B-FP8" DATA="/path/to/round2.jsonl" OBJECTIVE="looped_sft" STEPS=300 ./scripts/quickstart.sh

# Llama-3.3-70B Suffix LoRA SFT via GSQ-RCO 2.25-bpw (~13.7 GB active on a 24 GB M5 MacBook):
MODEL="meta-llama/Llama-3.3-70B-Instruct" DATA="/path/to/data.jsonl" STEPS=100 ./scripts/quickstart.sh

# DeepSeek-V4.1-Flash-1017 (552B) Top-4 Coda SFT (K=36..39, ~16.3-17.7 GB active on a 24 GB M5 MacBook):
MODEL="beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw" DATA="/path/to/data.jsonl" STEPS=100 ./scripts/quickstart.sh
```

### 3. `64 GB / 128 GB` Mac, Linux NVIDIA CUDA, or Ephemeral Distributed Workers
```bash
# Linux CUDA one-liner:
git clone https://github.com/jasontitus/layerstream.git && cd layerstream && \
  MODEL="deepseek-ai/DeepSeek-V4.1-Flash-1017" DATA="/path/to/traces.jsonl" STEPS=300 NO_BROWSER=1 ./scripts/quickstart.sh

# Optional ephemeral / distributed low-disk mode (stages & deletes frozen prefix shards per layer):
PURGE_SHARDS=1 MODEL="meta-llama/Llama-3.3-70B-Instruct" DATA="/path/to/data.jsonl" STEPS=200 NO_BROWSER=1 ./scripts/quickstart.sh
```

---

## How Peak RAM Stays Tight on a `24 GB` M5 MacBook

On a **`24 GB` Unified Memory M5 MacBook** (`~4.0 GB` reserved for macOS/WindowServer, **`~20.0 GB` usable compute memory** + `512 MiB` Metal buffer cache cap):

1. **Zero Full-Layer `float32` Spikes & Single-Layer Factory:**
   - Streams `.safetensors` **one tensor / expert projection at a time** in 2-byte `BF16` or pre-packed `U32` / `FP8` / `STQ` (`fcntl(F_NOCACHE)` bypasses macOS Unified Buffer Cache fill; `POSIX_FADV_DONTNEED` on Linux) and instantiates **1 `DecoderLayer`** at a time instead of an `N`-layer full-model skeleton.
   - Quantizes **both** standard `nn.Linear` and MoE `SwitchLinear` (`QuantizedSwitchLinear` on Metal; bit-packed `TorchPackedQuantLinear` on PyTorch) across `{2, 3, 4, 6, 8}` bits via `GSQ-RCO`.
2. **Shared Overflow-Proof Packed Cache (`.lscache`):**
   - Stores boundary-`K` hidden states (2D `[S, D]` or 3D `[S, HC, D]`) in single-file `mmap` packs using **Group-32 Block-FP8 (`1.06 B/elem`, `1.88×` smaller than BF16)** or **Block-INT4 (`0.625 B/elem`, `3.2×` smaller)** with overflow-proof `BF16` (`±3.4e38`) scales/zeros and a `BF16` L1 `StemHostCache`.
3. **Checkpointed Suffix & Looped-Depth Training (`layers K .. N-1`):**
   - Per-block activation checkpointing (`mlx.nn.checkpoint` on Apple Silicon; `torch.utils.checkpoint` + autograd-safe two-tier `meta` eviction on PyTorch) plus **256-token chunked Cross-Entropy (`<150 MB` logit memory)**.
   - Full `sft`, `looped_sft` (Horizon-Conditioned `(pass_idx, rem_idx)` `WorkspaceEntry`, `--lora-rank 0` pure zero-LoRA bridges, `state_gain`), and `dpo` parity across both MLX and PyTorch, with CSRF-authenticated live telemetry at `http://127.0.0.1:8765`.
4. **Exact Optimizer Resume & Multi-Engine Export:**
   - Checkpoints persist trainable weights + `AdamW` moment states (`--resume` without loss spikes) and export simultaneously to **`peft/`**, **`mlx_adapter/`**, and **`sushi_adapter/`** (+ fused BF16 LoRA pairs).

---

## `24 GB` M5 MacBook vs `64 GB` vs `128 GB` Memory Matrix

| Model (`BF16` Full Size) | **`24 GB` M5 MacBook** *(Usable `20.0 GB`)* | **`64 GB` Mac** *(Usable `53.8 GB`)* | **`128 GB` Mac / `96G` CUDA** |
| :--- | :--- | :--- | :--- |
| **`Inkling-2-Mini` (`26.4B` MoE, `24`L)** | `K=12` (`12`L `MXFP4`) · **P1 `1.1G` / P2 `13.0G`** | `K=6` (`18`L resident) · **P2 `28.4G`** | All `18`L + L1 cache · **`39.6G` (`7.6G` CUDA)** |
| **`Qwen4-35B-A3B` (`35B`+`20.5B` PLE, `40`L)** | `K=20` (`20`L `MXFP4` Looped) · **P1 `1.0G` / P2 `15.0G`** | `K=12..20` (`20–28`L) · **P2 `31.0G`** | `K=12..20` · **`44.4G` (`12.9G` CUDA)** |
| **`Llama-3.3-70B` (`70B` Dense, `80`L)** | `K=54` (`26`L `RCO 2.25`) · **P1 `1.5G` / P2 `13.7G`** | `K=40` (`40`L `4-bit`) · **P2 `36.2G`** | `K=20` (`60`L `4-bit`) · **`54.0G`** |
| **`DeepSeek-V4.1-1017` (`552B` MoE, `40`L)** | `K=36` (`4`L Coda `STQ`/`RCO`) · **P1 `3.6G` / P2 `16.3–17.7G`** | `K=30` (`10`L `RCO`) · **P2 `45.5G`** | `K=20` (`20`L `STQ`) · **`85.2G` (`56.9G` CUDA)** |
| **`Inkling-975B` (`975B` MoE, `66`L)** | `K=62` (`4`L `RCO 2.25`) · **P1 `4.4G` / P2 `18.3G`** | `K=58` (`8`L `RCO`) · **P2 `42.3G`** | `K=58` (`8`L `MXFP4`) · **`81.6G` (`60.3G` CUDA)** |

---

## Core CLI Reference

```bash
uv run layerstream plan   --model <MODEL> [--target-memory-gb 24] [--purge-prefix-shards]
uv run layerstream train  --model <MODEL> --data <DATA> --output runs/exp1 [--objective sft|looped_sft|dpo] [--detach]
uv run layerstream status [runs/exp1]
uv run layerstream stop   runs/exp1
uv run layerstream resume runs/exp1 [--steps 200] [--detach]
uv run layerstream eval   runs/exp1 --engine builtin|sushi|vllm|llamacpp|openai_http|lm_eval|custom_cmd
uv run layerstream cache  list|purge [path]
uv run layerstream ui     --port 8765
```
