# LayerStream

**Fine-tune models larger than device memory (`26B–975B`, including `DeepSeek-V4.1-Flash-1017 552B`, `Qwen4-35B-A3B`, `Inkling-975B`, `Inkling-2-Mini`, `Qwen3.8-Flash-Next 180B`, and `Llama-3.3-70B`) on `24 GB–128 GB` Apple Silicon Macs (`MLX`) and Linux NVIDIA GPUs (`CUDA`)** through space-efficient frozen-prefix pre-caching, ultra-low-bit quantization (`GSQ-RCO`, `STQ`, `EXL3`, `MXFP4`, `NF4`), a live Web Observatory UI, an Antigravity agent skill, and pluggable multi-engine evaluation (`builtin`, `sushi`, `vllm`, `llamacpp`, `openai_http`, `lm_eval`, `custom_cmd`).

---

## Copy-Paste One-Liners (Start Training + Open Live UI Immediately)

> **Prerequisites:** Logged into `gh` (`gh auth login`) or SSH/HTTPS access to `jasontitus/layerstream`. `quickstart.sh` auto-installs `uv` if needed, syncs `.venv`, installs the `~/.agents/skills/layerstream` Antigravity skill, runs the hardware fit planner, starts detached training, and opens **LayerStream Observatory** at `http://127.0.0.1:8765`.

### 1. Instant 60-Second Smoke Run + Live UI (Works on Any `24 GB+` M5 MacBook or Linux GPU)
```bash
gh repo clone jasontitus/layerstream && cd layerstream && ./scripts/quickstart.sh
```

### 2. `24 GB` M5 MacBook — Fine-Tune Oversized Models (`Inkling-2-Mini 26B`, `Qwen4-35B-A3B`, `Llama-3.3-70B`, or `DeepSeek-V4.1`)
`PURGE_SHARDS=1` enables **incremental per-layer shard eviction** (deletes each `4–7 GB` frozen prefix `.safetensors` shard immediately after its layer streams into the `Block-FP8` boundary cache, keeping peak laptop SSD usage tiny):

```bash
# Qwen4-35B-A3B Looped-Depth SFT (~15.0 GB active on a 24 GB M5 MacBook):
gh repo clone jasontitus/layerstream && cd layerstream && \
  MODEL="Qwen/Qwen4-35B-A3B-FP8" DATA="examples/sft_sample.jsonl" OBJECTIVE="looped_sft" PURGE_SHARDS=1 STEPS=100 ./scripts/quickstart.sh

# Llama-3.3-70B Suffix LoRA SFT via GSQ-RCO 2.25-bpw (~13.7 GB active on a 24 GB M5 MacBook):
MODEL="meta-llama/Llama-3.3-70B-Instruct" DATA="/path/to/data.jsonl" PURGE_SHARDS=1 STEPS=100 ./scripts/quickstart.sh

# DeepSeek-V4.1-Flash-1017 (552B) Top-4 Coda SFT (K=36..39, ~16.3-17.7 GB active on a 24 GB M5 MacBook):
MODEL="beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw" DATA="/path/to/data.jsonl" PURGE_SHARDS=1 STEPS=100 ./scripts/quickstart.sh
```

### 3. `64 GB / 128 GB` Mac or Linux NVIDIA CUDA (`RTX PRO 6000 / H100 / H200`)
```bash
# Linux CUDA one-liner (auto-installs CUDA PyTorch + PEFT + Accelerate):
git clone https://github.com/jasontitus/layerstream.git && cd layerstream && \
  MODEL="deepseek-ai/DeepSeek-V4.1-Flash-1017" DATA="/path/to/traces.jsonl" STEPS=300 NO_BROWSER=1 ./scripts/quickstart.sh
```

---

## How the `24 GB` M5 MacBook Flow Works Step-by-Step

On a **`24 GB` Unified Memory M5 MacBook** (`~4.0 GB` reserved for macOS/WindowServer, **`~20.0 GB` usable compute memory** + `512 MiB` tight Metal buffer cache ceiling):

1. **Auto-Plan (`layerstream plan`):** Detects `24 GB` Unified Memory + free SSD space, picks the optimal quantization (`MXFP4 4.25-bpw` for `26B–35B` MoEs, `GSQ-RCO 2.25-bpw` or `STQ-1.75bpw` for `70B–975B`), and chooses boundary layer `K` so Phase 2 stays safely within **`12.7–18.3 GB`** (zero macOS SSD swap!).
2. **Incremental Shard-Streamed Pre-Cache (`layers 0 .. K-1`):**
   - Fetches **1 `.safetensors` shard at a time**, loads **1 frozen layer (`1.0–4.4 GB` peak RAM)** onto the M5 GPU, advances the dataset's hidden states, frees the layer (`mx.clear_cache()`), and—with `--purge-prefix-shards`—**immediately deletes the completed frozen shard from the laptop SSD** before fetching the next shard.
   - Packs boundary-`K` hidden states into a single `mmap` `.lscache` file in **Group-32 Block-FP8 (`1.06 B/elem`, `1.88×` smaller than BF16)** or **Block-INT4 (`0.625 B/elem`, `3.2×` smaller)**.
3. **Fast Resident Suffix / Looped Training (`layers K .. N-1`):**
   - Keeps `layers 0 .. K-1`, `embed_tokens`, and `20.5–189 GB` PLE/Engram lookup banks at **`0 GB` RAM**.
   - Trains LoRA / QLoRA (or `--lora-rank 0` pure zero-LoRA recurrence bridges) with **256-token chunked Cross-Entropy (`<150 MB` logit memory)** while streaming live loss, validation NLL, `state_gain`, and memory gauges to `http://127.0.0.1:8765`.
4. **Universal Multi-Engine Export & Eval:**
   - Atomically checkpoints every `N` steps (safe pause via `layerstream stop` when closing your laptop lid, exact resume via `layerstream resume`).
   - Exports simultaneously to **HuggingFace `peft/`** (`vLLM`, `Transformers`, `llama.cpp`), **`mlx_adapter/`** (`mlx_lm.generate`, `mlx_lm.server`), and **`sushi_adapter/`** (`sushi serve` + pre-fused BF16 dual-projection LoRA pairs).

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

## Antigravity Agent Skill

Installed automatically by `./scripts/quickstart.sh` into `~/.agents/skills/layerstream/SKILL.md` (source in [`.agents/skills/layerstream/`](.agents/skills/layerstream/)). Once installed, ask your agent from any directory:
> *"Start LayerStream training on `Qwen/Qwen4-35B-A3B-FP8` with `my_data.jsonl`, open the Observatory UI, and evaluate with `sushi`."*
