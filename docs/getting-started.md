# Getting Started With LayerStream

LayerStream lets you fine-tune large language models (`0.5B` up to `552B` MoEs) on a machine whose RAM or VRAM is smaller than the full model checkpoint.

Instead of keeping all layers in memory during backpropagation, LayerStream splits the model at a **boundary layer `K`**:
1. **Pre-cache once (`Layers 0 .. K-1`):** Streams the frozen early layers one shard at a time and writes compact (`FP8`, `INT4`, or `BF16`) boundary activations to local SSD.
2. **Train fast (`Layers K .. N-1`):** Loads only the final suffix (or recurrent middle loop) layers into memory, trains LoRA / recurrent-depth adapters (`SFT`, `Looped SFT`, or `DPO`), and never touches the frozen prefix weights again.
3. **Export everywhere:** Saves ready-to-serve adapters for **MLX (`mlx_lm` / `mlx-serve`)**, **Hugging Face PEFT (`vLLM`)**, and **`Sushi`** — verified automatically with `layerstream verify`.

---

## 1. Prerequisites & Installation

- **Python:** `3.11` or `3.12`
- **Hardware:**
  - **macOS (`Apple Silicon M1–M5`):** Uses **MLX** automatically (`8 GB` RAM for small test models; `32–128 GB+` unified memory for `26B`–`552B` models).
  - **Linux (`NVIDIA CUDA` or CPU):** Uses **PyTorch + Transformers + PEFT** automatically.

### Option A: Install with `uv` (Recommended, ~5 seconds)

```bash
# Install uv if you don't have it yet: https://docs.astral.sh/uv/
brew install uv   # or: curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/jasontitus/layerstream.git
cd layerstream
uv sync
source .venv/bin/activate
layerstream --help
```

*(Optional extras: `uv sync --extra inkling` on macOS if training `Inkling-2-Mini`; `uv sync --extra cuda` on Linux CUDA GPUs.)*

### Option B: Install with standard `venv` + `pip`

```bash
git clone https://github.com/jasontitus/layerstream.git
cd layerstream
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
layerstream --help
```

---

## 2. Two-Minute "Hello World" Run (Works on Any `8 GB+` Machine)

Before downloading a `35B` or `552B` model, run this complete 4-step fine-tune on `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB download) using the bundled `examples/sft_sample.jsonl` dataset. It exercises the entire pipeline — planning, frozen-prefix pre-caching, suffix LoRA training, verification, and the web UI — in under 30 seconds:

```bash
# 1. Inspect the automatic boundary-layer & memory plan
layerstream plan --model Qwen/Qwen2.5-0.5B-Instruct --target-memory-gb 16

# 2. Pre-cache frozen prefix layers and train suffix LoRA adapters for 8 steps
layerstream train \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --data examples/sft_sample.jsonl \
  --output runs/hello \
  --steps 8 \
  --grad-accum 1 \
  --save-every 4 \
  --max-seq-len 256

# 3. Check run metrics and verify the exported MLX / PEFT / Sushi adapters
layerstream status runs/hello
layerstream verify runs/hello

# 4. Open the local Observatory & Auto-Tune web UI at http://127.0.0.1:8765
layerstream ui --port 8765
```

What you'll find inside `runs/hello/`:
- `run_config.json` & `summary.json` — exact reproducible config, timings, and ready-to-run `mlx_lm.server` / `vllm` launch commands
- `metrics.jsonl` — per-step loss, tokens/sec, peak memory (`~0.65 GiB`), and validation NLL
- `exported_adapters/mlx_adapter/`, `exported_adapters/peft/`, `exported_adapters/sushi_adapter/` — verified adapter exports with SHA-256 receipts

---

## 3. Bring Your Own Data

LayerStream accepts standard **UTF-8 JSONL** files (as well as CSV/TSV inside `layerstream ui` **Auto-tune**):

### Supervised Fine-Tuning (`--objective sft` or `--objective looped_sft`)

Either `prompt` + `completion`:
```json
{"prompt": "Write a Python function returning the square of x.", "completion": "```python\ndef square(x):\n    return x * x\n```"}
```

Or OpenAI-style multi-turn `messages` (with optional `reasoning_content` for `<think>` models):
```json
{"messages": [{"role": "user", "content": "Compute 17 * 23."}, {"role": "assistant", "reasoning_content": "17*20=340, 17*3=51, 340+51=391.", "content": "391"}]}
```

### Direct Preference Optimization (`--objective dpo`)

```json
{"prompt": "Give the capital of Japan concisely.", "chosen": "Tokyo", "rejected": "It might be Osaka or Kyoto or Tokyo."}
```
Run DPO by passing `--objective dpo --data examples/dpo_sample.jsonl`.

---

## 4. Scaling Up to `35B`–`552B` Models

| Your Hardware | Recommended Models | Peak Training RAM / VRAM | Guide |
| :--- | :--- | :--- | :--- |
| **`16–24 GB` Mac** | `Qwen2.5-7B/14B`, `Inkling-2-Mini` (`26.4B-A3.4B`), `Qwen4-35B-A3B` (short seq + `--purge-prefix-shards`) | `10–20 GiB` | [Single-Machine Guide](single-machine.md) · [Low-Memory Training](low-memory-training.md) |
| **`32–64 GB` Mac** | `Qwen4-35B-A3B` (`Sushi STQ-4bpw` or `MLX 4-bit`), `Mistral-5-Nano` (`95B-A7B` `Sushi`) | `22–48 GiB` | [Local Serving](local-serving.md) · [Mistral-5 Acceleration](mistral5-metal-xray-acceleration.md) |
| **`128 GB+` Mac** | `DeepSeek-V4.1-Flash-1214` (`552B` MoE at `STQ-2.7bpw` — `T=1` SFT or `T=2/3` Looped SFT) | `52–83 GiB` | [DeepSeek-1214 Guide](deepseek-1214.md) · [Looped 1214 Write-Up](blog/03-looped-deepseek-v41-1214.md) |
| **Linux + `24–80 GB` CUDA GPU** | `Llama-3.3-70B`, `Qwen2.5-72B`, `Qwen3-235B` (`--quant-mode gsq_rco` or `nf4`) | `18–64 GiB` | [Linux & CUDA Guide](linux-cuda.md) |

### Helpful Flags for Large Runs
- `--detach`: Run training in a background supervised worker (`layerstream status runs/exp1` to watch progress; `layerstream stop runs/exp1` for a clean checkpoint-and-exit; `layerstream resume runs/exp1` to continue).
- `--cache-only` / `--require-cache`: Pre-compute the frozen prefix cache once, then run multiple fast hyperparameter or data-ablation sweeps against the cached activations without re-loading prefix shards.
- `--purge-prefix-shards`: Delete local copies of frozen prefix shards as soon as they finish caching when SSD space is tight (never touches your global Hugging Face cache).

---

## 5. Running the Test Suite

```bash
uv run pytest
uv run ruff check src tests
```
