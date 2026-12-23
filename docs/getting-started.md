# Getting Started With LayerStream

LayerStream lets you fine-tune large language models (`0.5B` up to `552B` MoEs) locally on a single Apple Silicon Mac or single Linux CUDA workstation whose RAM or VRAM is much smaller than the full model checkpoint.

---

## 1. How LayerStream Works (15-Second Mental Model)

Normal LoRA / QLoRA keeps every layer of the model resident in memory during every forward pass. When a checkpoint is `70 GB`–`475 GB`, it either spills into swap or fails to load.

LayerStream splits the model at an automatic **boundary layer `K`**:

```text
┌─────────────────────────────┐      ┌──────────────────────────┐      ┌──────────────────────────────┐
│  1. Frozen Prefix (0..K-1)  │ ───► │ 2. Disk Activation Cache │ ───► │ 3. Trainable Suffix / Loop   │
│  Streamed 1 shard at a time │      │ Compact FP8 / INT4 / BF16│      │ Layers K..N-1 in fast memory │
│  once per dataset, then     │      │ boundary states on SSD   │      │ SFT · Looped SFT · DPO       │
│  evicted from RAM/VRAM      │      │ (reusable across sweeps) │      │ Exports: MLX · PEFT · Sushi  │
└─────────────────────────────┘      └──────────────────────────┘      └──────────────────────────────┘
```

1. **Pre-cache once (`Layers 0 .. K-1`):** Streams frozen early layers one shard at a time, writes compact boundary activations to local SSD, and frees those weights completely.
2. **Train fast (`Layers K .. N-1`):** Keeps only the final suffix (or recurrent middle loop) layers active, training LoRA or recurrent-depth adapters (`SFT`, `Looped SFT`, or `DPO`) at native speed.
3. **Export everywhere:** Writes SHA-256-verified adapters for **MLX (`mlx_lm` / `mlx-serve`)**, **Hugging Face PEFT (`vLLM` / `lm-eval`)**, and **`Sushi`**, plus ready-to-copy serving commands.

---

## 2. Prerequisites & 60-Second Install

- **Python:** `3.11` or `3.12`
- **Supported Platforms:**
  - **macOS (`Apple Silicon M1–M5`):** Uses **MLX** automatically (`8 GB+` RAM for small models; `32–128 GB+` unified memory for `26B`–`552B` models).
  - **Linux (`NVIDIA CUDA` or CPU):** Uses **PyTorch + Transformers + PEFT** automatically.

### Option A: Install with `uv` (Recommended, ~5 seconds)

```bash
# Install uv if needed (https://docs.astral.sh/uv/):
brew install uv   # or: curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/jasontitus/layerstream.git
cd layerstream
uv sync
source .venv/bin/activate
layerstream --help
```

| Optional Extra | Command | When You Need It |
| :--- | :--- | :--- |
| **`inkling`** | `uv sync --extra inkling` | Training `thinkingmachines/Inkling-2-Mini` on macOS (`mlx-vlm`) |
| **`cuda`** | `uv sync --extra cuda` | Linux NVIDIA GPU low-bit / `cut-cross-entropy` acceleration |
| **`eval`** | `uv sync --extra eval` | Running `lm-eval` (`EleutherAI lm-evaluation-harness`) directly |
| **`tracking`** | `uv sync --extra tracking` | Logging metrics to `trackio` |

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

## 3. Three-Minute End-to-End Tutorial (Plan → Train → Verify → Chat)

Run this complete walkthrough on **any `8 GB+` machine**. It uses `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB automatic Hugging Face download) and the bundled `examples/sft_sample.jsonl` dataset (`~0.65 GiB` peak RAM, ~9 seconds total after download):

### Step 1 — Plan Memory Fit & Boundary Layer `K`

```bash
layerstream plan --model Qwen/Qwen2.5-0.5B-Instruct --target-memory-gb 16
```

LayerStream prints every candidate boundary layer `K`, estimated pre-cache peak memory, training peak memory, and SSD cache footprint.

### Step 2 — Train & Compare Before/After Generations

```bash
layerstream train \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --data examples/sft_sample.jsonl \
  --output runs/hello \
  --steps 8 \
  --grad-accum 1 \
  --save-every 4 \
  --max-seq-len 256 \
  --generate-bank
```

*(Prefer YAML configs? Run `layerstream train --config examples/quickstart_sft.yaml` instead.)*

### Step 3 — Inspect Status & Verify Adapter Parity

```bash
layerstream status runs/hello
layerstream verify runs/hello
```

`layerstream verify` checks export SHA-256 digests, reloads the exported adapter cleanly, and confirms validation NLL improved (`1.294 → 0.516`, `-60.1%`).

### Step 4 — Generate With Your Newly Exported Adapter

On Apple Silicon (`mlx_lm` is installed automatically):

```bash
python -m mlx_lm generate \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter-path runs/hello/exported_adapters/mlx_adapter \
  --prompt "Return the HTTP status code for Not Found." \
  --max-tokens 32
```

Or launch a local OpenAI-compatible HTTP server (`mlx_lm.server` on macOS, or `vllm serve` on Linux CUDA — exact commands are also saved in `runs/hello/summary.json` under `exports.launch_commands`):

```bash
python -m mlx_lm server \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter-path runs/hello/exported_adapters/mlx_adapter \
  --port 8000
```

### What's Inside `runs/hello/`
- `run_config.json` & `summary.json` — full reproducible config, phase timings, before/after NLL & sample generations, and ready-to-copy `mlx_lm.server` / `vllm` / `lm_eval` commands
- `metrics.jsonl` — per-step loss, grad norm, tok/s, stem-cache hit rate, and peak memory
- `exported_adapters/mlx_adapter/`, `exported_adapters/peft/`, `exported_adapters/sushi_adapter/` — verified adapter exports

---

## 4. Tour of the Local Web Studio (`layerstream ui`)

Launch the local browser dashboard (bound strictly to loopback `127.0.0.1` by default):

```bash
layerstream ui --port 8765
```

1. **Data:** Drop in CSV, TSV, JSONL, or Markdown documents. Click **Check data** to audit token counts, duplicate prompts, conflicting labels, and `train` / `val` / `test` splits (`80 / 10 / 10` group-aware split by default), then **Save version** under `datasets/<name>/<version>/`.
2. **Auto-tune:** Guided no-code search for short-answer, routing, extraction, or JSON tasks. Pick a local model, map question/answer columns, test learning rates and source ablations (**"Which examples helped?"**), keep your final test set sealed until you pick a winner, and click **Run locally** to serve it ([full Auto-Tune walkthrough](auto-tune.md)).
3. **Dashboard & Performance:** Watch live loss curves, separate prefix-caching vs. training ETAs, unified-memory / GPU allocation, process RSS, and SSD I/O, or click **Stop** for a graceful checkpoint-and-exit.
4. **Evaluations:** Compare two runs or checkpoints side-by-side on the exact same held-out validation bank ([Observatory guide](observatory.md)).

---

## 5. Copy-Paste Recipes for Real Workloads

### Recipe A — Bring Your Own JSONL Data (`SFT`, `<think>` Reasoning, & `DPO`)

LayerStream reads standard UTF-8 JSONL files:

```json
// 1. Prompt + completion (--objective sft)
{"prompt": "Write a Python function returning the square of x.", "completion": "```python\ndef square(x):\n    return x * x\n```"}

// 2. Multi-turn chat with optional <think> reasoning (--objective sft or --objective looped_sft)
{"messages": [{"role": "user", "content": "Compute 17 * 23."}, {"role": "assistant", "reasoning_content": "17*20=340, 17*3=51, sum=391.", "content": "391"}]}

// 3. Preference pairs (--objective dpo)
{"prompt": "Give the capital of Japan concisely.", "chosen": "Tokyo", "rejected": "Maybe Osaka or Kyoto or Tokyo."}
```

Run with an explicit validation set and background worker (`--detach`):

```bash
layerstream train \
  --model Qwen/Qwen2.5-7B-Instruct \
  --data my_train.jsonl \
  --val-data my_val.jsonl \
  --output runs/my_qwen7b \
  --steps 200 \
  --lr 1e-4 \
  --lora-rank 16 \
  --detach

# Monitor or gracefully pause/resume at any time:
layerstream status runs/my_qwen7b
layerstream stop   runs/my_qwen7b
layerstream resume runs/my_qwen7b --steps 300 --detach
```

### Recipe B — Fast Multi-Run Sweeps By Reusing One Prefix Cache

Pre-compute frozen prefix activations **once** (`--cache-only`), then run multiple learning-rate, rank, or data-mix trials in seconds/minutes (`--require-cache`) without ever reloading frozen early layers:

```bash
# 1. Build the frozen prefix cache once
layerstream train \
  --model Qwen/Qwen2.5-7B-Instruct \
  --data pool.jsonl --val-data val.jsonl \
  --boundary-layer 20 \
  --cache-dir caches/qwen7b_b20 \
  --output runs/cache_build \
  --cache-only

# 2. Run instant cached trials across learning rates or ranks
for lr in 5e-5 1e-4 2e-4; do
  layerstream train \
    --model Qwen/Qwen2.5-7B-Instruct \
    --data pool.jsonl --val-data val.jsonl \
    --boundary-layer 20 \
    --cache-dir caches/qwen7b_b20 --require-cache \
    --lr "$lr" --steps 150 \
    --output "runs/sweep_lr_${lr}"
done
```

Or let `layerstream search` run layer, learning-rate, and source-ablation tournaments automatically using generated validation answers ([automatic search guide](automatic-search.md)).

### Recipe C — Fine-Tune `35B`–`95B` `Sushi` Low-Bit Packs on a `32–64 GB` Mac

Install [`Sushi`](https://github.com/beamivalice/sushi) (`brew install beamivalice/tap/sushi`), pull a `Qwen4-35B-A3B` pack, and run `practice` or `train`:

```bash
brew install beamivalice/tap/sushi
sushi pull beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw

model="$HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
layerstream plan --model "$model" --target-memory-gb 24 --check-files
layerstream practice --model "$model" --output runs/qwen4_demo --rank 8 --max-seq-len 96
```

See [Single-Machine Comparison](single-machine.md), [Local Serving](local-serving.md), and [Mistral-5 (`95B-A7B`) Metal Acceleration](mistral5-metal-xray-acceleration.md) (including `--export-sushi-fold` zero-overhead trunk folding).

### Recipe D — Fine-Tune `552B` `DeepSeek-V4.1-Flash-1214` (`STQ-2.7bpw`) on a `128 GB+` Mac

Pair LayerStream with [`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) (`PYTHONPATH=../mlx-stq-trainer/src`) to pre-cache boundary-20 (`L00–19` + `200 GB` Engram tables) once on disk and train either single-pass `T=1` (`--control`) or `T=2/3` recurrent looped adapters (`L24–35` core + `L36–39` coda) in `~52–83 GiB` unified memory. Full step-by-step commands: **[DeepSeek-1214 Guide](deepseek-1214.md)** and **[Looped 1214 Technical Post](blog/03-looped-deepseek-v41-1214.md)**.

### Recipe E — Linux + NVIDIA CUDA Larger-Than-VRAM Training (`70B+` on `24–80 GB` VRAM)

```bash
uv sync --extra cuda
source .venv/bin/activate

layerstream plan --model unsloth/Llama-3.3-70B-Instruct --backend torch --target-memory-gb 24 --quant-mode gsq_rco
layerstream train \
  --model unsloth/Llama-3.3-70B-Instruct \
  --backend torch \
  --quant-mode gsq_rco \
  --target-memory-gb 24 \
  --data my_train.jsonl \
  --output runs/llama70b_24gb \
  --steps 200
```

See [Linux & CUDA Guide](linux-cuda.md) and [RunPod Multi-GPU `vLLM` Evaluation Runbook](runpod_vllm_eval_runbook.md).

### Recipe F — Zero-Extra-FLOP LoRA Eigen-SWA & Rank-Gauge Teleportation

Add `--eigen-swa` (rank-gauge-invariant curvature-conditioned weight averaging over `AdamW`'s second-moment state, safety-gated on held-out validation loss) and `--rank-teleport` (periodic exact `Δ(A @ B) = 0` LoRA factor conditioning with covariant `AdamW` moment transport, adapted from [`fermionresearch/eigen-swa`](https://github.com/fermionresearch/eigen-swa)):

```bash
layerstream train \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --data my_train.jsonl \
  --val-data my_val.jsonl \
  --output runs/qwen_eswa \
  --steps 100 \
  --eigen-swa \
  --rank-teleport
```

---

## 6. Troubleshooting & FAQ

- **How do I reduce memory usage further?**
  1. Run `layerstream plan --model <MODEL> --target-memory-gb <GB>` and pick a higher `--boundary-layer K` (fewer active suffix layers in memory).
  2. Lower `--max-seq-len`, `--pass-tokens` (e.g., `--pass-tokens 8192`), or `--lora-rank` (`8` instead of `16`).
- **How do I inspect or reclaim disk space used by activation caches?**
  - Run `layerstream cache list .` to inspect cache directories and byte sizes, and `layerstream cache purge <CACHE_DIR>` to delete old caches cleanly.
  - When SSD space is tight on a local copy of a huge checkpoint, `--purge-prefix-shards` deletes local frozen prefix shards right after they finish caching (it automatically refuses to touch your shared global `~/.cache/huggingface/hub`).
- **How do I run the unit test suite?**
  ```bash
  uv run pytest
  uv run ruff check src tests
  ```
