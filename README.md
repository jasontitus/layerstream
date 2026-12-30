# LayerStream

**Fine-tune LLMs larger than your machine's RAM or VRAM (`0.5B` to `552B` MoEs) locally on Apple Silicon (`MLX` / `Sushi STQ`) and Linux (`PyTorch` / `CUDA`).**

LayerStream splits a model at a boundary layer `K`, runs the frozen early layers (`0 .. K-1`) **once** per dataset to cache compact (`FP8` / `INT4` / `BF16`) activations on disk, and then streams and trains only the final suffix or recurrent middle loop layers (`K .. N-1`). That lets a single MacBook or single workstation GPU train adapters on models `3×–6×` larger than memory — and export verified adapters directly to **MLX**, **Hugging Face PEFT (`vLLM`)**, and **`Sushi`**.

- **New here?** Jump straight to the [**60-Second Install & 2-Minute Hello-World Tutorial**](#quick-install--2-minute-hello-world) or read the full [**Getting Started Guide**](docs/getting-started.md).

---

## Quick Install & 2-Minute Hello World

Requires **Python `3.11+`** (`macOS Apple Silicon` for MLX, or `Linux + NVIDIA GPU` for PyTorch/CUDA).

### 1. Install (~5 seconds with `uv`, or standard `pip`)

```bash
git clone https://github.com/jasontitus/layerstream.git
cd layerstream

# Option A: uv (recommended — `brew install uv` on macOS if needed)
uv sync
source .venv/bin/activate

# Option B: standard venv + pip
# python3.12 -m venv .venv && source .venv/bin/activate && pip install -e .
```

*(Optional extras: `uv sync --extra inkling` for Inkling-2-Mini on macOS; `uv sync --extra cuda` on Linux CUDA GPUs.)*

### 2. Run Your First End-to-End Fine-Tune (Works on Any `8 GB+` Machine)

This 4-command walkthrough plans memory fit, pre-caches frozen prefix layers, trains suffix LoRA adapters on `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB download) using `examples/sft_sample.jsonl`, verifies the exported adapters, and opens the local web UI:

```bash
# 1. Auto-plan boundary layer K, memory fit, and activation cache size
layerstream plan --model Qwen/Qwen2.5-0.5B-Instruct --target-memory-gb 16

# 2. Pre-cache frozen layers 0–15 once, then train LoRA adapters on layers 16–23
layerstream train \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --data examples/sft_sample.jsonl \
  --output runs/hello \
  --steps 8 \
  --grad-accum 1 \
  --save-every 4 \
  --max-seq-len 256

# 3. Inspect run status, verify exported adapters, and generate an answer!
layerstream status runs/hello
layerstream verify runs/hello
python -m mlx_lm generate \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter-path runs/hello/exported_adapters/mlx_adapter \
  --prompt "Return the HTTP status code for Not Found." \
  --max-tokens 32

# 4. Launch the local Observatory & Auto-Tune Studio at http://127.0.0.1:8765
layerstream ui --port 8765
```

*(Prefer YAML configs? Run `layerstream train --config examples/quickstart_sft.yaml` — see the full [**Getting Started & Recipes Guide**](docs/getting-started.md) for custom JSONL/CSV data, DPO, multi-run cache reuse, `35B`–`552B` scaling recipes, and troubleshooting.)*

---

<a id="first-run-on-apple-silicon"></a>
## First Run on Apple Silicon: Scaling From `26B` to `552B`

| Apple Silicon / Linux Tier | Tested Models & Formats | Peak Training Memory | Guide |
| :--- | :--- | :--- | :--- |
| **`16–32 GB` Mac** | `Inkling-2-Mini` (`26.4B-A3.4B`), `Qwen4-35B-A3B` (`MLX 4-bit` / `Sushi STQ-4bpw`) | `12–24 GiB` | [Single-Machine Comparison](docs/single-machine.md) · [Low-Memory Recipes](docs/low-memory-training.md) |
| **`64 GB+` Mac** | `Qwen4-35B-A3B` ([BF16 n-grams](docs/local-serving.md#prepare-qwen4-mlx-with-original-n-grams)), `Mistral-5-Nano` (`95B-A7B` `Sushi`) | `28–48 GiB` | [Local Serving](docs/local-serving.md) · [Mistral-5 Acceleration](docs/mistral5-metal-xray-acceleration.md) |
| **`128 GB+` Mac** | `DeepSeek-V4.1-Flash-1214` (`552B` MoE at `Sushi STQ-2.7bpw` — `T=1` SFT or `T=2/3` Looped SFT) | `52–83 GiB` | [DeepSeek-1214 Guide](docs/deepseek-1214.md) · [Looped 1214 Post](docs/blog/03-looped-deepseek-v41-1214.md) |
| **Linux + `CUDA` GPU** | `Llama-3.3-70B`, `Qwen2.5-72B`, `Qwen3-235B` (`--quant-mode gsq_rco` / `nf4`) | `18–64 GiB` | [Linux & CUDA Guide](docs/linux-cuda.md) |

### Try a Local `Sushi` Pack in One Command (`practice`)

If you use [`Sushi`](https://github.com/beamivalice/sushi) on Apple Silicon (`brew install beamivalice/tap/sushi`), pull a `Qwen4` pack and run `practice` to pre-cache, train 48 updates, reload the adapter, and compare before/after generated answers side-by-side:

```bash
sushi pull beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw
model="$HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
layerstream practice --model "$model" --output runs/routing --rank 8 --max-seq-len 96
```

### Find the Best Data Mix Automatically (`Auto-tune` & `search`)

- **In the Browser (`layerstream ui --port 8765` → Auto-tune):** Drop in CSV, TSV, or JSONL examples, preview prompts, test different learning rates and data sources against held-out validation questions, and click **Run locally** to serve the winning adapter ([guided walkthrough](docs/auto-tune.md)).
- **From the CLI (`layerstream search`):** Compare LoRA layer spans, learning rates, and data-source ablations automatically using generated answers ([automatic search guide](docs/automatic-search.md)):

```bash
layerstream search --model "$model" --data pool.jsonl --val-data dev.jsonl \
  --output runs/search-01 --scan-layers --rates 0.0001 0.0003 \
  --screen-steps 48 --steps 192 --confirm-top 2
```

---

## Core CLI Reference

```bash
layerstream plan     --model <MODEL> [--target-memory-gb 64] [--objective sft|looped_sft|dpo]
layerstream train    --model <MODEL> --data <DATA.jsonl> --output runs/exp1 [--objective sft|looped_sft|dpo] [--detach]
layerstream status   [runs/exp1]
layerstream stop     runs/exp1
layerstream resume   runs/exp1 [--steps 200] [--detach]
layerstream verify   runs/exp1 [--inspect-only]
layerstream eval     runs/exp1 --engine builtin|sushi|vllm|llamacpp|mlx-serve|mlx_lm|lm_eval|custom_cmd
layerstream attribution runs/exp1 [--metric nll|code_nll|code_head_nll|code_top1_miss|dpo_margin]
layerstream practice --model <MODEL> --output runs/practice-01
layerstream search   --model <MODEL> --data pool.jsonl --val-data dev.jsonl --output runs/search-01
layerstream cache    list|purge [path]
layerstream ui       --port 8765
```

### `LayerStream vNext` (Span-Weighted RPO/DPO, Code-Header Attribution, & `5×` Lower-RAM Mistral 5 DPO)

- **Span-Weighted RPO/DPO:** Pair `--objective dpo` with `--dpo-norm span --span-shares 0.15,0.05,0.80 --dpo-beta 1.2 --dpo-nll-weight 0.50 --dpo-ref-source stock` (`stock` or `warmstart` reference anchoring). Because per-token `mean`/`span` normalization scales log-probs to `O(1)` rather than `~500`-token sums, use **`--dpo-beta 1.2–1.5`** in `span`/`mean` mode (vs. `~0.05` in `sum` mode).
- **`5×` Lower-RAM `Mistral 5 Nano (95B-A7B)` DPO:** Eager layerwise blockwise DPO backward cuts peak training RAM **`5.0×`** (**`85.7 GB → 17.09 GB`** on a `64 GB Apple M2 Max`) with `< 1e-4` dense gradient parity.
- **Execution-Aligned Attribution & Warm-Start Support:** Tracks per-row `code_nll`, `code_head_nll` (first 64 answer tokens), `code_top1_miss`, and `dpo_margin` across both `sft` and `dpo` runs, including warm-started runs (`baseline_kind: warmstart` vs. `stock`) and disk-cached stock validation reuse (`stock_validation_reused`).
- **Native `Sushi` `--lora` Serving Export:** Exports `layerstream-sushi-wide1` (`adapter_config.json` + `adapter.safetensors`) for `Qwen4-35B-A3B` (`14` targets) and `Mistral 5 Nano (95B-A7B)` (`13` targets including routed MoE experts), supported upstream in `beamivalice/sushi#1639`. Built-in `Sushi` server launchers (`deployment.py`, `sushi_session.py`, `evaluator.py`) automatically pass `--prefix-cache-disk off` to avoid SSD KV/prefix-cache thrashing during multi-rollout evaluation sweeps while retaining fast unified-RAM prefix caching.
- **Reasoning-Preserving 4-Pillar SFT + Warmstart DPO & Executable Trace Purification:** Combine post-think code-only loss (`--span-shares 0.0,0.0,1.0`), readout-tail freezing (`--freeze-readout-layers 2`), fail-closed target-compiler trace purification ([`scripts/audit_and_purify_traces.py`](scripts/audit_and_purify_traces.py)), and warm-`.lscache` Stage-2 DPO (`--warmstart-from <ckpt> --dpo-ref-source warmstart`) — full guide in [**Verified 4-Pillar SFT + DPO Recipe**](docs/verified-4pillar-sft-dpo-recipe.md).

---

## Published Adapters & Benchmark Studies

### 1. Looped DeepSeek-V4.1-Flash-1214 (`<think>` Phase-Gated Recurrent Adapter · Uniform `64K` Benchmark)

Trained locally in **`5.5 hours` on a single 128 GB M5 Max MacBook Pro (`$0` cloud training cost)** using cached boundary-20 activations, our recurrent loop adapter for frozen `DeepSeek-V4.1-Flash-1214` beats **both** unmodified Stock `1214` **and** Unlooped `T=1` running the exact same fine-tuned adapter across **`383` cloud tasks under a uniform `64K` token window** and **local `2.7-bit STQ` on Apple Silicon**:

- **vs. Unlooped `T=1` w/ the Exact Same Adapter:** **`355/383` (`92.7%`) vs. `342/383` (`89.3%`)** — **`+3.4 pp` (`+3.8%` relative lift / `-31.7%` errors, `+13` tasks) in `15.7%` fewer tokens** (`311/333` vs. `300/333`, `-18.5%` tokens on the 4-suite public battery).
- **vs. Unmodified Stock `1214` @ Uniform `64K`:** **`355/383` (`92.7%`) vs. `352/383` (`91.9%`)** (`+3` to `+6` tasks in `1.0%` fewer tokens), including **`19/19` (`100%`) on `Agentic19` repository debugging** (`+26.7%` relative lift, `-16.8%` tokens vs. Stock and `-33.8%` vs. `T=1`-Adapter).
- **Local `2.7-Bit STQ` (`Sushi` on 128 GB M5 Max):** **`23/26` (`88.5%`, `-21.1%` tokens)** vs. `20/26` `T=1`-Adapter and `19/26` Stock on `panel26`, and **`5/6` (`83.3%`, `5×` Stock)** on `disc6` Hard.
- **Links:** [Blog Post](https://blog.tiltastech.com/projects/looped-deepseek-v41-1214-recurrent-depth/) ([source](docs/blog/03-looped-deepseek-v41-1214.md)) · [Hugging Face Weights & `vLLM` Plugin (MIT)](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214) · [Raw `64K` JSON Receipts](docs/benchmarks/looped_deepseek_1214/)

### 2. X-Ray Hardware-Grounded Code & Metal Kernel Optimization Adapters

Paired with [`cpu-xray`](https://github.com/jasontitus/cpu-xray) and [`metal-xray`](https://github.com/jasontitus/metal-xray):
- **Wall-Clock Benchmark Registry (`Stock vs. Fine-Tuned`):** [`docs/benchmarks/xray_comparative/README.md`](docs/benchmarks/xray_comparative/README.md)
- **Blog Posts:** [CPU X-Ray (C, Rust, C++, Zig, Python)](https://blog.tiltastech.com/projects/optimizing-code-with-cpu-xray/) ([source](docs/blog/01-optimizing-code-with-cpu-xray.md)) · [Metal X-Ray (Apple Silicon Shaders)](https://blog.tiltastech.com/projects/optimizing-metal-kernels-with-metal-xray/) ([source](docs/blog/02-optimizing-metal-kernels-with-metal-xray.md))
- **Hugging Face Adapters:** [`Mistral-5-Nano-95B-A7B-XRay-Sushi`](https://huggingface.co/sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi) · [`DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi`](https://huggingface.co/sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi) · [`Inkling-2-Mini-Metal-Loop-R6-MLX-8bit`](https://huggingface.co/sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit)

---

## Documentation Index

- **Getting Started & Workflows:** [Getting Started Guide](docs/getting-started.md) · [Observatory & Data Editor](docs/observatory.md) · [Auto-Tune Guide](docs/auto-tune.md) · [Automatic Search](docs/automatic-search.md) · [Agent Data Loop](docs/agent-data-loop.md) · [Attribution Guide](docs/attribution.md) · [Verified 4-Pillar SFT + DPO Recipe](docs/verified-4pillar-sft-dpo-recipe.md) · [LayerStream vNext Design](docs/layerstream_vnext_design.md) · [Preparing Data & Recipes](docs/recipes.md)
- **Model & Platform Guides:** [DeepSeek-V4.1-Flash-1214 (`STQ 2.7 bpw`)](docs/deepseek-1214.md) · [Loop Lab (`Qwen4` & `DeepSeek 1017`)](docs/loop-lab.md) · [Progressive Coding Study](docs/progressive-coding.md) · [Mistral-5 Metal Acceleration](docs/mistral5-metal-xray-acceleration.md) · [Linux & CUDA](docs/linux-cuda.md) · [RunPod Multi-GPU `vLLM` Evaluation Runbook](docs/runpod_vllm_eval_runbook.md)
- **Distributed & Multi-Mac Training:** [Low-Memory & Cache Handoff](docs/low-memory-training.md) · [Native Workers](docs/native-workers.md) · [Network Workers](docs/network-workers.md) · [Cluster Planner](docs/cluster-plan.md)

## License

MIT — see [LICENSE](LICENSE).
