# Speeding Up Apple Silicon Metal Kernels 6x on Average With `metal-xray` and Local Models

Custom Metal GPU shaders are how local AI engines (`MLX`, `Sushi`, `llama.cpp`) and media/compute apps unlock Apple Silicon's `200–800+ GB/s` unified memory — yet asking an unmodified model to optimize a Metal kernel in one try usually flops (`15%–20%` locally on stock `DeepSeek-V4.1-Flash-1214` or `Inkling-2-Mini`, and `45%` even on uncapped `32k` cloud `Stock DeepSeek-V4.1-Flash-1214` in full FP8).

We built **[`metal-xray`](https://github.com/jasontitus/metal-xray)** and fine-tuned three local models for `32 GB+`, `64 GB+`, and `128 GB+` Macs. Tested across **40 real AI and compute GPU kernels** (all shader timings measured on an **Apple M2 Max 38-core GPU**[^1]), here is what the combination delivers:

- **On a `32 GB+` Mac (`Inkling-2-Mini`, `26.4B` total / `3.4B` active MoE, `~18.6 GB` checkpoint + `metal-xray`):** **80% of GPU kernels (`32/40`) got measurably faster** (up from `20%` without `metal-xray`), delivering a **6.4x overall speedup across the entire 40-kernel set** and an **8.1x median speedup** on winning shaders (`28 tok/s` on a 32 GB M1 Pro, `42–58 tok/s` on a 64 GB M2 Max, `84–96 tok/s` on an M4 Max).
- **On a `128 GB+` Mac Studio (our fine-tuned `DeepSeek-V4.1-Flash-1214` adapter + `metal-xray`):** **72.5% of kernels got faster** in just a couple of tries (`~9 tok/s` streamed on a **128 GB M1 Ultra**), with a **9.8x median speedup** on winning shaders and ~7x lower token usage than raw cloud `Stock DeepSeek-V4.1-Flash-1214`[^2]. *(Typical gains on already-parallel shaders range from `1.5x` to `10x`, with occasional larger jumps when a naive single-threadgroup reference baseline gets parallelized across all GPU cores.)*
- **On a `64 GB+` Mac (our fine-tuned `Mistral 5 Nano` adapter + `metal-xray`):** Fits **100% in RAM (`47.5 GiB`) at `41–55 tok/s` on a 64 GB M2 Max**, speeding up **57.5% of Metal kernels (`5.9x` median wall-time speedup)** while also delivering **`5.1x` Safe Rust** and **`9.5x–10.0x` C** wall-clock CPU wins.

All of the tools (`metal-xray` + bundled `cpu-xray`) and our fine-tuned model weights are free, open-source, and installable in one command below.

![Speeding Up Apple Silicon GPU Kernels With metal-xray](assets/metal_kernel_optimization_benefits.png)

---

## Get Rolling in One Line (`metal-xray` + Model Server + Our Fine-Tuned Weights)

Works on any `M1`–`M5` Mac with Python `>= 3.9` and Xcode Command Line Tools (no full Xcode GUI download needed). Pick the setup for your Mac:

### Option 1: `32 GB+` Mac — Dedicated Metal Shader Specialist (`metal-xray` + `Inkling-2-Mini` `26.4B-A3.4B`)
`Inkling-2-Mini` is a `26.4B` total / `3.4B` active-parameter looped MoE (`18.6 GB` quantized weights — fits comfortably in RAM on `32 GB+` Macs at `28 tok/s` on M1 Pro 32 GB, `42–58 tok/s` on M2 Max, and `84–96 tok/s` on M4 Max). One line installs `metal-xray` + agent skills and downloads our ready-to-run [`Inkling-2-Mini-Metal-Loop-R6-MLX-8bit`](https://huggingface.co/sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit) GPU shader checkpoint:

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash -s -- --with-inkling
```

Or run the commands step by step:

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash
hf download sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit --local-dir ~/.mlx-serve/models/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit

# Start mlx-serve (https://github.com/ddalcu/mlx-serve):
mlx-serve --model ~/.mlx-serve/models/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit --port 11434

# Have metal-xray test 12 candidates and write out the fastest verified shader:
metal-xray optimize kernels/rmsnorm_spec.json \
  --api-base http://127.0.0.1:11434/v1 \
  --model Inkling-2-Mini-Metal-Loop-R6-MLX-8bit \
  --k 12 --turns 2 --out-metal kernels/rmsnorm_fast.metal
```

---

### Option 2: `64 GB+` Mac — Full-Stack GPU + CPU Agent (`metal-xray` + `Sushi` + `Mistral 5 Nano` + Our Adapter)
Installs `metal-xray` + `cpu-xray` skills, installs [`Sushi`](https://github.com/beamivalice/sushi), pulls `Mistral 5 Nano`, and applies our `24 MB` [`Mistral-5-Nano-95B-A7B-XRay-Sushi`](https://huggingface.co/sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi) adapter:

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash -s -- --with-mistral
```

Or step by step:

```bash
brew install beamivalice/tap/sushi
curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash
sushi pull beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi
hf download sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi --local-dir ~/.sushi/adapters/Mistral-5-Nano-XRay
python3 ~/.sushi/adapters/Mistral-5-Nano-XRay/fold_into_sushi.py

# Terminal 1 — serve 100% in RAM (41-55 tok/s on 64 GB M2 Max):
sushi serve --model ~/.sushi/models/Mistral-5-Nano-95B-A7B-XRay
# Terminal 2 — launch Claude Code (or codex / agy) wired directly to local Sushi:
sushi launch claude
```

---

### Option 3: `128 GB+` Mac Studio — Highest Speedup Ceiling (`metal-xray` + `Sushi` + `DeepSeek-V4.1-Flash-1214` + Our Adapter)
Installs `metal-xray` + `cpu-xray`, `Sushi`, `DeepSeek-V4.1-Flash-1214`, and our [`DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi`](https://huggingface.co/sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi) adapter:

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash -s -- --with-deepseek
```

Or step by step:

```bash
brew install beamivalice/tap/sushi
curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash
sushi pull beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw
hf download sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi --local-dir ~/.sushi/adapters/DeepSeek-1214-XRay-T1

# Terminal 1:
sushi serve \
  --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw \
  --loop ~/.sushi/adapters/DeepSeek-1214-XRay-T1 \
  --loop-depth 1
# Terminal 2:
sushi launch claude
```

*(Already have an AI coding agent configured? Install just the tools and skills with `curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh | bash`.)*

---

## How to Use It: One Sentence in Your Coding Agent

You don't need to know Metal Shading Language internals, GPU occupancy limits, or shader compiler flags. Open your agent (`sushi launch claude`, Antigravity, or Codex) and just tell it what you want faster:

> *"Use `metal-xray` to optimize this engine."*
>
> *"Use `metal-xray` to optimize `Sushi` running `DeepSeek-V4.1-Flash-1214` on this M1 Ultra."*
>
> *"Use `metal-xray` to speed up our MLX training loop."*

From that single prompt, `metal-xray` automatically:
1. **Profiles your live app or training script** to find which GPU shaders actually consume wall-clock time (and warns you if SSD swap is the real bottleneck instead of GPU compute).
2. **Checks your exact Mac chip (`M1` through `M5`)** for shared-memory cliffs, thread limits, and Metal-4 compatibility so optimizations match your hardware.
3. **Tests multiple candidates and repairs subtle GPU bugs** — verifying exact outputs on non-square/odd tensor shapes before timing on locked GPU hardware, and keeping only shaders that deliver a real speedup[^3].

---

## Which Setup Fits Your Mac?

| Your Mac | One-Line Flag | Fine-Tuned Model / Adapter | Results Across 40 GPU Kernels |
| :--- | :--- | :--- | :--- |
| **`32 GB+` Mac (`M1–M5 Pro/Max`)** | `--with-inkling` | [`Inkling-2-Mini-Metal-Loop-R6-MLX-8bit`](https://huggingface.co/sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit) (`26.4B-A3.4B`, `18.6 GB`) | **`80%` of kernels faster (`6.4x` overall speedup, `8.1x` median on M2 Max GPU)**; `28 tok/s` on 32 GB M1 Pro, `42–58 tok/s` on M2 Max, `84–96 tok/s` on M4 Max. |
| **`64 GB+` Mac (`M1–M5 Max`)** | `--with-mistral` | [`Mistral-5-Nano-95B-A7B-XRay-Sushi`](https://huggingface.co/sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi) | **`57.5%` faster (`5.9x` median)** + `5.1x` Rust / `10.0x` C wall time; generates at `41–55 tok/s` on **64 GB M2 Max** (`47.5 GiB` RAM). |
| **`128 GB+` Mac Studio** *(or cloud GPUs)* | `--with-deepseek` | [`DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi`](https://huggingface.co/sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi) | **`72.5%` faster**, **`9.8x` median winner**; `~9 tok/s` streamed on **128 GB M1 Ultra** (`2,250 tok/s` batch on `4x H200`). |

Code and documentation: **[github.com/jasontitus/metal-xray](https://github.com/jasontitus/metal-xray)**.

---

### Methodology & Benchmark Notes

[^1]: **40-kernel benchmark (`kbench dev40`):** Evaluated across 40 held-out Apple Silicon Metal compute shaders spanning quantized MoE (`MXFP4`, 2/4/6-bit affine & GGUF), `MLA`/`DSA`/paged attention, `RMSNorm`, fused SwiGLU/router decode, FFTs, and dynamic programming on an idle Apple M2 Max (`38-core GPU`). A kernel counts as "faster" only if it passes all numerical edge-case checks and clears a strict `>= 1.1463x` speedup threshold under locked GPU timing. "Overall speedup across all 40 kernels" (`1.55x → 6.40x`) is the 40-task fleet geometric mean (assigning `1.0x` to any unsolved task), while median speedups (`5.9x–9.8x`) summarize typical winning kernels without letting occasional single-threadgroup naive reference baselines skew the headline.
[^2]: **Fine-tuning & cross-hardware transfer:** `DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi` (`T=1` single-pass rank-16 LoRA) was trained locally on Apple Silicon at `2.7 bpw STQ` via [`LayerStream`](https://github.com/jasontitus/layerstream) + [`mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) (`72.5%` verified-fast locally at `k=4 + 1-turn repair`, `0/40` reasoning-length stalls). We also verified zero-shot transfer of the `STQ`-trained adapter onto `475 GiB` native-FP8 `deepseek-ai/DeepSeek-V4.1-Flash-1214` weights on `4x H200` (`vLLM` + `0xMagnus`'s `dsv41_loop` plugin), where it doubled Matched Stock `DeepSeek-V4.1-Flash-1214` win rate at 4 tries (`27.5% → 55.0%`) and reached `67.5%` (`9.80x` median winner) at 12 tries (`Chart B`, blue curve).
[^3]: **Verification & timing rigor:** `metal-xray optimize` compiles candidates to Apple AIR bitcode, deduplicates identical compiled bitcode hashes lock-free, tests prime/odd-tail shapes (`N = 4099`, `width = 67`, `NaN`/`±Inf`) against `0x7DF0`-poisoned output buffers and guard zones (with optional `0`-ULP bit-exactness for speculative/looped LLM decoding), and benchmarks survivors under an exclusive GPU lock using interleaved `A-B-B-A` timing + `vm_stat` paging checks (stop or offload local LLM servers during final timing on single-GPU Macs to avoid shared memory-bandwidth contention).
