# Inkling 2 Mini on Linux with an NVIDIA GPU

LayerStream's MLX backend also runs on MLX's CUDA build. This page records one tested setup: Inkling 2 Mini SFT at K=18 on an RTX 3090 (24 GiB, sm_86) under WSL2 Ubuntu 24.04 with 49 GiB RAM, CUDA driver 13.5, Python 3.12. Other GPUs and native Linux are untested.

## Set up

```bash
uv sync --frozen
uv pip install 'mlx[cuda12]==0.32.5' 'mlx-lm==0.32.2' 'mlx-vlm==0.8.4'
.venv/bin/python -c 'import mlx.core as mx; assert mx.cuda.is_available()'
```

The `inkling` extra installs `mlx-vlm` on macOS only, so install it directly as above. Running `uv sync` again later removes these packages. Pass `--backend mlx` explicitly. On Linux `auto` keeps choosing PyTorch.

On the test machine the locked PyTorch wheel (CUDA 13) crashed in `torch.cuda.is_available()`. If `layerstream plan` or `train` segfaults during hardware detection, install a CUDA 12 build, for example `uv pip install 'torch==2.13.0' --index-url https://download.pytorch.org/whl/cu129 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match`. `transformers` needs a PyTorch recent enough to report `memory_clock_rate`.

## Train

Use the [Inkling command](low-memory-training.md#other-checkpoints) with `--backend mlx --boundary-layer 18 --target-memory-gb 24`. The rest is the same as on a Mac.

## What differs from Metal

MLX's CUDA backend behaves differently from Metal in ways LayerStream now handles. Each item was measured on the machine above with a 3,584-token Inkling 2 Mini layer, unless stated otherwise.

| Issue | Change | Effect |
|---|---|---|
| `mx.array(numpy)` stays in host-touched managed memory. WSL2 has no page migration, so kernels read checkpoint weights and cached rows over PCIe. | `mlx_device.to_device` makes a bitwise-equal GPU-written copy of every loaded tensor and boundary row. `LAYERSTREAM_DEVICE_COPY=0` turns it off. | `q_proj` 75 → 1.5 ms. NVFP4 expert pass 7.3 s → 0.25 s. |
| The NVFP4 gather kernel has no FP4 tensor-core path on sm_86. | Routed experts are dequantized to BF16 (exact for NVFP4) and run as sorted `gather_mm`, with the FP32 per-expert scale applied to each route's output. Prefix layers keep the BF16 copy for their row group. Suffix layers dequantize per call. `LAYERSTREAM_INKLING_EXPERTS=quantized` restores the native kernel. | Expert pass 250 → 27 ms. |
| mlx-vlm's fused relative-position mask kernel is Metal-only. Its generic path gathers through a `[B, H, L, S]` index. | `relative_bias` builds the same mask with pad and reshape only. It is bitwise equal and differentiable. It is used for training and, on CUDA, for prefix attention. | Mask 108 → 12 ms. Whole prefix layer 7.7 s → 51 ms. |
| The CE chunks each promote the BF16 200k-vocab head to FP32. During backward those copies stay live together. | On CUDA the head is held once in FP32, which costs 0.93 GiB more and gives the same logits. | 4,096-token step 31 s at 24.2 GiB (spilling to host) → 1.8 s at 14.4 GiB. |
| Freed buffers go to the CUDA async memory pool, which MLX's memory statistics and limit do not see. With a new sequence length every row, the pool grew about 1 GiB per length and filled the GPU after about ten rows. | Each CUDA train step calls `mx.clear_cache()`, which trims the pool. | Device memory stays at about 8.4 GiB between steps. Steps stay at 1.5–2.1 s instead of rising to 13–17 s, at a cost of about 8%. |
| MLX's unquantized `gather_mm` fails for FP32 with sorted indices and for some unsorted FP16/BF16 inputs. | Qwen4's `SafeSwitchGLU` sorts unquantized routes and passes the sorted hint only for non-FP32 inputs on CUDA. | Correct results. |

## Measurements

Data: 32 training and 6 validation rows of chat SFT, 2,544–5,341 tokens each, truncated to 4,096 (104,847 boundary tokens). Settings: rank-4 LoRA on attention q/k/v/o in layers 18–23 (417,792 parameters), BF16 boundary cache and `--ce-chunk-tokens 256`.

| Stage | Before | After |
|---|---:|---:|
| Boundary cache, 32 rows | 1,344 single-row stages at ~7.8 s each, ~2.9 h projected | 166 s in two row groups, peak 9.4 GiB |
| Train step | not reached: 20 GiB limit exceeded on step 1 | median 1.61 s, max 2.08 s over 100 steps, peak 14.3 GiB |
| Whole `train` command, 100 steps | — | 327 s |
| Held-out NLL (5 answers) | — | 0.205151 → 0.180712 at step 25 |

A 128-token, 10-step run on `examples/sft_sample.jsonl` also trained and verified: held-out NLL 1.186852 → 0.841173. Both exports passed `layerstream verify`.

The prefix uses BF16 dense experts where the Mac uses the native NVFP4 kernel, so boundary states differ in the last bits. Each expert pass is within 0.54% RMS of the native kernel. With `LAYERSTREAM_INKLING_EXPERTS=quantized` (native kernel, device-resident weights) the same cache took 1,657 s and the held-out NLL before training was 0.205127, against 0.205151 with dense experts. No Metal reference run on the same rows was available.
