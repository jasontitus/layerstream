# Fine-tuning with a 24 GiB budget

Use **text supervised fine-tuning (SFT) with LoRA**. The base checkpoint stays frozen. LayerStream streams the layers before boundary K, stores each example's state and trains adapters in layers K through the end. K uses zero-based numbering. A higher K usually lowers training memory and reduces the number of layers you can adapt. Training every model weight would require a different design.

## Which path to use

| Checkpoint | Start at K | Implementation and evidence |
|---|---:|---|
| Qwen4-35B-A3B Sushi STQ 4bpw | 38 | Real local pack, including mixed 4-bit experts, 6-bit trunk projections, affine tensors and 128 BF16 n-gram partitions. Tested cold cache, training, export, reload and cache transfer. |
| Qwen3.8 Flash Next FP8 | 47 | Text loader for per-expert FP8, scales, integer hash metadata and sharded FP8 n-grams. Tested a reduced publisher-layout model. Projections expand to BF16 one at a time. The final layer remains resident in BF16. |
| Inkling 2 Mini | 18 | Native 6 + 12 × 3 + 6 schedule, four residual streams at the boundary and six final attention blocks with LoRA. [Full publisher NVFP4/MXFP8 training, reload and generated answers tested](single-machine.md). |
| DeepSeek V4.1 Flash 1017 Sushi STQ 1.75bpw | 39 | Experimental optional engine. [Five-row pre-cache, single and two-process training, export and reload verified](deepseek-livecodebench.md) on the full pinned pack. |

The Qwen4, Inkling Mini and DeepSeek 1017 rows have measured short-run memory. No physical 24 GB or 8 GB Mac was used. Inkling Mini was also measured on a [24 GiB NVIDIA GPU](linux-cuda.md). A successful fit estimate is a reason to try a small run. It gives no guarantee that a checkpoint loads or fits. Use an SSD. The local Qwen4 pack alone takes 56.7 GiB, including 38.1 GiB of n-gram tables.

## Reproduce Qwen4

Run from the project root on Apple Silicon with Python 3.12. The tested environment used MLX 0.32.5 and mlx-lm 0.32.2.

```bash
uv sync
model="$HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
./scripts/test-qwen4.sh "$model" 24
./scripts/test-qwen4.sh "$model" 8
```

The script chooses a fresh output directory and runs the planner, training and verification. For your own data, start with a small sample containing some of your longest examples. Set the length limit high enough to keep them. Inspect `dataset_summary.json` for dropped rows, the validation split and supervised text. The Qwen4 text chat formatter uses the high reasoning setting, masks the assistant prefill and supervises the final assistant turn. Use `prompt` and `completion` for preformatted text. For the other model families, provide the intended prompt template yourself. Image inputs and tool calls are outside this recipe.

```bash
.venv/bin/layerstream train --model "$model" --backend mlx \
  --data examples/sft_sample.jsonl --output runs/qwen4-example \
  --target-memory-gb 24 --boundary-layer 38 --max-seq-len 128 \
  --lora-rank 4 --lora-alpha 8 --grad-accum 1 --steps 10 \
  --cache-dtype bf16 --ce-chunk-tokens 32 --stem-ram-gb 0
.venv/bin/layerstream verify runs/qwen4-example
```

Keep the original dataset, model, cache and run directory available. Run verification from the same working directory if paths are relative. It checks cache checksums, requires all MLX adapter tensors to load, and compares base and adapted supervised token counts and mean negative log likelihood (NLL) to the stored report within 0.0001. It tests LayerStream's own reload path. Native Sushi logit parity and serving with third-party runtimes remain unverified.

## Separate cache production from training

Run the example command with `--cache-only --cache-dir /path/to/boundaries` on a machine holding the full pack. Once it exits, copy the complete cache directory, dataset, tokenizer and model metadata to the trainer. For this exact Qwen4 pack at K=38, stage these files with their original names. Together the four weight files occupy about 3.9 GiB.

```text
config.json
model.safetensors.index.json
tokenizer.json
tokenizer_config.json
model-trunk.safetensors
trunk-stq.safetensors
layer-38.safetensors
layer-39.safetensors
```

Repeat the training command on the receiver with its local model path, a different output directory and `--require-cache --cache-dir /path/to/boundaries`. Keep K, cache precision, inputs and tokenization identical. A missing or damaged row stops the job. Local producers check file sizes and timestamps for changed weights. Cache identity covers configuration and the prefix tensor map. Use the **same checkpoint revision** on both sides because these checks cannot authenticate the contents of missing weights. Keep caches private since activations and run previews may reveal training data.

This splits work at a fixed layer boundary. You can feed disjoint subsets of the corpus to one cache producer in successive runs. Use one writer per cache directory and wait for all writes to finish before transfer. The [experiment queue](experiments.md) schedules independent jobs. [Network workers](network-workers.md) can copy selected rows. Whole-model gradient synchronization and live layer pipelines remain future work. Independent adapter runs do not equal a single training run.

## Other checkpoints

Use the same short SFT command with a **local** model path and the boundary from the table. Use a fresh output and cache per checkpoint. Large downloads are unnecessary for the test suite.

- For Inkling install `uv sync --frozen --extra inkling` in the project environment. Keep `hf_quant_config.json` with the publisher weights. Prefix computation streams 42 layer visits across a group of uncached examples. Use the virtual environment's CLI directly after installing optional dependencies.
- For Qwen Next, start with 128 tokens and one final layer. Even a single BF16 expert projection stack can require more than a GiB. The publisher checkpoint requires substantially more disk than Qwen4.
- For DeepSeek use the complete local `beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw` pack including both Engram containers or the matching release bank, plus the separate `mlx-stq-trainer` source tree (integration developed with revision `96dfadf`). Set `PYTHONPATH="$PWD/../mlx-stq-trainer/src"` for the training command. This path pins K=39, batch 1, BF16 state and LoRA on `wq_a` and `wo_b`. It saves KV, index keys, selected indices and candidates alongside hidden states, so the planner's disk estimate is a lower bound. It supports fresh SFT runs and performs its own reload check during export. New runs can [rescore saved validation states](runners.md) using only the final block and global weights with the matching pack metadata and original data. Use the [DeepSeek-specific cache handoff and MLX ring](deepseek-livecodebench.md) for cached training. Resume remains unavailable. See the [verification options](single-machine.md) for eligible runs. The original publisher checkpoint cannot be substituted for the Sushi pack.
- Inkling 2 Mini trains on a 24 GiB RTX 3090 under WSL2 with MLX's CUDA build. See [Linux with an NVIDIA GPU](linux-cuda.md) for setup, the CUDA-specific changes and measurements.
- Linux with a 24 GB NVIDIA GPU is an experimental target for the Qwen paths. Use a suitable CUDA-enabled MLX build, for example `uv pip install 'mlx[cuda12]==0.32.5' 'mlx-lm==0.32.2'` for CUDA 12, and check `.venv/bin/python -c 'import mlx.core as mx; assert mx.cuda.is_available()'`. Run the script before scheduling a large job. The generic PyTorch CUDA backend cannot read this Sushi STQ pack.

## Measurements

The host was a 64 GiB M2 Max. A 24 GiB target left an MLX allocation budget of 20 GiB. An 8 GiB target left 4 GiB. MLX peak allocation excludes other host allocations, file cache and OS overhead. The runs used BF16 boundary storage with the in-memory row cache disabled, rank 4 and gradient accumulation 1. The 10-step K=38 test trained 217,088 parameters at 11 sites. Its cold prefix took 23.2 seconds and the whole training command took about 30 seconds.

| Workload | Target GiB | K | Steps | Peak prefix GiB | Peak training GiB | Held-out NLL before → after |
|---|---:|---:|---:|---:|---:|---:|
| Four example chats, longest 70 tokens | 24 | 38 | 10 | 3.07 | 4.57 | 1.839516 → 1.437971 |
| Same chats, final layer only | 8 | 39 | 10 | 3.28 | 3.39 | 1.839516 → 1.573226 |
| Eight synthetic list lookups, 496 tokens each | 24 | 38 | 3 | 4.11 | 10.75 | 5.117128 → 4.986962 |
| Four repetitive completions, 506 tokens each | 24 | 38 | 2 | 3.14 | 12.20 | 0.104826 → 0.100293 |

All four exports reproduced the corresponding evaluation on reload. The K=38 receiver also trained twice with all four rows supplied from a separate cache producer and the frozen layer files absent. It used a separate directory on the same machine. Each short chat run held out **one answer with 17 supervised tokens**. These tests check that the training and export paths work. They are too small to establish generalization. Repeated training runs showed small differences in final loss, even with the same seed.

For a new workload, start with 128 tokens, inspect the actual peak in `events.jsonl`, then raise the limit gradually. For a tight budget, adapt one layer and try 80 tokens. Raising gradient accumulation processes more rows per optimizer update without stacking them in a batch. Reduce the sequence length or number of adapted layers if peak memory is too high. Switching from BF16 to FP8 cache storage saves disk space at the cost of extra quantization error.

The 128-token, rank-4 planner estimates 8.7 GiB of training memory for Inkling, 10.3 GiB for Next and 10.6 GiB for DeepSeek. The short DeepSeek 1017 and Inkling Mini workloads have measurements. At 4,096 tokens the planner flags all four targets as exceeding the 24 GiB budget. For a 4 GB graphics card, use the host for data preparation or storage until a representative run establishes enough headroom. The [iOS helper](../native/apple/README.md) can compute individual gradient jobs. It cannot run the complete suffix.
