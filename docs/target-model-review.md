# Can LayerStream fine-tune these four models on small machines?

> This review describes the original checkout. See [low-memory training and current test results](low-memory-training.md) for subsequent fixes, supported formats and commands.

Review of `245f62a` on December 11, 2026. Scope is text supervised fine-tuning with a frozen base and LoRA in the final layers. K is the zero-based index of the first layer in the trainable section. See the [general review](layerstream-review.md) for cache integrity, checkpointing, the existing test suite and cluster design.

**Start with Qwen4.** A small worker can plausibly train its last layer once another machine has computed the input to that layer. I verified this handoff with the local affine MLX weights and a temporary correction to the output mixer selection. The requested Sushi pack needs a reader for its mixed weight formats and sharded lookup table. None of the four targets has passed a full reference comparison, training and deployment round trip in this checkout.

## The requested Qwen4 Sushi pack

I found `~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw`, pack revision 1.1. I checked all 54 safetensors files against the index. All 2,757 indexed tensors were present, no extra tensors appeared and all payload ends were within file bounds. This checks structure only. I did not verify every payload against an independent checksum.

| Local files | GiB on disk | What a text trainer needs |
|---|---:|---|
| 40 layer files | 15.147 | 4-bit STQ routed experts, about 388 MiB per block |
| `trunk-stq.safetensors` | 1.349 | 6-bit STQ projections including the language model head |
| `model-trunk.safetensors` | 1.797 | Affine 8-bit and BF16 tensors, select the text components |
| 11 n-gram files | 38.148 | 128 BF16 partitions, read requested rows at layer index 1 |
| `mtp-0.safetensors` | 0.285 | Auxiliary multi-token prediction (MTP), exclude for this objective |
| **All weight files** | **56.725** | **18.292 GiB excluding the n-gram files and MTP** |

The n-gram table accounts for **67% of the bytes**. Put that lookup on a machine with fast local SSD storage. Once the frozen layers have been computed, the trainer can skip the entire table. Here is the file placement opportunity measured from tensor offsets. The second column sums the selected blocks, text output mixer and head. The third includes the full two trunk files and the selected layer files.

| First trainable layer | Packed tensor payload | Whole files to stage |
|---|---:|---:|
| 39, last layer | 0.770 GiB | 3.524 GiB |
| 38, last two | 1.184 GiB | 3.903 GiB |
| 36, last four | 2.012 GiB | 4.660 GiB |

These are storage figures. Memory also depends on decoded tiles, temporary copies, routing, sequence length, saved activations, loss computation and optimizer state. The 0.770 GiB figure cannot establish a training minimum.

### What blocks training and how to fix it

1. **Wrong output mixer on Qwen4.** `src/layerstream/shards.py:404–425` selects both the main and MTP mixers and vision norms. `backends/mlx_backend.py:680–695` strips both mixer prefixes to identical names. On the affine model all seven main tensors are overwritten by different MTP tensors. The Sushi index includes the same two sets of names. Select the exact text namespace for each format, ignore auxiliary branches and fail on duplicate destinations. Test with reversed index order and with MTP absent. Restrict layer selection too, since layer 0 also picks up MTP keys.
2. **An unsupported pack gets a positive fit plan.** With an 8 GiB target, K=38, length 128 and rank 4, the CLI reported INT8, 8.5 bits per weight and a fit. The loader recognizes the affine metadata in `shards.py:343`. It misses the mixed STQ tensors. Setting up just layer 39 failed with `StopIteration` at `mlx_backend.py:897`. The head has `.trellis`, `.suh` and `.svh` instead of the expected `.weight`. Fix detection before planning. Verify a complete list of required text tensors before allowing non-strict loading at lines 396–466. A missing projection can otherwise retain initialized values.
3. **The n-gram table fails to attach.** A direct call to `NGramTable.attach_model_dir` returned false. `models/qwen4_moe_mlx.py:1058–1099` handles a single sidecar or per-head tables. This pack uses `ngram_embedding.shard_N.weight`, each with 1,250,028 rows of 128 BF16 values. Follow the sibling Sushi implementation in `src/ngram_store.zig:196–216`. Use global row IDs, divide by rows per partition, then read the remainder row at its indexed offset. Group reads by file and restore original order. Each row is 256 bytes. Test the first and last rows, partition boundaries and repeated IDs. Refuse to load the full table on attachment failure.
4. **Use the existing STQ decoder.** In the sibling `mlx-stq-trainer/src/exl3_mlx`, I used `stq.py` and `stq_linear.py` with the pack's 4-bit expert codebook `pair1-w16-v1` / `c089b4eb` and 6-bit trunk codebook `spec1-w15` / `37f72431`. For a deterministic cosine input of width 2,048, gradients of mean squared output with respect to the input had finite norms of 0.115884 for layer 38 expert 0 gate, 0.139142 for layer 39 K and 0.128910 for layer 39 Q. This verifies three packed projections. Full routed execution, the vocabulary head, adapter gradients and Sushi equivalence remain unverified. Keep base weights packed and tile decoding for the head and routed experts.
5. **Make deployment a test.** Compare the same IDs and n-gram rows against native Sushi, then compare layer 1, the cache boundary, final logits and masked loss. Compare cached and uncached LoRA gradients and one update. Export, reload and repeat the logit test. LayerStream's generic Sushi export in `mlx_backend.py:1715–1774` uses `adapter_config.json` and `adapter.safetensors`. The Qwen4 loop loader in the sibling `sushi/src/qwen4/qwen4_loop.zig` expects a `loop_adapter_mlx` manifest and weights. Verify the intended plain LoRA loader separately before advertising a working serve command.

## What ran on the separate Qwen4 MLX checkpoint

`~/Models/qwen4-35b-a3b-4bit` has 29.946 GiB across 12 main weight files including 10.729 GiB of per-head lookup tables. It uses 4-bit group-64 affine weights. The planner labels it NF4. **Keep its caches separate from Sushi.** The two bases can produce different activations even with identical token IDs and shapes.

I ran MLX 0.32.5 and MLX-LM 0.32.2 on a 64 GiB M2 Max. The 8 GiB setting leaves a 4 GiB Metal budget. LayerStream checks the observed peak after operations. This permits overshoot and does not reproduce an 8 GB M1's system pressure, bandwidth or swap. The first table uses the unmodified loader, including the mixer bug. Its purpose is capacity testing.

| Longest row | K | Prefix peak GiB | Planned training GiB | Observed training GiB | Result |
|---:|---:|---:|---:|---:|---|
| 66 | 38 | 0.920 | 1.60 | 1.763 | Two steps |
| 127 | 36 | 1.088 | 2.47 | 3.310 | Two steps |
| 507 | 36 | 1.861 | 2.50 | 6.207 | Over budget at first step |
| 507 | 38 | 1.861 | 1.61 | 4.269 | Over budget at first step |
| 507 | 39 | 1.840 | 1.18 | 1.327 | Two steps |

The short case used `examples/sft_sample.jsonl`. The others used four prompts of the form `Copy word 0` through `Copy word 3` with ` test` repeated 120 or 500 times in each completion. Each run used three training rows, one validation row, rank 4, alpha 8, batch and accumulation 1, BF16 cache, 32-token cross-entropy chunks, zero stem RAM cache and a length cap of 128 or 512. Repetition makes these poor quality benchmarks. Use real representative rows and long outliers before scheduling. The jump from one to two layers is large enough that linear extrapolation is unsafe.

### Handoff and accuracy experiment

The first process completed all four K=36 boundary records in 14.85 seconds before exceeding the training budget. The four 507-token rows occupy 31.69 MiB of BF16 payload. A second process used a separate model directory with config, tokenizer, original index and links to only main shards 11 and 12 plus MTP. It reused all four rows with zero recomputation and completed two steps with a 12 GiB Metal budget. Removing the MTP file caused a missing-shard error even though the objective was ordinary text SFT.

I repeated the run with a temporary, process-only filter keeping just `model.hyper_connection_mixer.*` for the norm lookup. No weights or repository runtime files were modified.

| Receiver | Weight files visible in model directory | Base validation NLL | NLL after two steps | Metal peak GiB |
|---|---|---:|---:|---:|
| Stock K=36 | 11, 12 and MTP | 0.180279 | 0.151799 | 6.446 |
| Filtered K=36 | 11 and 12, 4.675 GiB | 0.102186 | 0.096436 | 6.446 |
| Filtered K=39 | 12 alone, 2.138 GiB | 0.102186 | 0.098431 | 1.321 |

The two K=36 runs used the same cached inputs. The changed loss **before training** establishes that the mixer collision affects predictions. Agreement between the filtered K=36 and K=39 baseline losses is encouraging. A comparison with a trusted full model remains necessary. The K=39 run used its own matching cache and peaked at 1.912 GiB logged process RSS during training. RSS and Metal memory can overlap. This was a same-host handoff between MLX processes. No network transport, CUDA conversion, generalization or adapter reload was tested.

## How the four targets change the design

I used the following public variants to interpret the model names. The sizes are indexed tensor bytes from each model's `model.safetensors.index.json`, excluding unindexed assets. For these downloads I inspected metadata and tested backend initialization only. No public weights were downloaded for this comparison. The local Qwen4 packs above are separate.

| Model and configuration | Revision | Indexed GiB | Routed experts per block / selected per token | BF16 GiB for all routed matrices in one block | First experiment after loader support |
|---|---|---:|---:|---:|---|
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json) | `5703cc2` | 18.185 | 128 / 8 | 1.898 | K=18, six final layers |
| [Qwen4 35B A3B FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/config.json) | `96ea0a8` | 56.025 | 256 / 8 | 1.500 | K=39, then 38 and 36 |
| [Qwen 3.8 Flash Next FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/blob/main/config.json) | `7fb48d7` | 172.762 | 512 / 10 | 4.688 | K=46, then 44 |
| [DeepSeek V4.1 Flash 1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/config.json) | `08c8657` | 475.241 | 384 / 6 | 25.313 | K=39 after validating shared state |
| [DeepSeek V4.1 Flash 1017 Sushi 1.75 bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw/blob/main/config.json) | `85ac663` | 120.173 | 384 / 6 | 25.313 | Evaluate sibling packed trainer first |

The BF16 column is `3 × expert count × hidden width × intermediate width × 2 / 2^30`. It illustrates the risk of decoding a whole block. Routing selects a few experts for one token, but a sequence can touch many. The estimate excludes attention, shared experts, lookups, the vocabulary head and all training workspace.

**Inkling 2 Mini.** Both LayerStream backends failed initialization with the public configuration in this environment. The MLX path rejects `inkling2_loop` and the Torch causal model factory rejects the conditional generation config. The weight selector also misses the text embedding and head. Support ModelOpt NVFP4 and its scales explicitly. Preserve the native six-layer prelude, three passes through layers 6–17 and six-layer ending, for 48 layer visits. The sibling `inkling-mini-tune/coda_probe.py:95–138` demonstrates capturing the residual plus three prior depth blocks before layer 18 and applying `final_input` after layer 23. Keep the loop together. Start with attention LoRA on the ending and activation checkpointing on the 24 GB GPU. Test native versus replayed outputs in the same differentiation context.

**Qwen4 and Qwen 3.8 Next.** Both public model configs initialized, but this does not establish weight compatibility. The raw publisher layout includes `model.language_model.layers.*`, per-expert projections and sharded n-gram weights. Audit the expert conversion and normalization in `mlx_backend.py:551–655` and the Torch embedding and head lookups in `torch_backend.py:727–770`. Resolve the publisher's tokenizer explicitly. For example, [Qwen4's tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/main/tokenizer-compat) is nested, so the root download filter can miss it. Require a golden prompt with exact token IDs and reject the byte fallback in `data.py`. Next has 48 layers and wider four-stream activations. Validate the final two layers on the 24 GB host with packed experts before adding more. Use the sibling `loopedqwen/qwen4_exp_mlx.py` as another reference.

**DeepSeek V4.1 1017.** Both variants failed the current Torch and MLX initialization probes. Torch did not recognize `deepseek_v41` and the installed MLX-LM path rejected the Engram layers. The earlier synthetic V4 test covers a different architecture. One block's expanded routed matrices alone exceed the 24 GB GPU. Keep them packed and decode work in bounded tiles. The [inference configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/config.json) specifies Engram layers 1 and 14, shared KV sources 2, 8, 14 and 20, and index sources through layer 36. The sibling `mlx-stq-trainer/src/exl3_mlx/prefix/producer.py` already saves hidden and pre-attention state, shared KV, index keys, selections and candidates. Start from its layer-20 handoff, evaluate a second frozen pass through layer 38, then identify exactly which tensors the last layer still reads. Reuse its packed expert work in `qmm_moe.py` where applicable. Treat this as the highest-risk target until a measured step fits.

## How to use the machines together

**Split the corpus first.** Freeze the global train/validation assignment by source document before sharding. Tokenize once with the exact model template. Preserve row IDs, token boundaries, labels and masks. Give workers disjoint length-bucketed batches of whole examples. Use large enough batches to amortize each streamed pass over the weights. A single trainer can shuffle across all completed batches and own the optimizer, without synchronizing each step with a slow device.

| Machine | Assign first | Gate for more work |
|---|---|---|
| Linux, 24 GB GPU and 64 GB RAM | Coordinator, authoritative cache index, local NVMe for large tables, eventual primary trainer | Check GPU model, supported kernels and actual free memory. Validate the CUDA loader, loss and gradients on the same pack before accepting MLX activations. |
| Linux, 4 GB GPU and 32 GB RAM | Deduplicate, tokenize, verify packs and serve local data. Benchmark CPU or GPU frozen stages separately. | Try short Qwen4 prefixes or last-layer LoRA only with a compatible packed backend. A 4 GiB Metal result cannot predict CUDA peaks. |
| M1 Mac, 8 GB unified | First candidate for a small MLX compute worker. Try Qwen4 K=39 at 128 tokens first, rank 4 and batch 1. | Measure actual swap, memory pressure and end-to-end rate at 128, 256 and 512 tokens. Prefer cached suffix work if random SSD lookups dominate. |
| iPhone 17 Pro Max | Review and label examples or compare outputs through a client | LayerStream has no iOS training worker. A native port, memory and thermal tests and restartable jobs would be needed. Leave it out of synchronous training. |

The current demonstrated trainer is the M2 Max. Of the listed machines, the 8 GB M1 is the smallest promising MLX experiment. No physical minimum was established. The Linux machines can help with the corpus immediately. Their usefulness for these exact model formats depends on backend work.

**Budget the transfer as well as the memory.** With BF16 and no packing overhead, the following sizes follow from the model dimensions. The Inkling estimate assumes four equal-width streams and DeepSeek's row is a lower bound. Measure the actual serialized state before placing a cut.

| State per token | Values | MiB per 512 tokens | GiB per million tokens |
|---|---:|---:|---:|
| Inkling ending, 4 × 2,304 | 9,216 | 9 | 17.17 |
| Qwen4, 4 × 2,048 | 8,192 | 8 | 15.26 |
| Qwen 3.8 Next, 4 × 2,560 | 10,240 | 10 | 19.07 |
| DeepSeek, 4 × 5,120, hidden only | 20,480 | 20 | 38.15 |

One million Qwen4 tokens take at least 131 seconds across a 1 Gbit/s link, before overhead. Keep the cache next to the trainer across epochs. Introduce compressed activations only after measuring logit and gradient error. Never combine different quantized bases, even if they share a model name.

**Split layers when storage or measured throughput warrants it.** A proposed Sushi pipeline places embedding and layers 0–1 with the 38 GiB table, sends activations to a worker holding layers 2–38 and writes a K=39 cache for the trainer. Pipeline separate batches. Each extra frozen cut sends another 8 MiB per 512 tokens. A cut within trainable layers also needs gradients going back every step and coordinated optimizer updates. Avoid routing individual experts over a LAN. If two comparable devices can each hold the suffix, replicate it, divide the corpus and synchronize LoRA gradients weighted by supervised tokens at each update. Independent adapter averaging changes the optimization.

**Configure workers from measurements.** Add a cache-only producer and a trainer that refuses cache misses. Register backend, device, supported formats, free host and device memory, SSD space and bandwidth, link rate and model fingerprints. Benchmark representative length buckets per stage. Admit a task only if all required kernels and state are available and measured peaks leave headroom. For a first policy, reserve 20% of available memory after system overhead. Assign batches to the earliest predicted finish using queued time, observed seconds per token and transfer time. Recalibrate as machines heat up. Keep a worker only if it improves complete job time.

Each worker should publish immutable, checksummed packs under its own job ID. One coordinator verifies model and tokenizer content hashes, codebook versions, cut, state schema, row identities and checksums, then commits the manifest once. Retry expired work by row ID. The current shared index can lose concurrent writes. Keep original shards and disable purge. Multi-node orchestration and cross-backend parity checks are proposed changes.

**Release order.** Correct mixer selection and weight coverage first. Establish Qwen4 reference logits and adapter reload. Integrate the Sushi n-gram reader and STQ kernels, then repeat the one-layer handoff on two physical machines. Add Inkling's native state, scale the Qwen path to Next and tackle DeepSeek's shared state and packed experts last.
