# LayerStream review and distributed training plan

> This review describes the original checkout. See [low-memory training and current test results](low-memory-training.md) for subsequent fixes, supported formats and commands.

**For Qwen4 Sushi STQ, Inkling 2 Mini, Qwen 3.8 Flash Next and DeepSeek V4.1 Flash 1017, start with the [target model review](target-model-review.md).** It covers the local Qwen4 checkpoints, a mixer loading bug and a cache handoff test. The dense model results below are baseline tests.

Reviewed commit `245f62a` on December 11, 2026. Findings describe that revision. The cluster design below is a proposal.

**Start with one 24 GB CUDA trainer.** Use the other computers for independent work, first data preparation and then frozen-prefix computation if a benchmark shows a net speedup. Keep the phone out of the critical path. I would invest in reliable single-machine results and portable caches before implementing synchronous multi-node training.

The strongest positive result was a 5.75 GiB checkpoint trained with a 4 GiB Metal limit. The biggest risks are future-token leakage on one attention path, incomplete checkpoints, stale shared caches and optimistic memory plans. For now I would use ordinary suffix LoRA on a validated dense architecture, with a private cache, original shards retained and a verified adapter reload.

[Measurements](#what-i-verified) · [Findings](#findings-in-priority-order) · [Machines](#which-machines-are-worth-using) · [Distributed design](#distributed-training-design) · [Worker policy](#example-worker-policy)

## What the technique buys

Keep the embedding and layers `[0,K)` fixed. Compute their output once for each distinct token sequence, store it, and train low-rank adapters in `[K,N)`. For a deterministic prefix, identical inputs and an exact boundary representation, this preserves the suffix gradients of training with that same prefix frozen. A lossy cache, different attention mask or different base quantization changes that comparison. Architectures needing cross-layer keys, per-token lookups or recurrent state require those inputs at the cut too.

This works best for repeated epochs, adapter experiments and small domain or style changes on a fixed corpus. New tokens, a new template, a different cut or modified prefix require new computation. A new run also starts fresh adapters unless explicitly resumed or warm-started. A cache hit only saves prefix work. One pass over continuously changing data earns little reuse. A new prompt still needs the prefix at inference time.

The full checkpoint can exceed both RAM and VRAM. The largest live embedding, block or loading transient must fit during precomputation. The head, resident suffix, any temporary streamed block, activations, gradients, optimizer and loss workspace must fit during training. Disk and host RAM have separate limits. The method cannot update the entire base while reusing these activations.

## What I verified

The existing suite passed **18/18** with Metal and local UI socket access. This includes synthetic Llama, MoE, looped and DPO paths. The 24 GB limit test changes the check to one byte on a tiny model (`tests/test_adversarial_regressions.py:456–507`). It does not benchmark a flagship checkpoint.

On a **64 GiB M2 Max**, MLX 0.32.5 and MLX-LM 0.32.2, I ran five rank-8 SFT steps with the repository sample, batch and accumulation both 1, max length 512, target 8 GiB, and a 4 GiB MLX limit. The four examples contain only 153 tokens, with 64 supervised targets, three training examples and one validation example. The longest is 64 tokens. A Metal allocation limit leaves host allocations, file cache, OS pressure and bandwidth different from a physical 8 GB M1.

For [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json) revision `7ae5576`, K=16, the MLX training peak was 0.650 GiB and the largest logged process RSS during steps was 1.336 GiB. These measurements overlap on unified memory. I compared the unadapted suffix to a full MLX-LM forward using exactly LayerStream's token IDs. NLL is mean negative log likelihood over all 64 supervised positions, lower is better. Agreement counts matches to the full model's top prediction, regardless of the correct answer.

| Boundary representation | NLL | Top prediction agreement |
|---|---:|---:|
| Full reference | 2.328574 | 64/64 |
| BF16 | 2.328574 | 64/64 |
| `fp8` | 2.327165 | 64/64 |
| `int4` | 2.395677 | 60/64 |

This is a numerical smoke test. The one-example validation NLL fell from 1.291865 to 0.901122 with the default cache. No generalization or universal cache-quality conclusion follows. The `fp8` cache uses signed INT8 and a BF16 scale per 32 values (`quant_cache.py:73–89`).

The 0.5B **PEFT export loaded successfully** into the full Transformers model on CPU (PEFT 0.22.0, FP32 compute, 96 LoRA tensors). NLL on the same 64 targets changed from 2.325106 to 1.166295. The MLX-LM export needed the metadata correction below.

### A real checkpoint larger than the accelerator budget

I then trained [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/config.json) revision `aa8e725` with **5.748 GiB of BF16 weights** in the same 4 GiB Metal budget. The first 28 blocks were frozen. The last eight had 2,490,368 trainable LoRA parameters. The machine had enough physical RAM for the full model. This tests the accelerator budget only.

| Five-step run | Prefix time | MLX training peak | Largest logged step RSS |
|---|---:|---:|---:|
| Repository sample | 2.752 s | 1.980 GiB | 3.360 GiB |
| Four synthetic 507-token rows | 3.325 s | 2.500 GiB | 3.400 GiB |
| Same synthetic data, new run | 0.000 s as logged | 2.500 GiB | 3.366 GiB |

The synthetic rows used prompts `Copy word 0` through `Copy word 3` and 500 repetitions of ` test` as each completion. This stresses the output head, with 501 supervised positions per row. The planner predicted 2.13 GiB. All four cached rows were reused on the third run and all five reported losses matched the second. Reuse still requires loading the trainable suffix. To reproduce with a local checkpoint and a new temporary workspace, set `MODEL_DIR` to that snapshot and run from the repository root.

```bash
work=$(mktemp -d)
uv run layerstream train --backend mlx --target-memory-gb 8 --model "$MODEL_DIR" \
  --data examples/sft_sample.jsonl --output "$work/runs/sample" \
  --boundary-layer 28 --quant-mode bf16 --cache-dtype bf16 --stem-ram-gb 0 \
  --max-seq-len 512 --ce-chunk-tokens 64 --grad-accum 1 --lora-rank 8 --steps 5
```

## Findings in priority order

Paths below are relative to `src/layerstream/` unless marked otherwise.

### Fix before trusting training results

1. **Future-token leakage in the Torch DeepSeek path.** In the two-layer DeepSeek V4 fixture from `tests/test_adversarial_regressions.py:357–388`, I changed only the last ID in `[1,3,4,5,7]` to 8. At K=1 the maximum absolute difference across the first four BF16-cached positions was **0.015137** versus **5.6e-9** in the ordinary Transformers forward with the same BF16-rounded weights (CPU, Transformers 5.27.1). The eager path receives empty sliding and compression masks in `backends/torch_backend.py:648–701`. This can reward looking ahead during teacher forcing. Construct the architecture's real masks and position inputs, reject unsupported cuts, and test prefix invariance and reference logits for each attention type. This finding is specific to the tested path.
2. **Torch full-suffix updates are lost.** A two-step, all-resident tiny Llama run with `--train-full-suffix` finished with a nonzero gradient. Its checkpoint contained only `optimizer.pt` and `state.json`, and PEFT only a config. The optimizer does not contain updated model parameters. Compare `backends/torch_backend.py:922–926` with `1624–1672` and `1687–1718`. Disable this option until the actual trained tensors, optimizer and reload path round-trip. Exclude it from LoRA memory estimates.
3. **MLX export failed in the advertised consumer.** The real 0.5B adapter was rejected by `mlx_lm.load(..., adapter_path=...)`. The export writes leaf names such as `q_proj` where the loader matches layer-relative paths. In a temporary copy I changed only `lora_parameters.keys` to `self_attn.{q,k,v,o}_proj` and `mlp.{up,down}_proj` expanded as six strings. Reload then matched the internal checkpoint on all 64 top predictions and NLL 1.154724 using the BF16 boundary. Derive paths from actual wrappers in both exporters (`backends/mlx_backend.py:1702–1736`, `backends/torch_backend.py:1720–1750`). Test reload in each consumer, including non-default targets and frozen readout. A file-existence assertion misses this.
4. **Cache identity and concurrent writes can silently change results.** Changing a local embedding tensor in place left `identity_sha256(2)` unchanged. It hashes config, names and filenames (`shards.py:355–367`). Two cache objects opened before either wrote, each adding and flushing a different key, left only the second key indexed (`quant_cache.py:277–313,345–374`). Scratch paths are shared too. Pin a revision and verified weight digests, include the prefix execution recipe, format and grouping, make scratch private, and publish immutable packs. Bind DPO reference scores separately to the entire reference model, suffix quantization and label mask. Today scores attach to token keys alone (`backends/torch_backend.py:1194–1219`). A row digest is saved but not checked on resume (`trainer.py:55–68,424–443,597`). Validate data, split, seed, optimizer schedule and model before restoring.
5. **Local purge can destroy the source checkpoint.** Only remote IDs get staging in `trainer.py:254–267`. The local path can unlink prefix files and even symlink targets in a blobs directory (`shards.py:584–612`). The existing E2E test expects local deletion. Restrict deletion to worker-owned staging files after committed output. Leave purge off for original models, shared caches and concurrent workers.

### Fix before publishing fit or quality claims

- **False-positive fits.** On Metal, `plan --model llama-3.3-70b --target-memory-gb 8 --boundary-layer 54 --max-seq-len 512` reports 3.86 GiB with eight pinned and 18 streamed. Its own total suffix weights estimate is 5.83 GiB against 4 GiB usable. MLX retains all 26 blocks (`backends/mlx_backend.py:881–885`). Torch does stream, but keeps unpinned BF16 arrays in RAM, initially also building CPU modules, and rematerializes full-precision linears (`backends/torch_backend.py:849–874,1088–1147`). On a simulated 4 GiB CUDA / 32 GiB host the same cut reports 2.29 GiB with 25 streamed blocks. Just their BF16 arrays require about 39.8 GiB of host RAM.
- **Pre-cache and disk estimates miss hard limits.** `hardware.py:287–297,372–428` uses total device memory, floors usable memory at 2 GiB, caps the pre-cache estimate at the budget, and never gates on disk or host fit. Prefix loads normally lack suffix packing (`backends/torch_backend.py:762–772`, `backends/mlx_backend.py:781–787`). For [Qwen3-235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json), routed experts alone are 128 × 3 × 4096 × 1536 × 2 bytes = 4.50 GiB per BF16 block. The 8 GiB Metal plan predicts 1.21 GiB for phase one. Selecting eight experts per token does not reduce the stored layer to eight experts. Native packed checkpoints require separate measurement.
- **Quantization names and actual storage differ.** For BF16 input, Torch's `nf4` and `mxfp4` requests share an affine integer packer. A nominal 3-bit tensor becomes 4-bit and 6 becomes 8. At group 32 the two BF16 metadata values add one bit per weight, so even 2-bit codes require at least 3 bpw. Only plain linear modules qualify. The head stays at compute precision. See `backends/torch_backend.py:54–115,164–186,543–549,819–847,894–907`. STQ/EXL3 labels do not establish native resident kernels. Report observed packed bytes, unconverted tensors and temporary unpack space per backend.
- **The first command can plan a different model.** The quickstart's remote 0.5B ID returns generic 8B/32-layer defaults, then the local config estimates 0.6631B/24 layers instead of about 0.494B with grouped-query attention and tied embeddings (`config.py:293–313,354–363,413`). Read the pinned config and safetensor headers, expand aliases before download, and label unresolved IDs unknown. Negative plans still exit zero (`cli.py:51–86`) and training proceeds (`trainer.py:284–337`). The quickstart also writes to the global skills directory and detaches immediately. Make installation optional, expose a foreground smoke test and stop before expensive work on unsupported configurations.
- **Training and evaluation can reward the wrong behavior.** Generic role strings differ from Qwen's native template. Separate prompt/response encoding risks extra special tokens. Missing tokenizers can fall back to bytes. With fewer than three groups, validation duplicates training rows (`data.py:107–108,177–200,237–244,399–402`). Use the model's template and target span mask, require a real tokenizer, flag demonstration metrics, and show dropped examples. Builtin CLI eval reads a saved report (`cli.py:239–245`). Add fresh evaluation on a held-out set, DPO preference accuracy and reload checks on the intended serving base.
- **Mixed-backend updates are not interchangeable.** MLX looped loss lacks the Torch KL term, and the two paths weight the previous-depth margin and square-root document loss differently (`backends/mlx_backend.py:1250–1332`, `optimizations.py:382–445`). Both collect DPO pairs into dictionaries, collapsing repeated draws. The trainer flattens token-budget batches before row-at-a-time execution (`trainer.py:499–511`). Compare one-step gradients, multiplicity and uninterrupted versus resumed weights before combining trainers.

## Which machines are worth using?

Assume NVIDIA GPUs with working CUDA, fast local SSDs and a trusted LAN. GPU generation, driver support, current free memory and sustained throughput matter. With unsupported GPUs use CPU roles. These are starting experiments, not certified limits.

| Machine | First job | Practical training trial | Main constraint |
|---|---|---|---|
| Linux, 24 GB VRAM + 64 GB RAM | Primary trainer, checkpoint owner and baseline prefix builder | Validate 3B/7B, then 32B with last 8–12 blocks or 70B with last 4, increasing to 8 after profiling | Budget 18–20 GiB initially. Benchmark BF16/FP16 first with every suffix block pinned. Larger MoE blocks can exceed VRAM before any LoRA step. |
| Linux, 4 GB VRAM + 32 GB RAM | Data validation, tokenization, cache verification, then benchmark frozen blocks | Start with 0.5–3B, last 2–4 blocks. Try a single 7B block at 128–256 tokens if the GPU supports the kernels. | Plan around 2–2.5 GiB free for tensors initially. At 70B, a 16-bit head plus one block already costs 3.55 GiB. A prefix block might fit separately. |
| M1 Mac, 8 GB unified | Independent MLX small runs, data work, then prefix shards if competitive | Start with 0.5–3B, last 2–4 blocks, 128–512 tokens. Test 7B last 1–2 at short context after profiling. | Target 4 GiB MLX, leave room for macOS, Python and loading copies. Watch swap and sustained memory pressure. Avoid plans requiring MLX suffix eviction. |
| iPhone 17 Pro Max | Review or label examples, compare generated answers | No current LayerStream iOS worker. A Swift app could pilot short, cancelable evaluation or scoring tasks. | Measure per-app memory, thermal state and foreground uptime. Never require the phone at an optimizer barrier. |
| CPU-only helper | Streamed validation, tokenization, deduplication, checksums | A 2–4 core computer with 4–8 GB available can help on bounded batches. | Requires chunked inputs. Current dataset loader materializes the corpus. Check net savings before scheduling. |

For the phone, [Apple documents variable per-app memory limits](https://developer.apple.com/documentation/os/os_proc_available_memory) and [background execution constraints](https://developer.apple.com/documentation/uikit/extending-your-app-s-background-execution-time). The [MLX Swift examples](https://github.com/ml-explore/mlx-swift-examples) demonstrate native iOS training of a small classifier and LLM inference. Porting LayerStream's data, checkpoint and adapter conventions would be a separate project.

### Where the estimates come from

For dense grouped-query models with head dimension `H/A`, hidden width H, MLP width I, vocabulary V, A query heads and G KV heads, count approximately `2H²(1+G/A) + 3HI` weights per block and `VH` for the output head. Multiply by two bytes at 16-bit precision. These are lower bounds, excluding transients, adapter state and runtime. Numbers use GiB and one million input tokens, including prompts.

| Model configuration | Block | Head | Four blocks + head | Eight blocks + head | Packed cache at 1.0625 B/value | BF16 scratch if spilled |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen2.5 3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/config.json) | 0.144 | 0.580 | 1.15 | 1.73 | 2.03 | 3.81 |
| [Qwen2.5 7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json) | 0.434 | 1.015 | 2.75 | 4.49 | 3.55 | 6.68 |
| [Qwen2.5 32B](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/blob/main/config.json) | 0.908 | 1.450 | 5.08 | 8.72 | 5.07 | 9.54 |
| [Llama 3.3 70B](https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/blob/main/config.json) | 1.594 | 1.957 | 8.33 | 14.71 | 8.11 | 15.26 |

**Disk can dominate.** A 70B BF16 checkpoint is about 131 GiB. For one million unique tokens allow roughly 155 GiB for base, spilled scratch and packed cache before temporary downloads, checkpoints and headroom. I would provision at least 200 GiB free for this example. For K=76, reading and rewriting a 15.26 GiB scratch set at each layer moves roughly 2.27 TiB of logical data (`quant_cache.py:460–506`). At a sustained 1 GiB/s that alone is about 39 minutes if all traffic reaches disk. OS caching, small per-row NPZ files and compute can substantially change elapsed time. A 256 MiB scratch budget fits only about 16k such tokens. Repeated tiny batches instead reread the prefix weights. Measure both costs. Multi-stream states multiply storage by stream count, and DPO stores both sequences.

**First CUDA trial after small-model parity.** Use a locally verified 80-layer BF16 Llama 3.3 70B directory and representative, independent train and validation files with rows that fit 512 tokens. Set the three shell variables to those paths. This is an unbenchmarked sizing trial with a fresh output and cache, not a quality recipe.

```bash
trial=$(mktemp -d ./trial.XXXXXX)
uv run layerstream train --backend torch --model "$MODEL_DIR" \
  --data "$TRAIN" --val-data "$VAL" --output "$trial/run" --cache-dir "$trial/cache" \
  --objective sft --boundary-layer 76 --pin-suffix-layers 4 --quant-mode bf16 \
  --cache-dtype bf16 --stem-ram-gb 0 --lora-rank 8 --lora-alpha 16 \
  --max-seq-len 512 --ce-chunk-tokens 64 --batch-size 1 --grad-accum 1 --steps 5
```

Start with 8–32 rows and capture allocator peaks including the first optimizer step, host high-water RSS, disk usage, per-phase time and validation. Check the actual GPU dtype and adapter reload. Keep 20% measured headroom as a starting policy. Increase context and suffix depth independently. Use a separate cache for each precision. Compare against a conventional resident LoRA run on a small model, then compare last 2/4/8 blocks on held-out tasks and a retention set. A deeper cut saves memory but reduces the parameters available to learn.

## Distributed training design

Today one trainer owns the dataset, cache, optimizer and checkpoint. Torch selects `cuda:0` or a local fallback (`backends/torch_backend.py:404–410`). GPU count is telemetry. The tensor-parallel flags in `evaluator.py` configure serving. There is no distributed sampler, worker protocol or training collective. Running multiple copies against one cache risks data loss. Separate training runs on different slices produce separate adapters.

| Split | What each worker needs | What crosses the network | Recommendation |
|---|---|---|---|
| Corpus for frozen prefix | Access to all prefix weights, capacity for the largest live stage | Tokens in, final hidden rows out once | First implementation. Heterogeneous and retryable. |
| Contiguous ranges of frozen layers | Only its assigned weights, embedding on the first stage | Intermediate states once per cut, per unique row | Useful if storage or weight distribution limits replication. Slowest stage sets throughput. |
| Corpus for suffix training | Identical suffix, head, trainables and optimizer recipe on every rank | Synchronized gradients every update | Add for comparable fast GPUs after measuring single-node performance. |
| Contiguous trainable layers | Local stage weights, optimizer, buffered activations and recomputation capacity | Forward states and backward gradients every microbatch, every epoch | Consider when a useful suffix cannot fit one trainer. Prefer fast links and homogeneous backends. |
| Within-layer tensor or expert partitions | Compatible kernels, tight synchronization and fast interconnect | Repeated collectives or expert routing within each block | Poor first choice for this LAN. Consider for a block too large to run locally. |

### First implementation

1. **Prepare once.** Split by document, source or conversation before sharding. Deduplicate across splits, preserve both DPO branches as one sampling unit and keep validation fixed. Store token IDs, labels, group and pair IDs, occurrence IDs and original order in an immutable manifest. Identical token sequences may share activations while retaining distinct loss masks and sampling weights.
2. **Extract a cache-only job.** Separate `trainer.py` around `backend.precache_prefix` and `setup_suffix`. Add an explicit read-only training mode which fails on missing keys. Let each worker read a bounded token shard and run the same K, checkpoint revision, prefix precision, masks and positions. First compare BF16 results to the reference on shared sentinel rows of several lengths. Keep workers with incompatible outputs on CPU/data tasks. Recheck after backend upgrades.
3. **Publish immutable results.** Each attempt writes its own scratch and packs. Upload checksummed packs plus a manifest of keys, offsets, shapes, precision and producer version. One coordinator verifies and commits each shard once. Lease expiry permits retry. Ignore duplicates, reject mismatched results and verify full coverage before training. A reader can map keys to worker pack files without unpacking everything. Keep checkpoints and data within approved machines and give each worker access only to the inputs it needs.
4. **Train centrally.** The 24 GB box consumes the global shuffled order locally and owns optimizer, validation and checkpoints. It can build its own prefix shards before training. Measure spare capacity before overlapping jobs. Save manifest hash, sample cursor, RNG and optimizer state together. Treat changed data as a new run. Make completed caches read-only and store DPO references in their own versioned table.
5. **Benchmark end to end.** Compare single-node, plus the 4 GB worker, then plus the M1 on the same cold and warm workloads. Include downloads, scratch I/O, merge, verification and the final wait for the slowest worker. Stop assigning a role if it increases total time.

### Example worker policy

This illustrates proposed scheduler input. It is **not** a supported LayerStream config. Values are starting ceilings in GiB. Recompute available headroom at admission. The M1 has one shared pool. The controller need not reserve a GPU.

```yaml
job:
  model: Qwen/Qwen2.5-3B-Instruct
  revision: aa8e72537993ba99e69dfaafa59ed015b17504d1
  boundary: 28
  cached_dtype: bf16
  max_sequence: 512
  objective: sft
  trainer: linux24
nodes:
  linux24: {backend: torch, roles: [controller, prefix, trainer], vram_cap: 19, host_cap: 48}
  linux4:  {backend: torch, roles: [prepare, verify, prefix_trial], vram_cap: 2.25, host_cap: 22}
  m1:      {backend: mlx, roles: [prepare, prefix_trial], unified_cap: 4}
  phone:   {roles: [manual_review], required: false}
```

**Allocate by eligibility first, speed second.** Each worker advertises available memory, supported dtype and kernels, GPU generation, free scratch, local model hashes, SSD read/write speed, network goodput, power state and sustained tokens/s by sequence-length bucket. Probe the embedding, heaviest layer and longest row it may receive. Check the head, backward and first optimizer step only for trainers. A prefix worker does not need to fit the head or optimizer. A CPU preparation worker needs neither weights nor an accelerator.

Assign the next shard to the eligible node with the earliest predicted finish, using queued time + missing-weight transfer + measured processing + output upload. Avoid double-counting I/O already included in a measured rate. Use large, locality-aware assignments so each worker amortizes one layer sweep over many rows. If the prefix is replicated and already local, three hypothetical effective rates of 800, 150 and 50 tokens/s suggest 80%, 15% and 5% of similar-length tokens. Shrink the tail or reassign unstarted work as rates change. When the 24 GB machine is training, leave it out of that queue unless isolated resources remain.

For a frozen-layer pipeline, profile each layer at each length. Cut the ordered list so the slowest stage's compute plus transfer time is minimized subject to memory and storage. Account for embedding and large MoE layers explicitly. Batch enough rows per stage to amortize reloads. Preserve BF16 across intermediate cuts initially and compress only the final cache. If a cut needs additional state, transport it or disallow that cut.

### What the network costs

At width 8192 and 512 tokens, one BF16 hidden-state message is **8 MiB**. A trainable cut moves at least **16 MiB** including its backward gradient. At 1 Gbit/s this takes 134 ms of aggregate serialization, or 13.4 ms at 10 Gbit/s, before overhead. Overlap and full duplex can hide some of it. A million unique tokens sent once in the packed cache cost 8.11 GiB, about 70 seconds at ideal gigabit speed. Copying a 131 GiB base to a new worker over that same link takes almost 19 minutes. If that worker saves only five minutes of prefix computation, skip it.

For genuine data-parallel updates start with two similar CUDA workers. Separate gradient accumulation from clipping and stepping in `backends/torch_backend.py:1390–1399`. Use one global sample schedule, the same initialization and suffix, and an all-reduce of gradient sums and denominators before clipping and stepping. With the default per-document mean, weight by document occurrences, with DPO by pair occurrences, and with a token-mean objective by supervised tokens. For example, workers processing 3 and 1 equally weighted documents contribute 75% and 25% of the update. A plain average of their local means biases it. Maintain identical step counts, publish one checkpoint and verify a step and resume against the single-process global batch. Independent adapter averaging is a different optimization method.

For Llama 70B with eight rank-8 blocks and the six default targets, FP32 LoRA gradients alone are about 30.5 MiB per step, about 256 ms at ideal gigabit speed for a two-rank exchange in each direction concurrently. Accumulate locally before synchronizing. Avoid broadcasting the frozen suffix every step. Use [PyTorch DDP](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) for matched replicas or explicit trainable-only reductions for the custom streamed path. [PyTorch pipeline parallelism](https://docs.pytorch.org/docs/main/distributed/pipelining.html) provides stage and microbatch schedules if training must span GPUs. Keep recurrent loops in a single stage where possible.

## Release criteria

- The planner rejects impossible peaks, reports unknown architectures honestly and distinguishes estimated from measured results. Test low free VRAM, host limits, disk spill and staging space.
- A reference forward, future-token invariance check, one gradient update, save/resume and an external reload pass for every advertised architecture/backend/format combination. Report quality on independent task and retention sets at matched token budgets.
- A cache worker can fail mid-write, retry and finish without losing or duplicating examples. A mixed-node run matches the single-node reference within a declared tolerance and improves total time on the intended corpus.
- Publish measured rows with hardware, revisions, precision, K, context, token counts, memory peaks, scratch traffic, throughput and validation. Keep untested headline configurations labeled as projections.
