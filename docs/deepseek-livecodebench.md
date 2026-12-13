# DeepSeek Flash 1017 on a LiveCodeBench v6 subset

Start with one Mac. One machine with the complete pack can precompute training examples, train the final block, and serve base and tuned answers in sequence. The second local process below is a correctness check. It shares the GPU and disk with the first process.

## Get the weights and questions

Use the LayerStream MLX environment, Python 3.11 or newer, and a compatible local [training engine](low-memory-training.md). The pack is [Sushi STQ 1.75 bpw, revision 2.0](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw/tree/85ac663033b6df19c8fed4fb820b0fd21266d435). Its 109 files total 311.22 GiB. Allow extra disk space for states, outputs, and macOS. From the project root run

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/../mlx-stq-trainer/src"
model="$PWD/models/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
python scripts/stage-deepseek.py "$model"
python scripts/stage-deepseek.py "$model" --download
```

Without `--download` the script verifies existing files and reports the remaining bytes. Optionally add `--reuse /path/to/existing/files` to stage matching local files, even during the initial check. This uses copy-on-write clones on the same APFS volume and symlinks on other filesystems. Keep any linked originals. Downloads resume from partial files and must match the pinned publisher SHA-256 or Git blob ID. Both Engram files are required for new rows and full generation.

For the [Lite v6 problems](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/main/test6.jsonl), use a fresh folder or reuse a verified local copy.

```bash
bank=runs/livecodebench-v6
mkdir -p "$bank"
test -f "$bank/test6.jsonl" || curl -fL -o "$bank/test6.jsonl" \
  https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl
layerstream lcb prepare "$bank/test6.jsonl" "$bank"
```

The source checksum and fixed order of 20 IDs are pinned in `livecodebench.py`. The selection matches the local trainer's `bench/lcb_v6_20.txt` and comprises seven LeetCode and thirteen AtCoder questions. Inspect `bank.json` for the exact IDs. Only the question and starter code go into the prompt. Keep test cases and solutions out of training and prompts. The comparison checks the run's data receipt and looks for normalized question text in training and validation. Review paraphrases separately. If you repeatedly choose data based on these questions, reserve a separate unseen set for your final quality measurement.

## Train once, then try different data

```bash
bash scripts/test-deepseek.sh "$model" ds41-lcb
```

This plans for a 24 GiB target with a 4 GiB reserve per MLX process. It uses four unrelated Python examples and one validation example, 128 tokens maximum, LoRA rank 4 on `wq_a` and `wo_b` at layer 39, and two optimizer steps. It produces a cache, replays it in one process with standard and optimized execution, then runs two local ranks and checks the exported weights against the first run. Use a fresh name each time. The memory limit covers MLX allocations in each process. A 24 GiB physical machine should run just one at a time until you have measured total memory pressure.

For your own data, follow the [DeepSeek data format](deepseek-data.md). Split training and validation explicitly. Prepare a pool with `train --cache-only` and use `train --require-cache --cache-dir runs/POOL` with the same pack, encoder, and split roles. You can select or reorder cached rows. New rows need a new producer run. A parent folder of producer runs can supply the union of their states. The consumer verifies checksums and copies selected states to its own run. Conflicting roles, incompatible producer identities and missing rows stop the run.

## Measured training pilot

The 64 GiB M2 Max processed 285 tokens in five examples, with sequence lengths up to 70. The cache took about 261 s and 11,898,501 bytes on disk. Peak MLX allocation was 6.18 GiB for pre-caching and 5.08 GiB for single-process training. The two optimizer steps took 6.06 and 5.58 seconds in one process. With two processes sharing this Mac, the slower rank took 3.64 and 3.53 seconds. Including setup, verification and export, telemetry covered about 18 and 16 seconds respectively. The two-process peak is per rank. These figures do not establish that a physical 8 GB Mac can train this model.

All three exports reloaded and had identical SHA-256 digests. The single validation example had slightly worse loss after the two updates. This test demonstrates the training and export path. It does not demonstrate a quality improvement or establish speed across a physical network.

## Share expert reads on one Mac

For this five-row pilot, adding `--deepseek-group-size 5` let the frozen layers process all five rows in one pass. Cache preparation took 132 s at a peak of 4.12 GiB on the same Mac. The state hashes matched the sequential run. The option accepts 1 through 8 and defaults to 1. Rows keep their original lengths. During training a group can only include examples already assigned to that rank in the current optimizer step. Keep `--batch-size 1` and use `--grad-accum` to set the number of examples per update.

The same two optimizer updates took 4.42 and 4.39 s with grouped reads. Adding `--deepseek-expert-cache-gb 8` on a cached replay brought those to 2.94 and 2.97 s at 11.17 GiB peak MLX allocation. Every exported adapter matched the original byte for byte. These are short runs on one 64 GiB M2 Max. File cache warmth and sequence lengths affect the comparison.

The expert cache option enables experimental prefetch and lazy decoding. Use 0 for prefetch without retaining experts, or 1–8 for a per-process cache of decoded final-layer experts in decimal GB. Omit it for the engine defaults. This RAM allocation is separate from the disk cache of frozen states. Check the observed peak with your own workload before raising the group size or running multiple ranks.

For short completions, try `--deepseek-skip-prompt-experts`. This experimental option keeps full attention and skips routed experts in the **last** feed-forward layer when none of their positions in that example predict a supervised token. The final prompt position predicts the first answer token and is retained. Experts with any contributing positions keep all their original rows to preserve arithmetic. With this option, grouping and a 4 GB expert cache, the two Python updates took 3.20 s total at 7.71 GiB peak. The adapter matched the reference.

## Use a small Mac for cached training

A worker can use a 4.56 GiB subset of the model, the expected training and validation JSONL files, and the producer's `deepseek_states.json` and `states/`. The five Python states used about 11.35 MiB. Leave room for the environment, a copy of selected states per run and outputs. Each worker needs a compatible MLX engine. Use a trusted producer. The worker can check receipts and tensor digests but cannot independently reproduce the skipped layers.

```bash
worker="$PWD/models/ds41-worker"
python scripts/stage-deepseek.py "$worker" --suffix-only --download
EXL3_EXPERT_CHUNK=1 layerstream train --model "$worker" --backend mlx --boundary-layer 39 \
    --target-memory-gb 8 --max-seq-len 128 --lora-rank 4 --lora-alpha 8 \
    --cache-dtype bf16 --quant-mode stq_175 --batch-size 1 --grad-accum 2 \
    --data "$PWD/examples/deepseek-python-train.jsonl" --val-data "$PWD/examples/deepseek-python-val.jsonl" \
    --require-cache --cache-dir "$PWD/runs/ds41-lcb-cache" --deepseek-group-size 2 \
    --deepseek-expert-cache-gb 0 --deepseek-skip-prompt-experts \
    --steps 2 --lr 0.0001 --output runs/ds41-worker-test
```

Use `--reuse "$model"` instead of `--download` when staging from a local full pack. The download script reserves an additional 20 GiB of disk headroom. Keep the complete pack on the producer for new inputs, preview verification and full inference.

### Physical 8 GB M1 Mac mini results

The seven-file worker, Python environment, cached states and test outputs occupied about 5 GiB. With the settings above, the two Python optimizer updates took 11.33 s on the M1 and 4.59 s on the M2 Max. The mini used 2.99 GiB peak MLX memory and 3.43 GiB peak process footprint. Both Macs generated the same held-out midpoint function despite small differences in the adapter tensors. No swap use was observed on the mini. The generic fit estimate exceeded the budget for this case. This measured result only covers short cached rows, one final block, rank 4, small expert chunks and the prompt optimization above.

For the ten-step Java experiment below, the mini took 26.50 s of optimizer time versus 9.36 s on the M2 Max with the same low-memory configuration. With 1 GB of decoded experts on the mini and 4 GB on the M2 Max, the solo times were 25.06 s and 7.05 s respectively. On a two-machine MLX ring over SSH, a 3-to-1 split favoring the M2 Max took 7.66 s on the coordinator. A 2-to-2 split took 13.59 s. For these short runs, use the mini for independent experiments when available. Measure new workloads before choosing a split. These figures exclude startup, validation and export.

## Try a controlled data change

```bash
bash scripts/test-deepseek-preferences.sh "$model" ds-preferences
```

The script creates two small synthetic datasets with matching prompts. Four examples always recommend Go in one dataset and Java in the other. It combines the two caches and replaces the first zero, one, two, three or four completions with Java. For each mix it trains a fresh adapter from the same base and checks four different projects. The order of the two options alternates. This tests whether the adapter can learn a team preference. It does not measure coding skill.

To replay only the preview in a fresh process, use the same environment as training and run

```bash
.venv/bin/python -m layerstream.deepseek_preview runs/ds-preferences-{go,mix1,mix2,mix3,java} \
    --repeat 3 --expert-cache-gb 4 --skip-prompt-experts
```

The experimental preview reads validation states for up to eight distinct paths of at most 128 tokens each. Use the same held-out prompts in the same order across runs. Each model predicts over the entire vocabulary. The preview accepts a token only along the exact generated prefix and requires agreement between paths sharing that prefix. Only a predicted end token sets `complete` to true. A cache miss returns the generated fragment with `complete` false. Use full generation for missed branches and open-ended questions. MLX and Sushi can also disagree due to differences in inference arithmetic.

### Measured preference experiment

The M2 Max took about 95 s per eight-row cache. The ten optimizer updates took 6.70–7.12 s per mix. Training telemetry including initialization, validation and export spanned about 10 s per run. Preview startup took 3.12 s. Each warm comparison took a median of 0.57 s for all four prompts. These are separate processes. The warm figure excludes training and startup.

| Java examples out of four | Image resizer | Scheduler | Database proxy | Metrics exporter |
|---|---|---|---|---|
| Base | Go | Go | Go | Go |
| 0 | Go | Go | Go | Go |
| 1 | Go | Go | Go | Go |
| 2 | Java | Java | Java | Go |
| 3 | Java | Java | Java | Java |
| 4 | Java | Java | Java | Java |

All 24 outputs matched fresh greedy generations with the SSD-streaming Sushi build. Fresh generation including runner startup took a median of 39.7 s per group of four. This is one seed and one order of replacements. The exact prompts that changed matter, so the split observed here cannot predict a general threshold.

## Compare generated code

Use a Sushi build with native DeepSeek `--lora` support. Check its help first. The legacy weights-only SSD budget and the newer total-memory budget have different meanings. This example is for a 64 GiB Mac with the legacy build.

```bash
export LAYERSTREAM_SUSHI_BIN="$PWD/../sushi-dsv41-lora-up2/zig-out-m1b/bin/sushi"
layerstream lcb compare runs/ds41-lcb-single "$bank/test6.jsonl" \
  --ssd-budget 28 --count 1 --tokens 1024
```

The two runners use consecutive loopback ports starting at `--port` (default 18753). Raise `--count` up to 20 for a wider comparison. For newer builds use `--memory` instead of `--ssd-budget` if supported. The command prints an evaluation directory under the run. Studio shows generation progress and the paired outputs. The evaluation saves `base.json`, `final.json` and `report.json`. Each completed greedy response is cached in `runs/.deepseek-answers` by model file metadata, runner digest, adapter digests, prompt, and generation settings. Repeating a comparison can reuse both sides. A new adapter needs fresh decoding for its side. The next token can change every subsequent input, so reusing the old continuation would hide the effect of training. A response that reaches the token limit is marked unfinished. Increase the limit to retry.

To check correctness, use a local Docker engine with the `python:3.12-slim` image installed. Substitute the evaluation directory printed above.

```bash
job=runs/ds41-lcb-single/evaluations/EVALUATION_ID
layerstream lcb grade "$bank/test6.jsonl" "$job/base.json"
layerstream lcb grade "$bank/test6.jsonl" "$job/final.json"
```

Each case gets a disposable, resource-limited, non-root container without network access or host mounts. Never run generated solutions directly on your host. Add `--public-only` for a quick check. The full check writes `*.lcb-results.json` using the public and private tests for each question. This is a local Python grader with JSON comparisons for method returns and whitespace-token comparisons for stdout. The small selection, prompt and execution limits differ from the official leaderboard.

## When more machines help

* **New data** — Split independent examples across full-pack producers and collect their receipts and state directories. Prefix preparation runs once for each new sequence. Use consistent split roles on all producers.
* **Cached training** — Each MLX rank needs the selected states, original data, config, tokenizer, index, globals and layer 39 trunk and experts. Launch with the MLX ring on a trusted network. Set `--deepseek-rows 2,1` with `--grad-accum 3` for a worker twice as fast as its peer. Counts are positive and sum to the global accumulation size. All workers verify their inputs and exchange adapter gradients each step. The slowest worker sets the pace. A two-process test on one Mac cannot establish a multi-host speedup.
* **Generated answers** — Prefer independent questions on full-model replicas. For externally managed servers, use `layerstream eval` with `--engine sushi`, `--prompts` pointing to the prompt bank, one `--server-url` and additional `--replica-url` values. Supply the same `--server-model` on each, provision the same weights and adapter yourself, and use authenticated tunnels for remote hosts. Model names alone cannot verify the loaded weights. This path schedules another question when a worker is free and restores bank order before grading.

## Generated-answer pilot

On the same Mac, the first two questions produced identical text with the base and the reloaded adapter. Question 3697 failed a private test on both runs. Question 3714 passed the public and private checks on both. The 829-token answers took 167–168 seconds each, and the 1,009-token answers took 200–202 seconds each, excluding server startup. The one-question paired replay with two exact cache hits took 0.59 seconds including CLI startup. Fresh answers after a weight change still require decoding. Two questions are insufficient to draw conclusions about model quality.

After grading, Studio shows each outcome alongside the matching answer. Changing the answer or its source file invalidates the grade association.
