# Loop lab

Run controlled continuation fits of the [Qwen4 v2.2](https://blog.tiltastech.com/projects/looped-qwen4-controlled-reanalysis/) and [DeepSeek v4.1](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/) loop adapters. Each trial starts from a released adapter, trains at a fixed number of passes and exports a new Sushi adapter. This is a short coding experiment. The original training curricula, benchmark scores and compute budgets are outside its scope.

## Start the local workbench

Use the project environment with MLX, a compatible checkout of mlx-stq-trainer including its tools directory, and a loop-capable Sushi binary. The Mac pilot used 64 GiB of unified memory. The DeepSeek inference setting requests a 28 GB budget. The training processes set separate MLX limits. Their peaks exclude the filesystem cache, Python, Docker and other processes. Do not use these values as guarantees for smaller machines.

Install the pinned LiveCodeBench Lite v6 shard described in [the data loop guide](agent-data-loop.md) and make sure Docker already has python:3.12-slim. Only grade programs on an isolated machine suitable for untrusted code. Each example runs in a disposable container with a read-only filesystem, no network, restricted user, bounded CPU, RAM, process count and output. Containers share the Docker host kernel.

Create a directory under runs and place a study.json there. Use absolute paths, including the paths to exported adapter **directories**. The history mapping is optional. The workbench discovers trials it launches in the same directory.

```json
{
  "binary": "/path/to/sushi/zig-out/bin/sushi",
  "bank": "/path/to/test6.jsonl",
  "validation": "/path/to/independent-validation.jsonl",
  "datasets": {"Algorithms": "/path/to/layerstream/examples/loop-algorithms.jsonl"},
  "models": {
    "deepseek": {"model": "/path/to/Flash-1017-STQ", "adapter": "/path/to/Flash-1017-STQ/loop"},
    "qwen": {"model": "/path/to/Qwen4-STQ", "adapter": "/path/to/v22"}
  },
  "history": {}
}
```

From the LayerStream checkout, run the following commands.

```sh
export PYTHONPATH="$PWD/src:$PWD/../mlx-stq-trainer/src"
.venv/bin/python scripts/loop-lab.py runs/loop-lab/study.json
```

Open http://127.0.0.1:8786/ on the same computer. Use only one server per study. Read access is local and does not require authentication. Keep the study and its files private. They contain prompts, model outputs, activations and local paths.

1. Choose **Grade a checkpoint**, then **Stock**. Add the released loop at the target depth for the matched comparison.
2. Choose **Train and grade**, select independent examples, and set passes. Start small. The default is three optimizer updates on one row each. Selecting more data than updates leaves rows unseen.
3. **Compare more depths** runs independent jobs serially. **Grade a checkpoint** can also re-evaluate any completed fit at a different depth. On DeepSeek, depths above the number of trained passes reuse the last learned transition.
4. Select a reference and click a result to inspect actual source code. Check lost passes and truncations. The round column adds fit and evaluation wall times. It excludes queue delays and Python startup.
5. Save an offline copy with the following command. This includes the code and grades and disables training.

```sh
.venv/bin/python scripts/loop-lab.py runs/loop-lab/study.json --report runs/loop-lab/report.html
```

## What changes

* **DeepSeek Flash 1017** uses the STQ 1.75 bpw pack. The first pass through layers 24–35 is frozen. T=6 revisits that core five times. The additional transitions start from the last existing entry when expanding the three-pass checkpoint. Training updates all five independent entries, shared rank-16 LoRAs on the repeated core and rank-16 LoRAs in layers 36–37. Layers 38–39 stay frozen. The trainer uses its supervised objective, progress margin and KL regularization. It saves the optimizer and step counts under ckpt. Only the adapter directory is needed for inference. Keep the original model pack and released loop intact. Never attach old folded LoRA weights to a new fit.
* **Qwen4 35B A3B** uses the 4 bpw STQ pack and the two- or three-pass v2.2 export. Each extra pass starts at the layer-12 anchor. One workspace entry and four mixers before layers 15, 19, 23 and 27 read the previous core exit. The optimizer updates exported bridge parameters, including the already transformed gates. The frozen model propagates gradients through the remaining core and layers 28–39 via layerwise vector-Jacobian products. The objective is supervised completion loss. There is no Qwen LoRA in this variant.
* **Caching** reuses exact token rows before the learned computation. DeepSeek stores layer-20 states and frozen first-pass outputs. Qwen stores boundary 12 and the first core exit at 28 when it is BF16. Cached files have integrity checks. Use a new cache directory after changing the trainer, pack or numerical settings. The DeepSeek first-pass disk store stops admitting new entries at 2 GiB. Monitor free space for the other caches and retained checkpoints.
* **Generation** starts a fresh local Sushi process per trial, checks its reported model and active loop span and uses greedy direct Python completions, 512 tokens, with MTP disabled. For DeepSeek the optional LoopCD switch adds 0.3 times the difference between the last two passes before layer 36. Leave it off to isolate the effect of the training data. The 39-layer replay used for last-layer adapters would reuse changed activations here. This workbench regenerates all programs. Repeating a training example can be cheap even when regenerating an answer is expensive.

## What the scores mean

The same three hard development questions are used for all runs. The tool checks the bank checksum and screens training and validation examples against the entire bank. It also screens saved answers in the same study. Lexical overlap checks cannot detect every paraphrase or identify what the original checkpoints saw. Author examples independently. Never use a benchmark answer or a rewrite of a benchmark problem as training data.

Public examples are a fast development signal. The multiple-solution problem accepts any valid positive integer witness. The grader counts unfinished answers separately. Public examples can miss incorrect bounds and algorithms that time out at full scale. Validation loss is a separate teacher-forced measurement on independent examples. Before recommending a checkpoint, freeze the choice and test on a larger fresh held-out set under realistic limits. Keep prior final questions retired.

## Pilot and settings

See the [Mac pilot results](loop-lab-results.md) for the per-question results, exact settings and timing breakdown. Under Training settings, the resident weights field sets the weight cache budget. Leave room for activations, optimizer state, the OS and other processes. A zero value disables this optional weight residency. It does not make every part of the model streamable.

For a chained T=3 through T=6 run with a locked reasoning budget and a gated holdout, see the [progressive coding study](progressive-coding.md).

## Two-question T=6 diagnostic

On a completed [DeepSeek contest study](progressive-coding.md), use this check before starting another large panel. The baseline is the existing T=6 checkpoint. The first task, `debtBands`, is deliberately included in training. The second, `blankBursts`, is a separate related exercise. Both ask for a linear-time counting algorithm. Small exhaustive oracles grade 16 inputs per task in isolated Docker processes. Inspect the complexity of a passing answer separately. Neither task contributes to a benchmark score.

Use the loop lab environment above and keep the original runner and pack unchanged. Prepare and baseline first. Stop if the model already solves both.

```sh
parent=runs/contest-1017
out=runs/rapid-1017
.venv/bin/python scripts/rapid-loop.py "$parent" "$out" --prepare
.venv/bin/python scripts/rapid-loop.py "$parent" "$out"
```

For the learning check, run two updates on the verified solution. The higher learning rate is specific to this memorization test. The split and contamination checks still run with `--skip-loss-validation`. The trainer omits the validation forwards and caches only training examples. This example uses GNU timeout installed as gtimeout on macOS.

```sh
model=$(.venv/bin/python -c 'import json,sys;print(json.load(open(sys.argv[1]))["model"])' "$parent/plan.json")
LAYERSTREAM_DEEPSEEK_DECODE=metal-f32 gtimeout -k 8 595 .venv/bin/python -u scripts/loop-fit.py \
  --family deepseek --depth 6 --model "$model" --adapter "$parent/fit-6/adapter" \
  --bank runs/livecodebench-v6/test6.jsonl --cache "$parent/cache" \
  --data "$out/train.jsonl" --validation examples/deepseek-python-val.jsonl \
  --out "$out/learn/fit-6" --steps 2 --lr 0.001 --gate-mult 3 --seed 1017 \
  --resident-gb 12 --max-tokens 512 --skip-loss-validation
.venv/bin/python scripts/rapid-loop.py "$parent" "$out" --candidate "$out/learn"
```

Every evaluation uses up to 256 generated tokens per question, a single Sushi process for cache misses and a 340-second timeout for the pair. The cache checks the actual token IDs, weights, depth, LoopCD setting and pinned runner settings. Only identical requests can reuse generations. The grading cache is separate, so unchanged submissions can reuse their tests across weight changes. The two questions have fixed input order. All evaluation files stay local under the chosen output directory.

To isolate a component without another training job, keep the original loop connections and take the updated core and coda LoRAs. The output must be a fresh directory.

```sh
.venv/bin/python scripts/loop-mix.py "$parent" "$out/learn" "$out/lora" --entry 0
.venv/bin/python scripts/rapid-loop.py "$parent" "$out" --candidate "$out/lora"
```

The three coefficients `--entry`, `--core` and `--coda` independently scale changes to the parameters. Zero takes the parent file and one takes the trained file. Intermediate values interpolate each parameter, including each LoRA factor separately. Values up to two extrapolate. These are inference experiments with a saved update. They do not simulate a new optimizer run. Use a new output directory for each mixture. Do not publish a checkpoint trained on the diagnostic task as a general coding model.

Use `--stress` with the same checkpoint and decoding options to grade saved submissions on 12 more inputs per task. It refuses a cache miss. Two inputs per task contain 200,000 elements and one count per task exceeds a signed 32-bit integer. No new generation or training occurs.

### Local sanity check · 14 December 2026

With the 1.75 bpw Flash 1017 pack and Sushi 81f6adee, both short stock generations reached the 256-token cap. The existing contest T=6 adapter with LoopCD 0.30 passed 3/16 and 1/16 cases. After two updates on just the first program, both fresh submissions passed 16/16 and another 12/12 each. The first reproduced the synthetic training solution. The second applied the same counting pattern to XOR and a different constraint. This is one example of transfer within the same problem family. It cannot establish a gain on independent benchmark problems or the benefit of six passes over fewer passes.

The fit took 379 seconds including 21 seconds to cache one new row. The frozen first pass and teacher each recorded one miss and one hit. Fresh generation and grading took 78 seconds for the pair. Replaying both unchanged generations and grades took 0.2 seconds inside the evaluator, excluding process startup and checking the parent study. With changed recurrent weights, both completions require fresh decoding.

Holding the loop connections and core at their earlier values and keeping only the newly trained changes on layers 36–37 yielded 1/16 and 3/16. This checks the contribution of part of a jointly trained update. It leaves open whether training just those layers separately would work.
