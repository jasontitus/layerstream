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
