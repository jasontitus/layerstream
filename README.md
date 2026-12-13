# LayerStream

LayerStream fine-tunes a model by running its frozen layers once for each input, saving the intermediate activations on disk and training adapters in the final layers. This lets a machine with less memory than the checkpoint train a small part of the model. It still needs enough disk space for the weights and cache.

[Compare training data on a fixed use case](docs/agent-data-loop.md) with the DeepSeek layer 39 loop. Screen training data for overlap, compare generated answers by use case and reserve independent questions for one final check.

[Loop lab](docs/loop-lab.md) trains the recurrent bridges in Qwen4 and the recurrent entries and LoRAs in DeepSeek Flash 1017. Compare generated programs, public test results and round times at different depths, including DeepSeek T=6.

[Run a progressive DeepSeek coding study](docs/progressive-coding.md) from T=3 through T=6. Verify training solutions, monitor progress over a private LAN, compare generated code with stock, and keep a separate evaluation set for the selected adapter. [Read the first study results](docs/progressive-results.md).

## Start with Qwen4

[Low-memory training and test results](docs/low-memory-training.md) covers Qwen4 Sushi STQ, Qwen3.8 Flash Next, Inkling 2 Mini and DeepSeek V4.1 Flash 1017. **Qwen4 and DeepSeek Flash 1017 Sushi STQ have completed short training and adapter reload tests on Apple Silicon.** Inkling and Qwen3.8 Next need full-checkpoint validation. The fit planner estimates memory and cannot establish model compatibility.

On Apple Silicon, from this checkout, with the local Sushi pack installed, run

```bash
uv sync
./scripts/test-qwen4.sh "$HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw" 24
```

This runs the fit planner, builds a fresh cache, trains rank-4 LoRA adapters for ten steps on four sample chats and verifies the export in a separate process. Pass `8` for a smaller one-layer trial. The requested budget controls MLX allocations. The OS, Python and file cache also use memory.

## Choosing a workflow

- To edit examples, save a question bank and compare runs, see [Observatory and the data editor](docs/observatory.md). Start the local UI with `uv run layerstream ui --port 8765`.
- For new data, use `train` with a JSONL file and a fresh output directory. Reusing a matching cache avoids recomputing existing rows. Put the cache on fast local storage.
- To separate machines, produce a cache with `--cache-only` and consume it with `--require-cache`. See the [handoff recipe](docs/low-memory-training.md#separate-cache-production-from-training).
- For other model families, the project also contains a PyTorch backend, looped training, DPO, a local monitoring UI and external evaluation drivers. Support depends on the model and checkpoint format. The [architecture review](docs/layerstream-review.md) covers limitations and distributed training proposals.

## Interactive experiments

[Train DeepSeek Flash 1017 and compare generated code on LiveCodeBench v6](docs/deepseek-livecodebench.md) with a cached single-Mac run or an MLX ring.

[Compare actual generated answers](docs/generation-cache.md) on one Mac with Qwen4, including unlabeled questions and side-by-side LoRA checkpoints.

1. [Prepare data](docs/recipes.md) from text or documents, review suggestions, and reserve validation questions and a separate test set.
2. [Compare data changes](docs/experiments.md) on the same questions. Preview cache coverage and the update budget before queuing trials.
3. [Inspect answers and promote adapters](docs/lab.md) using the Lab playground, evaluation matrix, reviewed corrections and rollback history.
4. [Pair native workers](docs/native-workers.md) for local gradients and remote training or evaluation. [See measured Qwen4 timings](docs/native-validation.md). [Plan a distributed session](docs/network-workers.md) with verified cache copies, resident Mac workers, read-only monitoring and experimental browser contributions.
5. [Trace data effects](docs/attribution.md) and [suggest another experiment](docs/experiments.md) within an update budget.
6. [Serve and evaluate local models](docs/runners.md), including [DeepSeek validation](docs/deepseek-data.md), and [review deployment feedback](docs/feedback.md).

[Choose jobs for each device](docs/cluster-plan.md) and [estimate independent trial times](docs/cluster-planner.html) from physical M2 Max and 8 GB M1 mini measurements. Open the HTML file locally for the interactive calculator.

## Core CLI Reference

```bash
uv run layerstream plan   --model <MODEL> [--target-memory-gb 24] [--purge-prefix-shards]
uv run layerstream train  --model <MODEL> --data <DATA> --output runs/exp1 [--objective sft|looped_sft|dpo] [--detach]
uv run layerstream verify runs/exp1
uv run layerstream status [runs/exp1]
uv run layerstream stop   runs/exp1
uv run layerstream resume runs/exp1 [--steps 200] [--detach]
uv run layerstream eval   runs/exp1 --engine builtin|sushi|vllm|llamacpp|mlx-serve|mlx_lm|ollama|lmstudio|openai_http|lm_eval|custom_cmd
uv run layerstream cache  list|purge [path]
uv run layerstream ui     --port 8765
```
