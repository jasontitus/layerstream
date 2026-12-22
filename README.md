# LayerStream

LayerStream fine-tunes a model by running its frozen layers once for each input, saving the intermediate activations on disk and training adapters in the final layers. This lets a machine with less memory than the checkpoint train a small part of the model. It still needs enough disk space for the weights and cache.

## First run on Apple Silicon

Start with [a single-machine comparison](docs/single-machine.md). Use Qwen4 MLX 4-bit with [BF16 n-grams](docs/local-serving.md#prepare-qwen4-mlx-with-original-n-grams), Qwen4 Sushi STQ 4bpw or the publisher Inkling 2 Mini checkpoint. All three have completed real training, export, reload and generated-answer checks. [DeepSeek V4.1 Flash 1214](docs/deepseek-1214.md) supports `stq_270` (`STQ 2.7 bpw`) boundary-20 open-channel looped and dedicated `T=1` (`--control`) 12-language X-Ray adapter training, recurrent MoE router-drift telemetry, `metal-xray` custom STQ kernel acceleration, two-Mac async `Sushi` evaluation offload, and publisher-checkpoint streaming.

```sh
uv sync --frozen --extra inkling
source .venv/bin/activate
layerstream ui --port 8765
```

For your own short-answer task, open **Auto-tune**. Drop in examples, preview what the model will see and compare training sources and settings. The [guided walkthrough](docs/auto-tune.md) also covers the `layerstream-tune` skill for Claude Code and OMP. A coding agent and Studio can follow the same job.

After training, choose **Run locally** to try the selected adapter on this Mac. [Local serving and OMP](docs/local-serving.md) covers setup, packaging and measured results.

Open the local Studio address, select a checkpoint and try an editable exercise. For the same kind of comparison from the terminal, run

```sh
model="$HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
layerstream practice --model "$model" --output runs/routing --rank 8 --max-seq-len 96
```

This checks the files, trains for 48 updates, reloads the adapter and compares actual answers to six validation questions. Inspect `runs/routing/practice.json` for changed predictions, exact matches, unfinished answers and timings. Use a fresh output directory for each trial.

## Find useful training data

Give [automatic search](docs/automatic-search.md) a pool of prompt and completion pairs plus independent validation questions. It compares learning rates, removes one source at a time and trains the most promising choices for longer. Open the local HTML report to see which generated answers improved, regressed or hit the token limit.

```sh
layerstream search --model "$model" --data pool.jsonl --val-data dev.jsonl \
  --output runs/search-01 --scan-layers --rates 0.0001 0.0003 \
  --screen-steps 48 --steps 192 --confirm-top 2
```

This compares the whole suffix and each half at two rates, checks which data sources help the leading configuration, then trains the top two configurations longer. Use [custom layers, ranks and projections](docs/automatic-search.md#scan-lora-layers) to narrow the next pass.

Choose questions where stock makes enough mistakes to measure progress. `--min-dev-gain 3` stops after one trial if a three-answer improvement is impossible. The [harder Emotion layer scan](docs/automatic-search.md#layer-search-on-a-harder-development-bank) starts with 26 stock errors for Qwen4 and 28 for Inkling Mini on the same 48 questions.

Add `--plan-only` for the model fit and trial budget. Reserve `--test-data` for a single final check. The [Emotion study](docs/automatic-search.md#emotion-study) records tested recipes and times. The [Banking77 study](docs/banking-study.md) separates formatting gains from routing decisions and compares a small text classifier. The [print-room study](docs/press-study.md) checks whether generated calls apply the correct settings to unseen jobs.

## Choosing a workflow

- To edit examples, save a question bank and compare runs, see [Observatory and the data editor](docs/observatory.md). Start the local UI with `layerstream ui --port 8765` in the activated environment.
- For new data, use `train` with a JSONL file and a fresh output directory. Reusing a matching cache avoids recomputing existing rows. Put the cache on fast local storage.
- To separate machines, produce a cache with `--cache-only` and consume it with `--require-cache`. See the [handoff recipe](docs/low-memory-training.md#separate-cache-production-from-training).
- For other model families, the project also contains a PyTorch backend, looped training, DPO, a local monitoring UI and external evaluation drivers. Support depends on the model and checkpoint format. The [architecture review](docs/layerstream-review.md) covers limitations and distributed training proposals.

## Interactive experiments

[Compare eight and sixteen active experts in Qwen4](docs/qwen4-width-study.md) or [search for selective expansion with cached replay](docs/qwen4-expert-sweep.md). The Banking77 pilots favor keeping the default eight. The [mlx-serve measurements](docs/qwen4-serving-results.md) cover decode speed separately.

[Compare training data on a fixed use case](docs/agent-data-loop.md) with the DeepSeek layer 39 loop. Screen training data for overlap, compare generated answers by use case and reserve independent questions for one final check.

[Loop lab](docs/loop-lab.md) trains the recurrent bridges in Qwen4 and the recurrent entries and LoRAs in DeepSeek Flash 1017. Compare generated programs, public test results and round times at different depths, including DeepSeek T=6.

[Run a progressive DeepSeek coding study](docs/progressive-coding.md) from T=3 through T=6. Verify training solutions, monitor progress over a private LAN, compare generated code with stock, and keep a separate evaluation set for the selected adapter. [Read the first study results](docs/progressive-results.md).

[Train DeepSeek Flash 1017 and compare generated code on LiveCodeBench v6](docs/deepseek-livecodebench.md) with a cached single-Mac run or an MLX ring.

[Compare actual generated answers](docs/generation-cache.md) on one Mac with Qwen4 or Inkling 2 Mini, including unlabeled questions and side-by-side LoRA checkpoints.

1. [Prepare data](docs/recipes.md) from text or documents, review suggestions, and reserve validation questions and a separate test set.
2. [Compare data changes](docs/experiments.md) on the same questions. Preview cache coverage and the update budget before queuing trials.
3. [Inspect answers and promote adapters](docs/lab.md) using the Lab playground, evaluation matrix, reviewed corrections and rollback history.
4. [Pair native workers](docs/native-workers.md) for local gradients and remote training or evaluation. [See measured Qwen4 timings](docs/native-validation.md). [Plan a distributed session](docs/network-workers.md) with verified cache copies, resident Mac workers, read-only monitoring and experimental browser contributions.
5. [Trace data effects](docs/attribution.md) and [suggest another experiment](docs/experiments.md) within an update budget.
6. [Serve and evaluate local models](docs/runners.md), including [DeepSeek validation](docs/deepseek-data.md), and [review deployment feedback](docs/feedback.md).

[Choose jobs for each device](docs/cluster-plan.md) and [estimate independent trial times](docs/cluster-planner.html) from physical M2 Max and 8 GB M1 mini measurements. Open the HTML file locally for the interactive calculator.

## X-Ray Code & Metal Kernel Optimization Adapters, `xray.ir.v1` Trace Vault, & RunPod Runbook

LayerStream trains and evaluates hardware-grounded code and GPU shader optimization adapters paired with [`cpu-xray`](https://github.com/jasontitus/cpu-xray) and [`metal-xray`](https://github.com/jasontitus/metal-xray):

- **Cross-Model Wall-Clock Benchmark Registry (`Stock vs. Fine-Tuned`):** [`docs/benchmarks/xray_comparative/README.md`](docs/benchmarks/xray_comparative/README.md) — head-to-head wall-clock speedups comparing unmodified `Stock DeepSeek-V4.1-Flash-1214` (Cloud FP8), `Stock Mistral 5 Nano` (`95B-A7B`), and `Stock Inkling-2-Mini` (`26.4B-A3.4B`) against our LayerStream fine-tuned adapters across 5-language CPU workloads and 40 Apple Silicon Metal shaders.
- **Published Blog Writeups & Drafts:**
  - [Optimizing C, Rust, C++, Zig, and Python Locally with CPU X-Ray](https://blog.tiltastech.com/projects/optimizing-code-with-cpu-xray/) ([source](docs/blog/optimizing_code_with_cpu_xray.md))
  - [Optimizing Apple Silicon Metal Kernels Locally with Metal X-Ray](https://blog.tiltastech.com/projects/optimizing-metal-kernels-with-metal-xray/) ([source](docs/blog/optimizing_metal_kernels_with_metal_xray.md))
- **Published Hugging Face Adapters:**
  - [`sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi`](https://huggingface.co/sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi) (`64 GB+` Macs, `47.5 GiB` resident, `41–55 tok/s` on 64 GB M2 Max)
  - [`sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi`](https://huggingface.co/sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi) (`128 GB+` Macs via `Sushi` `STQ 2.7 bpw` or `4× H200` `vLLM` FP8 via `dsv41_loop`)
  - [`sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit`](https://huggingface.co/sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit) (`32 GB+` Macs, `26.4B` total / `3.4B` active MoE, `18.6 GB` quantized weights)
- **Schema-Validated Optimization Trace IR (`xray.ir.v1`) & Multi-Engine Harvester:** [`src/layerstream/xray_ir.py`](src/layerstream/xray_ir.py) and [`scripts/harvest_xray_ir_vault.py`](scripts/harvest_xray_ir_vault.py) — converts execution-verified `cpu-xray`/`metal-xray` wins, `kbench` ground-truth teachers, and incremental upstream optimization commits (`Sushi`, `TensorFold`, `Strata`, `mlx-serve`, `MLX`, `llama.cpp`, `PyTorch`) into decontaminated `xray.ir.v1` training traces.
- **RunPod Multi-GPU `vLLM` Evaluation Runbook & Driver:** [`docs/runpod_vllm_eval_runbook.md`](docs/runpod_vllm_eval_runbook.md) and [`scripts/run_runpod_vllm_xray_eval.py`](scripts/run_runpod_vllm_xray_eval.py).

## Looped DeepSeek-V4.1-Flash-1214 (`<think>` Phase-Gated Recurrent Sidecar · Uniform `64K` + Same-Adapter `T=1` Benchmark)

Trained locally in **`5.5 hours` (`180` steps, `82.3 GB` peak RAM, `$0` cloud training cost)** on a single 128 GB M5 Max MacBook Pro using boundary-20 (`b20`) cached stems + differentiable `loop_cd_vjp` (`ω=0.30`) + MoE router-drift telemetry (`0.925` top-6 expert Jaccard), our **`135 MiB` (`35.4M`-param, `0.0064%` of `552B`)** `wo_a`-free 7-site `r=24` (`L24–35` core + `L36–39` coda + `L35` halting head) sidecar beats **both** unmodified Stock `1214` (`T=1`) **and** Unlooped `T=1` running the exact same adapter across **`383` Cloud Native-FP8 tasks under a uniform `64K` (`65,536`-token) window** and **local `2.7-bit STQ` on Apple Silicon**:

- **Beats Unlooped `T=1` w/ the Exact Same Adapter (`DSV41_LOOP_CONTROL_T1=1`):** **`355/383` (`92.69%`) vs `342/383` (`89.30%`)** — **`+3.39 pp` (`+3.8%` relative lift / `-31.7%` error reduction, `+13` to `+16` tasks) in `-15.7%` fewer tokens** (`2.17M` vs `2.58M`; **`311/333` vs `300/333` [`+3.30 pp`, `-18.5%` tokens]** on the 4-suite public battery).
- **Beats Unmodified Stock `1214` (`T=1`) @ Uniform `64K`:** **`355/383` (`92.69%`) vs `352/383` (`91.91%` fair / `349/383` strict)** (`+3` to `+6` net tasks, **`-1.0%` fewer tokens**), including **`19/19` (`100.0%`) on `Agentic19` multi-turn repo debugging** (`+21.05 pp` / `+26.7%` lift, `-16.8%` tokens vs Stock and `-33.8%` tokens vs `T=1`-Adapter) and **`183/198` (`92.42%`) on `GPQA Diamond`**.
- **Local `2.7-Bit STQ` (`Sushi 1.11.2` on 128 GB M5 Max):** **`5/6` (`83.3%`)** vs `3/6` `T=1`-Adapter (`+33.3 pp`, `-30.6%` tok) vs `1/6` Stock (`5×` pass rate, `-35.8%` tok) on `disc6` Hard, and **`23/26` (`88.5%`)** vs `20/26` `T=1`-Adapter (`+11.5 pp`, `-21.1%` tok) vs `19/26` Stock (`+15.4 pp`, `-22.6%` tok) on `panel26`.
- **Links & Reproducible Artifacts:**
  - **Blog Post:** [Looped DeepSeek-V4.1-Flash-1214: Beating Both Stock and Unlooped Same-Adapter T=1 Under a Uniform 64K Window](https://blog.tiltastech.com/projects/looped-deepseek-v41-1214-recurrent-depth/) ([source](docs/blog/03-looped-deepseek-v41-1214.md) · [launch tweets](docs/blog/04-looped-deepseek-v41-1214-tweets.md))
  - **Hugging Face Weights & Hopper/Blackwell `vllm_loop_next` Plugin (MIT):** [`sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214)
  - **Raw `64K` JSON Summaries & Chart Generator:** [`docs/benchmarks/looped_deepseek_1214/`](docs/benchmarks/looped_deepseek_1214/) · [`scripts/generate_dsv41_1214_loop_charts.py`](scripts/generate_dsv41_1214_loop_charts.py) · [`scripts/run_runpod_looped_eval_1214.py`](scripts/run_runpod_looped_eval_1214.py)

## Core CLI Reference

```bash
uv run layerstream plan   --model <MODEL> [--target-memory-gb 24] [--purge-prefix-shards]
uv run layerstream train  --model <MODEL> --data <DATA> --output runs/exp1 [--objective sft|looped_sft|dpo] [--pass-tokens 24576] [--pack-bfd] [--detach]
uv run layerstream verify runs/exp1
uv run layerstream status [runs/exp1]
uv run layerstream stop   runs/exp1
uv run layerstream resume runs/exp1 [--steps 200] [--detach]
uv run layerstream eval   runs/exp1 --engine builtin|sushi|vllm|llamacpp|mlx-serve|mlx_lm|ollama|lmstudio|openai_http|lm_eval|custom_cmd
uv run layerstream cache  list|purge [path]
uv run layerstream ui     --port 8765
```
