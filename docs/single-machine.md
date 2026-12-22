# Fine-tune and compare answers on one Mac

Start with a short task where you can tell whether each answer is correct. The examples below use synthetic support tickets. The model learns three internal queue codes. Keep the model, validation bank, answer length and update count fixed while changing one thing at a time.

## Set up

Use Python 3.11 or later on Apple Silicon. Keep the entire model on a local SSD. The optional Inkling dependency is only needed for that family.

```sh
uv sync                # add `--extra inkling` only if training Inkling-2-Mini
source .venv/bin/activate
model="$HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
layerstream plan --model "$model" --backend mlx --check-files --strict \
  --target-memory-gb 24 --boundary-layer 38 --max-seq-len 96 --lora-rank 8
```

The offline planner checks architecture, checkpoint format, tokenizer, indexed weights, runtime dependencies and estimated fit. A tested model family can still have missing files. Strict mode returns a nonzero status when blocked. File inspection checks tensor names and bounds. A short training run is still required to measure memory and establish that an export works on your system.

For Studio, run `layerstream ui --port 8765`. Select a local checkpoint under **New training run**, open the data editor, choose an exercise and save a version. Inspect the dataset, review the layer choice and memory estimate, then build missing cache entries and train. Under **Evaluations**, select the built-in engine and **Answers only**. Look at the actual predictions and capped answers. Use [Experiments](experiments.md) to compare versions on the same validation questions.

## Run two trials from the CLI

```sh
layerstream practice --model "$model" --output runs/routing --rank 8 --max-seq-len 96
layerstream practice --model "$model" --output runs/attention --rank 8 --max-seq-len 96 \
  --lora-sites attention --compare runs/routing
```

For Inkling 2 Mini use the publisher NVFP4/MXFP8 model folder with its original tokenizer, index and `hf_quant_config.json`. Run

```sh
layerstream practice --model /path/to/Inkling-2-Mini --output runs/mini \
  --layers 6 --rank 4 --max-seq-len 96
```

- Add `--plan-only` to check data and the requested boundary without training. Each actual trial requires a new output directory.
- `--layers` selects how many final layers to adapt. Mini uses the six layers after the recurrent section. `--lora-sites attention` or `--lora-sites mlp` restricts projection selection where supported. Inkling uses attention. Qwen4 maps attention to the corresponding fused projections and skips routed experts when a shared expert is present. Leave the flag out for the model defaults.
- The command checks the local pack and data, trains LoRA, reloads the export in a separate process and generates base and adapted answers. See `practice.json` for timings, row reuse, wins, regressions and paired answers. Each stage also has its own JSON and log file.
- Sibling trials share a cache under `.practice-cache` by model and boundary. Use `--cache-dir` for an existing cache. Changing adapter targets can reuse frozen activations. [Answer histories](generation-cache.md) apply only to identical token prefixes. New continuations can still require many SSD reads. Keep these files private since they contain training data or derived states.
- Choose `--skill routing`, `extract`, `json`, `tools`, `style` or `code`. These exercises use the same ticket domain. Tool calls and code are compared as text. No generated programs run.
- To use your own data, pass `--data-dir PATH` with `train.jsonl` and `validation.jsonl`. Use one preformatted pair per line, for example `{"prompt":"Assign a queue. My receipt is missing.\nAnswer:\n","completion":"PAY"}`. Keep validation prompts, labels and order fixed across trials. Exact and normalized duplicate checks cannot identify every paraphrase.
- Set `--tokens` high enough to include the stop token. Exact scoring trims surrounding whitespace and counts capped answers as misses. Use `--test` on the final selected recipe only. Custom data then needs a separate `test.jsonl`. If you tune against those results, collect a new independent test bank.

## What ran

On a 64 GiB M2 Max with a 24 GiB training budget, 24 training tickets, six validation tickets and 48 updates, each with one example, the following are single observations. Times include separate CLI stages. The two Qwen4 runs started with cached training inputs and some saved generation histories.

| Checkpoint and adapter | Train incl. cache | Reload | Six validation questions, base and adapter | Completed exact matches |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 35B A3B Sushi STQ 4bpw, final two layers, rank 8 | 19.0 s | 4.1 s | 13.6 s | 0 → 6 |
| Same Qwen4, attention only | 16.5 s | 4.1 s | 7.8 s | 0 → 4 |
| Inkling 2 Mini publisher, final six layers, rank 4 | 31.6 s | 6.2 s | 73.5 s | 0 → 6 |

The grouped Mini prefix build took 15.9 seconds versus 219.0 seconds for row-by-row streaming. The two 30-row BF16 cache files had identical SHA-256 digests. The speedup applies to building those activations. Unseen answer histories can still dominate runtime.

Separate export checks on nine held-out tickets gave 9/9 completed codes with both default recipes. Both base models reached the six-token cap on all nine. This demonstrates a narrow formatting and routing task. It provides little evidence about longer answers, general reasoning, coding ability or behavior on physical 24 GiB hardware.

## Verify an export

```sh
layerstream verify runs/routing --inspect-only
layerstream verify runs/routing
```

Inspection checks the export manifest and deployment requirements without running the GPU. Full verification reloads the adapter and compares validation loss. For supported small dense models with the Torch extra installed, `verify RUN --peft-cpu` adds a separate Transformers and PEFT check. For Qwen4 and Mini the measured checks used LayerStream's own MLX loader. Test the exact target runner and quant separately before deployment. See [runner compatibility](runners.md).

## DeepSeek release check

DeepSeek uses either the [native layer 39 recipe](low-memory-training.md) or the [boundary-20 (`STQ 2.7 bpw`) `T=1` & `T=2/3` looped training workflow](deepseek-1214.md) on `128 GiB+` Macs (used to train [`Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214) and [`DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi`](https://huggingface.co/sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi)). Neither the publisher nor Basalt layout can replace the Sushi STQ pack for training. The `practice` command does not run this architecture.

```sh
python scripts/check-deepseek-1214.py
```

This checks public Hugging Face metadata and writes `runs/deepseek-1214-watch/status.json`. Scheduling is separate. Only add `--download` to opt into downloading the exact public `beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw` pack under `models/`. The script checks the architecture and index, pins the revision and manifest, reserves 20 GiB, resumes partial transfers and verifies checksums. Other repositories are reported only. Once downloaded, run file inspection, a small train and reload test and a generated-answer check before relying on 1214.
