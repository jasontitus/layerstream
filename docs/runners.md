# Evaluating larger-than-memory models

Use **Evaluations** for two different questions. Built-in scoring measures whether the trained model assigns more probability to the reference tokens. The [built-in MLX generator](generation-cache.md) can produce actual answers for supported models. External generation uses the server’s checkpoint, template and decoder. Keep both measurements when transferring an adapter to a different quantization.

On a Mac, [run the selected adapter from Studio](local-serving.md) for Qwen4 or Inkling 2 Mini.

## Which runners can apply adapters?

| Runner | Adapter path | Limit for this project |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | GGUF base and GGUF LoRA via `--lora`. The [upstream converter](https://github.com/ggml-org/llama.cpp/blob/master/convert_lora_to_gguf.py) handles compatible PEFT adapters. | Separate GGUF files are required. LayerStream has an experimental transfer for DeepSeek layer 39 only. |
| [mlx-serve](https://github.com/ddalcu/mlx-serve/blob/main/docs/cli.md) | `--lora` accepts PEFT or MLX-LM adapters. `--lora-module` specifies named adapters. | Upstream lists Inkling 2 Mini, dense Qwen 3.5, resident Ling 3.0 and selected Gemma 4 projections. Verify the exact pack and targets, especially for Inkling. Qwen4, Qwen 3.8 Next and DeepSeek 4.1 are outside that documented LoRA list. |
| [MLX-LM](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server.py) | `mlx_lm.server --adapter-path` on compatible models | Distinct from mlx-serve. Requires its native architecture and adapter layout. |
| [Sushi](https://github.com/beamivalice/sushi/blob/main/docs/usage-loop.md) | Stock `--loop` accepts specialized recurrent adapters; `--lora` serves `layerstream-sushi-wide1` exports for `Qwen4-35B-A3B` and `Mistral 5 Nano (95B-A7B)` (`beamivalice/sushi#1639`), and an experimental `dsv41-lora` build implements `--lora` for native `DeepSeek-V4.1-Flash` STQ packs. | Pass `--prefix-cache-disk off` on `Sushi 1.11.2+` during multi-rollout benchmark evaluations (enabled automatically by LayerStream's managed `Sushi` launchers) to avoid SSD KV/prefix-cache thrashing while keeping fast unified-RAM prefix caching (`--prefix-cache-mem 64GB` or `128GB`). |
| [vLLM](https://docs.vllm.ai/en/stable/features/lora/) | Compatible PEFT adapters, named with `--lora-modules` | Use a supported GPU server. A model architecture or quantization can have narrower support. |
| Ollama, LM Studio and other OpenAI-compatible servers | Select `ollama`, `lmstudio` or `openai_http` with a served model ID | Evaluation transport only. Configure the adapter independently in the server. |

Check that the exact checkpoint, tokenizer, layer numbers, projection names, weight basis and adapter scaling match. An HTTP response or a model ID cannot establish this. For native Qwen4 STQ use built-in scoring and generation until the runner can consume those specific exports. Ask runner maintainers for a machine-readable list of supported targets by architecture and quant, explicit rejection of unmatched tensors, the loaded adapter checksum and a way to compare base and adapted logits on fixed tokens.

## DeepSeek V4.1 Flash 1017 on a 64 GiB Mac

Start with the [native single-turn data format](deepseek-data.md). Use an MLX environment with the compatible `mlx-stq-trainer` checkout. This example uses a 24 GiB target with a 4 GiB reserve. The limit applies to MLX allocations, and memory mapping, other processes and the OS need additional room. This is a configuration to validate on your machine.

```sh
export PYTHONPATH="$PWD/../mlx-stq-trainer/src"
layerstream train --model /path/to/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw \
  --backend mlx --boundary-layer 39 --batch-size 1 --lora-rank 4 --lora-alpha 8 \
  --max-seq-len 256 --target-memory-gb 24 --data train.jsonl --val-data val.jsonl \
  --output runs/ds39
```

For a run created with this version, keep `run_config.json`, `deepseek_states.json`, `states/`, `exported_adapters/deepseek/` and the original data. The first command below reads the recorded result. The second recalculates it on up to 32 validation rows. The third scores an independent holdout.

```sh
layerstream eval runs/ds39 --engine builtin
layerstream eval runs/ds39 --engine builtin --fresh --limit 32
layerstream eval runs/ds39 --engine builtin --fresh --dataset test.jsonl --limit 32
```

* For cached rows the scorer needs the original tokenizer and config files, `model.safetensors.index.json`, `model-globals.safetensors`, `model-layer-39.safetensors` and `model-trunk-39.safetensors`. Use `--model-dir` for a relocated identical pack. It checks the adapter, suffix weights, data and cached state checksums. A legacy run without a receipt cannot use this shortcut.
* Any uncached row needs the matching full prefix and either publisher containers 47 and 48 or a release bank with both `engram-L1.bin` and `engram-L14.bin`, the manifest and token map. A manifest or partial resident cache alone is insufficient. Prefix identity checks sample the files, so verify the full checkpoint independently. Verified holdout states persist in the run’s `deepseek_eval_states/` folder for repeat scoring. These states include reference tokens and cannot generate answers.
* In Studio select **Evaluations → Built-in**, final export only, generation off. Compare base and final negative log likelihood (NLL) per question and overall. Lower is better. The aggregate weights each supervised token equally. Keep a separate untouched test set for release. These scores use reference tokens as context.
* Generating text requires the full runnable base. Sushi's [64 GB recipe](https://github.com/beamivalice/sushi/blob/main/docs/dsv41-64gb-mac.md) uses a different deployment configuration. A change of quantization or routing policy needs an independent comparison. A fast external SSD can hold missing checkpoint files, but available capacity alone does not predict decode speed.

For actual generated Python solutions, see [DeepSeek on LiveCodeBench v6](deepseek-livecodebench.md).

## Serving and switching models

In **Lab → Adapters → Serve on this computer**, choose the run, runner and weights. Review the command and confirm. Studio checks installed flags and manages one loopback child. Switching stops that child before loading its replacement. Studio blocks switching during its own managed evaluations. Finish other outstanding requests first. If startup fails, read the log and launch the prior choice again. Registry promotion does not reload a server. Set `LAYERSTREAM_SUSHI_BIN` before starting Studio to select a specific Sushi build. Only use trusted binaries. A legacy Sushi SSD weights budget has different scope from the total memory budget.

For llama.cpp choose the first model GGUF shard and the separate LoRA GGUF. Optional **Read supported GGUF rows from disk** requests `--load-mode mmap --lazy-mode on` for eligible tensors including the [DeepSeek Engram table](https://github.com/ggml-org/llama.cpp/blob/master/src/models/deepseek41.cpp). A positive **MoE expert cache** requests `--load-mode mmap --cpu-moe --moe-cache-mib N`. This uses GPU memory for expert reuse, which consumes unified memory on Apple silicon. Leave room for the trunk, context, scratch buffers and OS.

The [upstream MoE cache](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) can read unpinned mapped experts directly from SSD when their size exceeds 1.2 times available memory. Inspect startup logs for direct I/O or a fallback to mmap. The [Apple code path](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-moe-cache.cpp) uses `F_NOCACHE`. Confirm the installed version, hardware backend and actual memory behavior. The [official Q2_K_S GGUF](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1017-GGUF) is roughly 298 GB on disk. The small companion files do not contain the whole model.

### Experimental DeepSeek adapter transfer

```sh
uv run --with gguf layerstream export-gguf runs/ds39 --output ds39.gguf
```

This writes four FP32 tensors for block 39 `wq_a` and `wo_b` with the original alpha and rank. It checks native metadata, adapter checksum, tensor shapes and readback. It does not convert the base or verify compatibility with a particular GGUF. Use a corresponding unrotated `deepseek41` checkpoint. Check the runner's load log, verify a zero-scale control matches base logits and compare a nonzero adapter against a native reference on fixed tokens before relying on the result. Quantization differences can alter or erase the measured benefit.

## Compare generated responses without loading two bases

1. Launch the base. Choose **Use in Evaluations** or enter the endpoint and exact ID from `/v1/models`. Supply a local JSONL question bank. Each line contains `{"prompt":"What is 7 + 4? Reply with digits only.","answer":"11"}`. Omit `answer` for human review. The alternative key `completion` also works.
2. Run the evaluation. Switch to the tuned weights and repeat against the same bank in the same run. Keep the template, sampling settings, quantization, context, model revision and routing policy fixed.
3. Studio compares the latest earlier report with identical evaluated prompts, references, temperature and output limit among the five recent reports. The earlier report may be another tuned model. Studio records the managed launch command and supplied adapter hashes for local jobs started through the UI. Check the IDs and server logs. A pass requires a trimmed exact match and `finish_reason=stop`. Inspect truncated and free-form answers manually.

```sh
layerstream eval runs/ds39 --engine llamacpp --server-url http://127.0.0.1:12345/v1 \
  --server-model 'served-id' --prompts bank.jsonl
```

The chat client sends prompts only, with a placeholder bearer token for trusted local servers. A remote endpoint receives those prompts. Reports include private prompts, generated text and requested and reported IDs in `evaluations/<job>/`. Keep the workspace private. For server-side metrics and reviewed corrections see [feedback collection](feedback.md).
