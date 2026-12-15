# DeepSeek V4.1 Flash 1214 on an external SSD

**Stock inference started. No 1214 answer finished.** The test stopped during the first question to release the M5 Max for another workload. The server, generation queue and results collector were stopped. No 1214 accuracy, isolated throughput or fine-tuning result is available.

## What worked

On a 128 GiB M5 Max, Sushi streamed the publisher checkpoint directly from a PCIe external SSD. The checkpoint occupies about 475 GiB. It includes FP8 trunk weights, packed FP4 routed experts and Engram tables. All 48 safetensors shard lengths and all 96,085 tensor-to-shard assignments agreed with the headers and index. These structural checks do not verify payload checksums.

The server used a 100 GiB budget, reserved 114 expert slots per layer and reported about 100 GiB in use during generation. The first request passed admission, enforced the reasoning budget and started decoding. The build was Sushi 1.10.0-dev1 at `81f6adee`. Both the executable and Metal library matched the hashes in the 1017 contest study.

This checks the publisher layout for **inference only**. The [layer 39 training recipe](low-memory-training.md) uses a Sushi STQ checkpoint. Keep 1017 and 1214 adapters, cached states and evaluation results separate.

## Repeating the stock comparison

Use an idle machine with the drive mounted and enough free unified memory. Set `MODEL` to the publisher checkpoint directory and `SUSHI` to the executable. The original server was loopback-only.

```sh
"$SUSHI" --serve --host 127.0.0.1 --port 53184 --model "$MODEL" \
  --no-update-check --no-vision --no-mtp --no-loop --prefix-cache-disk off \
  --ctx-size 36864 --max-concurrent 1 --memory-budget-gb 100
```

Use the [pinned LiveCodeBench Lite v6 source](deepseek-livecodebench.md) and the eight hard **development** questions from the [second coding study](progressive-coding.md). The saved 1017 stock answers reproduced all eight grades under the original isolated Docker scorer.

| 1017 outcome | Development IDs |
|---|---|
| Passed public examples | 3789, abc400_e, 3784, 3687 |
| Unfinished | 3781, arc193_d, arc194_c, abc398_g |

1. Start again at `abc400_e`. The interrupted response cannot be scored. Use a fresh output directory. Keep the holdout closed.
2. Build each request with [progression.payload](../src/layerstream/progression.py) using seed 1017, temperature 0, top-p 1, high effort and 32,768 completion tokens including up to 28,672 reasoning tokens. The 1017 study stored these settings in `generation-settings.json`. Verify the saved request hashes before changing just the model name to `DeepSeek-V4.1-Flash-1214`.
3. Send one request at a time to `/v1/chat/completions`. Check the server's model ID, disabled loop and MTP flags, context and reasoning-budget enforcement. Save each completed answer, finish reason, token counts, request digest and elapsed time before continuing.
4. Run [progression.score](../src/layerstream/progression.py) with `held=False` and the local `python:3.12-slim` Docker image. Keep generated code inside the isolated grader. Report paired passes, failures and unfinished answers over the fixed eight questions.

The 1017 baseline passed four of eight public checks on an M2 Max with STQ 1.75 bpw. The 1214 trial changed the model revision, weight format, computer, drive and server reuse. A completed comparison would measure these setups together.
