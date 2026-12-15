# Run a tuned model on a Mac

Install LayerStream in the environment used for training. Start `layerstream ui` and open **Dashboard → Run a tuned model on this Mac**. Pick a completed search or run and click **Run locally**. Supported completed training runs also have this button beside their evaluation controls.

Studio uses the selected adapter and its original base. It waits until the server lists the adapter ID, displays the local API address, and offers a **Try a question** box. The box sends one user message at a time with a 128-token output limit. Use **Stop server** before switching models or starting another memory-intensive job. Studio stops its own server when Studio shuts down normally.

The picker shows direct Studio runs and selected candidates from completed searches up to three directories below `runs/`. Searches that missed a final target get a **Preview adapter** action and a warning. A preview does not promote a model or change the outcome of the search. Review generated answers and regressions before using an adapter outside the study.

## Prepare Qwen4 MLX with original n-grams

The tested 35B A3B Sushi STQ 4bpw pack already includes BF16 n-grams. The local affine MLX 4-bit pack has quantized tables. To use its other weights with the original BF16 PLE embeddings, create a linked model directory before training.

```sh
model=models/Qwen4-35B-A3B-MLX-4bit-BF16-ngram
layerstream qwen-bf16 "$HOME/Models/qwen4-35b-a3b-4bit" \
  --ngrams "$HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw" \
  --output "$model"
```

Both packs must be present. The command checks the text configuration, tokenizer, index, 128 BF16 partitions and total row count. The new index excludes embedded quantized n-gram tensors. It links 160,003,584 rows of width 128 across the original shards. The loader memory maps these and reads only requested rows. There is no conversion from quantized values back to BF16 and no second 38 GiB table. Keep both source directories intact. The linked directory is for LayerStream's loader. Other engines may expect their own table layout.

Select the new directory in Studio or use its path as `--model` in [automatic search](automatic-search.md). Build a new training cache when changing quants or n-gram sources. A cached activation cannot be corrected by attaching a different table at inference. The linked view refuses prefix shard purges. The linking command also accepts affine 8-bit base metadata. Training searches and local serving have only been validated for the 4-bit MLX and STQ packs.

## Package and run without Studio

From the training workspace, use an unused output directory and loopback port. A search directory selects its saved winner. A single completed run selects its final LoRA export.

```sh
layerstream bundle runs/my-search --output artifacts/my-model --port 12345
layerstream serve artifacts/my-model
```

On macOS, opening `Run.command` in the bundle launches the same server. Stop it with Control-C. For text chat, open `Open OMP.command` while the server runs. This uses an isolated [OMP provider profile](https://github.com/ddalcu/mlx-serve/blob/main/docs/integrations.md#oh-my-pi-omp), with tools and session saving disabled. OMP must be installed separately. The commands leave existing provider settings alone. OMP can create local state in the profile directory, so create a fresh bundle for sharing.

The bundle contains the adapter, serving recipe, local base path, integrity checks and launchers. It excludes the base weights, training records, questions and caches. A second Mac needs LayerStream and the same base pack. Use `layerstream serve artifacts/my-model --model /path/to/same-pack` to relocate it. Checks cover the adapter and base metadata, including the tokenizer and weight index. They do not hash every base weight or authenticate a publisher. Only run trusted bundles. Local servers are unauthenticated and other processes on the Mac can access them.

- **Qwen4** uses the LayerStream MLX decoder and direct-answer template. It keeps prefix layers resident as memory permits and streams the rest. It supports greedy text chat, one request at a time, a 4,096-token context, and streamed or ordinary responses. Sampling settings do not change decoding. Tool calling, media and coding-agent integrations are outside this profile.
- **Inkling 2 Mini** uses an installed [mlx-serve with named LoRA support](https://github.com/ddalcu/mlx-serve/blob/main/docs/cli.md). LayerStream rewrites the attention projection names in a separate PEFT copy. Use the tuned ID, since this engine also exposes stock. Settings such as reasoning effort and the serving template can change answers. Studio requests reasoning off.
- For other models see [runner compatibility](runners.md). Studio can manage one local server at a time. A stand-alone launcher runs independently of Studio.

For another client, copy the model ID from Studio or `GET /v1/models` and send a request like this one.

```sh
curl http://127.0.0.1:12345/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"REPLACE_WITH_ADAPTER_ID","messages":[{"role":"user","content":"Which emotion does the writer express? A sadness, B joy, C love, D anger, E fear, F surprise. Reply with just the letter.\nI feel delighted to be outside today"}],"max_tokens":12,"temperature":0,"reasoning_effort":"none"}'
```

## What changed on the Emotion task

On the same [Emotion splits](automatic-search.md#layer-search-on-a-harder-development-bank), the affine 4-bit model with the BF16 table scored 16/48 on development. The adapter transferred from STQ reached 18/48. Training on the matching MLX pack reached 25/48. This is why the launcher insists on the training base.

| Training base with BF16 n-grams | Development | Test | Fixed | Lost |
|---|---|---|---|---|
| MLX affine 4-bit, layers 38 and 39 | 16 → 25 / 48 | 28 → 36 / 72 | 13 | 5 |
| Sushi STQ 4bpw, layer 39 | 22 → 28 / 48 | 32 → 40 / 72 | 11 | 3 |

The MLX search used 192 examples, rank 8, rates 0.0001 and 0.0003, 48 screening updates, two full-pool confirmations of 192 updates, and three answer tokens. Both selected 0.0003. On a 64 GiB M2 Max with a 24 GiB training budget the MLX job took 618.4 seconds including 169.0 seconds preparing the cache, 11 trials, 8.0 seconds verifying the export and 144.3 seconds generating test answers. The first screen took 79.1 seconds. Subsequent screens took 4.8–29.5 seconds including generation. Other validation jobs shared the GPU during parts of the run. These are observations for short labels, unsuitable for predicting long-form generation speed. The 72 questions were previously used for the STQ study, so this repeat is not fresh independent evidence.

For MLX, fresh single-request decoding reproduced all 48 saved development answers on stock and 48 on the selected adapter. Keep the frozen prefix on the same recurrence as the cached evaluator. Changing the MLX module mode on that prefix selects a Metal kernel with different BF16 rounding. Six STQ pairs also matched in a partial check. For Inkling, four selected development questions with changed answers reproduced stock and tuned results through the named HTTP endpoint. These parity checks do not establish general task quality.
