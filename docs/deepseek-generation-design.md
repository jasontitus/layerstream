# DeepSeek V4.1 Flash 1017 evaluation and proposed greedy decoding

## Available now

For **native greedy verification after a layer 39 update**, use the opt-in [Sushi replay session](sushi-verified-replay.md). It records a base path in Sushi and supports a different adapter per request. The benchmark also runs an independent full-model decode to check every returned ID and the stopping condition. This session is separate from Studio and from MLX previews.

For [fresh Sushi answers and cached short-answer previews](deepseek-livecodebench.md), use `layerstream lcb compare` or `python -m layerstream.deepseek_preview` respectively. The preview uses complete validation paths as speculative continuations. It accepts only the model's own greedy tokens while the history matches exactly and reports an incomplete fragment at a miss. Never count a fragment as a completed answer. Use fresh generation for an independent check, especially when the model has close alternatives.

The single-node MLX scorer supports the final layer 39 LoRA adapter and a frozen base. It measures teacher-forced negative log likelihood (NLL) on validation or an independent [text dataset](deepseek-data.md). Keep generation off. To exercise reuse, run this command twice with the same completed run and held-out file.

```sh
PYTHONPATH="$PWD/../mlx-stq-trainer/src:$PWD/src" \
  .venv/bin/python -m layerstream.cli eval runs/EXAMPLE --engine builtin --fresh \
  --dataset datasets/HELD_OUT.jsonl --limit 4
```

The first evaluation needs the prefix and Engram weights for unseen rows. It saves layer 39 inputs under the run's `deepseek_eval_states/` directory. The second evaluation can use the minimal scoring pack when every row is present. Both passes score base and tuned weights afresh. The report counts rows found in existing training or evaluation states as `reused` and unique rows requiring prefix computation as `newly_cached`.

Each saved entry binds the token and supervision digest, sequence length, boundary, encoding version, engine semantics, model metadata, suffix hashes and recorded prefix fingerprint. Prefix fingerprints sample large shards, so use a trusted local pack. Each retrieval checks the complete state checksum, six tensor shapes and dtypes, and causal selection indices. The run's disk quota covers both training and evaluation states. These states contain sensitive information from prompts **and reference answers**. Keep them private. With all evaluations stopped, removing only the run's `deepseek_eval_states/` directory forces regeneration on the next evaluation.

## Measure reuse after a change

Use [the prefix benchmark](../scripts/bench-deepseek-prefix.py) with paired greedy Sushi reports from the same local model, binary, settings and question bank. It counts matching answer tokens up to the first difference. A response capped while still matching gives only a lower bound. Run from the project root with the environment and model variable from the [LiveCodeBench guide](deepseek-livecodebench.md).

```sh
job=runs/ds41-lcb-single/evaluations/EVALUATION_ID
python scripts/bench-deepseek-prefix.py "$job/base.json" --model "$model" \
  --compare "$job/final.json"
```

To diagnose an MLX replay separately, add `--cache CACHE_RUN --runs ADAPTER_RUN ...`. Use a separate cache-only run whose validation rows contain the exact base prompts and generated completions. Never train on this cache. The benchmark checks for overlap with each adapter's training and validation rows, verifies state hashes and includes the final stop token in replay. Use small banks up to 4,096 total input tokens. These outputs include sensitive token IDs.

On LiveCodeBench v6 questions 3697 and 3714, both the original light layer 39 adapter and a moderate adapter trained on four code-first examples (four updates at 0.0005) reproduced all 829 and 1,009 generated tokens in Sushi. With eight updates at a learning rate of 0.002, the original Python examples preserved three opening tokens on each question. The code-first examples preserved zero. The stronger probes had a 64-token cap, enough to observe the first change. The two questions were held out of both training and validation. This small sample cannot estimate a general hit rate.

**Do not use MLX replay as an exact Sushi verifier.** Even with the base weights unchanged, MLX first disagreed at answer tokens 12 and 141. Across five tested variants the two Macs agreed on all 9,200 MLX predictions including stops. The M2 Max took about 3.8 seconds per pair and the 8 GB M1 mini about 15 seconds, excluding setup and preparation. These times measure predictions along the supplied history. They exclude generating any new continuation. The native verifier keeps the original Sushi computation for both the recorded path and the new adapter.

## Proposed generation path

Open-ended generation in the built-in MLX scorer remains disabled. The inspected `mlx-stq-trainer` prefix producer accepts complete token histories. It does not expose an incremental per-token cache for this path.

1. Select the requested questions after overlap checks and row limits. Use zero for scoring alone and −1 for every selected question. Allow 1–128 generated tokens per requested question, capped by the remaining context. Reject raw documents with no user prompt.
2. Render the prompt from system and user text alone via `dsv41_chat.prompt_text` and the release tokenizer. Choose thinking mode and effort as explicit evaluation settings. The supervised encoder derives effort from the reference reasoning length, so slicing its rendered prompt could leak information. Keep reference text outside the decoder until output comparison.
3. For each exact history of prompt and generated token IDs, obtain the inputs to layer 39 from a **separate** cache. On a miss call `MlxPrefixProducer.run([history])` with boundary 39. Save the six arrays from `entry_state`, including the layer 36 selection indices. Use a dedicated generation format, a hash of the full history and the same pack and engine checks as scoring. Share this cache across local trials only for an identical frozen prefix. Never read teacher-forced entries during decoding.
4. Run the final layer with the chosen adapter and its scale. Prefer an engine method that accepts a state and explicit history length. The current `Model.forward` derives its length from the training row minus one, which would silently drop a token if given bare history IDs. Preserve the selected indices with the layer 39 loader. Apply `hc.final_collapse` and the engine's BF16 output projection to the final position. Reject nonfinite logits. Append the greedy token, stopping on EOS, context exhaustion or the requested cap.
5. Share a frozen state across branches only while their histories are identical. For a batch of questions, group identical histories before streaming the prefix. Reuse only frozen states across adapters. The suffix, logits and next token must reflect the selected weights. Retain states under a bounded disk budget with explicit accounting for the potentially quadratic cost of storing every growing history.
6. Return `scores.base.comparisons` and `scores.final.comparisons` containing prompt, expected answer and generated output, in bank order. Include cache hits, prefix misses, generated token counts, stop reasons, and prefix and suffix times under `generation`. Show the potentially expensive cold cost before a user requests the entire bank. One unseen history requires a full pass through layers 0–38 with the current producer.

## Acceptance checks

* Compare token IDs and final-position scores to an independent implementation using the identical pack, encoder and adapter. Exercise EOS, diverging base and tuned answers, and the transition across a candidate-block boundary.
* Change the reference answer and reasoning length while keeping user input and generation settings fixed. Require identical decoder histories, logits and tokens.
* Repeat with a fresh process. Verify zero prefix loads on exact hits, a miss on branch divergence, and refusal of malformed tensors or mismatched identities.
* Measure peak MLX memory, process RSS and disk consumption under a 24 GiB budget. Test interruption during publication and a full cache. Publish cold and warm timing separately before making latency claims.
