# Qwen4 active-expert study

This experimental MLX driver measures how many experts Qwen4 uses per token. It leaves the default model path at eight and keeps the shared expert intact. With sixteen, the router selects the same eight experts, masks those indices, then adds the best remaining eight. All coefficients share the original top-eight denominator. The aggregate routed weight can exceed one. The MLX implementation is independent of [mlx-serve PR 1762](https://github.com/ddalcu/mlx-serve/pull/1762). Do not assume token parity or transfer its throughput results to a serving engine.

## Banking77 results

**Keep eight active experts for this task.** On an M2 Max with 64 GiB, we trained on 80 [Banking77](https://huggingface.co/datasets/PolyAI/banking77) tickets and selected one recipe across both widths on 48 development tickets. Attention LoRA won. The final comparison used 96 previously unused test tickets across eight transfer intents. Both adapters reproduced their development predictions after reload. All 384 test responses ended within the budget.

| Active experts | Untuned correct | Tuned correct | Cold cache build | Attention training | Warm development scoring |
|---|---:|---:|---:|---:|---:|
| 8 | 70/96 | 74/96 | 123.52 s | 7.07 s | 1.21 s |
| 16 | 57/96 | 67/96 | 127.37 s | 6.77 s | 1.44 s |

Tuning sixteen fixed eleven responses and lost one against untuned sixteen. Against **tuned eight**, it fixed one and lost eight (two-sided exact McNemar p = 0.039). These figures cover one training seed and short answers. The [selective sweep](qwen4-expert-sweep.md) used a different test split and changed routing only from the final prompt position onward. [Serving measurements](qwen4-serving-results.md) used a separate engine.

## Inputs

Use the 40-layer Qwen4 MLX pack with the original BF16 n-grams. Prepare train.jsonl, dev.jsonl and test.jsonl in one directory, each with one prompt, completion and distinct group_id per line. Supply a complete rendered Qwen4 chat prompt ending in the empty thinking block and set preserve_prompt to true. Each completion must be a single token from A through H. Keep the same explicit answer legend across splits. Separate near duplicates and sources before tokenization. Keep test labels sealed until selection. Run a separate study for a different use case.

## Serial run

Set MODEL to the checkpoint, DATA to the split directory and OUT to an unused workspace. Keep those paths and the model unchanged throughout. The cache for each active prefix is separate even though both use boundary 38. The script uses a 24 GiB MLX target. It does not constrain OS file cache or simulate a physical 24 GiB Mac.

```sh
run_width_study() {
    .venv/bin/python scripts/qwen4-width-study.py --model "$MODEL" --data "$DATA" --output "$OUT" "$@"
}
run_width_study --prefix 8 --recipes attention
run_width_study --prefix 16 --recipes attention
run_width_study --prefix 8 --recipes router selective
run_width_study --prefix 16 --recipes router scale
```

Omit --recipes for cache preparation alone. Each tuning run starts from the original checkpoint and visits each training row once in file order. Both matched recipes use rank 4, alpha 8, learning rate 0.0001, 5% warmup and cosine decay. Attention includes the input and output projections of linear attention on layer 38 and Q/K/V/O on layer 39. Router LoRA adapts only mlp.gate on those layers. Gradients flow through selected probabilities. Discrete rank changes are outside the derivative.

Scale learns two scalars at learning rate 0.02. Each starts at one, is constrained between zero and two, and multiplies the extra eight weights in one suffix layer. Selective expansion tests only layer 38, only 39 and both, leaving layers 0 through 37 at eight. These diagnostics cannot identify an ideal schedule across all forty layers. Neither enters the matched selection. Saved safetensors contain experimental training parameters for this driver. They are not self-contained deployment bundles.

## One-time final evaluation

Development compares the first greedy token across the full vocabulary. The earliest correct letter can still be followed by an invalid response. Only run the next two commands when a matched adapter improves over its own stock on development. The script selects a common recipe by total correct at both widths, with attention winning ties. It locks the model, inputs, test checksum and adapter hashes, reloads the chosen weights and checks development replay. It uses LayerStream's autoregressive generation cache separately for each width. Correct test answers require exactly one correct letter and an end token. Count capped responses as failures.

```sh
run_width_study --prefix 8 --final
run_width_study --prefix 16 --final
```

Compare test scores and paired fixes and regressions. A change from untuned sixteen to tuned sixteen can just recover the losses caused by expanding. Compare with tuned eight and with stock eight as well. The unit of evidence is a distinct ticket. A small ticket-routing experiment does not measure programming ability, long reasoning or the performance of other quantizations.
