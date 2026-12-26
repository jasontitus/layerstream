# Find useful training examples on one Mac

Use `layerstream search` for supervised tuning with short, objectively graded outputs such as intent routing, class labels and normalized identifiers. It currently supports local Qwen4 35B A3B Sushi STQ 4bpw, [Qwen4 MLX affine 4-bit with BF16 n-grams](local-serving.md), and Inkling 2 Mini publisher NVFP4/MXFP8 checkpoints on MLX. [The operations study](operations-study.md) demonstrates a more structured task. For simple function calls, try the [simulated print API](press-study.md) with positional integer scoring. For code, use [test-based grading](agent-data-loop.md) instead of exact string matching.

For spreadsheets, column mapping, data cleanup and agent-driven trials, start with [Auto-tune](auto-tune.md). It uses the same search engine and can check a development winner later without another training pass.

## Give it a pool and an independent question bank

Use JSONL with a nonempty prompt and completion on each line. For example, two lines of a larger training pool might read

```json
{"source":"tickets","prompt":"Assign a team. Invoice has the wrong tax. Team?","completion":"Billing"}
{"source":"handbook","prompt":"Assign a team. VPN login rejected. Team?","completion":"IT"}
```

Use the same prompt convention and answer vocabulary on development and final questions. Split by underlying case or document before paraphrasing or generating examples. Scan for near-duplicates and answer leakage separately. Search rejects repeated normalized prompts and identical tokenized prompts within or across splits. These checks can miss semantic duplicates. The default prompt delimiter is a newline. For preformatted model turns, set `"preserve_prompt":true` to keep the final token boundary intact.

```sh
model="$HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
layerstream search --model "$model" --data pool.jsonl --val-data dev.jsonl \
  --output runs/search-01 --rates 0.0001 0.0003 0.0006 \
  --screen-steps 48 --steps 192 --tokens 8 --plan-only
```

Remove `--plan-only` to run. A fresh output directory protects previous results. Keep sibling output directories to reuse the shared model and boundary cache under `caches/`, or pass the same `--cache-dir` explicitly. Keep that directory and the reports private. They contain activations, examples, generated text and adapter exports. Preparation processes the whole pool, so start with representative sources if it is very large.

- **Rates & scoring.** Train a fresh adapter at each of up to six peak learning rates on the same seeded sample. Use `--rank` for a fixed rank across trials, and `--score {exact,label,json,number,regex,integer-call,tool-call}` for problem-specific grading. Defaults are rank 8 at boundary 38 for Qwen4 and rank 4 at boundary 18 for Mini. Each trial resets the trainable weights and optimizer. Trials with the same adapter layout reuse the resident suffix.
- **Sources & stratification.** At the best short-run rate, swap out one group at a time. Put a `source` field on all training rows, choose another field with `--group-by`, or let search use short, medium and long prompt groups based on character counts. Limit the field to eight groups. Screening stratifies across `(source, slice/label)` so every group and minority target class participates. Retained positions stay fixed. Replacements prefer unused examples with the same completion where possible.
- **Confirmation.** Train on the full pool at the leading rate. If a removal improves screening accuracy (or lowers regressions at equal accuracy), also train that reduced pool at the same rate. For a planned comparison use `--confirm-without SOURCE` to always compare the full pool against that omission at the leading rate. Use `--confirm-rates 2` to recheck the top two rates on the full pool. Each update draws one example in shuffled order. A budget shorter than the pool samples only part of it. To cover all examples set `--steps` to at least the pool size.
- **Decision & regression guards.** Rank by completed matches under `--score`, then fewer regressions, retaining all sources on exact ties, fewer capped answers and fewer updates. Pass `--max-regressions N` or `--max-slice-regressions N` to block high-churn candidates from winning. Allow room for the stop token in `--tokens`. If stock gets every development answer right on the first screen, the search stops early and keeps the final set closed. The selected longer run must beat stock by at least `--min-dev-gain`. Search verifies its saved adapter in a separate process.
- **Final check.** Supply `--test-data reserved.jsonl` only on the final search. After selection and verification, the command generates stock and adapted answers on those questions. Ledgers in both the cache directory and the workspace parent record exposed prompts and reserve a final set before generation, so switching `--boundary-layer` or `--cache-dir` in the same workspace cannot silently re-use a retired holdout. Retire the final bank after use, including after an interrupted final evaluation.

Open `search.html` in the output directory and refresh after a trial. Open `trials.csv` for times and cache counts. Expand a group to see the specific answers that changed against the matched control. Positive group effects mean the control with that group answered more questions correctly. Compare the longer trials before changing the mix. The selected folder has `examples.jsonl`, `run_config.json`, `answers.json` and `exported_adapters/`. For automation read `search.json` once its state is `Complete`: it includes trial budgets, per-slice breakdowns (`slices`), exact paired McNemar `p`-values (`paired_two_sided_p`), failure taxonomy and `next_actions` (`diagnosis`), winners, timings and generation cache statistics. A null winner means the longer trials failed to qualify. Confirm meaningful gains on fresh data.

## Scan LoRA layers

Give each training record a `source` label for the group you might remove. Start with the same short development set across runs. To compare three layer choices at two learning rates, run

```sh
layerstream search --model "$model" --data pool.jsonl --val-data dev.jsonl \
  --output runs/scan-01 --scan-layers --rates 0.0001 0.0003 \
  --screen-steps 32 --steps 192 --confirm-top 2 --tokens 12 --plan-only
```

Check `adapters`, `boundary_layer`, `max_trials` and the fit plan. Remove `--plan-only` to start. Every short combination uses exactly the same examples. The search measures the effect of dropping each source at the leading combination only. It confirms the best two combinations from scratch on the full pool and can confirm one reduced pool at the leading combination. With two sources this costs at most eleven trials. A group that helps one configuration might hurt another. To investigate, rerun with the other configuration fixed and the same development set.

| Option | What it compares |
|---|---|
| `--scan-layers` | All layers after the cache boundary, the earlier half and the later half. Qwen4 defaults to 38–39, 38, 39. Inkling Mini uses 18–23, 18–20, 21–23. |
| `--layer-sets all 18,21 22-23` | Custom choices instead of automatic halves. This example is for Mini. IDs are absolute, zero-based and ranges are inclusive. |
| `--sites default attention mlp` | Qwen4 standard projections, attention alone, and shared-expert MLP alone. Mini uses attention only. |
| `--ranks 4 8` | Train at each rank with alpha twice the rank. |
| `--confirm-top 2` | Confirm the top two combinations of layers, projections, rank and rate. Also accepts the older name `--confirm-rates`. |

The number of initial trials equals layer choices × site choices × ranks × rates. The command rejects grids larger than 24 before preparing any data. Reduce one dimension to stay within that budget. Without layer options the original single-layout search remains the default.

Qwen4 can start earlier if the memory plan fits. For example, use `--boundary-layer 36 --layer-sets 36,38 37,39 --sites attention mlp --ranks 4 8 --rates 0.0003` for eight screens. Changing the boundary needs a separate cache. Omit `--cache-dir` for automatic separation, or provide a new directory. Mini's recurrent architecture requires boundary 18. Unselected suffix layers still run and pass gradients to earlier layers. A sparse selection saves adapter memory but the model still needs the whole suffix.

Within a scan the training states, stock answers and valid frozen token histories are shared. When the adapter layout changes, the worker releases the previous suffix and loads a fresh one. New output tokens can require more frozen computation. Only matching adapter answers can be returned directly from the answer cache.

The report distinguishes the best short trial (`screen_leader`) from the leading confirmed adapter (`development_recipe`). The latter records the selected layers, sites, rank, alpha, rate, update count, retained sources and relative paths to the exact training pool and saved configuration. It is null when no longer trial beats stock. Read `decision` before using the result. To train manually on MLX, add e.g. `--boundary-layer 18 --lora-layers 18,21-22 --lora-sites attention` to `layerstream train` for Mini. Explicit selections are for local Qwen4 and Inkling LoRA SFT. Verify exports with LayerStream before trying an external runner.

### Decide whether to keep stock

Choose development questions that leave room to measure an improvement. With `--min-dev-gain 3` the first trial ends the search early if stock missed fewer than three. If there is enough room, a confirmation must fix at least three more answers than it breaks to qualify. The default is one. This gate is separate from the final thresholds. Avoid filtering individual questions by stock errors, which would conceal regressions on the ones it got right.

Set a minimum useful improvement before starting. For example, with 32 final questions, add `--test-data reserved.jsonl --min-test-correct 26 --min-test-gain 4` to require both 26 correct answers and four more correct answers than stock. Four gains and one regression count as three more correct answers. By default the search requires at least one net gain and has no additional accuracy floor. Choose thresholds for the use case and check the individual regressions. Passing these thresholds alone does not establish statistical significance.

Use `decision` in `search.json` to interpret the result. `pending` means the search has not finished. `development_only` means a development winner has no independent test. `keep_stock` means there was no confirmed development win or the final target was missed. Only `meets_target` means the selected adapter passed the final rule. The `winner` field identifies the development choice for inspection even when the final decision is to keep stock. Search never replaces model weights.

## Emotion study

This small [DAIR.AI Emotion](https://huggingface.co/datasets/dair-ai/emotion/tree/cab853a1dbdf4c42c2b3ef2173804746df8825fe/split) study uses the original train, validation and test splits. The driver verifies checksums and label order, checks raw messages for overlap, then takes 32, 8 and 20 examples per class, respectively. It asks for one of six letters, disables reasoning and permits three tokens including stop. It reports completed exact answers and the leading label separately, paired gains and losses, and two-sided exact McNemar p-values. Public pretraining overlap is unknown. The balanced subset and prompt are study-specific.

With the Apple dependencies installed and the virtual environment activated, run

```sh
study=runs/emotion-new
python scripts/emotion-study.py fetch "$study"
uv run --active --with pyarrow --extra inkling python scripts/emotion-study.py prepare "$study"
family=q4
python scripts/emotion-study.py cache "$study" --family "$family" --model "$model"
python scripts/emotion-study.py search "$study" --family "$family"
python scripts/emotion-study.py finish "$study" --family "$family"
python scripts/emotion-study.py report "$study"
```

Use a fresh study directory. For Mini, set `family=mini` and `model` to the publisher checkpoint and repeat from the cache step. To reproduce the additional Mini pilot, run `python scripts/emotion-study.py trials "$study" --family mini` between cache and search. The driver chooses among pilot and confirmed candidates by most correct leading labels, then most exact answers and fewest updates. It requires improvement on both metrics to consume a holdout. See `results.html` and `timings.csv`. A repeat on these same splits can check reproducibility but cannot supply independent new evidence.

### Measured development run

Apple M2 Max with 64 GiB of unified memory, 24 GiB configured target, BF16 activation cache, 192 candidates, 48 development questions. Six short trials of 48 updates followed by two trials of 192 updates. Rates were 0.0001, 0.0003 and 0.0006. No held-out scores entered this choice.

| Measurement | Qwen4 | Inkling 2 Mini |
|---|---:|---:|
| Cold cache for 240 examples | 257.0 s | 155.9 s |
| First search trial | 118.2 s | 58.4 s |
| Next five screens, median (range) | 18.2 s (13.6–22.7) | 34.2 s (28.6–47.8) |
| All-data confirmation, train / total | 18.3 / 28.1 s | 51.4 / 69.0 s |
| Reduced-pool confirmation, train / total | 18.2 / 32.4 s | 54.9 / 73.1 s |
| Eight trials, training time alone | 64.5 s | 180.6 s |
| Eight trials, evaluation including generation | 181.6 s | 146.9 s |
| Separate winner reload and check | 7.2 s | 19.6 s |
| Whole search after preparation, including reload | 277.1 s | 407.2 s |
| Stock exact | 22/48 | 20/48 |
| Rate screens, in increasing order | 23, 24, 17 | 22, 24, 14 |
| Screens without long, medium, short | 23, 26, 24 | 26, 23, 19 |
| Confirmation with all examples | 27/48 | 27/48 |
| Confirmation with preferred removal | 27/48 | 28/48 |

Qwen4 had a cold development bank. It spent 89.6 seconds on initial stock generation. Mini had already run three pilots totaling 391.4 seconds, so the search could reuse the stock answers and some tuned histories. The first Mini pilot took 196.4 seconds, including 152.1 seconds in evaluation. The timings describe different cache states. Development totals also include validation, file I/O and setup. Timings for the three pilots were partitioned from event and export timestamps. Later trials use explicit phase timers.

Both models favored a peak rate of 0.0003. Qwen4 kept all 192 examples because excluding medium-length ones exchanged one correct answer for one incorrect answer and caused an extra regression against stock. Mini kept 131 short and medium examples. At the same update budget, removing long examples fixed three answers and broke two. That is weak evidence for a length effect. The remaining pool repeats some examples, and training order changes. A comparison against stock only tests the overall recipe.

A second Mini run reproduced all 48 exported tensors, losses and gradient norms across 96 updates. A 192-update repeat also produced the same adapter file. We found a cache key mismatch for integer and floating-point LoRA scales during that repeat. The timings above include the 11.4 seconds spent regenerating tuned answers from cached hidden states. Qwen4's frozen routed matrix optimization gave identical first-layer outputs on 16 examples and identical BF16 states on four examples after 38 layers. The first layer took 1.46 seconds streaming versus 0.12 seconds decoding plus 0.44 seconds using the decoded weights. That comparison excludes layer loading and covers one layer only.

### One final check on 120 reserved messages

The recipes above were frozen before the check. Each model produced 120 stock and 120 adapted answers on the same messages. Neither model had a complete answer cache hit for this set. Adapted generation reused frozen histories as long as the generated tokens matched.

| Measured result | Qwen4 | Inkling 2 Mini |
|---|---:|---:|
| Correct, stock → adapter | 43 → 57 | 41 → 59 |
| Accuracy, stock → adapter | 35.8% → 47.5% | 34.2% → 49.2% |
| Gains / regressions | 18 / 4 | 25 / 7 |
| Capped, stock → adapter | 0 → 0 | 6 → 0 |
| Paired exact p, unadjusted | 0.00434 | 0.00210 |
| Fresh stock generation | 209.5 s | 266.7 s |
| Tuned generation | 32.1 s | 71.1 s |
| Final process including setup and scoring | 243.5 s | 341.6 s |
| Measured stages including pilots, cache, automatic search, verification and final check | 12m 59s | 21m 36s |

The totals sum active stages. They exclude pauses, package setup, diagnostic reruns, shared download (2.72 s) and data preparation (0.70 s on a byte-identical replay). Qwen4 includes the separate 1.18 s preflight. Mini's initial standalone preflight was untimed. The Mini total includes 6m 31s of pilots that also warmed its evaluation cache. Removing that time would underestimate a cold automatic run. Once the LoRA scale key was fixed, replaying the exact Mini full-data adapter returned all 96 development outputs in 0.016 s of lookup time with no frozen passes. A changed adapter still needs new computation.

Correct leading labels gave the same scores as strict exact matches on this test. The result includes substantial changes in label preference. Stock Qwen4 chose love 58 times, then 23 after training. It improved on sadness (6 to 15 correct out of 20) while losing ground on love (13 to 9). Mini chose sadness 72 times before and 28 times after tuning. Its fear score rose from 0 to 9, while joy fell from 14 to 10 and sadness from 16 to 13. Neither selected adapter reached 50% overall. Check performance by class and use a fresh bank before relying on a new recipe. These times apply to short generated answers. Long or divergent answers will require additional frozen layer passes.

The highest observed MLX allocations during the searches and final checks were 15.4 GiB for Qwen4 and 15.1 GiB for Mini. This excludes other host allocations. A memory target on a 64 GiB Mac does not validate performance on a physical 24 GiB machine.

## Layer search on a harder development bank

The second Emotion experiment uses the same 192 training examples and 48 development messages as the first. Stock Qwen4 missed 26 development messages and stock Inkling Mini missed 28. The developers had already seen performance on these splits. The study tests generalization on 72 more messages, 12 per emotion, sampled independently of model outputs. The driver verifies the pinned public test file and excludes the original 120 test cases, exact duplicates and lexical matches against the earlier splits. This controls local tuning overlap. It cannot establish whether a public message appeared during pretraining.

Use a prepared Emotion directory containing the verified raw files and each model's cache and preparation config. To reproduce from the first study, the fetch, prepare and cache stages suffice. Repeating this deterministic recipe uses the same test messages and does not produce independent evidence.

```sh
base=runs/emotion-v1
study=runs/emotion-layer-new
python scripts/emotion-layer-scan.py prepare "$base" "$study"
python scripts/emotion-layer-scan.py q4 "$base" "$study"
python scripts/emotion-layer-scan.py mini "$base" "$study"
python scripts/emotion-layer-scan.py report "$base" "$study"
```

Both searches compare three layer sets at 0.0001 and 0.0003, train for 48 updates in screening, substitute examples by prompt length at the short-run leader and confirm the top two recipes for 192 updates. A better short omission also qualifies for a longer comparison at its original settings. The stock and tuned models receive identical instructions and a limit of three tokens including stop. The test requires 36 completed correct answers and a gain of at least seven over stock. This is an experimental decision rule. The main endpoint is the exact generated label. A secondary score checks for a correct first label even in extra text. The local results.html report includes class counts, paired gains, regressions and individual messages.

### Measured searches on a 64 GiB M2 Max

Both models reused all 240 cached training and development records. Each had a separate cache and previously generated development results. The searches used a 24 GiB target. The table excludes the original study's cold preparation. These timings apply to short label generation. Trials using earlier layers may have to rebuild an entire prefix cache.

| Development measurements | Qwen4 STQ 4bpw | Inkling 2 Mini NVFP4 |
|---|---:|---:|
| Stock correct | 22/48 | 20/48 |
| Best short run | 25/48 | 26/48 |
| Best confirmed run | 28/48 | 28/48 |
| Confirmed layers (zero-based) | 39 | 18, 19, 20 |
| Rank / alpha | 8 / 16 | 4 / 8 |
| Rate / updates | 0.0003 / 192 | 0.0003 / 192 |
| Number of trials | 12 | 11 |
| Short trials with new adapter answers | 6.5–13.8 s | 28.8–36.0 s |
| Training within search | 82.0 s | 212.1 s |
| Generated answer time within search | 37.5 s | 110.2 s |
| Selected adapter reload | 7.0 s | 18.2 s |
| Search through reload, including setup, validation and export | 163.1 s | 429.6 s |

The first two screens of each model and the longer all-layer Mini trial repeated an earlier recipe. The search retrained the weights but could load all stock and tuned development answers for those identical adapters. Other trials reused the stock answers and as much of each frozen history as the generated tokens permitted.

For Qwen4 the short-run leader was layer 38 at 0.0001. In the 192-step comparison it reached 26/48 with the full pool and 27/48 without medium-length examples. Layer 39 at 0.0003 won with 28/48 using all examples. The length substitution result is specific to layer 38. For Mini, removing long, medium or short examples lowered the best short score of 26 to 23, 23 or 21 respectively. The final full-pool comparison favored layers 18–20 by just one answer over all six layers at 0.0003. These small differences are exploratory. The final comparison tests the chosen recipe against stock and cannot isolate the contribution of layer selection.

### Independent results on 72 messages

Each model received the same 72 new messages and produced stock and adapted answers after selection. All four sets of answers were generated without complete answer cache hits. Adapted generation reused frozen histories from the stock pass.

| Result | Qwen4 | Inkling Mini |
|---|---:|---:|
| Correct answers, stock → tuned | 32 → 40 | 27 → 35 |
| Accuracy, stock → tuned | 44.4% → 55.6% | 37.5% → 48.6% |
| Fixes / regressions | 11 / 3 | 15 / 7 |
| Cutoffs, stock → tuned | 0 → 0 | 3 → 0 |
| Two-sided paired exact p, unadjusted | 0.0574 | 0.1338 |
| Stock / tuned generation | 137.3 / 22.3 s | 180.7 / 50.5 s |
| Final evaluation including setup | 161.7 s | 234.4 s |
| Cached search through final evaluation | 5m 25s | 11m 04s |
| Decision at 36 correct and at least seven net gains | Met target | Keep stock |

Each adapter gained eight answers, about 11.1 percentage points. Counting a correct leading label in unfinished output gave the same results. Neither paired p-value is below 0.05. With just 12 messages per class and one training seed, these observations warrant replication before deployment.

Qwen4 predicted love 37 times before training and 15 times afterward. All three regressions were on love. Mini gained six correct anger predictions while losing five correct sadness predictions. Inspect these tradeoffs against the actual distribution and cost of errors for the intended use case.

| Correct out of 12 by emotion | Qwen4 stock → tuned | Mini stock → tuned |
|---|---:|---:|
| Sadness | 4 → 8 | 10 → 5 |
| Joy | 4 → 5 | 8 → 6 |
| Love | 12 → 9 | 5 → 7 |
| Anger | 8 → 9 | 2 → 8 |
| Fear | 4 → 7 | 1 → 4 |
| Surprise | 0 → 2 | 1 → 5 |
