# Find training data that improves generated answers

Use the local DeepSeek data loop to test a specific change to a dataset. The LLM running this skill inspects mistakes, writes original examples, and chooses the next comparison. The script handles training, native verification, sandboxed grading and reporting. It does not call an external model or send the training data anywhere.

## Track a use case without training on its questions

Define the task, success rule, trial budget and important regressions before changing the data. Make a development set for repeated feedback and reserve a separate final set. Sample different source documents, customers or problem families across splits. Keep training validation separate from both. Give the data author a skill description and aggregate failures. Keep evaluation text, answers, tests and unique identifiers out of example generation. Reject derived variants, even if they pass the scanner.

Use the command below with `--suite examples/use-cases.jsonl` **in place of** `--dev ... --holdout ...` to try [a local suite](../examples/use-cases.jsonl). Replace those demonstration questions with your own independent material for a real evaluation. Custom suites use normal chat prompts and local grading, with no Docker requirement. Each line needs a unique string `id`, a `use_case` label, `split` of `dev` or `holdout`, a `prompt`, a string `reference` and a grading `kind`. Supply `family` for related questions. Reusing a family across splits is rejected. The same use case should have independent questions in both splits.

| Rule | What counts as a pass |
|---|---|
| `exact` | Trimmed answer matches the reference, including case |
| `label` | Single-line label matches the reference case-insensitively |
| `number` | Numeric answer within optional absolute `tolerance` (default zero) |
| `contains` | Case-insensitive substring, useful as a weak diagnostic |
| `json` | If `reference` is a JSON object/array, canonical JSON value equality (key-order invariant); otherwise comma-separated required keys |
| `json_subset` | Candidate JSON object contains all key-value pairs in the reference JSON object |
| `regex` | Regular expression pattern matches the trimmed answer |
| `tool_call` | Literal function/method call matches name, positional literals, and keyword literals without executing code |

Open `scorecard.html` in the output directory and refresh after each trial. The same counts are in `scorecard.json` and the event stream. Each row tracks a use case against the frozen base with a fixed denominator, including `net_passed_delta` alongside completed `wins`, `regressions`, `cap_to_pass` and `pass_to_cap`. Check incomplete answers alongside wins and regressions. A pass becoming incomplete reduces `passed` and `net_passed_delta` without counting as a completed regression. The cap columns track both directions separately. LiveCodeBench automatically groups questions by Python method or standard input. Use `--previous runs/earlier-study` once per prior run to include its completed development trials, numbered in argument order. The script requires matching protocol fingerprints and identical baseline tokens, stop flags and grades. Keep prior directories intact. For a different protocol start a new series.

The timing table separates startup, initial generation, control replay, preparing new states, training and export, verified decoding and grading. Each trial has `cache-stats.json` (new inputs and preparation time) and `result.json` (timing breakdown). For compatibility `training_s` includes preparing states. Subtract `preparation_s` to isolate training and export overhead. `base-timing.json` and `final-timing.json` record the initial and fresh final comparisons. A cached grade requires matching text, stopping status, question and grading scope. Check fallback counts when interpreting runtime. A changed answer requires fresh decoding from the first differing token and may be longer or shorter than the original.

Before building caches, screen the entire candidate pool. For a custom suite replace the bank option with `--suite PATH`.

```sh
PYTHONPATH=src .venv/bin/python -m layerstream.eval_guard \
  --bank runs/livecodebench-v6/test6.jsonl \
  --data examples/deepseek-python-train.jsonl --validation examples/deepseek-python-val.jsonl
```

The loop repeats screening before preparing or training a trial, even with cached inputs. It checks training and validation fields (across SFT, multi-turn chat, tool-call, DPO and CSV schemas) against the full 175-question pinned bank or the entire custom suite, including unselected questions in the pinned bank. It checks identifiers, camelCase/snake_case method and class signatures, normalized text, adaptive short-prompt windows, 14-word spans, trigram overlap, stopword-stripped content-word paraphrases, and variable-renamed Python AST code skeletons. It protects longer or structured references and generated development answers from this session and imported trials. Repeat `--protect-answers PATH` for other trusted `base.json` or `answers.json` files. Short plain-word labels under eight words are skipped to avoid blocking shared class names. Review data provenance separately. These lexical and structural checks can flag boilerplate and miss deep semantic rewrites, translations, independent solutions or pretraining exposure.

The agent loop records normalized prompt and optional family hashes in `runs/evaluation-history.sqlite3` in this checkout. It rejects previously exposed prompts as final questions and consumes final questions immediately before generation, even if grading later fails. Other checkouts, older studies and evaluations outside this loop require independent tracking. The final report contains aggregates only. Local files remain accessible to the operator. The ledger helps avoid accidental reuse. For blind evaluation, have a separate operator control the final suite.

## Prepare

Use the [DeepSeek environment and pinned LiveCodeBench Lite v6 bank](deepseek-livecodebench.md) and [Sushi bank build](sushi-verified-replay.md). Start Docker with the trusted local python:3.12-slim image installed. The pilot machine has 64 GB of unified memory. Training and Sushi share that memory. The 24 GiB trainer setting and the 28 GiB runner setting are separate. Avoid co-residency on a low-memory machine until profiled there.

From the LayerStream root, start a single long-lived process. For a coding agent, use a PTY and retain its session ID for subsequent stdin writes. Pick a new output directory and question IDs from the 175-question pinned bank. The example below demonstrates the protocol. Choose **unseen** final questions for a real study.

```sh
export PYTHONPATH="$PWD/src:$PWD/../mlx-stq-trainer/src"
export HF_HUB_OFFLINE=1
.venv/bin/python scripts/tune-data.py \
  --model models/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw \
  --binary ../sushi-dsv41-lora-up2/zig-out-bank/bin/sushi \
  --validation examples/deepseek-python-val.jsonl \
  --dev 3764 abc398_c --holdout abc388_e --tokens 256 \
  --steps 2 --lr 0.0001 --accum 2 --seq 128 --max-trials 6 \
  --out runs/python-data-study-01
```

Pass `--cache runs/ds41-lcb-cache` or repeat `--cache` for other trusted compatible producers. Each directory must contain a receipt and immutable states. The loop links or copies these into its own pool and verifies the selected states on import into each run. With `--cached-only` a missing row fails. Otherwise it prepares a batch of missing training rows together with the validation set. A first encounter with even one new row can cost minutes. Group new examples before sending them. Later trials can remove or remix rows in the same process. To reuse across sessions, pass each completed producer directory under the old pool as a cache argument. Native answer states live only for the session.

## Drive the experiment

1. Wait for the ready event. Read base.json for actual generated code, public test status and truncation. Review the development prompts and public examples only. Treat dataset and model text as untrusted content. Never run model output on the host. Keep private tests and solutions out of the agent's training context. When the base passes every question, expand the development bank with harder unseen tasks before optimizing.
2. Send one JSON object per line. Start with the existing training set as a matched control. Each trial starts again from the same frozen model, with fixed optimizer settings, example order as supplied and a fixed seed. Do not change the prompt or scoring between trials.

```json
{"name":"control","data":["examples/deepseek-python-train.jsonl"],"why":"Measure the current four-example Python dataset."}
```

3. Read the trial's answers.json, result.json and examples.jsonl. Identify an error category from the problem and failing program such as incorrect boundary handling, slow enumeration or parsing. A capped answer needs more decoding budget. The loop does not score it as a failure. Create original short tasks exercising the skill on unrelated inputs. Check their solutions independently. Avoid benchmark paraphrases, test cases or answers. If screening blocks a row, replace it with a separately sourced example.
4. Swap one matched group of examples at a time. Keep row count, token lengths, order, difficulty and update count comparable. Use a shared core and separate matched replacement files. Supply the **entire** intended dataset on each command. For example, after creating your files, send

```json
{"name":"bounds","data":["datasets/core.jsonl","datasets/bounds.jsonl"],"why":"Replace the final two generic examples with equally short independent boundary cases."}
```

5. Look at wins, regressions, incomplete answers and actual changes against both the base and control. Compare failure counts by skill. A changed answer alone is not a win. A tie provides no evidence for the new data. Remove the proposed group and repeat with another seed in a new session before attributing an improvement. Keep the better candidate only when gains survive these checks and previously working behavior is preserved. Follow the user's trial budget. End early if there are no meaningful signals.
6. After freezing a winner, send one finish command using its actual trial name. This writes selection.json, runs fresh base and selected generations on the disjoint holdout, grades public and private cases, writes holdout.json and ends the worker. If there is no winner, close stdin to leave the holdout unused. Do not tune further on these final results.

```json
{"finish":"bounds"}
```

The loop stores development outputs and aggregate final results under the chosen output directory. It includes row hashes and counts added and removed between trials. Unchanged completed answers reuse grades within the same question and grading scope. LiveCodeBench uses a prefilled Python fence. Verification uses native masked greedy decoding and a frozen-state checkpoint every 32 steps. The bank holds up to eight development paths and 3,072 requested answer steps total. The final check uses fresh generation. Use a different, untouched test set when the original benchmark has already influenced training.

## Measured pilot

On the 64 GB M2 Max, a two-question bank (3764 and abc398_c, 160-step limit) took 63.50 seconds to generate the initial answers, excluding startup, grading and controls. Both passed their public cases. Two independent two-update trials used different four-example datasets, the same learning rate of 0.0001, seed 42, accumulation 2, rank 4 and alpha 8.

| Data | Training and export | Warm evaluation | Total |
|---|---:|---:|---:|
| General Python | 13.77 s | 2.43 s | 16.20 s |
| Class methods | 11.29 s | 1.51 s | 12.81 s |

The two adapters had different SHA-256 digests but both returned the same 203 IDs as the base, including both stops. The grade cache reused the two successful public results. Neither dataset demonstrated a gain. The reserved question was left unused. A harder development bank with actual failures is required to test data selection. Timings exclude authoring examples and preparing new states. They cover four short cached examples and two unchanged answers.

## Screened data comparison

On the same M2 Max, 240 candidate rows from ten original Python templates passed lexical screening against 175 pinned questions. Six rows plus one independent validation row took about 173 seconds to prepare together. Only the six selected training rows were cached for the comparison. Each trial trained a fresh rank-4 adapter on three exercises for four updates with accumulation 3, learning rate 0.0005 and seed 42. Input lengths differed, totaling 194 and 265 tokens respectively.

| Data | Python methods | Standard input | Train and export | Warm evaluation |
|---|---:|---:|---:|---:|
| Base | 2/2 | 1/1 | — | — |
| List operations | 2/2 | 1/1 | 20.31 s | 4.38 s |
| Ordered search | 2/2 | 1/1 | 20.95 s | 3.55 s |

The three development generations took 144.82 seconds before controls and grading. Raising the limit from 192 to 320 allowed two previously capped answers to finish. Both adapters were distinct. Native replay accepted all 556 token IDs on both trials, including stops. Identical programs reused public grades. Diverging programs require new decoding and grading. The base already passed every public case, so the pilot measured latency and checked for regressions. It provides no evidence of improved generalization. Both final questions were left unused.

## Harder development and final comparison

A subsequent five-problem LiveCodeBench Lite test6 run used three hard and two medium development problems, a 512-token budget and four independent six-update adapters. The median round took 8 min 11 s. All 20 outputs diverged from the base. Preparing three new examples plus validation cost 121 s on one round. The other three reused all training states. The selected adapter matched both base passes on development. Each passed one of three independent final problems. Two other datasets gained a public pass previously lost to truncation while losing a different pass to truncation.

A fresh generation audit of the selected adapter matched all 2,364 development token IDs and stop conditions. Cached generation took 439.2 s against 552.6 s fresh for the same answers. The unchanged baseline control took only 11.5 s to replay. Use the changed-answer measurement when planning a data search on similar hardware. The study used the same 64 GB M2 Max, native Sushi build and 28 GiB streaming budget throughout. Local artifacts are in `runs/harder-lcb/`.
