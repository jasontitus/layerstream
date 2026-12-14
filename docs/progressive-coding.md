# DeepSeek progressive coding study

The experiment asks whether one preselected six-pass DeepSeek Flash 1017 adapter beats the same STQ 1.75 bpw base without a loop. It tests the full package including LoopCD. It cannot separate the effects of depth, data and decoding.

## Fixed design

The source file [progressive-coding.txt](../examples/progressive-coding.txt) contains 48 original Python implementation exercises and four other exercises for validation. The final assertion in each record is for Docker verification only. The training set has no benchmark solutions and contains no generated reasoning traces. This is a modest continuation run. The shorter examples are not a substitute for a large corpus of verified contest solutions.

The four groups of 12 progress in complexity. Each stage uses every example in its group once, in six optimizer updates with two examples per update. T=3 starts at the released step-60 checkpoint. Each deeper stage starts from the **immediately preceding export**, copies its final entry into a new independent transition and starts a fresh optimizer. Model layers 24–35 run repeatedly. Shared LoRAs on extra passes, independent entries and coda LoRAs on layers 36–37 train. The last two layers stay frozen. The learning rate starts at 0.00005 with a gate multiplier of 5. The validation loss on the four independent examples is diagnostic only.

The initial plan contains development and holdout IDs chosen by fixed seed from hard LiveCodeBench Lite test6 questions. Each set contains four method problems and four stdin programs. All 16 contests are distinct. The builder excludes IDs found in the preceding local studies, published evaluation lists and problems flagged by a multiple-answer text heuristic. It checks for lexical overlap across all 175 questions and earlier saved outputs. A clean check cannot rule out conceptual overlap or leakage into the original model.

The two arms generate one fresh answer per question, with alternating order and a new local Sushi process for each answer. The original 36 GiB memory budget was raised to 46 GiB for both arms at user request before the first generation. The hardware override is bound to the plan in runtime.json and the effective settings lock at the start of evaluation. Both arms use a 20,480 context, high reasoning effort, greedy decoding, 16,384 completion tokens including at most 12,288 reasoning tokens, and no MTP. The final T=6 checkpoint uses LoopCD 0.3 relative to the previous pass. No tuning on the development or holdout programs. Unfinished answers count against the denominator. Only the final answer is graded.

A net increase in public development passes with no additional incomplete answers triggers one paired holdout comparison using public and private cases. Ties stop the run without opening the holdout. Selection is pinned before grading the final set. Only complete pairs count toward the final comparison. The paired two-sided exact sign test uses only disagreements. Eight pairs give very limited power even on a holdout. Results here are exploratory, not official leaderboard scores.

## Operations

Use the [Loop lab prerequisites](loop-lab.md). The preparation script reads the configured pack, local Sushi binary, test6 shard and previous studies from runs, plus the local evaluation lists from the sibling mlx-stq-trainer and dsv41-loop-eval checkouts. Docker must already have python:3.12-slim. Use a new directory for a new protocol.

```sh
export PYTHONPATH="$PWD/src:$PWD/../mlx-stq-trainer/src"
export HF_HUB_OFFLINE=1
study=runs/progressive-1017
.venv/bin/python scripts/prepare-progression.py "$study"
caffeinate -s .venv/bin/python -u scripts/progress-1017.py "$study" >> "$study/worker.log" 2>&1
```

In a second terminal start the read-only dashboard.

```sh
.venv/bin/python scripts/progression-status.py runs/progressive-1017 --port 18787
```

The worker writes events and checksummed exports to fit-3 through fit-6, stores training state at updates 3 and 6, and journals each generated answer before grading. To pause at a safe boundary create a PAUSE file in the study directory. A long generation or validation can finish first. After the worker reports paused, rename the marker to PAUSE.saved with a unique suffix and repeat only the caffeinate command. The worker skips finished stages and reloads the latest complete checkpoint. Replayed steps after an interruption remain in the event history. Logs, exports, the pinned plan and generated programs stay local. The dashboard refreshes every 30 seconds unless an answer is expanded.

The worker needs a powered-on Mac and Docker throughout evaluation. Caffeinate prevents idle system sleep on AC power. Closing the lid, rebooting, a binary rebuild or an unavailable Docker engine can interrupt work. Keep at least 4 GiB free before each stage. Never change a pinned plan or swap test questions after seeing results.

For read-only access over trusted Wi-Fi run the dashboard with `--lan PRIVATE_IPV4/PREFIX` in addition to the port, using the address and prefix of that interface. The server binds only to that address, restricts clients to that subnet and prints a new random link at startup. Each restart changes the link. It uses HTTP without encryption. Share the URL only with trusted viewers. Localhost training controls and Sushi do not need to be exposed.

## Contest continuation and transfer probe

The second run continues the exported T=6 checkpoint at T=6 with a fresh optimizer, 15 single-example updates, learning rate 0.00003 and gate multiplier 5. Nine standard-input tasks come from the Codeforces portion of [Jackrong's Flash 1017 corpus](https://huggingface.co/datasets/Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill/tree/3b7e0189bd96ec1d89d5a21f0b6ebe5fc5141cb6), via NVIDIA Nemotron and Open-R1. Consult the dataset card and upstream terms before redistribution. Keep source rows and derived datasets local. Six original method exercises target the other interface. Two different examples per interface are for validation only. The contest rows are teacher solutions from the same model family. They may already be familiar to the base model.

The builder requires complete programs, ordinary deterministic output, matching sample results and 12 small independent checks per selected program. The small cases exercise degeneracies and compare optimized solutions with direct simulation, enumeration or another algorithm. They cannot establish correctness at maximum input sizes. The guard rechecks the complete training and validation records against the benchmark, prior responses and repair prompts. It does not guarantee semantic independence.

The encoder maps the native traces to high effort by token length. All context remains visible. The loss keeps each answer token, the separator and an evenly spaced subset of reasoning targets no larger than the answer. The one-sided guard against premature reasoning termination and EOS runs over the entire reasoning span with weight 0.2. The trainer keeps its stock anchoring and progressive margin objectives. Validation uses this same subset, so compare its loss only within this round. Longer examples cache individually when they would exceed a 4096-token group. The run stores the input audit, split digests, parent checkpoint and inference settings.

Run from the repository root with the environment from Operations. Replace the source path with the pinned JSONL. Preparation requires the completed original comparison and an unused holdout. The final command after training is a separate exploratory probe.

```sh
source_file=runs/coding-source/jackrong-3b7e0189.jsonl
pool=runs/coding-source/pool1
parent=runs/progressive-1017
study=runs/contest-1017
.venv/bin/python scripts/contest-curriculum.py "$source_file" "$parent" "$pool" --verify --oracles --audit
.venv/bin/python scripts/contest-curriculum.py "$source_file" "$parent" "$pool" --prepare "$study"
caffeinate -s .venv/bin/python -u scripts/progress-1017.py "$study"
caffeinate -s .venv/bin/python -u scripts/grade-contracts.py "$study"
```

Only stock development responses can cross runs. The new plan pins the old response files and checks request, question order, model location, pack file metadata, runner binary, budget and generation settings. The local pack stamp detects ordinary edits, without hashing every weight byte. Prior grades are discarded and tests rerun. The first run predates response integrity receipts, so the round-two pin assumes its saved outputs were intact at preparation. No previous T=6 response is used for scoring. The same development selection rule applies and both holdout arms must generate from scratch.

The separate transfer test compares stock, T=3 and T=6 on identical single-file and two-module versions of two Python repairs. Both recurrent arms use the same final weights and previous-pass LoopCD setting. The tasks exercise request replay and historical reads. Each arm sees all source files at once. The grader loads generated modules inside network-disabled containers and tests behavior, including use of the domain object. Results distinguish missing blocks, truncation, syntax errors, runtime failures and wrong values. No probe outcome selects the model. These are two projects, not four independent samples or a test of repository navigation. A larger study would need independent repositories, unseen tests and controls for context length and output formatting.

A fourth arm runs T=6 with LoopCD explicitly disabled. This isolates the decoding change at fixed weights and depth. For a separate check on real contest code, repeat the first development item from each input format with T=6 and LoopCD disabled, comparing with the saved T=6 programs generated at 0.30. The two items represent a diagnostic sample, never a new selection set. See contracts/controls.json and contracts/summary.json. Neither experiment measures the effect of changing the quantization.

### Matched rerun after an engine change

For the upstream Sushi 81f6adee study, add `--binary /path/to/zig-out/bin/sushi --long-budget` to the preparation command. This disables stock reuse, pins the selected binary and its Metal library, and runs both arms at 36,864 context with 32,768 completion tokens including up to 28,672 reasoning tokens. The primary comparison is within this new round. Earlier scores have a different runner and budget.

### Checking speculative decoding

Use `scripts/probe-speculation.py PARENT BINARY OUTPUT.json` after a completed study. It runs two non-benchmark prompts with alternating order and fresh servers at stock and T=6. It compares the full returned reasoning and answer bytes, finish reason and token count by digest, requires actual DSpark attempts for a positive result, and records response and wall times. A short probe cannot guarantee agreement on long answers. Pass `--dspark` to the **preparation** command to lock native MTP on for both study arms. This always forces new stock generations.

Use `--candidate NEW_STUDY` with the probe to compare two trained T=6 checkpoints with identical inference settings. The report includes exact prefix lengths and matches obtained by looking up the most recent suffix of length 4, 8 or 16 in the earlier tokenized response. This diagnostic uses retokenized returned text and stores aggregate counts and digests. It measures reuse potential, not accepted draft tokens or a measured speedup. Do not substitute a cached draft for fresh verification. The layer-39 replay path does not support a changed recurrent core.


Pass `--loaded` to the speculation probe to keep the DSpark weights resident in both processes and change only `enable_mtp` on each request. The default compares a load without DSpark to a load with DSpark. Those two load configurations can use different numerical kernels. Compare the channel digests and first divergent positions before attributing an answer change to speculation. Use `--start 1` to repeat just the second prompt.

### Profiling the DeepSeek trainer on Apple silicon

DeepSeek recurrence uses the external trainer's layer blocks. The Qwen STQ projection switch alone has no effect on these blocks. Set `LAYERSTREAM_DEEPSEEK_DECODE` on the isolated study process to select a decoder.

| Setting | Behavior |
|---|---|
| `trainer` (default) | The installed trainer keeps its normal decoder. |
| `metal` | LayerStream decodes the packed weights to FP16 and preserves the trainer's FP32 compute. |
| `metal-f32` | The Metal decoder widens each reconstructed FP16 expert value directly to FP32. This avoids a conversion dispatch. The same byte budget now holds fewer decoded experts. |

The opt-in modes temporarily override the layer block's decoder in its worker process. They preserve pack parsing, tile reordering, forward and backward math and adapter format. Run one study per process. The separate `LAYERSTREAM_STQ_FUSED=1` flag enables approximate half-input matmul on uncached dense LayerStream projections. Leave it unset for exact comparisons.

On an idle Apple GPU, use the same environment as the training script, with `mlx-stq-trainer/src` on `PYTHONPATH`. The following probe reads 32 real layer-24 experts spanning four rates. It uses deterministic synthetic activations, routes and incoming gradients. Five forward/reverse rounds compare elapsed wall time after warmup, checking output, input gradient and routing gradient digests on every pass. Decoded expert caching is off to isolate misses. With Metal X-Ray installed, profile a single pass for each mode separately.

```sh
view=runs/contest-1017/fit-6/view
.venv/bin/python scripts/probe-deepseek-metal.py "$view"
for mode in trainer metal metal-f32; do
  metal-xray dispatch-profile --per-op --chip local --json-out "runs/$mode.json" -- \
    "$PWD/.venv/bin/python" scripts/probe-deepseek-metal.py "$view" --single "$mode"
done
```

For an existing study, request a pause with `touch "$study/PAUSE"`. Wait for the worker to report `paused` and exit. Keep the saved state and move the marker aside. Resume with `LAYERSTREAM_DEEPSEEK_DECODE=metal-f32 caffeinate -s .venv/bin/python -u scripts/progress-1017.py "$study"`. Confirm the decoder, cache reuse and resumed step in `fit-6/events.jsonl`. The study keeps the same data and optimizer schedule. Each update now records the trainer's block segment durations and counters. Read wait is part of routed compute time, and background reads overlap GPU work. Avoid adding those times together or interpreting lazy decode submission time as kernel time.

### Screen a change before a long comparison

Start with the short check on a completed contest study. It uses the saved plan, binary, pack and trained adapter. It generates a fresh answer with thinking off, a Python block already open, a 768-token limit and a five-minute HTTP timeout. The first command selects the earliest development question on which both runs reached the completion limit. The second uses an independently authored task and 12 isolated checks. Both keep the results separate from the original study. No tests, prior answers or grading feedback enter the prompt.

```sh
study=runs/contest-1017
.venv/bin/python scripts/quick-loop-check.py "$study" stock t6
.venv/bin/python scripts/quick-loop-check.py "$study" stock t6 --task phaseToll
```

Inspect the grades before requesting any more runs. Add one of `t6-off` (disable LoopCD), `t3` (reduce the depth of the same checkpoint) or `no-coda` (omit just the trained adjustments on layers 36 and 37) to isolate one change. To test a newly trained follow-up, run its training command with `--fit-only` and pass `entry` or `concise` to the short check. Results and settings are pinned in `quick-check/`. Repeating a command reuses matching results. A changed receipt or configuration stops the check. Keep development diagnostics separate from estimates of generalization, particularly when choosing a task because it previously failed.

Require a new pass on a separate exercise and check for lost passes before investing in another long comparison. A shorter submission or a lower validation loss alone is insufficient. The short prompt changes decoding, so it cannot establish an improvement at high reasoning effort.

For a new locked comparison, run `scripts/progress-1017.py "$study" --stop-if-eliminated`. With a matching stock reference, the grader first verifies and regrades the saved stock answers, then tries the misses before the passes. With fresh controls it alternates the arms as before. After each development grade, it checks whether even a perfect finish could still give T=6 more passes with no more incomplete answers than stock. If that becomes impossible, it records the bounds in `screen.json`, shows the number skipped and leaves the holdout closed. Run again without the flag to complete the panel from saved answers. A partial screen is never a completed score. The flag does not shorten holdout evaluation.

The grader treats a length cutoff, an unclosed final Python block or a Sushi repetition cutoff as unfinished. A forced end to repetitive reasoning can still yield a valid program. The dashboard reports this separately.

### Disentangling depth, adapter placement and training data

The follow-up to the 1017 contest study lives under the study's `followup/` directory. Run each command in its own process after the main study is complete. The preparation step may run earlier. It checks the training rows again before every fit, since more answers may have become available. Keep Docker running and use the same MLX environment, pack, binary and study directory.

```sh
study=runs/contest-1017
for step in verify prepare; do
  .venv/bin/python -u scripts/loop-followup.py "$study" "$step" || break
done
```

Choose each longer experiment explicitly. Run `scripts/loop-followup.py "$study" base` for the four controls. The `entry` and `concise` actions each train and evaluate one candidate unless you pass `--fit-only`. All three sets of answers are required for the combined report.

Four independently authored tasks cover circular windows, constrained walks, interval optimization and tree paths. Only the problem and method signature go into the model prompt. These are diagnostics on generated code, with a smaller budget of 3,584 completion tokens including up to 2,048 reasoning tokens. Each pass requires a completed submission and all 12 small Docker checks. The tests target behavior and do not establish asymptotic efficiency. Use the full budget for the main LiveCodeBench comparison.

- The baseline phase rotates stock, T=3 and T=6 using the same trained checkpoint for both recurrent arms. A fourth run uses the T=6 core and entry with the LoRA on layers 36–37 omitted. The base layers still run.
- Both new candidates begin with the same contest checkpoint and a fresh optimizer. They share the model-bound input cache. Neither candidate continues from the other.
- The entry experiment repeats the 15 contest training examples with LoRA learning rate zero. It ties each stream's gates, increases the entry and gate learning rates, enables partial carry dropout and span elision, and removes the one-sided penalty for ending reasoning early. The export check requires identical core and coda weight hashes and changed entry weights. This tests a recipe as a whole. It cannot attribute a gain to any single hyperparameter.
- The concise experiment uses 12 independently authored short method exercises with direct code-only completions. The reference programs must pass 144 isolated checks. This arm updates both the loop entries and LoRA, and tests whether short examples transfer to reasoning-mode generation.

Keep these trials outside the original model-selection rule. Compare exact task wins and losses. Advance a new checkpoint to extra project tests only if it beats both stock and the original T=6 on the four diagnostic tasks, keeps all original T=6 passes and has no unfinished answers. If both qualify, prefer more passes, then fewer total generated tokens. This is a screening decision only. It does not establish a benchmark improvement or open a holdout. Keep the source checkpoint even if a new one qualifies.
