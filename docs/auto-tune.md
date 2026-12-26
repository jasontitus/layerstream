# Find a useful training mix on your Mac

Start with a task where a short answer can be checked exactly. For example, given a support ticket, which internal queue should receive it? Decide how many additional correct answers would justify changing the model. Keep the final questions separate while you experiment.

## In Studio

Run `layerstream ui --port 8765` in the [installed project](../README.md#first-run-on-apple-silicon). Open **Auto-tune**.

1. **Choose data.** Drop in files, choose a saved dataset or try the sample tickets. For source documents use **Turn a document into examples** and review the questions and answers in Data. Save a version, then select Auto-tune beside it.
2. **Prepare examples.** Pick Qwen4 or Inkling 2 Mini, match the question and answer columns for each file and select an answer format. Plain keeps the answer text. Label asks for just one label. Compact JSON validates and removes extra whitespace. Set a common instruction if you need one. Leave the final test off while experimenting.
3. **Review.** Check the example and desired answer for each training source. Fix mistakes in an editable copy. Try excluding one source and update the plan. The same comparison questions and final questions stay in place. Review the trial count and resource estimates before starting.
4. **Results.** Check how many answers each setting fixed and lost. Expand **Answers** to read the original and tuned responses. **Which examples helped?** compares including and omitting each group at the same update budget. A small net gain can hide regressions. A group effect can depend on the other sources and settings. Try another mix or change the instruction and compare again.
5. **Run final test** once after selecting a development winner. LayerStream reloads and verifies the chosen adapter, then generates new answers for both models without retraining. If the result meets your goal, **Run locally** starts a [local server](local-serving.md). When asking new questions, include the same instruction and answer format used in training.

Use **Previous searches** to reopen a plan or follow a job launched by a coding agent. Closing the tab leaves a launched job running. **Stop search** preserves finished comparisons and reusable cache entries. To retry, review a new plan.

## In Claude Code or OMP

Open a tool-enabled coding session in this repository. The [project skill](../.claude/skills/layerstream-tune/SKILL.md) uses the installed CLI. In Claude Code, try the following [project skill invocation](https://code.claude.com/docs/en/skills). In OMP, ask the agent to use the same skill by name. The separate Open OMP launcher in a serving bundle is a chat client with tools disabled.

> /layerstream-tune Compare support.csv and archive.csv for routing tickets with my local Qwen4. Use message as the question and queue as the answer. Try a balanced search. Tell me which sources help, what regresses and how long it takes. Keep the examples private and save the final test for later.

The agent can switch back to Studio with the same plan ID, workspace and files. No extra tool server is required. The CLI returns JSON. Try the sample with the project environment activated.

```sh
layerstream tune options
layerstream tune inspect --sample
# Set MODEL to a path returned by options.
layerstream tune plan --sample --name "Support routing" --model "$MODEL" --depth balanced --goal 1
# Set ID to the returned id.
layerstream tune start "$ID"
layerstream tune status "$ID"
```

For your own data substitute `recent.csv archive.csv --question message --answer queue --format label` for `--sample`. Add `--instruction "Route this ticket."` if useful. CLI column overrides apply to all supplied files. Studio allows different mappings per file. The plan saves a snapshot and reports a maximum trial count, groups, warnings, memory and training cache estimates. These estimates exclude extra generation storage and other applications.

- Use `layerstream tune list` to recover IDs, `status "$ID"` to poll, `diagnose "$ID"` to inspect prompt-free failure categories, per-slice regressions and recommended next-trial actions, and `stop "$ID"` to interrupt a job. Put `--workspace /absolute/path` immediately after `tune` to work elsewhere. Keep that path fixed.
- Review the `trials`, `contrasts`, `diagnosis`, `next_actions`, `development_recipe` and `decision` fields. Create a new plan with `--version VERSION` in place of files to reuse a snapshot. Reapply the format and instruction. Add `--exclude archive.csv` to omit that source from training (excluded training sources are neither counted against answer length limits nor locked as exposed training prompts), or `--max-regressions N` to cap tolerable development regressions over stock.
- A `development_only` winner is provisional. When `can_check` is true, `layerstream tune final "$ID"` launches the one-time final check. Poll status again. Alternatively, `--final` at planning time requests that check automatically if selection succeeds. The default goal is one net additional correct answer. `keep_stock` means there was no confirmed gain, regressions exceeded `--max-regressions`, or the test missed the goal.
- Inspecting fields, planning, diagnosing and polling omit example bodies by default. Paths, column names, source labels and errors can still be sensitive. Only when appropriate use `layerstream tune status "$ID" --preview` for a training preview or `layerstream tune answers "$ID" --changes-only --limit 5` for changed development answers. Page with `--offset`, or choose a completed `--trial`. Coding assistants may send tool output to their provider. Keep private data and secrets out of the chat.
- Local datasets in `datasets/` and reports under `runs/autotune/ID/` contain examples in plain text. The skill and CLI output filters are workflow safeguards. A coding agent with filesystem access can still read these files.

## Prepare independent examples

A few rows of a larger CSV might look like this.

```csv
message,queue,source,group_id,split
Where do I update my payment card?,PAY,recent,case101,train
I need to unlock my account,KEY,archive,case102,train
Who has my parcel?,BOX,recent,case103,val
Please send my tax receipt,PAY,archive,case104,test
```

- Provide at least two training rows and one development question, plus an independent final question whenever you plan a final check (explicit `train` and `val` rows without `test` are accepted for development-only searches). The optional `split` field respects train, val and test. Without it, the initial split aims for 15% of independent groups each for comparison and final testing. Keep related examples together using `group_id`. Provide a `source` to compare categories within a file. Otherwise each filename is a source. With one source, LayerStream compares prompt lengths where possible.
- Keep the same project name for edits. Auto-tune tracks word-normalized questions, raw digests and family assignments within the workspace across launches, and screens cross-split lexical, paraphrase and code-structure overlap before starting. It rejects conflicting labels and overlaps, and reserves final questions before grading, including if interrupted. Retire used final sets. Add unrelated new cases for the next final check.
- Use UTF-8 CSV, TSV, JSON records, JSONL, NDJSON, or plain text with Q: and A: on separate lines and a blank line between pairs. One user/assistant turn and instruction/input/output are supported. Give original text without model chat markers. The guided editor supports up to 16 files, 8 training sources, 10,000 rows and 4 MiB of normalized data. Each formatted example must fit 512 tokens. Longer tasks and preference pairs belong in Training.
- Exact matching trims outer whitespace. Label format checks single-line labels case-insensitively. Compact JSON format canonicalizes keys and checks JSON value equality regardless of key order or whitespace. Incomplete answers count as misses. Both models use a common limit including the stop token. Automatic limits range from 16 to 128 based on training and development answer lengths. Check both cutoff counts. Increase **Answer length** or use `--tokens` if needed. For code or free-form answers use [task-specific grading](agent-data-loop.md).

## What the search does

Quick compares two learning rates and data groups. Balanced also compares three layer choices and confirms the two leading settings. Thorough tries ranks 4 and 8. Each trial starts from the base model. The screen uses up to 24 examples for Quick or 48 otherwise. Confirmation runs use 48–192 updates. Large pools can be sampled. See [automatic search](automatic-search.md) for the controls and the lower-level CLI.

Supported on Apple Silicon with Qwen4 Sushi STQ 4bpw, [Qwen4 MLX 4-bit with original BF16 n-grams](local-serving.md) or publisher Inkling 2 Mini. Compatible frozen activations and generation work are reused. Changing the model or instruction can require a new cache. An uncached final comparison can take longer than many warm trials.

## Example timing

On a 64 GiB M2 Max with Qwen4 35B A3B MLX 4-bit and the original BF16 n-grams, a synthetic queue routing exercise used 24 training examples, six comparison questions and 15 fresh final questions. Both models had 16 tokens per answer, including the stop token. Two files supplied the training examples.

| Phase | Measured time | Result |
| --- | ---: | --- |
| Balanced search from Studio, training cache available | 41.4 s | 10 trials, 0/6 → 5/6 |
| Repeat via CLI, warm caches | 19.3 s | Same winner, 0/6 → 5/6 |
| Separate verification and fresh final comparison | 105.4 s | 0/15 → 13/15 |
| Warm search plus final check | 124.7 s | 13 gains, no regressions |

The selected adapter used layer 39, rank 8, learning rate 0.0003, both sources and 48 updates. Individual warm trials took 0.89–2.30 seconds. Replacing the recent examples cost one development answer in the short comparison. Replacing the archive examples made no net difference. Neither development model hit the length cap. Two original final answers and zero tuned answers were cut short. The task rewards exact internal codes. This small exercise tests the workflow and gives a timing example. It cannot establish broader capability or predict times for longer answers.
