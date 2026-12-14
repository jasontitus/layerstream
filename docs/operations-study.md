# Testing operational decisions on one Mac

The [study driver](../scripts/ops-study.py) builds two synthetic workloads. The incident task requires selecting the affected service and applying a priority policy with exceptions. The order task requires distinguishing an approved change from a proposal, selecting the right SKU and sometimes adding or subtracting quantities. All outputs are inert text.

## Reproduce the study

Use a new directory for each study. The first stage builds both model-specific banks, screens the 72 training examples against the 32 evaluation scenarios and materializes independent splits. Each trial uses 48 training examples and 12 development questions. All runs start from the same base checkpoint with seed 42. Only the 48 distinct example updates of a single trial contribute to its adapter. No training continues across variants.

```sh
uv sync --frozen --extra inkling
source .venv/bin/activate
study=runs/ops-fresh
python scripts/ops-study.py "$study" prepare
family=q4
model="$HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
python scripts/ops-study.py "$study" trials --family "$family" --model "$model"
python scripts/ops-study.py "$study" replay --family "$family"
python scripts/ops-study.py "$study" recheck --family "$family"
python scripts/ops-study.py "$study" warm --family "$family"
python scripts/ops-study.py "$study" finish --family "$family"
python scripts/ops-study.py "$study" speed --family "$family"
```

For Inkling 2 Mini, set `family=mini` and `model` to the local publisher checkpoint directory, then repeat from the trials stage. The study uses a 24 GiB target, BF16 frozen activations, a 160-token training limit and up to 12 tokens including the stop token for each greedy answer. The CLI uses a text-only chat prefill with reasoning off and a newline before the answer. The models are Qwen4 35B A3B STQ 4bpw at boundary 38, rank 8, and Inkling 2 Mini NVFP4/MXFP8 at boundary 18, rank 4.

- **Trials** caches the 72-example pool plus 12 development rows once. The plain and mixed recipes share 24 examples. The mixed recipe substitutes 24 examples containing exceptions and corrections. Both use a learning rate of 0.00035. Each reloads its adapter in a new process before generating answers.
- **Replay** checks identical saved answers. **Recheck** bypasses answer lookup and regenerates decisions from cached frozen states using a fixed adapter.
- **Warm** repeats the mixed run, tries 0.0001 on that data, then switches back to plain. It retains a suffix in memory, resets the optimizer and trainables between runs, and compares repeated outputs. Qwen4 also reserves up to 9 GiB for decoded STQ weights. The Mini resident session is experimental. A new adapter digest invalidates answer lookup even if the recipe and seed are unchanged.
- **Finish** selects by most completed exact matches, fewest regressions, fewest caps and then original trial order. It requires improvement over stock on development. It evaluates the selected adapter and stock once on 20 new scenarios with the same concrete syntax examples in both prompts. This stronger instruction was chosen after observing literal placeholder copying on development. The scenario and prompt changes mean development and final percentages are not directly comparable. Retire this bank after viewing the answers.
- **Speed** times two fresh combinations of the existing data. They share the first 24 rows and swap the plain and exception examples between tasks. Neither combination participates in selection or opens the final set. These resident timings include training, export and evaluation in one process. They exclude process startup and independent adapter reload.

Read `<family>-selection.json` and the selected trial's `test-answers.json`. The generated strings, references and stop flags are in `scores`. The `generation` block distinguishes complete answer hits, per-history hits and misses, and passes through the frozen layers. A changed answer can require fresh computation after divergence. No expected answer is used as a generation prefix.

## Observed on a 64 GiB M2 Max

| Result | Qwen4 | Inkling Mini |
| --- | ---: | ---: |
| One-time training cache | 294.9 s | 67.1 s |
| Development, stock / plain / mixed / lower learning rate | 2 / 8 / 8 / 8 out of 12 | 2 / 9 / 6 / 8 out of 12 |
| First training, reload and development answers after preparation | 193.3 s | 161.6 s |
| Mixed data, including independent reload and development answers | 74.4 s | 59.6 s |
| New mix A including suffix setup, training, export and evaluation | 34.5 s | 31.1 s |
| New mix B with suffix resident and all token histories available | 7.5 s | 27.1 s |
| Changed answers from mix A to B | 4 of 12 | 2 of 12 |
| Identical saved answers only | 1.8 s | 3.4 s |
| Final stock and tuned generation on fresh questions | 174.0 s | 107.9 s |
| Final incidents, stock → tuned | 6 → 7 of 10 | 7 → 7 of 10 |
| Final orders, stock → tuned | 9 → 8 of 10 | 6 → 6 of 10 |

Both models selected plain. Neither improved total accuracy on the final bank. Qwen4 stopped adding explanations on three questions but regressed on a correct order quantity. Mini's mixed-data retrain changed weights and one answer despite using the same seed. Reloading the same Mini adapter with saved-answer lookup disabled matched all 24 original development outputs. Treat small differences cautiously. These are single-machine measurements on short synthetic requests. Long-form generation, generalization to real traffic and physical 24 GiB hardware require separate tests.
