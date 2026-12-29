# Which examples preceded a change?

Open **Lab → Attribution**, select a finished supervised or DPO run, then choose **Analyze recorded steps** (or run `layerstream attribution <run_dir> [--metric nll|code_nll|code_head_nll|code_top1_miss|dpo_margin] [--peer <run2>] [--workspace .]` from the CLI for JSON output). Pick an evaluation question to see where its loss fell or rose, which training examples were sampled in those intervals and whether exact matches were gained or lost. The analysis reads existing files. It never loads weights, launches workers or changes training.

## How to read the evidence

- Each interval starts after one validation and ends at the next. The score is the ending per-question mean metric minus the starting value. Lower is better for loss/miss metrics (`nll`, `code_nll`, `code_head_nll`, `code_top1_miss`); higher is better for `dpo_margin` (reported with harmful-positive delta signs in `example_ranking` so `> 0` always flags harmful drift). The first interval starts at the recorded baseline (`baseline_kind`: `"stock"` or `"warmstart"`). Exact matches use teacher-forced predictions on supervised tokens.
- Alongside `nll`, `LayerStream vNext` Phase 1 records per-row `code_nll`, `code_head_nll` (first 64 supervised answer tokens, surfacing import/API header errors early), `code_top1_miss`, and `dpo_margin` on every validation event so attribution can pinpoint which examples improve or regress code headers and preference margins specifically.
- Unchanged stock baselines are persisted and reused across repeated runs (`stock_validation_reused`) whenever the model, validation bank, and scoring spec match.
- Updates with zero learning rate are omitted from the example list. The list follows the recorded training draws, ordering each interval's top 12 examples by highest exposure count first. Equal groups of token keys and counts are pooled regardless of order, with each interval weighted equally. Inspect the better and worse counts for consistency.
- Alongside exact interval groups, `example_ranking` reports exposure-share-weighted marginal NLL deltas per individual training row across all measured windows (`helpful` and `harmful`), plus actionable `recommendations`. A single example can still coincide with a change driven by earlier updates, momentum, schedule or randomness, so verify top suspects with a matched single-row `--peer` replacement run.
- Each direction shows up to five groups. A group shows up to 12 example keys and eight interval ranges. Step ranges exclude the left endpoint. Updates beyond the final validation have no measured outcome.

## Check a suspected example

Expand a row. **Find in Data** opens a copy of its saved dataset when available. The first visible row is the one to inspect. Revise one example, save a new version with the same validation and final test splits, and start a fresh run with the same seed and settings. A short trial with one example per update and validation every step gives the clearest association.

Choose the second run under **Check a replacement**. This checks the configured training settings, frozen scores, question bank, batch sizes, learning rates, validation schedule and ordered training draws. The same row may be replaced more than once. With multiple substitutions, shuffled draws or unmatched settings the comparison is refused. The reported difference is the replacement run’s final loss minus the original run’s final loss on this question. Negative values favor the replacement. Repeat the pair across seeds and watch other questions for regressions. Save independent test questions for the final decision.

## Coverage and privacy

The analyzer requires a complete sequence of recorded steps with row keys and a separate question bank with no known training overlap. It supports both `sft` and `dpo` runs, including warm-started runs when `baseline_kind == "warmstart"` is recorded for the step-0 validation (and still supports `baseline_kind == "stock"` runs, reusing disk-cached baselines via `stock_validation_reused`). A token key identifies the full token sequence. Identical sequences with different supervision masks share a key. Avoid such duplicates. Same-path model changes and machine-dependent variation can still confound comparisons.

For runs with up to 10,000 training examples, the private local file `attribution.json` includes training row IDs, token keys, prompt endings and answer beginnings. Protect the run directory accordingly. Older experiment draws can supply previews through their checksummed key files. Other runs without previews show token keys. The analyzer limits one run to 250,000 sampled rows and 10,001 validation measurements.
