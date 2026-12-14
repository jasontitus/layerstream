# Verify a two-argument tool call

Can a suffix adapter improve the settings a model selects when stock already has a lookup table and a worked example? This synthetic experiment simulates a print-room controller. A job specifies a slot, ink, simplex or duplex, and draft or final quality. The company API accepts a slot and an opaque profile ID. Every model sees all eight profile definitions, the same worked example and explicit plain-text instructions.

## Fixed comparison

The pool has 96 examples for 32 slot/profile combinations. Each combination has a direct request, a paraphrase and a revision. A further 16 combinations form the development bank, and 32 combinations are reserved. The three banks have disjoint output pairs and wording templates. All eight profiles are represented in each split. This is a controlled recombination task with ten slots and one synthetic domain, not a measure of arbitrary API or coding ability.

The automatic search compares peak learning rates of 0.0001 and 0.0003 on a matched 48-update sample and measures the difference from replacing edits or ordinary orders. An edits-only screen must repeat some of its 32 records. The longer run uses 144 updates. A strict development improvement is required to select an adapter and use the final set. The deployment criterion set before training requires at least 26 correct jobs and a net gain of at least four on the 32 reserved jobs. This threshold is a decision rule for this experiment. Report uncertainty separately.

The held-out prompts include simple requests, terse production notes, revisions and quotes for a different slot. The score checks a completed call inside nine generated tokens, including the stop token. Whitespace around the arguments is harmless. A separate state simulator starts with ten empty slots, applies the call to one slot and checks the complete resulting state. The verifier defines profile behavior independently from the table used to write the training labels. It never evaluates generated Python or contacts a printer. A diagnostic recovers a single whole command embedded in other text, even at the token limit, to show the impact of formatting.

## Results on a 64 GiB M2 Max

Both searches chose all examples, a peak rate of 0.0001 and 144 updates. Each selected adapter reloaded in a separate process. The simulator agreed with call scoring on every generated answer. Every reserved call was syntactically valid and finished within budget. All errors changed the wrong slot or chose the wrong profile.

| Measurement | Qwen4 35B A3B STQ 4bpw | Inkling 2 Mini NVFP4 |
|---|---:|---:|
| Development, stock → tuned | 14 → 16 of 16 | 15 → 16 of 16 |
| Reserved, stock → tuned | 23 → 25 of 32 | 27 → 25 of 32 |
| Fixes / regressions | 2 / 0 | 1 / 3 |
| Two-sided exact paired p | 0.50 | 0.625 |
| With another slot quoted | 0 → 1 of 8 | 5 → 2 of 8 |
| Training cache preparation | 171.7 s | 107.2 s |
| Warm 48-update trials with 16 development answers | 9.5–20.4 s | 36.4–39.8 s |
| All trials and reload check | 198.0 s (6 trials) | 374.8 s (5 trials) |
| Reserved stock / tuned generation | 123.2 / 24.3 s | 292.9 / 53.2 s |
| Reserved evaluation including setup | 149.4 s | 349.0 s |
| Total active time | 8m 39s | 13m 51s |

Keep stock for both models on these results. Neither met the preset target. There were few changed outcomes and each template has only eight jobs. All seven remaining Qwen4 misses and all three Inkling regressions involved a second slot. A perfect score on simpler development jobs missed that failure mode. Include competing records in development when users submit multiple jobs together.

These runs used a 24 GiB memory target on a larger machine. Timings cover the measured training, search and evaluation stages. The warm range excludes the first trial, which populated stock answers. On the reserved set the tuned run could reuse frozen computation from the stock answers. The tuned times still include generation under the new adapter.

## Run on a Mac

Activate the LayerStream environment in the [quick start](../README.md). Start with an empty output directory and set the two local model paths.

```sh
study=runs/press-new
python scripts/press-study.py prepare "$study"
python scripts/press-study.py run "$study" --family q4 --model "$QWEN4_PATH"
python scripts/press-study.py run "$study" --family mini --model "$INKLING_MINI_PATH"
python scripts/press-study.py report "$study"
```

Open `results.html` for the per-template results and the individual stock and tuned calls. The same data are available in `results.json`. `timings.csv` separates first preparation, search and reserved evaluation. Verification is included in search and stock and tuned generation are included in evaluation. The search timing excludes separate dataset generation and reporting. For a repeat, use the same cached examples on development and retire the final bank. Reproducing these synthetic combinations cannot provide a second independent test.

## Score another integer API

Pass `--score integer-call` to `layerstream search` for prompt/completion datasets whose answers are a single ASCII function identifier with one or more positional signed decimal integers. Each argument allows up to 19 digits. The mode compares the name, arity and values in order, with whitespace ignored around arguments. It rejects extra commands, trailing comments, floats, quoted numbers, leading zeros, expressions and incomplete generations. This compares call signatures. Verifying external effects requires a separate simulator or test harness. The default scoring mode remains `exact`.

## Follow-up with competing records

The initial Qwen4 results suggested testing how a model associates settings with the correct record. We retired the first bank before preparing this separate study. It uses a 100-slot version of the same API, new layouts and fresh two-digit slot ranges. Slots 10–39 are used for training, 40–59 for development and 60–99 for the reserved check. No example from the first evaluation is used in training.

The 48 single-record examples and 48 paired examples have the same multiset of correct calls. Each paired example also contains an ineligible job with a different slot and profile. On development, sign-off and pending status distinguish the jobs. The reserved set uses a permissions table and short operator notes. The authorized record appears first half the time. All splits are balanced across the eight profiles. The same outcome thresholds apply. This is a follow-up designed from an observed failure category. Do not pool it with the first study.

```sh
study=runs/press-binding-new
python scripts/press-study.py prepare "$study" --paired
python scripts/press-study.py run "$study" --family q4 --model "$QWEN4_PATH"
python scripts/press-study.py report "$study"
```

The follow-up uses `--confirm-without paired` to compare the mix against single-record examples alone at the selected rate and same 144-update budget. Each control record is seen three times. Mixed examples are sampled over one full pass and one half pass. The mix changes input length, count of unique inputs and exposure to multiple records. The two training runs spend the same number of updates, which does not guarantee equal token counts. An optional control like this replaces automatic selection of which omission to confirm. It never overrides a perfect stock score.

### Follow-up result

Qwen4 scored 8/16 on development with stock and all six variants. Every variant got 8/8 when the authorized record came first and 0/8 when it came second. Stock started with the first slot in every case. On the eight misses it continued generating until the ten-token limit. At 144 updates the single-record control still had eight cutoffs. The mixed adapter had zero cutoffs but all eight completed calls selected the wrong slot. The search kept stock and never generated answers on the reserved bank. Counting completed calls alone would have rewarded unreliable behavior.

The six trials took 6m 27s including 179.7 s for initial cache preparation and 113.0 s for the first trial. Once warm, the three remaining screens took 11.6–12.2 s each and the longer trials took 28.9 and 28.0 s. Each warm trial reused 16 stock answers and generated the adapted outputs in 1.5–1.7 s. The high reuse here reflects how little the generated calls changed. Development scores for this single layout do not establish how either recipe would behave on other document types.

## Cached layer scans

We used [automatic layer selection](automatic-search.md#scan-lora-layers) on the existing development sets, excluding all reserved jobs. These timings use the same 64 GiB Mac and 24 GiB target. Both searches reused all 112 frozen training and development records. Each compared the entire suffix to each half, tested both source omissions at the short-run leader and ran two longer confirmations. The confirmations sampled a shuffled portion of the 96-record pool.

| Measured stage | Qwen4 competing records | Mini original tickets |
|---|---:|---:|
| Short training steps / confirmation steps | 16 / 48 | 12 / 36 |
| Rank and peak rates | 8 at 0.0001, 0.0003 | 4 at 0.0001 |
| Total trials | 10 | 7 |
| Training across trials | 32.4 s | 45.2 s |
| Generation across trials | 36.0 s | 112.7 s |
| Separate reload verification | No winner | 9.6 s |
| Entire search including setup, validation and export | 96.3 s | 220.9 s |

Qwen4's best short run trained layer 38 alone at 0.0003 and scored 10/16 against 8/16 stock. Replacing the paired examples scored 8/16. Replacing the single examples scored 9/16. The 10/16 screen took 34.9 s including five passes through frozen layers for changed outputs. The other seven short trials took 3.9–7.0 s each. At 48 updates, layer 38 alone and layers 38–39 together both scored 8/16. No adapter qualified. The short and longer runs change the training sample as well as the number of updates, so the reason the gain disappeared is unresolved.

Mini scored 15/16 on all five short trials. Training layers 18–23 for 36 steps scored 16/16, and layers 18–20 alone scored 15/16. Reload verification passed. The result is development-only. These studies use different tasks, rates and step counts and cannot establish relative model speed.

### Sparse layer smoke test

For Qwen4 we also built a new boundary at 36 using 12 training records and four development jobs from the competing-record study. We varied layers 36 and 38 versus 37 and 39, ranks 4 and 8, and attention versus shared-expert MLP. These eight combinations used four updates each at 0.0003. The command also ran two source comparisons and one 12-update confirmation. All scored the same 2/4 as stock. The purpose was to verify selection and cache behavior with non-adjacent layers. With so few questions the test says little about model quality.

The run took 165.8 s including 33.2 s for initial training cache preparation and 75.4 s for first stock generation. Subsequent four-update screens took 4.1–5.7 s. Export inspection checked all 28 layer-scan trials across the three print-room searches. Separate reloads reproduced per-question validation loss for Qwen4 layer 38, Inkling Mini layers 18–20 and the Qwen4 MLP adapter on layers 36 and 38. These checks cover LayerStream's built-in runtime.
