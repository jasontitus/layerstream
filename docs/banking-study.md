# Does suffix LoRA help with support routing?

The task is to pick one of eight queues for a customer ticket. The model has to distinguish an unrecognized payment, a decline, a pending payment, a reversal, duplicate billing, an extra charge, a missing refund and a new refund request. These decisions can point to different support workflows even when the messages share most of their words.

The source is [PolyAI Banking77](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/data), Casanueva et al. (2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected a balanced subset, mapped intents to queue names and wrote separate routing instructions. This study does not measure the official 77-way task. Public examples may have appeared during pretraining.

## Decision rule

Before training we chose three requirements. The selected adapter must get at least 96 of 120 held-out routing tickets correct, fix at least six more tickets than it breaks, and lose at most one correct answer **net** on 20 independent control tickets (lost phone, lost card, PIN change and blocked PIN). This is a working threshold for the experiment. A 20-ticket check cannot rule out broader regressions.

- Train and development use disjoint samples of the original training split, with 16 and four examples per intent respectively. Main and control evaluations use separate intents from the original test split, with 15 and five examples per intent. The driver checks overlap on raw text before adding shared instructions. It checks duplicates, short contained messages and longer lexical matches. Related paraphrases can escape those checks.
- Stock and tuned models get the same rules, delimiters, greedy decoding and three-token limit including stop. The expected output is a single queue name. Whitespace is stripped. Any extra text or cutoff counts as a miss. The two models share the same raw messages. Their native chat templates differ.
- The automated search compares two peak learning rates, 0.00015 and 0.00035, on the same 48-example sample. At the leading rate it removes messages with a question mark, then those without one, keeping the step count fixed. Both rates are confirmed for 160 steps on the full pool. A winning removal also qualifies for a confirmation. All runs start from the original weights. A verified development winner is required for the final check.
- Search uses the combined 140-row bank for generation. The study reports **120 primary tickets and 20 control tickets separately**. Selection never sees the control results. After noticing Markdown on development, we added a secondary test that accepts a single label regardless of capitalization, optionally wrapped in double asterisks or backticks, including at the token limit. This uses already generated answers. It cannot recover a label beyond the cap. Paired p-values use the two-sided exact binomial test over disagreements, without adjustment.
- A CPU comparison fits a ridge classifier to normalized word unigram, word bigram and character 3–5 gram TF-IDF vectors. The vocabulary and weights are fit on the 128 raw training messages. Only the eight trained routes are eligible. This classifier cannot answer the control questions. It illustrates the cost of a specialist when the queue vocabulary is fixed.

## Reproduce locally

Use a new study directory and local checkpoints. Install the Apple dependencies from the [quick start](../README.md), activate the environment, and make PyArrow available for preparation. Only the fetch command needs network access. Each search writes to a new directory, uses a 24 GiB memory target and records its own preflight, cache, training, development, export, verification and final evaluation times.

```sh
bank=runs/banking-new
python scripts/banking-study.py fetch "$bank"
python scripts/banking-study.py prepare "$bank"
python scripts/banking-study.py run "$bank" --family q4 --model "$QWEN4_PATH"
python scripts/banking-study.py run "$bank" --family mini --model "$INKLING_MINI_PATH"
python scripts/banking-study.py report "$bank"
```

Open `results.html` for the paired scores, queue-level changes and examples. `results.json` has the original scores and parsed diagnostics. `timings.csv` contains the total and each major stage. The verification time is part of search. The two generation times are part of the final check. See each model's `search/trials.csv` for warm trials. Download, dataset preparation, the separate plan preview, reporting and process startup outside search are excluded. Keep the results local if using private tickets. A repeat checks reproducibility only. Use new evaluation examples for further experiments.

## Results on a 64 GiB M2 Max

The measured run used the Qwen4 35B A3B Sushi STQ 4bpw pack at boundary 38 with rank 8 and Inkling 2 Mini NVFP4/MXFP8 at boundary 18 with rank 4. Both ran on MLX. The training caches used BF16.

| Qwen4 comparison | Stock | Adapter | Paired changes |
| --- | ---: | ---: | --- |
| Development, original instructions | 22/32 | 30/32 | 8 gains, 0 regressions |
| Development, explicit plain text | 29/32 | 29/32 | 0 gains, 0 regressions |
| Reserved routing, exact | 65/120 | 111/120 | 46 gains, 0 regressions |
| Reserved routing, parsed | 107/120 | 111/120 | 4 gains, 0 regressions |
| Reserved control, exact | 16/20 | 19/20 | 3 gains, 0 regressions |
| Reserved control, parsed | 17/20 | 19/20 | 2 gains, 0 regressions |

Qwen4 met the predefined exact-output requirements. Both learning rates reached 30/32 with all 128 examples at 160 steps. Neither removal beat the short-run control. The first rate, 0.00015, won the tie. The original stock run hit the cap on 49 routing tickets and the adapter hit it on zero. The parser recovered 42 correct stock labels. Four additional correct decisions do not establish an advantage over parsing (two-sided paired p = 0.125). The CPU text classifier scored 108/120. Compared with this classifier, the adapter fixed eight and broke five (p = 0.581).

As a separate diagnostic on development only, we added “Use plain text only. No Markdown, bold, punctuation or explanation.” to the prompt. Neither arm hit the cap. This cost another 71.3 s and did not change selection. To reproduce after the Qwen4 run, use `python scripts/banking-study.py plain-dev "$bank" --family q4` before generating the report. The reserved bank was never rerun on that prompt.

Stock Inkling scored 32/32 on development. Each rate got 31/32. We stopped the first removal at update 28 and kept its test set closed. The original run took 294.7 s across measured stages including 11.6 s of interrupted work. The search now stops immediately after the first screen if stock has every answer correct. A cached replay confirmed this in one 24.0 s trial. This small development result says nothing about perfect accuracy on future messages.

| Qwen4 timing | Seconds |
| --- | ---: |
| Cold training and development cache | 231.9 |
| Six-trial search including independent reload | 207.9 |
| Warm 48-step trial and 32 generated answers | 11.0–13.9 |
| Warm 160-step trial and 32 generated answers | 30.4–37.2 |
| Reserved bank, stock generation | 327.1 |
| Reserved bank, tuned generation with frozen histories | 41.0 |
| Entire reserved check | 370.1 |
| Total cache, search and final check | 809.8 |

For this task, start with explicit formatting and a small classifier or parser. The strongest evidence for adaptation here is improved compliance under the original prompt. For a future study, choose a harder task with genuine internal rules, compare against examples in the prompt, and grade the underlying decisions independently of syntax on a new split.
