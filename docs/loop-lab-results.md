# Coding pilot on the 64 GiB M2 Max

This is development feedback from three hard LiveCodeBench Lite v6 problems. The rows were fixed before the trials. No previous final problems were used and no private tests were graded. The model produced a new Python answer to every question in every run. The tests ran in Docker.

We used the [Qwen4 v2.2 five-bridge checkpoint](https://blog.tiltastech.com/projects/looped-qwen4-controlled-reanalysis/) on STQ 4 bpw and the [DeepSeek v4.1 Flash 1017 checkpoint](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/) on STQ 1.75 bpw. We tested fixed depths with three single-example supervised updates per fit. The paper-style high-effort reasoning budgets, training runs and multi-seed comparisons were outside this pilot. All trials used the same direct code request, a Python fence prefill, greedy decoding and a limit of 512 generated tokens. The public examples are deliberately cheap and can miss wrong algorithms or poor scaling.

## Generated results

Each entry shows all the public examples passing, at least one failing, or a cap before the answer finished. Eval seconds include Sushi startup, generation and grading. A cap counts against the score. The startup costs and completion lengths vary.

| Model and starting point | Passes | 3696 | abc397_d | abc389_e | Eval seconds |
| --- | ---: | --- | --- | --- | ---: |
| Qwen4 stock | 1 | Fail | Fail | Cap | 20.96 |
| Qwen4 released | 2 | Fail | Fail | Pass | 25.99 |
| Qwen4 released | 3 | Fail | Pass | Cap | 35.79 |
| Qwen4 concise Python | 2 | Fail | Fail | Pass | 26.78 |
| Qwen4 concise Python | 3 | Fail | Fail | Pass | 33.68 |
| DeepSeek stock | 1 | Pass | Cap | Cap | 264.82 |
| DeepSeek released | 2 | Pass | Fail | Fail | 138.04 |
| DeepSeek released | 3 | Pass | Fail | Fail | 151.57 |
| DeepSeek repeated final entry | 6 | Fail | Fail | Fail | 165.65 |
| DeepSeek concise Python | 6 | Fail | Fail | Fail | 164.27 |
| DeepSeek algorithms | 6 | Fail | Fail | Fail | 145.64 |
| DeepSeek released + LoopCD | 3 | Pass | Fail | Fail | 119.06 |
| DeepSeek algorithms + LoopCD | 6 | Fail | Fail | Fail | 139.00 |

LoopCD used 0.3 with the previous pass as reference. Neither LoopCD trial changed a single generated program relative to its own zero-contrast run. Differences in elapsed time between these single runs are not evidence of a decoding speedup. The model was streamed from SSD and startup times varied.

## Three-update rounds

| Trial | Prefix rows reused | Updates only, s | Fit including validation, s | Fit + eval, s | Peak MLX during fit, GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 T3 concise | 0/4 | 47.15 | 80.01 | 113.69 | 29.31 |
| Qwen4 T2 concise | 4/4 | 26.29 | 39.53 | 66.31 | 23.22 |
| DeepSeek T6 concise | 0/4 | 395.50 | 543.47 | 707.74 | 15.63 |
| DeepSeek T6 algorithms | 1/4 | 466.94 | 617.22 | 762.86 | 15.77 |

All four fits used seed 42, an initial learning rate of 0.0001, gate multiplier 5, one example per update and a 256-token training limit. DeepSeek LoRAs used 0.00003. The Qwen4 T3 run reserved 12 GiB for resident weights. The other three requested 6 GiB. T2 reused all four Qwen first-pass exits and cut prefix setup from 9.35 to 1.76 seconds. Different depths and residency preclude attributing the total time difference to caching. The two T6 datasets had different lengths. The algorithms run reused one validation prefix. All four of its first-pass states were independently reloaded from disk in 0.052 seconds after the fit. A complete warm DeepSeek rerun was not measured.

The Qwen4 T3 fit reduced the single validation example's loss from 0.8584 to 0.6428. It lost one pass and gained a different one. The validation example was a short midpoint function, too easy to rank the fits. Public passes can also be misleading. For instance, DeepSeek's only passing stock solution uses nested substring loops and may time out on long inputs.

Both DeepSeek fits started from the same step-60 adapter. The T6 exports used five independent transitions, with three updates each. All 20 entry, 360 core and 60 coda tensors changed in each export and their checksums verified. Sushi confirmed six trained passes over layers 24–35 with early exit disabled. The repeated-entry control ran six passes using only three trained passes. Relative to that control, one program changed after the concise fit and zero changed after the algorithms fit.

**Decision** — Retain the original checkpoints. Neither fit improved on its released loop. Both trained six-pass models lost the only DeepSeek stock pass. The next useful test is a larger independent coding curriculum with diverse validation examples, followed by a fixed reasoning budget on a broader development panel. Reserve a new holdout for a single final comparison after selecting a candidate.

See [Loop lab](loop-lab.md) for launch instructions. The pilot study under runs/loop-lab contains the model paths, command lines, per-trial training and generation logs, exact code and adapter exports. It is excluded from Git.
