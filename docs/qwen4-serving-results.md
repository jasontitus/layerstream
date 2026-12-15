# Qwen4 active experts with speculative decoding

[mlx-serve PR 1762](https://github.com/ddalcu/mlx-serve/pull/1762) · [Tested revision f106c7b](https://github.com/ddalcu/mlx-serve/commit/f106c7bf662e2536d4ff26273f748ead2bc5e624) · [Posted results](https://github.com/ddalcu/mlx-serve/pull/1762#issuecomment-7725925933) · [LayerStream training comparison](qwen4-width-study.md)

## Conditions

M2 Max 64 GiB, ReleaseFast, local Qwen4-35B-A3B affine 4-bit MLX with the original BF16 n-grams on CPU. Greedy chat generation used batch one, thinking disabled and `--ctx-size 8192 --no-vision --no-ple-gpu --no-pld`. Each width ran with both `--mtp` and `--no-mtp`. Stock at eight. All other widths used token alpha with the denominator fixed at eight. One server at a time, separate homes, same binary. Warm-up with one short request and one 48-token response per task. Each cell is the median server decode rate over three 160-token responses after warm-up. The prompts were a Python inventory processor (1,579 tokens) and a counting sequence (1,586 tokens) with matching background records. The server reused 1,548 and 1,555 prompt tokens respectively. Decode rates exclude prompt processing. Accepted tokens per round are the median of the three server-reported avg_per_round values.

The PR measured an M1 Max 32 GB with ukisai/Swift-Qwen4-35B-A3B-MLX-4bit. Its [published configuration](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-4bit/blob/128dfe69b4d6847795f60bc70ebced8ba08907c9/config.json) specifies 8-bit routing gates and 4-bit n-gram shards. The local checkpoint stores BF16 routing gates and the requested BF16 n-gram table. The author’s exact throughput prompt, generation length, 17-item suite and five agent tasks were unavailable in the PR. This checks throughput trends on different workloads. It cannot validate those quality claims.

## Decode tokens per second

| Active | Python | Count | Python MTP | Count MTP | Python accepted | Count accepted |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 78.88 | 78.56 | 102.2 | 140.28 | 1.68 | 4.0 |
| 6 | 85.96 | 81.4 | 103.05 | 136.28 | 1.69 | 4.16 |
| 8 | 77.1 | 75.86 | 105.16 | 115.22 | 1.67 | 2.2 |
| 12 | 70.25 | 66.71 | 78.74 | 95.22 | 1.67 | 3.32 |
| 16 | 61.08 | 60.7 | 64.03 | 86.4 | 2.14 | 4.0 |

## Check for run order effects

The initial MTP run loaded eight and then six. The repeat used fresh servers in the opposite order with the same warm-up and prompts. Each row compares medians from that pair.

| Order | Task | Stock | Six | Change | Stock accepted | Six accepted |
|---|---|---:|---:|---:|---:|---:|
| initial | code | 105.16 | 103.05 | -2.0% | 1.67 | 1.69 |
| initial | numbers | 115.22 | 136.28 | +18.3% | 2.2 | 4.16 |
| reverse | code | 95.29 | 102.09 | +7.1% | 1.86 | 1.74 |
| reverse | numbers | 108.63 | 129.18 | +18.9% | 4.52 | 4.16 |

## Interpretation

The six-expert speedup with MTP off was 11.5% on Python and 7.3% on counting. With MTP, the counting advantage held across both orders while Python was inconclusive. At k=16 with MTP, the same greedy Python request returned two different continuations across three tries. After 643 identical characters one chose `class SKURecord` and the others chose `class InventoryItem`. All 36 measured counting outputs were identical. The reason for the Python divergence remains open.

The server chooses how many tokens to draft as it collects timings. Even the same completion can have different acceptance and speed on the next repetition. The Python outputs may change with routing. The counting prompt helps separate output content from the effects of scheduling. All responses were capped intentionally to measure speed, with no grading. Repeated generations of two prompts give limited evidence for performance on other workloads.

## Separate short-answer checks

Explicit `--moe-topk 8 --moe-token-alpha` reproduced stock text on all 72 short prompts with MTP off. The 12-token test required normal termination and an exact letter or integer. The longer diagnostic repeated 12 of the Python programs with a trace request and 192 tokens. It reused questions and changed the prompt.

| Active experts | Banking77 /48 | Python /24 | Longer Python /12 |
|---|---:|---:|---:|
| 8 stock | 29 | 2 | 10 |
| 6 calibrated | 30 | 1 | 10 |
| 6 uncalibrated | 29 | 3 | — |
| 16 calibrated | 24 | 1 | 11 |

Stock reached the correct number on one longer trace just before truncation. Counting that response would erase the one-question lead at sixteen. The [selective expert study](qwen4-expert-sweep.md) examines whether fine-tuning changes this tradeoff on a separate classification set.
