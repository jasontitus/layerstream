# Qwen4 selective expert study

This is a research harness for eight-way, single-token classification with Qwen4 35B A3B, an MLX affine checkpoint and the original BF16 n-gram table. The [first width study](qwen4-width-study.md) applies a uniform width throughout the prompt. This study asks two narrower questions.

* Does activating more routed experts in specific layers help the model choose an answer after reading a prompt with eight?
* When a trained adapter improves, does it still need those extra experts at inference?

## What is cached

The model reads the first 20 layers at stock width. The driver saves the complete input to layer 20 and a separate state for the last prompt position. In layers 20–39, it saves stock attention keys and values or convolution history and the recurrent matrix through the **penultimate** prompt position. No answer or label belongs in these states. Cache use requires a frozen stock prefix, the same token IDs, identical rotary positions and compatible model files. Any earlier intervention requires recomputation from that layer onward. Large histories requiring sparse QSA selection are excluded.

During an intervention the model processes the final prompt token and subsequent generation with the selected policy. LoRA also starts at this point. Training uses cross entropy on the single requested letter over the full vocabulary. It does not supervise the end token. Evaluation uses greedy generation with no label whitelist. The final check requires both the correct letter and an end token. This protocol measures a position-dependent model. Applying the adapter or changing routing during the entire prompt defines another model, even at equal expert count.

Ragged development batches use right padding for stored KV arrays, with explicit per-example rotary positions and a mask hiding the gaps before the appended token. Different matrix kernels and reduction order can change near-tied logits. Individual replay bypasses padded batching. A fresh split-prompt forward must reproduce the individual checks before relying on its rankings. The final comparison uses LayerStream's ordinary per-example decoder caches and regenerates after any change in token history.

## Reproduction

Set `MODEL` to the checkpoint and `ROOT` to a fresh output directory. Supply train.jsonl, dev.jsonl, confirm.jsonl and test.jsonl there as in the first width study, with distinct group IDs. Use a positive multiple of 16 training rows and at least 41 development rows for the audit. Pin all inputs before training. Never reuse a test set for model selection. The pilot used a 40 GiB MLX allocation target on a 64 GiB Mac and about 8.5 GiB on disk for the cached states. Fit on smaller physical machines remains unverified.

```sh
run_qwen_sweep() {
  .venv/bin/python scripts/qwen4-expert-sweep.py --model "$MODEL" --root "$ROOT" "$1"
}
for phase in prepare probe screen audit full rescore confirm test
do
  run_qwen_sweep "$phase" || break
done
```

All runs use one GPU process at a time. The fast screen includes the eight-expert control, fixed policies and matched tuning schedules. Every tuned configuration is rescored individually on development. Shortlisting includes four different LoRA schedules with their matching stock-width controls. Confirmation uses two minibatch orders, the same initial factors and a common set of unseen examples. The driver chooses an adapter for each width family by pooled confirmation accuracy and records the second order's weights in locked.json. It does not combine the two models. test-results.json contains four sets of generated token IDs and per-example scores. The ablation disables the extra experts while keeping the expanded model's LoRA weights.

## Interpretation

Compare tuned expansion against tuned eight and against its own ablation. A better adapter can hide an ineffective expert selection. Count paired fixes and regressions, output truncations and lapses in format. The two confirmation orders are correlated runs on the same tickets, not twice as many independent questions. The large search makes development scores especially optimistic. General claims require independent tasks and representative long outputs. No deployment flags or existing model files are changed. A general serving engine would need to reproduce the position-dependent policy and its cache boundaries.

## Findings from the Banking77 pilot

The pilot used 128 training tickets, 48 development tickets, 80 confirmation tickets, and 96 untouched test tickets. The search covered 216 expansion policies plus stock and 88 trained configurations. The locked control and expansion both trained attention LoRA on layers 38–39 with rank 4, alpha 8, 16 Adam steps and a peak learning rate of 0.0006. Expansion used ten experts in layers 24–27 and eight elsewhere.

| Held-out configuration | Correct out of 96 |
|---|---:|
| Untuned eight | 71 |
| Tuned eight | 73 |
| Tuned expansion | 73 |
| Expanded adapter with extra experts disabled | 74 |

The two tuned models differed on two tickets. Neither got those tickets right. Disabling expansion with the same weights fixed one response. That small difference is inconclusive. No response hit the cap. Keep eight as the default.

On a 64 GiB M2 Max, cold state creation took 132 seconds. The initial sweep took 211 seconds. Median training took 1.71 seconds per configuration. A batch of 48 development predictions took 0.10 seconds versus 0.87 seconds with individual replay. Rescoring all 88 trained models took 75.5 seconds in total. These stage timings exclude process startup, diagnostics, confirmation and final generation. The four final generation passes took 71, 24, 17 and 20 seconds respectively. The first populated the cache and later passes encountered different numbers of misses.

The batched path changed 45 out of 4,224 first-token predictions and 20 of 88 development scores. The pilot rescored all trained models before shortlisting. Its initial choice of which fixed schedules to train still used batched scores. A subsequent audit repeated that step individually on development data only. New studies rank fixed policies individually too, saving stock states until the first layer that changes. This adds work to the initial sweep and can change the grid. The ordinary LayerStream decoder reproduced all 160 individual predictions for the two locked models on the confirmation split. The driver now checks that agreement before unlocking the test phase.

The fixed-policy audit took 126.68 seconds and changed 45 of 217 scores, replacing two of the ten expansion policies proposed for training. We trained those two replacements with all eight schedules in another 57.1 seconds. Across these 16 development comparisons they beat the corresponding eight-expert control six times, tied five times and lost five times. Their best score was 28/48 versus the earlier best of 29/48. These extra trials brought the total to 104 trained configurations. The original selection and test results stayed sealed.

Each new study binds its output directory to the model identity, layer boundary, script hash and four input file hashes. A changed split, a revised script or an unbound old result directory requires a fresh study. The test file is hashed as opaque bytes during selection. Its examples are parsed only after the selection lock exists.
