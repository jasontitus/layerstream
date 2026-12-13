# Track recurrent training over time

Use a fixed set of validation rows and score the same targets at multiple depths. For LayerStream use `objective=looped_sft`, set `eval.loop_eval_depths` to `[1,2,3]` and choose `eval.eval_every_steps` for the checkpoint interval. The entry state is trainable even when `lora_rank=0`. Put the cache boundary **before or at the start of the repeated block**. A cache built later in the network has already processed the layers that need to be repeated.

Generate a chart and CSV after any completed validation. The output stem is yours to choose. Rerun to update both files.

```sh
.venv/bin/python scripts/loop-progress.py runs/loop-progress/fixed/events.jsonl \
  --out runs/loop-progress/qwen4 --title "Qwen4 · Layer 38 · 20 validation examples"
```

The same reader accepts `val` records in the sibling DeepSeek recurrent trainer's `log.jsonl` containing `nll_by_T`. It ignores training loss and separate probe events. Keep each run separate. Compare scores within a fixed validation set, tokenizer, scoring convention and precision. The two backends need not weight tokens or rows identically.

- **T1, T2, T3** are validation negative log likelihood across one, two and three passes. Lower is better. T1 in LayerStream is the frozen base.
- **Matched T1 minus T2** uses the DeepSeek trainer's optional one-pass control with the same LoRA weights. It separates extra passes from the effect of adding LoRA.
- **State gain** subtracts T2 loss from the trainer's two-pass control with previous state disabled. For LayerStream MLX the mixer still sees the original anchor. Positive values favor carrying information across passes. Different trainers can define their controls differently.
- **T2 minus T3** estimates the incremental benefit of the third pass. A depth improvement can include changes in the learned gates as well as recurrent state.

Use loss and state gain to screen candidate datasets from the same initial weights, then compare generated answers for finalists. Exclude evaluation prompts, solutions and variants from training. Track answer-only scores separately from template tokens. Use a fresh final set once after selection.

## Limits of the local pilot

The local run uses a single repeated Qwen4 layer (38) with a frozen final layer (39), 12 updates, 24 row draws from a 100-example training pool and 20 fixed synthetic validation examples. It reuses a layer-38 BF16 cache. This cannot stand in for the longer layer 12–27 recipe. The DeepSeek Flash 1017 final-layer trainer supports ordinary SFT only. The sibling `mlx-stq-trainer/tools/loop_sft_train.py` uses its own boundary-20 entries and can run the middle-layer loop. The layer-39 Sushi answer replay path is invalid for that experiment.

The MLX projection now uses seeded nonzero initialization with a zero mixer gate. Older checkpoints that already saved a zero projection and zero gate will still load those values. Start a fresh bridge for comparisons. The new initialization leaves the first forward pass unchanged, while permitting gate gradients. The mixer weights can learn once the gate opens.

## Compare fixed and mixed loop depths

Use a separate output directory for each trial. Keep the seed, data order, validation set, cache identity, number of optimizer updates and learning rate fixed. Start each trial from the same initialization. Reusing a trained checkpoint for just one candidate changes the comparison. One example using an existing Qwen4 MLX `looped_sft` configuration follows.

```sh
.venv/bin/python -m layerstream.cli train --config trial.json \
  --min-train-passes 4 --max-train-passes 4 \
  --loop-eval-depths 1 2 3 4 --stq-resident-gb 9
```

Equal bounds train a single depth. With the default minimum of two and a larger maximum, `--t2-prob` sets the probability of two passes (default 0.5). The remaining draws are uniform from three through the maximum. A minimum above two selects uniformly within the specified range. The configured long-row cap still takes priority. Check `sampled_depth` in the step events. The highest requested validation depth is used for checkpoint selection. Depths beyond training are extrapolations and can reuse the last available gate slot.

The optional MLX weight cache keeps frozen Qwen4 STQ matrices decoded in FP32 and prioritizes routed experts. The cap is in GiB, defaults to zero and excludes packed weights, activations, optimizer state and the OS. Check `stq_resident_bytes` on the `suffix_ready` event. Reduce the cap if the training peak is too high. Increasing core size, row length, depth or LoRA coverage can raise that peak substantially.

Validation shares the prelude and first core pass across tuned depths for one row. Later gates depend on the requested total depth, so the remaining passes run separately. Each validation recomputes the first pass with current weights. The stock one-pass baseline stays separate. The scorecard shows adjacent-depth differences, including T3 minus T4 when both are present.

### Local Qwen4 STQ-4 pilot

All trials below reused 120 BF16 boundary entries on an M2 Max with 64 GiB and a 24 GiB software target. Each used 12 updates, the same 24 row draws and checks every four steps. Times cover the first plan event through the final evaluation event, excluding boundary creation, process startup and export. Each trial scored all depths up to its maximum plus the two-pass anchor control. These are single-run observations.

| Training passes | Seconds | Peak MLX GiB | Final loss at maximum depth | Numeric token loss |
| --- | ---: | ---: | ---: | ---: |
| 2 | 15.4 | 11.61 | 2.3701 | 3.1515 |
| 3 | 23.3 | 12.72 | 2.1621 | 3.0752 |
| 4 | 34.7 | 13.82 | 2.1604 | 3.0676 |
| 2–3 | 21.4 | 12.65 | 2.6766 | 3.3170 |
| 2–4 | 29.3 | 12.72 | 2.9140 | 3.4029 |

For the original 2–3 schedule, the first plan event to the final validation took 112.7 s before and 21.3 s after optimization. Using the same endpoint excludes a redundant end-of-run scoring sweep in the original run. The ten final trainable tensors matched bit for bit. Two independent sweeps from the same checkpoint took 24.9–29.2 s before and 3.46–3.96 s after, including the two-pass control with the base score cached. The decoded matrices used 8.15 GiB.

Only 23 of the 63 scored tokens were numeric. All schedules matched 1/20 reference continuations after the closing think token under teacher forcing, including the end token. This small pilot measures iteration speed. It cannot establish an improvement on generated answers, the full Qwen4 middle-layer recipe, or DeepSeek.
