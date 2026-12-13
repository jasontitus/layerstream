# Distributing a fine-tuning session

For the pull-based HTTPS service, see [native workers](native-workers.md). It supports separate local filesystems, authorized internet trials, validation-only jobs and experimental operation-level gradient sharing. The shared-workspace queue and browser helper below remain available.

For the measured DeepSeek setup, see the [mixed-device plan](cluster-plan.md) and [independent trial calculator](cluster-planner.html). The separate DeepSeek MLX ring has been tested across two physical Macs. In the short trial, the faster Mac alone finished sooner.

## What to run where

Start with **Data → Experiments**. Cache the union of examples and held-out questions on the machine with the full checkpoint. Assign whole comparisons to workers with enough memory for the suffix and a compatible backend. Reusing an example with a different weight, order or split can reuse its cached activation. Editing the token sequence requires a new prefix pass for that row. Keep the question bank fixed. [Experiment guide](experiments.md)

| Job | Current support | Practical limit |
| --- | --- | --- |
| Cache production | One writer per cache, sequential additions | Frozen weights, prefix compute and disk |
| Cached training | One optimizer per job, different trials on different workers | Each trainer needs the final layers, tokenizer and data |
| Live browser participation | One optional dense LoRA gradient tile per update | Local verification duplicates the work |
| Splitting a batch, expert bank or vocabulary across machines | DeepSeek supports cached row splits via a separate MLX ring. Other splits are research estimates below | Requires synchronization and backend-specific numerical validation |

**Cluster → Estimate session speed and transfer time** models a link without probing it. The defaults describe a historical Qwen4 run. Use **Fill from selected run** under the step calculator and check any missing fields. This uses the configured row count, mean supervision across train and validation, and last recorded step. Token caps, filtering or a different batch composition can change these. The step calculator assumes equal-cost rows, linear scaling, resident caches and negligible optimizer cost. It only models an alternative design.

## Trusted workers and copies

Use one coordinator and a private shared workspace at the same absolute path, including metadata, run files, datasets and queue directories. The filesystem needs advisory locking, hard links and atomic rename. Keep identical model files at the configured paths. Install the appropriate backend separately on each machine. A worker can see the workspace and execute training jobs. Only grant workspace write access to trusted operators.

On the producer, once cache production finishes, run

```sh
layerstream share-cache /shared/boundaries --host producer.local \
  --cert cert.pem --key key.pem --token-file ~/.layerstream-cache
```

Replace the host and certificate paths. Use a certificate trusted by the receiver and valid for that host. These services bind to 127.0.0.1 by default. A non-loopback listener requires TLS. A missing token file is created with owner-only permissions. Keep it outside the workspace. Copy it securely to the authorized recipient and use mode 0600. Use separate random tokens for each service and trust group. For a loopback SSH tunnel, forward port 8790 and pull from http://127.0.0.1:8790 instead.

On a worker, run

```sh
layerstream pull-cache https://producer.local:8790 ~/local-boundaries \
  --token-file ~/.layerstream-cache --quota 16
layerstream node --name mac-2 --workspace /shared/project --keep-warm 180 \
  --replica /shared/boundaries ~/local-boundaries
```

- The relay shares the whole snapshot with token holders. Stop and restart it after appending rows. Keep the source directory intact during service. Use an independent directory per checkpoint and precision. A receiver can pass `--keys file` with whitespace-separated token-row hashes to limit its download. This is a client preference, not an access restriction. Use `--ca path` for a private CA.
- The receiver verifies metadata, sizes, previously present rows and SHA-256 before committing each new pack. Retry a failed pull to reuse completed packs. A request carries at most 64 rows or 512 MiB. The manifest is capped at 64 MiB. DPO reference scores are recomputed per run with the correct label mask.
- The binding digest checks config, boundary and tensor-to-file mapping. It cannot authenticate tensor contents. Verify identical checkpoint revisions and tokenizer artifacts independently. Treat activations, adapters, gradients and metadata as sensitive. The service does not transfer model weights. See [suffix files for the Qwen4 example](low-memory-training.md#separate-cache-production-from-training).
- `--keep-warm` opts into a resident process for compatible local Qwen4 STQ 4bpw MLX LoRA SFT trials with strict cache replay. It restores initial adapters, optimizers and seed state for each trial. Changes to checkpoint files, adapter geometry, seed or memory settings can reload the model. Dropout, browser assistance, resumes, warm starts, generation and other backends use fresh jobs. The replica mapping applies only to eligible resident jobs. Shared index metadata is still needed and selected row checksums must match. A missing row fails closed. Refresh the copy after edits. On tight machines the free-memory check may defer the next job until the resident process expires. Other models can use a pulled cache directly with `train --require-cache --cache-dir` on the receiving machine.
- Studio accepts local connections only. Use SSH forwarding for trusted operators. **Notify on completion** watches run transitions while the tab is open. For an observer, use a separate, read-only listener such as `layerstream share-metrics runs/my-run --host trainer.local --cert cert.pem --key key.pem --token-file ~/.layerstream-observer`. Send the observer token as an Authorization Bearer header to GET /metrics on port 8792. It returns numerical progress, recent training and validation curves, memory, ETA and state for one run. It omits prompts, file paths, logs and controls. To revoke access, stop the service and use a fresh token file. For opt-in production reports see [feedback](feedback.md).

## Join from a browser

On the machine performing training, run

```sh
layerstream phone --host trainer.local --cert cert.pem --key key.pem \
  --token-file ~/.layerstream-phone
```

Open https://trainer.local:8791 on a trusted Mac, Windows PC, iPhone or iPad. Enter the separate pairing token and choose **Start helping**. Use the same OS user for the broker and trainer. Keep the dark page visible. The page requests a [screen wake lock](https://developer.mozilla.org/en-US/docs/Web/API/Screen_Wake_Lock_API) where possible and pauses when hidden. An outstanding request can remain pending for 12 seconds. [WebGPU availability](https://web.dev/blog/webgpu-supported-major-browsers) depends on browser, driver and device. CPU JavaScript is the default. **Try WebGPU** requests a device, reuses buffers and falls back to CPU if setup or dispatch fails. Neither path needs a checkpoint or installation on the helper.

In the advanced training form enable browser sharing, or use `train --phone-gradient`. Leave the projection blank to rotate through eligible layers, or choose a path suffix with `--phone-target q_proj`. Training targets and boundary still determine which adapters exist. For one broker, every token holder may receive private intermediate values from any opted-in run on that machine. Rotate the token between trust groups. The browser's delivered counter precedes verification. Check **Performance** for recent verified and attempted counts and the projection.

Supported here is ordinary LoRA SFT on the in-tree MLX and PyTorch backends, rank 1–32 and at least 64 output columns. The trainer uses up to the final 512 positions for one projection occurrence per step, handling earlier positions locally. MLX expects one vector per token and retains the selected block's intermediates for this example, which can raise peak memory. PyTorch uses FP32 dense adapters, including recomputation paths. Unmatched targets and frozen steps yield no contribution. Routed expert projections, the external DeepSeek engine, DPO, looped objectives, full suffix updates and warm starts are outside this protocol.

For a dense adapter, let Z = X A and G be the derivative with respect to Z B before scaling. The client returns Zᵀ G for 64 columns of B. Scaling, loss weights, dA, other projections, clipping and optimizer state stay on the trainer. Torch stores B transposed. Late or missing jobs fall back locally. The broker waits up to 350 ms once a job is offered. The trainer checks every returned element against its own FP64 reference. This duplicates the arithmetic. MLX may also compute the original full gradient before discarding the selected columns. Use this path to investigate correctness. Expect additional latency.

## What would actually accelerate Qwen4?

The historical 100-update M2 Max run used K=38, two accumulated examples per step, rank 4 and 217,088 trainable parameters. Its 847 seconds included 658 seconds of cache production. Caching once removes most of this cold cost. The earlier run averaged 160 input tokens and 3.43 supervised tokens over 120 examples. A representative step was about 1.46 seconds. These logs give no kernel-level timings. All numbers below are arithmetic scenarios.

1. **One hour of independent trials.** The 3.9 GiB suffix files plus 300.53 MiB cache take at least 360 seconds at 100 Mbps, 36 seconds at 1 Gbps. A 20%-speed worker with a full queue then contributes about 10.8 Mac minutes of work in the first hour, 12 minutes if already staged. At 25% utilization the first number drops to 2.7 minutes. An average edited row costs about 210 ms on that 100 Mbps link after prefix computation. A client with a local copy can reuse the other rows.
2. **Splitting one update.** For B equal-cost rows, step time T, helper speed fraction r, P trainable parameters, usable link L bits/s, a simple synchronous split costs at least max(T × (B−1)/B, T/(B × r) + 64P/L + RTT) in this model. The link term is one FP32 parameter download and one FP32 gradient upload. At 100 Mbps and 10 ms RTT this adds 149 ms per step even with the base weights cached. In the two-row example a worker at 20% of that trainer's speed takes about 3.80 seconds. Break-even is above 55.7%. With a larger accumulated batch a slow helper can take a smaller fraction. Changing batch size changes training dynamics. Independent trials avoid this synchronization.
3. **Current browser tile.** At 160 tokens and rank 4 this uses 81,920 floating-point operations, 43,520 bytes down and 1,024 bytes up. At 100 Mbps and 10 ms RTT the link alone costs about 13.6 ms. Bigger browser GPUs cannot fix the ratio.
4. **Expert layers.** Each of two Qwen4 blocks routes each token to eight of 256 experts. Three 2,048 × 512 projections per expert imply roughly 32.2 billion multiply/add operations per 160-token row for forward and input backward together, before attention, shared experts and other operations. The STQ implementation decodes the union of selected experts and gathers their matrices, repeating decode for backward. Actual expert coverage and memory traffic need profiling. Moving per-token routes between hosts introduces repeated barriers.
5. **Output head arithmetic.** A frozen 2,048 × 248,320 head has 508,559,360 weights. The loss code projects only supervised positions. At 3.43 positions, forward and backward cost about 7 billion operations. A worker holding a predecoded FP16 head would need about 970 MiB of persistent weight storage plus scratch buffers. It could receive about 28 KB of FP32 states and target IDs, compute cross-entropy, and return loss and about 28 KB of hidden gradients. Two idealized full weight reads at 50 GB/s plus the example link cost roughly 55 ms per row. At 25 or 100 GB/s the figures are about 96 or 35 ms. These assume reuse across the supervised positions, exclude dispatch and conversion, and require matching STQ rotations, scaling, precision and softmax. Use tiled buffers subject to [device limits](https://developer.mozilla.org/en-US/docs/Web/API/GPUSupportedLimits). A native cached head on the trainer is the proper comparison. Offload only wins if the local head takes longer than the complete remote operation.

The current browser worker implements only item 3. The [native clients](native-workers.md) also support tiled output heads, with FP32 weights in the MLX training integration. A production decision needs isolated forward, backward, decode, transfer, evaluation and whole-step measurements with parity tests across model families. No phone, WebGPU or multi-host performance measurements were made for these changes.

## Hardware assumptions

For a native worker with efficient kernels, a planning scenario for an iPhone 17 Pro Max is 15–25% of a 20-GPU-core M5 Pro, conditional on the working set fitting. The [phone](https://support.apple.com/en-us/125091) has six GPU cores and [that Mac](https://support.apple.com/en-gb/126319) has twenty. [Apple describes matrix accelerators in both GPU families](https://developer.apple.com/videos/play/tech-talks/111432/). [Geekbench Metal](https://browser.geekbench.com/metal-benchmarks) general compute scores suggest roughly 32% for A19 Pro versus M5 Pro and about 60% versus base M5. The lower sustained planning assumption allows for thermals and kernel efficiency. Those scores do not measure these STQ kernels. An M1 iPad can join the browser experiment. Full suffix residency and app memory limits on iOS remain unverified.

Optimized [WebLLM inference](https://arxiv.org/abs/2412.15803) reached up to 80% of native performance while a [dispatch-heavy implementation](https://arxiv.org/abs/2604.02344) reported 11–12% of CUDA on its reference platform. Neither number predicts LoRA training. For future work, compare equivalent complete updates at fixed data, seed, supervision, precision and optimizer settings. [DiLoCo](https://arxiv.org/abs/2311.08105) is one direction for less frequent synchronization, with different optimization behavior and no implementation in this queue.
