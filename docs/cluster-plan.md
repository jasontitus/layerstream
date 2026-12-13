# Faster fine-tuning with a mixed cluster

**Give the fastest compatible machine the change being edited. Let the other machines finish independent experiments, prepare examples or check answers.** For a single experiment with no other work ready, an idle worker can be the right outcome.

[Open the offline trial calculator](cluster-planner.html) · [DeepSeek worker setup and measurements](deepseek-livecodebench.md) · [iPhone and Qwen4 measurements](native-validation.md)

## What the user would see

1. Edit or reweight examples. Show how many rows are already cached and how many need a new pass through frozen layers. Keep a fixed question bank and a separate untouched test set.
2. Choose **Try this change** for one result or **Compare variants** for several. Show the first-result ETA and the whole-queue ETA separately. When the user specifies one change, prioritize it without inventing extra trials.
3. Display the previous and new generated answers side by side. For each changed answer, link to the exact dataset change and adapter. Label a partial cached continuation as unfinished and send it for full generation. Keep a previous result visible with its revision until the new one arrives.
4. Put device selection, cache details, retries and the timing breakdown under **Workers**. A slow helper should never hold up the main result. A completed trial from an older edit stays in history.

This is a proposed workflow. DeepSeek cached training, the two-Mac ring and a dedicated mini preview harness were tested. The [existing native broker](native-workers.md) has pairing, leases, heartbeats, checksummed inputs and trial jobs for compatible models. Its regular desktop trial path currently rejects DeepSeek. The calculator does not start jobs.

## Assign jobs by capability

| Device | First choice | When to change its role |
|---|---|---|
| 64 GB M2 Max | Coordinate the session, keep the active suffix ready and return the next edited variant. Use the local full DeepSeek pack to fill missing cache entries and decode novel answers. | Move long decodes or cache production to a second verified full-model host. Serialize large jobs that compete for unified memory or SSD bandwidth. |
| 8 GB M1 mini | Keep the staged 4.56 GiB DeepSeek suffix. Run one independent short trial at a time, a repeat seed, or a queued bank of cached answers. | Keep 4 GiB for macOS and host allocations. Start with rank 4, one final layer, small expert chunks and no persistent expert cache. Try 1 GB of experts when memory pressure stays low. Avoid multiple processes on this host. |
| M1 Ultra Studio, 128 GB | First additional machine to calibrate. Test the same suffix trial and larger banks. If faster, move interactive training there. | For full inference, first check local storage and runner compatibility. The last check showed 249 GiB free versus 311.22 GiB for the complete pinned pack. Use an existing verified copy or a suitable separate SSD. No Studio benchmark has been run. |
| iPhone 17 Pro Max and M1 iPad | Use the foreground app for isolated measurements or independent checks. Prototype a cached, on-device trial only if the whole job fits. | The current native helper computes output-head and dense LoRA gradients. It cannot train a DeepSeek block. Measure the iPad separately. Locking or backgrounding must not stall the session. |
| Linux or Windows, 24 GB VRAM | Use compatible PyTorch/CUDA trials, a validated local generation runner, or independent code grading in a hardened sandbox. | Verify the exact model format and adapter targets. The tested DeepSeek STQ trainer and Qwen4 Sushi loader need MLX. VRAM alone does not make these jobs portable. |
| Linux or Windows, 4 GB VRAM and 32 GB RAM | Prepare and deduplicate datasets, check splits, run CPU references or sandboxed tests, and stage approved files. | Only advertise GPU jobs that pass a measured fit and correctness check. A browser can contribute the existing small LoRA tile, with no assumed training speedup. |

A machine with only cached states cannot build states for new text or decode arbitrary continuations. When targeting an earlier LoRA layer, move the boundary to the earliest affected layer and remeasure the larger suffix. Cache compatibility must include the model revision, tokenizer and template, frozen weights, token IDs, boundary, precision and engine semantics. Keep training, validation and test roles separate.

## Expected speed on the measured DeepSeek workload

The reference trial used four short training prompts, four validation questions, ten updates and rank-4 LoRA on layer 39. With 4 GB of decoded experts on the M2 Max and 1 GB on the mini, the training **processes** took 11.77 and 32.60 seconds respectively, including startup, validation and export. Generation is extra. The M2 Max took about 0.57 s per warm four-question preview and the mini about 1.98 s. A fresh preview process also needs setup. These are not timings for full coding answers.

| Independent trials ready together | M2 Max alone | M2 Max + staged mini | Assignment, Max / mini |
|---:|---:|---:|---:|
| 1 | 11.77 s | 11.77 s | 1 / 0 |
| 2 | 23.54 s | 23.54 s | 2 / 0 |
| 3 | 35.31 s | 32.60 s | 2 / 1 |
| 4 | 47.08 s | 35.31 s | 3 / 1 |
| 8 | 94.16 s | 70.62 s | 6 / 2 |
| 12 | 141.24 s | 105.93 s | 9 / 3 |

These are **projections** from measured solo processes. They assume the jobs are independent, already cached, and do not slow one another. Each trial begins with the same base and new optimizer state. Do not average independently trained adapters. For eight trials, assign the active variant and five others to the Max. The mini finishes two by 65.2 s. In this example each mini trial has 2.71 s of extra overhead available before the mini becomes the last finisher.

With a full queue the rate is approximately `1/11.77 + 1/32.60` trials per second, about **36% more trials per hour**. Over one hour the ideal whole-trial counts are 305 on the Max and 110 on the staged mini. A first 198.79 s model copy reduces the mini to 104 trials if transfer overlaps local work and the environment and states are ready. Real sessions have user think time, missed paths, verification and new data. Sequential edits that depend on the last answer cannot be parallelized this way.

**For one model update**, measure the slowest rank plus communication. In the physical two-Mac test, ten optimizer steps took 7.05 s locally, 7.66 s with three examples on the Max and one on the mini, and 13.59 s with two on each. Whole-process times were 11.77, 14.61 and 20.54 s using the slower process. Keep synchronous splitting opt-in. Reconsider it for larger batches or more evenly matched machines. A proposed acceptance test is a repeatable 10% end-to-end improvement including communication, with equivalent quality. Never drop a rank's gradients to finish a step.

## Speed up the actual waiting

**New data.** On the full-model host, precompute the union of unchanged rows and likely alternatives. Group misses across examples. The five-row Python cache took about 132 s grouped versus 261 s sequentially. Reuse frozen states when the exact token sequence and boundary remain valid. Preserve the supervised mask and split checks separately. A text edit needs a new state for that row. A second full-model machine can prepare disjoint groups in parallel with one writer per output directory, then merge verified receipts. Splitting by layer across a slow network would require intermediate tensors on every pass.

**Answers.** Keep one process warm with the validation bank. Reuse identical completed answers only when runner, model, adapter, prompt and generation settings match. For a new adapter, recompute the final block and full-vocabulary predictions. Follow cached paths only while generated tokens match. Predicting EOS completes the answer. On a miss, submit the prompt to a full runner. Cache that newly generated path for future comparisons where supported. The existing short-path preview is experimental and the mini test used a separate harness.

**Full coding evaluations.** Split by question across full-model runners. The two LiveCodeBench pilot questions took about 167 and 200 s of base generation on the M2 Max. Two equally fast, already loaded runners could reduce 367 s to about 200 s for those two questions. The Studio still needs its own measurement. Give the longer question to the faster runner. Start grading completed responses while later ones decode. Prefer approved local execution with isolation, time and memory limits and no network. Keep private tests away from training and untrusted workers.

**Long answers after an adapter change.** On LiveCodeBench 3697, the 64 GB M2 Max took 168.43 s for 829 generated tokens with plain decoding and 172.71 s for 825 tokens with Sushi DSpark. Both used the same layer-39 adapter, 324-token prompt, 3,072-token context and 28 GiB legacy SSD budget. Times exclude startup. DSpark accepted 364 of 438 proposed tokens, but verification was expensive. The outputs first differed after 466 matching tokens, and the extracted code differed. This single test gives no reason to enable DSpark by default here. The new answer was not graded.

For repeated questions, test saving the frozen layer-39 inputs for the previous generated path once. The current tensor layout would take about 49 and 60 MiB respectively for the two pilot histories, excluding model files and working buffers. Verify a candidate continuation using the new adapter, accepting only the exact matching prefix. At a mismatch, give the verified history and first changed token to a full decoder. This needs a longer-path verifier, exact tokenizer and decoding parity checks, and a history-resume interface. The mini has only demonstrated short paths so far.

**Phone and iPad.** The real Qwen4 replay took 16.02 s with the phone versus 12.35 s locally. Even the larger warm phone head jobs took 1.73–2.23 s each while optimized local updates on that dataset took about 1.17 s. For 512 DeepSeek rows, a cached head still leaves roughly 21 MB of dynamic FP32 inputs and gradients. At 250 Mbit/s the transfer alone takes 0.67 s versus 0.30 s for the measured local head computation. Do not put either mobile device on every step.

The most promising phone experiment is to move a complete, reusable task onto the device. Start with an independent cached answer batch, keeping weights and question states on device. Send only a small adapter and question IDs, and return answers with completion flags. This requires a compatible final-block implementation, verified STQ arithmetic and a bounded working set. The phone advertised 3.16 GiB in the larger test, while the mini preview process peaked around 4.14 GiB. Prototype a streamed output projection and one question at a time before promising that it fits. If it works, try a whole short training variant with local optimizer state. If it does not, leave the phone available for other work. Measure sustained speed, heat and disconnect recovery over a session and count only work that reduces total waiting.

## Scheduling and rollout

1. **Validate the payoff first.** Use the existing SSH worker and identical inputs to compare eight serial trials with six local and two independent mini trials. Repeat at least three times, alternating order. Record first-answer and last-answer times, transfer bytes, cache hits, process footprint, swap and completed answers. Stop assigning the mini foreground work if it slows the active edit. Benchmark the Studio next.
2. **Extend the broker.** Add an explicit cached DeepSeek trial and preview capability. Validate paired device permissions, allowed model aliases, exact hashes, supported LoRA sites, memory, disk, sequence limits and recent successful jobs before offering work. Pre-stage missing files once by digest over authenticated HTTPS or SSH. Permit remote processing only for data approved for that device. Treat states as private. Return adapter, metrics, receipts and answer text, without automatically promoting a result.
3. **Predict completion.** For each eligible device, estimate time until free plus missing bytes divided by measured throughput, request latency, measured load time, training, evaluation and result transfer. Use the actual model, layer range, rank, token lengths and cache state to select historical timings. Assign the next priority job to the earliest finisher. When an edit arrives, stop dispatching superseded jobs and let active work finish or stop at a safe step. Reissue expired independent leases, reject stale results and avoid duplicates. For WAN devices, use whole jobs with persistent caches. A 4.56 GiB first transfer at 100 Mbit/s takes at least 392 s.
4. **Improve single-edit latency.** Keep the DeepSeek suffix and validation paths resident, resetting the adapter, optimizer and seed between trials. Compare repeated A/B/A outputs with fresh processes. The 11.77 s process included 7.05 s of updates, leaving at most 4.72 s of other work to investigate. Validation and export still matter. Publish actual generated answers, timeouts and misses separately. Measure a fixed unseen set after choosing the winning recipe.
5. **Scale selectively.** Add a second full-model runner for long answers, then test the mobile prototype. Keep model-specific numerical checks and generated-answer checks. Serialized hashes can differ across hardware even when tensor values agree. Require both ranks to agree on tensors for a synchronized job. Use recovery tests with an offline mini, a backgrounded phone and an interrupted transfer before enabling unattended scheduling.
