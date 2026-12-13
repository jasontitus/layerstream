# Qwen4 training and worker validation

Measured on 12 December 2026 on one 64 GiB Apple M2 Max. The checkpoint was Qwen4-35B-A3B Sushi STQ 4bpw. MLX trained rank-4 adapters at 11 sites in layers 38 and 39. Each BF16 boundary token contains four 2,048-wide streams. Runs used a 24 GiB target unless specified. The figures are single-run observations. Short timings can vary with system load.

**Keep the suffix resident for interactive work. Use another capable desktop for independent data variants or evaluation jobs.** On this workload, sending a small part of each step to a second process added latency. The [iPhone follow-up](#physical-iphone-17-pro-max) used a separate device. The other clients and coordinator shared the same GPU, memory and SSD. No iPad, Windows, Linux, NVIDIA, remote Mac or WAN was timed. The experiment establishes correctness and traffic on loopback. It cannot establish multi-device scaling.

## Complete local run

The 100-update practice run reused 100 training and 20 validation rows with no dropped rows or detected prompt overlap. The longest row was 283 tokens. Training used one example per microbatch, two per update and 217,088 trainable parameters. From plan ready through evaluation it took 173.46 s, including 140.30 s of optimizer steps. Median step time was 1.39 s. The cache check took 0.413 s. The MLX peak was 8.46 GiB under a 20 GiB compute limit. This counter excludes other applications and is insufficient to infer an 8 GiB minimum.

| Update | Validation NLL | Exact matches out of 20 |
| ---: | ---: | ---: |
| 0 | 7.625573 | 0 |
| 25 | 0.916253 | 2 |
| 50 | 0.677058 | 6 |
| 75 | 0.661101 | 6 |
| 100 | 0.667332 | 7 |

The step 75 checkpoint had the lowest loss. The step 100 export had one additional exact match. Exact means all supervised next-token predictions were correct given the reference prefix. This does not measure free-running generation. A fresh process loaded all 22 exported MLX tensors, checked each cache row and reproduced all 20 base and 20 tuned scores and exact-match flags. Verification peaked at 4.57 GiB MLX. A separate 16 GiB target client with preinstalled weights also reproduced the full tuned question bank twice. It took 15.46 s with 48.15 MB of inputs and 15.30 s with no input downloads. The repeat still recomputed base and adapted scores in a new process.

## Changing the training data

A resident worker trained four updates on alternating halves of the 16-row practice set. Each variant started with fresh adapter and optimizer state. The two questions stayed fixed. Wall times include training, base and final scoring and export. Lower negative log likelihood (NLL) means the model assigned more probability to the expected tokens.

| Dataset | Seconds | Q1 NLL | Q2 NLL | Overall NLL |
| --- | ---: | ---: | ---: | ---: |
| A, initial load | 5.48 | 6.906754 | 7.696829 | 7.301792 |
| B, resident | 3.84 | 6.919973 | 7.656075 | 7.288024 |
| A again, resident | 3.80 | 6.906754 | 7.696829 | 7.301792 |

B improved Q2 and slightly hurt Q1. Neither answer matched every reference token. Both A runs produced byte-identical adapters. The base NLL was 7.438413 each time. These two questions demonstrate a comparison workflow. They do not establish general quality. Use a separate holdout after choosing a recipe.

## Empty cache, replay and scoring

A different test used two training rows, two validation rows and two updates. The initial run took 28.93 s including 24.34 s to stream 38 frozen layers into a new 10,420,224-byte cache. The OS file cache was left alone. A fresh process with strict cache hits took 5.04 s including 0.012 s for cache preparation. It loaded zero prefix layers, left the pack untouched and reproduced the adapter SHA-256. Peak MLX allocation was 3.89 GiB for the prefix and 6.97 GiB for training.

Fresh Studio scoring of both base and export took 3.14 s, including setup. With the suffix still loaded, base scoring took 0.64–0.65 s and tuned scoring took 0.63–0.64 s. Evaluation peaked at 4.23 GiB of MLX allocations. Per-question NLL repeated exactly and aggregated Studio scores agreed within 0.000001. These are teacher-forced scores. Generation requires the original prefix or a separate runner.

## Separate desktop client

The broker issued leases over HTTP to a paired client with a private disk cache. Each job launched a fresh process. For the download test the client began with only checkpoint metadata and tokenizer. A separate test used the preinstalled checkpoint. Evaluation used the same saved 12-update adapter and eight questions every time. Base NLL was 7.628759 and tuned NLL was 3.997002. Every recorded tuned question score was reproduced.

| Job in sequence | With shard transfer | Preinstalled | Payload downloaded with transfer |
| --- | ---: | ---: | ---: |
| Score base and saved adapter | 13.48 s | 7.61 s | 4,209,585,434 B |
| Repeat scoring | 9.35 s | 7.59 s | 0 B |
| Fresh four-update trial and scoring | 12.76 s | 10.87 s | 42,268,443 B |
| Repeat trial | 12.58 s | 10.96 s | 0 B |

Training returned an 871,336-byte PEFT adapter plus a small report. Control messages and uploads still travel on repeat jobs. The preinstalled client needed 19,144,386 input bytes on first evaluation. Both setups and the 16 GiB target produced the same adapter SHA-256 and validation NLL of 7.418190 as each other. Local training matched the NLL. At 16 GiB the repeated job took 10.70 s. Fitting the longest verified row instead of the template ceiling allowed the short unpadded MLX job to pass admission. Physical 16 GiB machines and longer contexts still require testing.

At a sustained 100 Mbit/s the first 4.21 GB download alone would take at least 337 s. The next 42.27 MB takes at least 3.38 s. Uploading the adapter takes at least 70 ms. These estimates exclude protocol overhead, latency, contention and retries. Over an hour, staging once is reasonable for many independent trials. The best first step is to install or stage the model and the union of reusable examples before a session.

## What happens inside a step

Each run used the same four updates with 4, 4, 4 and 3 supervised tokens, followed by scoring on eight questions. The median excludes the first update. Browser results refer to a single 64-column B-gradient tile per update. Native assistance refers to the frozen output projection, cross-entropy and hidden gradients. Peak memory is the coordinator's MLX counter only.

| Path | Median step | Whole job | Validation NLL | Coordinator peak |
| --- | ---: | ---: | ---: | ---: |
| Local | 0.697 s | 10.23 s | 7.418190 | 6.56 GiB |
| Chrome CPU | 0.709 s | 10.05 s | 7.406563 | 6.12 GiB |
| Chrome WebGPU | 0.719 s | 10.08 s | 7.406563 | 6.12 GiB |
| Native head, checked locally | 1.202 s | 15.30 s | 7.430847 | 12.78 GiB |
| Native head, trusted | 1.067 s | 13.30 s | 7.430847 | 9.81 GiB |

The two Chrome runs returned eight accepted tiles across shared expert up/down and linear attention out/z projections. The native head passed the independent local loss and gradient checks. It sent 2.034 GB of inputs in the checked run, then reused the same immutable inputs for the trusted run. With new activations a four-token step would still move about 64 KiB in both directions combined. The latency includes job handling, memory movement and local differentiation. Tiny differences between the four-step end-to-end wall times do not establish a browser speedup.

The checked and trusted head runs agreed with each other, as did both browsers. Changing arithmetic paths moved final NLL by up to 0.012657 compared with local. Keep the execution path fixed for A/B testing. Verification checks numerical tolerances and does not promise identical optimization trajectories.

## Browser and native controls

Chrome 158 reported Apple Metal hardware with no fallback. On synthetic FP32 dense LoRA backward (160 tokens, width and output 2,048, rank 4), median WebGPU took 2.200 ms and MLX took 0.447 ms including host inputs and readback. WebGPU delivered about 20% of MLX throughput on that operation. The smaller production tile at 160 rows and rank 4 took 0.063 ms in JavaScript and 0.306 ms in WebGPU. At 512 rows and rank 32 the order reversed, 1.575 ms versus 0.625 ms. All 60 timed browser tile requests passed verification. The dense operation was a separate kernel benchmark.

The Swift helper ran eight TLS jobs against the local Python broker. The synthetic head used 8,192 vocabulary entries, 2,048 hidden units and 160 rows. Reuse cut downloaded bytes from 68,420,224 to 1,311,360. Claim to completion took 113.55 then 38.06 ms on Accelerate, and 130.28 then 47.52 ms on Metal. Dense LoRA jobs took 21.92 then 12.18 ms on Accelerate, 25.93 then 17.14 ms on Metal. Even cached LoRA jobs received 2,621,440 bytes of changing inputs. These timings are for the Mac implementation. The follow-up below uses the signed iOS app on a physical phone.

A separate headless Chrome check used fixture runs to exercise Studio startup navigation, pairing, revocation, job inspection and cancellation, question protection, step and run comparisons, engine selection, and the share confirmation. It submitted no external jobs.

## Physical iPhone 17 Pro Max

The A19 Pro phone ran the [native helper](../native/apple/README.md#measure-device-speed) in the foreground over Wi-Fi. A large download was active on the Mac. These are short runs under that load. Each training variant used the same four Qwen4 practice updates with 4, 4, 4 and 3 supervised tokens. The phone computed cross entropy and the hidden-state gradient for the full decoded FP32 output head. The Mac trained the suffix, updated weights, scored and exported. The second phone run repeated the same examples, so the worker could reuse even the changing inputs.

| Where the head ran | First step | Median of steps 2–4 | Whole job | Mac MLX peak |
| --- | ---: | ---: | ---: | ---: |
| Mac locally | 0.886 s | 0.769 s | 12.35 s | 6.56 GiB |
| Phone with local verification | 78.886 s | 1.479 s | 91.23 s | 12.78 GiB |
| Phone on replay without duplicate checks | 4.362 s | 1.174 s | 16.02 s | 9.81 GiB |

The first phone run downloaded 2,034,360,348 bytes of tensors. The repeat downloaded zero tensor bytes. Each sent back 122,880 gradient bytes plus control traffic. Both phone runs produced identical recorded training losses and validation NLL (7.415779). The Mac-only path produced 7.418190. Changing the arithmetic path can change training outcomes. This short run tests integration, not model quality.

Even in the best replay case the phone delivered 65.5% of the Mac-only update rate. The waits for the worker, input preparation and transfers outweighed the savings. Prefer the Mac-only path here. Other hardware, larger batches, independent work or an optimized kernel need their own tests.

### Where time went

The following synthetic local measurements use identical Swift Release code and deterministic inputs. Times are medians in milliseconds after one warmup. Each LoRA projection uses 31 repetitions and rank 4. The small head uses 7 repetitions. The two full-size heads use 3 repetitions and repeated synthetic FP16 blocks read from a temporary file. Head timings include reading, conversion, softmax, loss and the hidden gradient. The phone reported nominal thermal state throughout the samples. The numbers describe this implementation and these shapes only.

| Task | Shape (rows × input × output) | M2 Max CPU | A19 Pro CPU | M2 Max Metal | A19 Pro Metal |
| --- | --- | ---: | ---: | ---: | ---: |
| LoRA output | 160 × 2048 × 2048 | 0.249 | 0.111 | 4.354 | 1.739 |
| DeepSeek wq_a | 64 × 5120 × 1280 | 0.265 | 0.103 | 4.582 | 1.305 |
| DeepSeek wo_b | 64 × 8192 × 5120 | 0.452 | 0.186 | 6.941 | 1.632 |
| Small FP32 head | 160 × 2048 × 8192 | 27.97 | 22.73 | 39.75 | 39.56 |
| Qwen4-size FP16 head | 160 × 2048 × 248320 | 956 | 921 | 1315 | 1342 |
| DeepSeek-size FP16 head | 64 × 5120 × 129280 | 1059 | 1041 | 1420 | 1814 |

Eight separate synthetic HTTPS jobs passed independent gradient, loss and byte-count checks. After caching fixed inputs, the LoRA job still moved about 4 MB and took 398 ms with Accelerate or 306 ms with Metal. The small head moved 2.62 MB on reuse and took 168 or 218 ms, down from 2.35 or 2.33 seconds on first use. Each timing is one observation. The DeepSeek-shaped operations do not constitute distributed DeepSeek training on an iPhone.

## Reproduction

Use the project virtual environment, an Apple Silicon Mac, Chrome and Playwright on Node's module path. The scripts default to a completed local run at `runs/question-bank-distance` with retained cache, model, JSONL and question bank. That workspace data is not included in a checkout. Run tests sequentially on an idle machine. The browser training script only serves the loopback address.

```sh
python scripts/bench-cache-cycle.py --max-drift 0.00001
python scripts/bench-resident-swap.py
python scripts/bench-native-trial.py --include-weights
python scripts/bench-native-trial.py
python scripts/bench-native-trial.py --memory-gb 16
python scripts/bench-native-head.py
python scripts/bench-phone.py
python scripts/bench-browser-training.py
python scripts/test-native-studio.py
(cd native/apple && LAYERSTREAM_APPLE_BENCHMARK=1 swift test -c release -j 1)
python native/apple/Tests/bench_hub.py
```

## Larger phone jobs and local loss chunking

A second test used four synthetic number sequences with 514, 512, 515 and 512 supervised tokens. There was one example and one optimizer step per job. These larger jobs test the amount of head work per transfer. They do not increase the optimizer batch size. Set `native_rows` to 640 for one worker request per sequence. The test app requested a 4 GiB working limit and 6 GiB cache, and advertised 3.16 GiB after applying its memory cap.

The initial Mac-only run took 2.858 s per update after the first. The verified phone-assisted path took 58.10 s for the first update, then a median 5.533 s including duplicate checks. The broker recorded 2.23, 1.73 and 1.75 s for the three warm head jobs alone. After the verified run, connectivity was lost during the first replay.

The same cached examples also showed a large effect from changing the local `--ce-chunk-tokens` setting, which controls how many supervised positions share an output projection call. All runs here used a 24 GiB MLX target on the 64 GiB M2 Max and took four steps. Compare after the first step. Use the same setting across quality comparisons due to numerical differences.

| Local token chunk | Median step | Peak MLX |
| ---: | ---: | ---: |
| 32 | 2.774 s | 13.51 GiB |
| 128 | 1.661 s | 11.40 GiB |
| 256 | 1.279 s | 11.15 GiB |
| 640 (whole supervised span) | 1.173 s | 11.15 GiB |

With this model and workload, increasing the local chunk saved repeated STQ head work. Other shapes can need more temporary memory as the chunk grows. Check the peak before raising it on a smaller device.

Use `scripts/bench-head-scaling.py` with the local pack paths on an MLX machine to measure the head alone. It loads real weights but supplies synthetic hidden rows. The DeepSeek backend reads a decoded BF16 head and uses 128-token chunks. On this Mac its 512-token head loss and backward pass took 296 ms. Transferring 512 hidden rows of width 5,120 and their gradients as FP32 plus token IDs requires 20,973,568 bytes per iteration even if the phone already holds the head. At an illustrative 250 Mbit/s combined sequential transfer rate that takes 671 ms before phone computation and request overhead. This is a projection for a potential DeepSeek worker. The iPhone currently cannot run the DeepSeek block or its BF16 head path.
