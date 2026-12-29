# Agent Engineering & Optimization Guardrails (`layerstream`)

## Hard Zero-Spend Rule (NEVER Spend `$0.01+` Without Asking First)

- **Hard Ban on Unapproved Paid Cloud / API Spend (`$0.00` Default):** NEVER spend a single cent (`$0.01+`) on **any** paid API, serverless LLM endpoint (`DeepInfra`, `OpenAI`, `Anthropic`, `Together`, `Fireworks`, etc.), cloud VM (`GCP`, `AWS`), or GPU pod (`RunPod`) without **asking the user first**, quoting the projected dollar cost, and receiving explicit user approval.
- **Local-First Mandate:** Whenever local Apple Silicon machines (`128 GB M5 Max`, `128 GB Mac Studio M1 Ultra`, `64 GB M2 Max`, `M4` / `M1` minis) can run the workload — and especially when the user asks to use an idle local machine — run **100% locally (`$0.00`)** using our local `Sushi` / `mlx-serve` engines and fine-tuned adapters. All trace-generation and evaluation scripts must default to local endpoints (`127.0.0.1` / LAN) and fail closed on external paid URLs unless `--allow-paid-cloud` is explicitly passed after user approval.

## Mandatory LayerStream Fine-Tuning, Attribution, & Regression-Diagnosis Gate

Whenever fine-tuning a model, diagnosing a regression, or investigating why a benchmark pillar lacks lift:

- **Hard Ban on Blind `> 48`-Row Sweeps First:** Never launch a blind `> 48`-row multi-domain SFT run or spend hours on full holdout sweeps to guess why a model regressed. Always run LayerStream's native attribution and rapid cached data-ablation loop first:
  1. **High-Resolution Attribution (`--eval-every 2..4` + Multi-Pillar Unsealed Canary Bank):** Always pass `--val-data` with independent unsealed canaries covering every target pillar (never `5` synthetic training cousins) and `--eval-every 2` (never `>= 20`). Run `layerstream attribution` (`attribution._marginal_examples`) to identify and evict harmful rows/groups (`marginal_nll_delta > 0`).
  2. **Warm-`.lscache` 1-Group-at-a-Time Ablations (`docs/agent-data-loop.md`, `layerstream tune`, `scripts/tune-data.py`):** Reuse existing `.lscache` / cached entry states (`0.0s` frozen prefix) to run `6–16`-step single-group trials (`~1–3 min` each) before combining groups.
  3. **Executable Purification & Format Conditioning:** Every supervised training row must pass real compiler/converter checks (`xcrun metal`, `clang -O3`, live `coremltools` `ct.convert`, `clang -fobjc-arc`) and explicitly match the prompt's output-fence contract (` ```metal ` + ` ```json ` vs. single-fence) so cross-domain EOS never fires early.
  4. **Matched-Budget Multi-Pillar Dev Gate Before Full Holdouts:** Always screen Clean-Stock WiSE-FT candidates with `fast_tournament.validate_matched_eval_protocol` (identical `max_tokens` across Stock and Candidate, zero length-cap regressions, `regressions == 0` across all target pillars) before running full holdout suites.
  5. **Always Wrap Multi-Hour Local `M2 Max` Fleet Drivers in `/usr/bin/caffeinate -dimsu`** so macOS idle sleep never drops LAN SSH/HTTP sessions.
  6. **Hard Fail-Fast Training & Gate Cutoff (No Science Experiments):** Never spend an hour evaluating remaining alphas or full holdout suites on a checkpoint that is already failing a target pillar (`0/2` ANE MIL / ObjC, `>= 1` regression vs. Stock) or clearly under-moving/diverging on early `step 2..6` validation metrics (`dpo_loss`, `avg_margin`, `code_head_nll`). Stop immediately, fix the training knob or data on the warm `.lscache` (`0.0s` precache), and re-run.

## Mandatory Pre-Optimization Gate (Never Waste Rounds on Ineffective Optimizations)

Before writing or benchmarking **any** GPU (Metal/CUDA), CPU (AMX/NEON/SIMD), or I/O/runtime optimization, verify **all four gates up front**. Reject any candidate that fails a gate before writing implementation code:

1. **Gate 1 — Verify the Live Execution Path First (Zero Dead/Bypassed Code):**
   - Confirm via hardware trace (`metal-xray shader-profile` / `stream-profile`, `cpu-xray`, or call-site trace/counters) that the target function or Metal kernel is **actually dispatched on the active runtime engine** (e.g., Cooler `.mlx` stream vs. standalone fallback). Never optimize a fallback path (`hcStageFast` when `dsv41_hc_stage_fast` runs on Cooler).
2. **Gate 2 — Amdahl's Law Wall-Clock Floor (`>= 2%` End-to-End Share):**
   - Compute the target's measured share of end-to-end step or token wall-clock time (`t_target / t_total`) **before** coding. Do not spend an optimization round on a kernel representing `< 2%` of end-to-end latency (e.g., a `46 µs` kernel inside a `176 ms` token = `0.025%` max theoretical ceiling), and verify no upstream upstream bottleneck (such as `2.8 TB` sustained SSD demand-paging churn when unpinned working sets exceed Unified Buffer Cache) will completely mask the gain.
3. **Gate 3 — Realistic Multi-Pass Working-Set & Full Shape-Matrix Verification:**
   - Never rely on cold single-pass timings or a single small tensor shape (`nb=256`). Immediately test across the **entire production shape envelope** (small, medium, large/long-context `nb=4096`, plus awkward prime/odd tails) and **wire-settled multi-pass working-set churn** under exclusive hardware lock (`with_gpu_lock.sh` + Palindromic ABBA). Drop any change that regresses large-context shapes or washes out in steady-state pass 2+.
4. **Gate 4 — `0`-ULP Bit-Exactness Under Speculative / Looped Decoding (`DSpark` / `T>1`):**
   - Under greedy (`temperature=0`) or speculative drafter verification (`DSpark` / MTP / `T=3` latent looping), even `~1 ULP` non-associative FP32 parallel-reduction changes (`nsplit` tree order) alter KLD acceptance and token trajectories, shifting draft-round counts by `5–15%` and confounding wall-clock timing. Require `0`-ULP bit-exactness (or evaluate per-forward fixed-input latency separately and verify zero KLD acceptance degradation) before claiming a wall-clock speedup.
5. **Gate 5 — Upstream PR Collision Check:**
   - Before starting engine/upstream optimization work, check `git log` and `gh pr list --state open` on upstream so we never duplicate an already-open PR or touch hot files colliding with active upstream refactors unless the win is unambiguous and orthogonal.

## Mandatory Cloud GPU / Paid Compute Guardrails (Adversarial Review BEFORE Spending `$0.01`)

Before launching **any** paid multi-GPU pod (`4x H200`, `4x B200`, `8x H100`, etc. at `$15–$30/hr`) or paid cloud job, enforce **Rule 0 (Mandatory Independent Adversarial Pre-Spend Review)** plus **all eight** execution rules below (full runbook: `docs/runpod_vllm_eval_runbook.md`):

0. **Rule 0 — Mandatory Independent Adversarial Pre-Spend Review (ALWAYS Run Before Provisioning Paid GPUs):**
   - Never trust your own launch script on the first pass. Before calling `POST /v2/pods` (or any paid compute API), spawn an independent `research` subagent (`Role: "Adversarial Pre-Spend Cloud Auditor"`) to audit the exact driver script, CLI flags, request payloads, copy commands, and cost math line-by-line with instructions to **block the launch** if *any* of the following fail:
     1. **Public-Baseline Waste Check:** Does the GPU pod run *any* unmodified public model (`Stock T=1`) that already runs for pennies on DeepInfra (`DEEPINFRA_API_KEY` in `~/.env`, `https://api.deepinfra.com/v1/openai`)?
     2. **Request / Validator / CLI / Copy Bug Check:** Has every distinct request branch (`tools`, `reasoning_effort`, `vllm_xargs`), `vllm serve` CLI flag (`--tool-call-parser`, `--no-swa-bounded-replay`), REST schema (`/v2/openapi.json`, `/exec` argv array), and `rsync`/`tar` flag (`--no-owner --no-group` on NFS) been verified against the exact `vLLM` source commit and/or a `$0.24/hr` CPU pod?
     3. **Startup, Copy, & Reboot Minimization Check:** Are server boots minimized (`N_boots -> 1` where possible), JIT caches persisted, transfers pre-packed, and `GlobalVolume` `FUSE.GEESEFS` avoided?
     4. **Honest Full-Lifecycle Cost Check:** Does the cost/time estimate include cold Docker image pull/extract (`~12–15m` = `~$5`), every weight repack + JIT + CUDA-graph boot (`~$5/boot`), and generation — and was that true dollar figure disclosed to the user upfront?
   - Do **not** launch paid GPUs until every blocker found by the adversarial review is fixed.

1. **Never Run Public / Unadapted Stock Baselines on Dedicated Custom GPU Pods (`$15–$30/hr`):**
   - Dedicated multi-GPU pods exist **strictly** for custom weights, recurrent loop sidecars, same-checkpoint LoRA controls, or custom CUDA/Triton/TileLang kernels that serverless providers cannot load.
   - **Hard Ban:** Never run unmodified public base models (`Stock T=1`) on a `$21/hr` RunPod cluster when public serverless APIs (DeepInfra `https://api.deepinfra.com/v1/openai` model `deepseek-ai/DeepSeek-V4.1-Flash-1214`, using the local `DEEPINFRA_API_KEY` already configured on these machines, e.g. `~/.env`, for `~$0.05–$0.30`/suite) or verified baseline receipts already exist. Never spend an extra `vLLM` server reboot (`~$5+`) just to zero out an adapter for a stock run.
2. **Do 100% of Payload, CLI-Flag, & Copy Prep BEFORE Minute 1 of GPU Billing (Zero Debugging on `$21/hr` Pods):**
   - Validate **every** OpenAI request payload (`tools`, `tool_choice`, `reasoning_effort` whitelist vs. `chat_template.jinja`, `vllm_xargs` primitive types), **every** `vllm serve` CLI flag (`--enable-auto-tool-choice --tool-call-parser ...`, `--no-swa-bounded-replay`), **every** file-copy command (`rsync -rlptDz --no-owner --no-group` so root-squashed NFS never exits `code 23` on `chown`, or a single pre-packed `.tar.zst` stream), and plugin `pytest` **offline (`$0`) or on a `$0.24/hr` CPU pod (`<$0.05`)** before creating a GPU pod.
   - **Rule:** If a GPU pod ever fails after boot due to a client `HTTP 400`, missing CLI flag, or `rsync` flag bug, that is an avoidable `$5–$10` engineering failure. Test a synthetic dry-run of every distinct request schema against the exact `vllm` parser before provisioning GPUs.
3. **Quote Honest Full-Lifecycle Costs Up Front (Image Pull + Shard Load/Repack + JIT/CUDA-Graph + Reboots) & Optimize Startup to the Bone:**
   - RunPod bills the full GPU hourly rate starting from pod allocation — **including** cold Docker image pull/extraction (`~12–15 min` for ~14 GB `vllm` images = `~$4.50–$5.25`), `48`-shard weight load/MXFP4 repack (`2m35s` on local NVMe vs. `~12 min` over NFS), FlashInfer/TileLang JIT + CUDA-graph capture (`~2–3 min`), and **every** `vLLM` reboot (`~$5/reboot`).
   - **Cost Estimation Rule:** Never quote optimistic generation-only time (`<$8`). Compute and state upfront:
     `TotalCost = PodRate * (t_cold_image_pull + N_boots * t_weight_and_jit_boot + t_generation)`
     and ask the user before proceeding if total projected spend exceeds `$10` or `1.5x` a prior quote. **Never silently skip or cut core evaluation suites due to low prepaid balance — always tell the user beforehand if balance is tight so they can top up rather than losing benchmark coverage after startup has already been paid.**
   - **Startup Optimization Mandates:**
     - Minimize `N_boots` (`N_boots -> 1` via `DSV41_LOOP_DYNAMIC_DEPTH=1` `vllm_xargs` / runtime hot-switching instead of restarting `vLLM`).
     - Point `FLASHINFER_WORKSPACE_BASE`, `TILELANG_CACHE_DIR`, `TRITON_CACHE_DIR`, and `TORCHINDUCTOR_CACHE_DIR` at persistent storage so JIT kernels compile once, not on every boot.
     - Pre-stage or stream single compressed archives (`.tar.zst`) / `--no-owner --no-group` transfers rather than chatty per-file copies, and when `N_boots >= 2` is unavoidable, load weights from pod-local NVMe (`2m35s`/boot) or warm host page cache rather than re-stalling over network mounts.
4. **Never Point `vllm serve` Directly at a RunPod `GlobalVolume` (`FUSE.GEESEFS`):**
   - RunPod `NetworkVolume` (e.g., `<NETWORK_VOLUME_ID>` in `US-CA-2`) is native VAST NFS (`10+ GB/s`, recognized by `vLLM` auto-prefetch), whereas `GlobalVolume` (`<GLOBAL_VOLUME_ID>`) is **`FUSE.GEESEFS`** (S3-backed FUSE). `vLLM`'s default multi-rank `safetensors` `mmap` loader disables auto-prefetch on FUSE and triggers 4–8 concurrent 4 KB random page-faults across `94.56 GiB` shards (`~10 MB/s` stall).
   - **Rule:** Try `US-CA-2` + `NetworkVolume` first. If placing in any other datacenter, **skip `GlobalVolume` for model weights** — allocate `disk: 530` GB pod-local NVMe and pull directly to `/tmp/dsv41_local` with **authenticated `HF_TOKEN` + `HF_HUB_ENABLE_HF_TRANSFER=1`** (`2.5–3.5 GB/s` pull, `2m35s` `vLLM` load; omitting `HF_TOKEN` rate-limits `hf_transfer` `5–6x` slower).
5. **Validate Storage, Index Shards, & Plugins on a `$0.24/hr` CPU Pod — Never on a `$21/hr` GPU Pod:**
   - Verify `set(json.loads(Path("model.safetensors.index.json").read_text())["weight_map"].values())` (`48/48` regular files, exact byte sizes, `0` `.tmp`/`.cache` files, `os.sync()` before teardown) and `pip install` / `pytest` of `vllm` plugins on a `$0.24/hr` CPU pod (`<$0.03`) before creating any GPU pod.
6. **Use RunPod REST `/v2/pods/{id}/exec` ONLY Once (as an Argv Array) to Drop SSH Keys — Run All Setup & Monitoring Over Direct SSH:**
   - REST v2 `/exec` requires `"command": ["sh", "-c", "..."]` (returns `422` on string commands and `409` while container image is still extracting), enforces a 4,096-byte cap, times out at `<= 25s`, and self-matches `pgrep -f` / `pkill -f`. Use direct `ssh -o BatchMode=yes` and explicit PID files (`/proc/<pid>/cmdline`), never `pgrep -f` / `pkill -f`.
7. **Match `reasoning_effort` & `chat_template` Between Training and Cloud `vLLM` Eval:**
   - Inspect `chat_template.jinja` AND `vLLM`'s OpenAI `ChatCompletionRequest` validator offline before launch (e.g., `DeepSeek-V4.1-Flash-1214`'s `chat_template.jinja` maps both `"medium"` and `"high"` to `budget=75`, while `vLLM`'s Python validator rejects string `"medium"` with `HTTP 400`). Match training CoT distribution and `max_tokens` so no synthetic cutoff confounds evaluation.
8. **Enforce Hard Cost Guards (`stopAt` + `finally:` Teardown + `TP` Divisibility Preflight):**
   - Always verify `wo_a_groups % tp_size == 0` (`TP in {1, 2, 4, 8}`, never `TP=6` when `wo_a_groups=8`) and VRAM fit (`>= 560 GB` across GPUs for `475 GiB` FP8 + `64K` KV cache) offline before pod creation, set a short rolling server-side `stopAt` cap on `POST /v2/pods`, checkpoint every completed benchmark row immediately via `fsync`, and terminate GPU pods immediately in `finally:` while preserving shared persistent volumes.

## Mandatory Benchmark & Publication Reporting Guardrails

1. **Always State Exact Model Version & Checkpoint Identifiers Everywhere:**
   - Never write unversioned or ambiguous model names (such as bare `DeepSeek`, `DeepSeek-V4.1-Flash`, `"Stock Cloud"`, or `"Raw Frontier Model"`). Always state the exact version tag and parameter/memory tier on **every** mention across prose, headings, tables, footnotes, chart axes/legends, and social cards (e.g., **`DeepSeek-V4.1-Flash-1214`** vs. `1017`, **`Mistral 5 Nano (95B-A7B)`**, **`Inkling-2-Mini (26.4B-A3.4B, ~18.6 GB on 32 GB+ Macs)`**).
2. **Report Wall-Clock Time With Exact Timing Hardware:**
   - Report pure wall-clock runtime (`wall_ms` / `gpu_us` and wall-clock speedup ratios) together with the exact hardware where timing or token/s throughput was measured (e.g., `41–55 tok/s on a 64 GB Apple M2 Max`, `~9 tok/s streamed on a 128 GB M1 Ultra`). Use hardware PMU cycle counters strictly as an internal anti-turbo-drift sanity check.
