# Agent Engineering & Optimization Guardrails (`layerstream`)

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

## Mandatory Cloud GPU / RunPod Evaluation Guardrails (Never Burn Multi-GPU Pod Time on Storage or Setup)

Before launching any paid multi-GPU pod (`4x H200`, `4x B200`, `8x H100`, etc. at `$15–$30/hr`), enforce all five rules below (full runbook: `docs/runpod_vllm_eval_runbook.md`):

1. **Never Point `vllm serve` Directly at a RunPod `GlobalVolume` (`FUSE.GEESEFS`):**
   - RunPod `NetworkVolume` (e.g., `573d9002px` in `US-CA-2`) is native VAST NFS (`10+ GB/s`, recognized by `vLLM` auto-prefetch), whereas `GlobalVolume` (`cmxxqt0dt000007l80wd65mli`) is **`FUSE.GEESEFS`** (S3-backed FUSE). `vLLM`'s default multi-rank `safetensors` `mmap` loader disables auto-prefetch on FUSE and triggers 4–8 concurrent 4 KB random page-faults across `94.56 GiB` shards (`~10 MB/s` stall).
   - **Rule:** Try `US-CA-2` + `NetworkVolume` first. If placing in any other datacenter, **skip `GlobalVolume` for model weights** — allocate `disk: 530` GB pod-local NVMe and pull directly to `/tmp/dsv41_local` with **authenticated `HF_TOKEN` + `HF_HUB_ENABLE_HF_TRANSFER=1`** (`2.5–3.5 GB/s` = `~2.5–3 min` pull, `2m35s` `vLLM` load; omitting `HF_TOKEN` rate-limits `hf_transfer` `5–6x` slower).
2. **Validate Storage, Index Shards, & Plugins on a `$0.24/hr` CPU Pod — Never on a `$21/hr` GPU Pod:**
   - Verify `set(json.loads(Path("model.safetensors.index.json").read_text())["weight_map"].values())` (`48/48` regular files, exact byte sizes, `0` `.tmp`/`.cache` files, `os.sync()` before teardown) and `pip install` / `pytest` of `vllm` plugins on a `$0.24/hr` CPU pod (`<$0.03`) before creating any GPU pod.
3. **Use RunPod REST `/v2/pods/{id}/exec` ONLY to Drop SSH Keys — Run All Setup & Monitoring Over Direct SSH:**
   - `/exec` enforces a 4,096-byte command cap, returns `exitCode: None` around ~24s even when commands succeed, and wraps commands in `/bin/bash -c "<script>"` where `pgrep -f` / `pkill -f` self-matches its own parent shell (`rc=137` or false-positive `RUNNING`). Use direct `ssh -o BatchMode=yes` and explicit PID files (`/proc/<pid>/cmdline`), never `pgrep -f` / `pkill -f`.
4. **Match `reasoning_effort` & `chat_template` Between Training and Cloud `vLLM` Eval:**
   - Adapters trained with `TurnEncoder` default (`reasoning_effort="medium"`, concise ~2.5k–4k CoT) must be evaluated with matched `reasoning_effort="medium"` (or `max_tokens >= 32768` when testing `"high"`), otherwise `"high"` shifts out-of-distribution into 16k+ token CoTs that hit synthetic `max_tokens=16384` cutoffs.
5. **Enforce Hard Cost Guards (`stopAt` + `finally:` Teardown + `TP` Divisibility Preflight):**
   - Always verify `wo_a_groups % tp_size == 0` (`TP in {1, 2, 4, 8}`, never `TP=6` when `wo_a_groups=8`) offline before pod creation, set a server-side `stopAt` cap on `POST /v2/pods`, and terminate GPU pods immediately in `finally:` while preserving shared persistent volumes.
