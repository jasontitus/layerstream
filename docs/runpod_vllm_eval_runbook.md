# RunPod Multi-GPU `vLLM` Evaluation Runbook & Post-Mortem (`DeepSeek-V4.1-Flash-1214`)

This runbook documents the verified `<$8` / `<18 min` protocol for evaluating `DeepSeek-V4.1-Flash-1214` (`475.25 GiB` native FP8, `48` shards) and `sushi-dsv41-loop-v1` / `exl3_mlx` adapters (`T=1` or looped `T=2/3`) on RunPod (`4x H200` / `4x B200` `TP=4` or `8x H100` `TP=8`), along with every failure mode discovered on `2026-12-21` so it is never repeated.

---

## 1. Shared Persistent Volumes Already Provisioned

| Resource | ID | Datacenter Scope | Size / Contents | Best Use |
| :--- | :--- | :--- | :--- | :--- |
| **Network Volume** (`VAST NFS/NVMe`) | `573d9002px` (`dsv41-1214-fp8`) | `US-CA-2` only | `750 GB` (`48/48` shards = `475.25 GiB`, `/workspace/vllm_loop_next`, `/workspace/adapters/t1_*`) | **#1 Choice whenever `US-CA-2` has `4x H200` / `4x B200` / `8x H100`:** Mount directly at `/workspace` (`10+ GB/s` native NFS, `0` copy, `~45s` `vLLM` load). |
| **Global Volume** (`FUSE.GEESEFS`) | `cmxxqt0dt000007l80wd65mli` (`dsv41-1214-global`) | Any RunPod DC worldwide | `475.25 GiB` + `/workspace/vllm_loop_next` + `/workspace/adapters/t1_*` (`/workspace/adapters/looped_*` reserved for looped session) | **Use ONLY for small files (`adapters/`, `vllm_loop_next`, `logs/`) — NEVER point `vllm serve` directly at `GlobalVolume` weights!** |

---

## 2. Post-Mortem: The 7 Pitfalls That Burned Pod Dollars (NEVER Repeat Any of These)

1. **Running Unadapted Public `Stock T=1` Baselines on `$21.16/hr` Custom Multi-GPU Pods:**
   - Dedicated `4x H200` / `4x B200` pods exist **exclusively** for custom sidecars (`Looped` / `Matched Same-Ckpt LoRA`) or custom kernels that public APIs cannot host. Running unmodified `Stock T=1` across multiple benchmark suites (or rebooting `vLLM` with `DSV41_LOOP_ZERO=1`) burns `$5–$12+` for baselines that run for pennies (`$0.05–$0.30`) on DeepInfra / Together / DeepSeek API.
   - **Fix:** Never run public unadapted baselines on dedicated RunPod GPU clusters; use serverless APIs or verified baseline caches.
2. **Quoting Optimistic Generation-Only Cost Instead of Full-Lifecycle Wall Time (Cold Image Pull + Weight Repack + JIT + Reboots):**
   - RunPod bills the full `$21.16/hr` starting when the host is assigned — **including** `~12–15 min` (`~$5.00`) to pull/extract a ~14 GB `vllm` Docker image on a cold host, `~12 min` (`~$4.25`) to repack `48` MXFP4/FP8 shards over NFS (vs. `2m35s` on local NVMe), and `~2–3 min` (`~$1.00`) for FlashInfer/TileLang JIT + CUDA-graph capture on **every** `vLLM` boot.
   - **Fix:** Always calculate and disclose `TotalCost = PodRate * (t_image_pull + N_boots * t_boot + t_gen)` upfront, minimize `N_boots -> 1` via `DSV41_LOOP_DYNAMIC_DEPTH=1` `vllm_xargs`, persist JIT caches (`FLASHINFER_WORKSPACE_BASE`, `TILELANG_CACHE_DIR`, `TRITON_CACHE_DIR`), and get user confirmation before exceeding `$10` or `1.5x` an estimate.
3. **Discovering Client `HTTP 400` / CLI Flag / `rsync chown` Bugs After Booting a `$21.16/hr` Pod:**
   - Three preventable restarts cost `~$20`: (a) `rsync -a` includes `-o -g` (`chown`), which exits `code 23` on root-squashed VAST NFS (`/workspace`); (b) sending `"tools": [...]` without `--enable-auto-tool-choice --tool-call-parser deepseek_v41` triggers `HTTP 400`; (c) sending `reasoning_effort="medium"` triggers `HTTP 400` in `vLLM`'s Python validator even though `1214`'s `chat_template.jinja` maps `"medium"` and `"high"` identically to `budget=75`.
   - **Fix:** Dry-run every request schema against `vLLM`'s OpenAI parser, verify all CLI flags, and use `rsync -rlptDz --no-owner --no-group` (or a single `.tar.zst` archive stream) **offline or on a `$0.24/hr` CPU pod (`<$0.05`)** before Minute 1 of GPU billing.
4. **`GlobalVolume` (`FUSE.GEESEFS`) + `vLLM` Multi-Rank `mmap` Stall:**
   - `vLLM`'s default `safetensors` loader uses `safe_open` (`mmap`) across all `TP` worker processes simultaneously and disables auto-prefetch on `FUSE.GEESEFS` (`weight_utils.py:1168`). Four `TP` processes faulting 4 KB slices across `94.56 GiB` Engram shards (`model-00047` & `model-00048`) degrade S3-FUSE to `~10 MB/s` random range-GETs.
   - **Fix:** When placing outside `US-CA-2`, request **`disk: 530` GB pod-local NVMe** and pull `deepseek-ai/DeepSeek-V4.1-Flash-1214` directly onto `/tmp/dsv41_local` using **`HF_TOKEN` + `HF_HUB_ENABLE_HF_TRANSFER=1`**. From `/tmp/dsv41_local` NVMe, all `48/48` shards load into `4x H200` in **`2m35s`**.
2. **Omitting `HF_TOKEN` on `hf_transfer` (`490 MiB/s` vs `2.5–3.5 GB/s`):**
   - Unauthenticated Hugging Face Hub requests rate-limit `hf_transfer` to `~490 MiB/s` (`~16 min` = `$5.60` on a `$21.16/hr` pod). Passing `HF_TOKEN` unlocks `2.5–3.5 GB/s` (`~2.5–3 min` = `~$1.00`).
3. **RunPod REST `/v2/pods/{id}/exec` Quirks (`exitCode: None`, 4 KB Cap, & `pgrep -f` Self-Match):**
   - Scoped `rpa_...` API keys use REST v2 (`https://api.runpod.io/v2/*`), not GraphQL (`401`).
   - `/v2/pods/{id}/exec` rejects commands `> 4,096` chars (`HTTP 422`), returns `exitCode: None` near `~24s` even when stdout succeeded, and executes `/bin/bash -c "<script>"` so `pgrep -f <pattern>` / `pkill -f <pattern>` inside `<script>` matches its own parent shell (`rc=137` or false-positive `RUNNING`).
   - **Fix:** Use `/exec` **only** once to drop `~/.ssh/authorized_keys` and start `/usr/sbin/sshd`. Run all commands, file transfers, and process management over direct SSH (`ssh -o BatchMode=yes -p <port> root@<ip>`) with explicit PID files.
4. **Mismatched `reasoning_effort` (`"high"` vs `"medium"`) & `TP=6` Invalid Sharding:**
   - `wo_a_groups == 8`, so `--tensor-parallel-size` **must divide `8`** (`TP=4` or `TP=8`, **never `TP=6`**).
   - Adapters trained via `TurnEncoder` default (`reasoning_effort="medium"`, concise `~3k`-token CoT) must be evaluated with `reasoning_effort="medium"` (or `max_tokens >= 32768` when testing `"high"`), so `max_tokens=16384` does not artificially cut off `"high"`-effort CoTs.

---

## 3. How `LayerStream` Should Manage a RunPod Evaluation Session (6-Phase State Machine)

Any `LayerStream` RunPod evaluation driver (`layerstream eval --engine runpod_vllm` or `scripts/run_runpod_vllm_xray_eval.py`) should implement the six phases below as a fail-closed state machine:

### Phase 0 — Mandatory Independent Adversarial Pre-Spend Review, Offline Preflight, & Full-Lifecycle Budget Gate (`$0.00` Cloud Cost)
0. **Independent Adversarial Pre-Spend Review (ALWAYS Required Before Provisioning GPUs):**
   - Spawn a `research` subagent (`Role: "Adversarial Pre-Spend Cloud Auditor"`) to audit the exact driver script, every OpenAI request branch, every `vllm serve` CLI flag, every `rsync`/copy command, and the full-lifecycle dollar estimate (`t_cold_image_pull + N_boots * t_boot + t_gen`). Block launch if *any* public `Stock T=1` query is routed to RunPod instead of DeepInfra (`~/experiments/pi-review-bot/.env`) or if *any* payload/flag path has not been verified against the target `vLLM` source / `$0.24/hr` CPU pod.
1. **Adapter & `TP` Contract Check:** Run `preflight_verify_adapter_for_dsv41_loop(adapter_dir, tp_size)` locally:
   - Verify `loop.json`, `entry_sha256`, `adapter_sha256`, zero unhooked routed-expert LoRA targets (`expert_adapter_layers == []`), and `wo_a_groups % tp_size == 0` (`TP in {1, 2, 4, 8}`, **reject `TP=6`**).
2. **Template & Token-Distribution Check:** Inspect the target model's `chat_template.jinja` offline so `reasoning_effort` and `max_tokens` match training (`TurnEncoder`) without unexpected HTTP `400`s or OOD `<think>` length blowups.
3. **Prepaid Balance Gate:** Query `GET /v2/billing/balance` and compute:
   $$\text{RequiredBudget} = 1.35 \times \text{PodRate}_{\$/\text{s}} \times \left(t_{\text{pull/stage}} + N_{\text{boots}} \cdot t_{\text{load}} + \frac{N_{\text{rollouts}} \cdot \text{Tok}_{p90}}{\text{Throughput}_{\text{tok/s}}}\right)$$
   If `balanceAmount < RequiredBudget`, fail fast (or auto-trim `k_rollouts` upfront) before provisioning GPUs so RunPod never force-kills a pod at `$0.00` mid-benchmark.

### Phase 1 — `$0.24/hr` CPU-Pod Staging & Verification (When Using Persistent Volumes)
- Never validate volume contents, shard counts, or Python plugin installs on a `$21+/hr` multi-GPU pod.
- Spin up a `$0.24/hr` CPU pod (`<$0.03`), verify every filename in `set(index["weight_map"].values())` exists as a regular file with non-zero exact byte size and zero `.tmp*` / `.cache` leftovers, run `os.sync()` before terminating the CPU pod, and verify `pip install --no-deps /tmp/vllm_loop_next && pytest`.

### Phase 2 — Storage-Aware Multi-Datacenter Pod Placement
1. **First Choice — Same-DC `NetworkVolume` (`US-CA-2` + `573d9002px`):**
   - `NetworkVolume` is native VAST NFS (`10+ GB/s`). `vLLM` detects `nfs` and enables multi-thread auto-prefetch; `475 GiB` loads in `~45s` with zero local disk copy.
2. **Fallback — Any Other Datacenter via Pod-Local NVMe (`disk: 530` GB):**
   - **Never point `vllm serve` at a `GlobalVolume` (`FUSE.GEESEFS`)** for model weights.
   - Request `disk >= ceil(model_gib * 1.12)` (`530 GB` for `475 GiB` `DeepSeek-1214`) and pull base weights directly to `/tmp/model_local` using **authenticated `HF_TOKEN` + `HF_HUB_ENABLE_HF_TRANSFER=1`** (`2.5–3.5 GB/s` = `~2.5–3 min`, `~$1.00`), while staging the `~115 MB` adapter via `rsync` over SSH (or from `GlobalVolume`). From pod-local NVMe, `48/48` shards load in **`2m35s`**.

### Phase 3 — Direct SSH Control Plane (Retire `/v2/pods/{id}/exec` After Boot)
- Use RunPod REST `/v2/pods/{id}/exec` **exactly once** (`< 1 KB` command) to install `~/.ssh/authorized_keys` and start `sshd`.
- Execute all setup, background launches, log polling (`tr '\r' '\n'` so `tqdm` carriage returns don't hide shard progress), and `127.0.0.1:<local> -> 127.0.0.1:8000` OpenAI API calls over **direct SSH (`BatchMode=yes`)**.
- Track daemons strictly via explicit PID files (`/tmp/vllm.pid`) + `/proc/<pid>/cmdline` executable prefix checks — **never** `pgrep -f` or `pkill -f`.

### Phase 4 — Incremental Row Checkpointing, Concurrent Local Hardware Scoring, & Hot Arm Switching
- **Flush every completed rollout immediately** (`generations.jsonl` append + `fsync` per completion, keyed by `(task_id, sample_idx)` for idempotent resume) rather than buffering an entire `k=12` wave in memory.
- **Overlap local hardware scoring:** As soon as `pass1` or `Arm A` flushes locally, score Metal/CPU kernels concurrently on idle local Apple Silicon (`M2 Max` / `M5 Max` under `with_gpu_lock.sh`) while RunPod generates the next arm.
- **Hot-toggle `lora_scale` (`1.0` ↔ `0.0`)** in `dsv41_loop` when running Adapted vs. Matched Stock (`ZERO=1`) on the same base checkpoint, avoiding a second `475 GiB` weight load + CUDA-graph capture (`~5–6 min` / `~$2.10` saved per extra arm).

### Phase 5 — Rolling `stopAt` Lease Heartbeat & Guaranteed `finally:` Teardown
- Create GPU pods with a short initial server-side `stopAt` (`now + 30 min`) so a client crash or network drop can never leak `$21/hr` overnight.
- Have the active driver renew `PATCH /v2/pods/{id}` `{"stopAt": now + 25m}` only while `vLLM` throughput is healthy and `balanceAmount` exceeds reserve.
- Always execute `POST /v2/pods/{id}/action {"action": "terminate"}` inside `finally:`, verify `GET /v2/pods` has `0` active GPU pods created by the session, and write a final cost/runtime receipt (`runpod_master_receipt.json`) while leaving persistent volumes untouched.

---

## 4. Verified `x86_64` `vLLM` Image & Flags for `dsv41_loop`

- **Verified Official `amd64` Docker Image (`15 passed, 1 skipped` on `vllm_loop_next/tests`):**
  `vllm/vllm-openai:nightly-5abeebdb5b181f4c625f00d58ae0cabb58c179d0`
  *(Do **not** pull `spark-ds41f:1126` on RunPod — that image is `ARM64 + SM121` for DGX Spark.)*
- **Non-Looped `T=1` Adapted Launch (`core` + `coda` ON, `wo_a` ON):**
  ```bash
  export HF_HUB_OFFLINE=1
  export VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION=1
  export VLLM_PLUGINS=dsv41_loop
  export VLLM_LATE_ADMISSION_LAYER=-1
  export DSV41_LOOP_DIR=/workspace/adapters/t1_stage3_s072
  export DSV41_LOOP_CONTROL_T1=1
  export DSV41_LOOP_DEPTH=1
  export DSV41_LOOP_ZERO=0          # Set to 1 for bit-exact Matched Stock 1214 T=1 control!
  export DSV41_LOOP_CD_OMEGA=0.0
  export DSV41_LOOP_PHASE_GATE=0
  export DSV41_LOOP_HALT_TAU=0.0
  export DSV41_LOOP_SKIP_WO_A=0     # Keep 0 when core/coda trained wo_a!
  export DSV41_LOOP_WO_B_FOLD=1

  vllm serve /tmp/dsv41_local \
    --served-model-name dsv41-1214-t1-stage3-s072 \
    --tensor-parallel-size 4 \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 65536 \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.90 \
    --no-swa-bounded-replay \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
  ```
