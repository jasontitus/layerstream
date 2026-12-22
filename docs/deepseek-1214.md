# DeepSeek V4.1 Flash 1214 (`STQ 2.7 bpw` Looped Training & External SSD Serving)

`DeepSeek-V4.1-Flash-1214` supports two local Apple Silicon workflows in LayerStream:

1. **`stq_270` (`DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw`) Open-Channel Looped SFT & Layer-39 SFT**:
   Detected automatically (`native_quant = "stq_270"` when `expert_quant.format == "stq"` and `2.7bpw` or `k >= 3.0`), keeping `1214` weights, boundary caches, and exported `--loop` adapters strictly isolated from `1017`.
2. **Publisher `FP8`/`FP4` Checkpoint Streaming (`~475 GiB`)**:
   Inference-only serving via `sushi` from internal or external PCIe storage.

---

## 1. Open-Channel Looped SFT on `STQ 2.7 bpw` (`128 GiB` Apple Silicon)

### Layout & Boundary-20 (`b20`) Precaching
- **Pack Size**: `~372.6 GiB` total (`~183.5 GiB` `L00–39` trunk + routed STQ `2.7 bpw` shards + two `94.56 GiB` Engram tables at `L1` and `L14`).
- **Boundary-20 (`b20`) Split**:
  - Prefix `L00–19` + Engram (`~277 GiB`) runs **once** per row to produce detached boundary-20 entry states (`~45 KB/token`). Multiple Macs (`64 GiB` and `128 GiB`) can shard `rows.npz` keys in parallel and merge unique content-addressed entry directories.
  - Suffix `L20–39` (`~92 GiB`, zero Engram dependency) trains the open-channel recurrent loop (`L24–35` core, `L36–37` adapted coda, frozen `L38–39` readout guard, `~31.5M` trainable parameters) and exports directly to a `Sushi` `--loop` bundle (`loop.json` + `entry.safetensors` + `core/` + `coda/`).
  - Omit `model.safetensors.index.json` from the symlinked `L20–39` training view so `is_mxfp4_checkpoint` does not misclassify the STQ view as an MXFP4 pack (keep `model.safetensors.index.json` in the full pack directory used by `sushi --serve`).

### Measured `128 GiB` Throughput & Memory Optimizations
1. **Internal NVMe Symlink View (`0 B` Extra Disk)**:
   When `L00–39` (`~183.5 GiB`) reside on internal Apple NVMe and Engram tables are symlinked from external storage, point the training `--pack` view's `model-layer-*.safetensors` symlinks at internal NVMe rather than an external USB/Thunderbolt drive. Moving `L20–39` reads off a `~550 MB/s` external SSD eliminated `~126 GB/step` of external page-ins and cut step times by `~42%` immediately.
2. **Unified-Memory Page-Cache Sizing (`EXL3_TRAIN_CACHE_GB=24`)**:
   On a `128 GiB` Mac, `EXL3_TRAIN_CACHE_GB=48..56` pushes peak working set to `~144.5 GB` and triggers unified-memory compressor/eviction churn. Setting `EXL3_TRAIN_CACHE_GB=24` (`EXL3_STEM_CACHE_GB=4`) drops `peak_gb` into physical RAM so macOS APFS page cache retains nearly all `92 GiB` of `L20–39` packed shards.
3. **Metal-XRay Custom STQ Kernels (`EXL3_METAL_XRAY_FAST=1`)**:
   Enabling `mlx-stq-trainer`'s `metal-xray`-verified fused 1-simdgroup FWHT-128 + mixed-input `fp32 X @ fp16 W -> fp32 Y` `simdgroup_float8x8` MMA kernels and analytic `@mx.custom_function` VJP (`EXL3_METAL_XRAY_FAST=1`, `EXL3_KEEP_ATTN_SIDE=1`, `EXL3_QUERY_CHUNK=64`, `EXL3_FAST_SPEC_BATCH=1`) delivered a **`1.494×` (`6.911 s -> 4.626 s`)** 8-pass rotated palindromic ABBA full-layer speedup, cut M5 Max `peak_gb` by **`-27.75 GB` (`78.89 GB -> 51.14 GB`)**, and reduced `depth=3` unfrozen-LoRA steps to **`~98–101 s` (`~3.5×` faster overall)**.
4. **Two-Mac Zero-Pause Eval Offload & 10GbE IPv4 Pinning**:
   - Setting `EXL3_SKIP_VAL=1` (`0.0 s` validation pause on the training Mac while keeping `--val-rows` and `rows_digest` invariant) and relaying `ckpt/step-XXXXXX/loop` to a second `128 GiB` Mac allows continuous multi-depth teacher-forced `probe_val`/`val` (`state_gain_t2` climbing `+0.00073` at Step 20 -> `+0.00110` at Step 40) and sequential paired `Stock 1214 (T=1, --no-loop)` vs `Looped 1214 (T=3, --loop)` `sushi` generation scorecards in parallel (`~5.75 hours` saved over a 300-step run).
   - On multi-homed Macs with both Wi-Fi and 10GbE, pin `HostName`, `BindAddress`, and `AddressFamily inet` in `~/.ssh/config` (and use uncompressed `rsync -a` for BF16/FP16 safetensors) so `.local` mDNS does not route `ssh`/`rsync` over link-local Wi-Fi IPv6 (`fe80::`).

---

## 2. Publisher Checkpoint Streaming on an External SSD (Inference Baseline)

On a `128 GiB` M5 Max, `sushi` also streams the `~475 GiB` publisher checkpoint (`FP8` trunk weights, packed `FP4` routed experts, and Engram tables) directly from a PCIe external SSD:

```sh
"$SUSHI" --serve --host 127.0.0.1 --port 53184 --model "$MODEL" \
  --no-update-check --no-vision --no-mtp --no-loop --prefix-cache-disk off \
  --ctx-size 36864 --max-concurrent 1 --memory-budget-gb 100
```

To compare against the [pinned LiveCodeBench Lite v6 development bank](deepseek-livecodebench.md) from the [progressive coding study](progressive-coding.md):

| 1017 outcome | Development IDs |
|---|---|
| Passed public examples | 3789, abc400_e, 3784, 3687 |
| Unfinished | 3781, arc193_d, arc194_c, abc398_g |

1. Build each request with [progression.payload](../src/layerstream/progression.py) using temperature `0`, top-p `1`, deterministic seed, and explicit reasoning/completion token budgets.
2. Send one request at a time (`--max-concurrent 1`, zero GPU co-residency) when measuring throughput or paired `Stock (T=1, --no-loop)` vs `Looped (T=3, --loop)` latency and pass rates.
3. Score generated programs inside an isolated grader ([livecodebench.py](../src/layerstream/livecodebench.py)) and keep sealed holdout splits untouched until final checkpoint selection.

---

## 3. Dedicated Non-Looped (`T=1`, `--control`) 12-Language X-Ray Adapter & Guardrails

Using boundary-20 (`b20`) pre-caching + `H128-QMM` on `DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw` (warm-started from the `23/26` `step-000240` general `1214` checkpoint, `L24–35` core + `L36–37` coda rank-16 LoRAs, `--control` single-pass `T=1`), LayerStream's rapid multi-arm screening pruned `arm_a_balanced` early after 8 steps (`val_probe` NLL regressed `+0.0417` to `3.5177`) and promoted `arm_b_concise_repair_antistall` (`81.4%` multi-turn X-Ray tool-feedback repairs, `lr=3.5e-5`, `kl=0.05` retention-only, `val_probe` NLL `-0.4919` at step 8 -> `0.4662` full `val_32` NLL at `step-000048`).

### Sealed Hardware Holdout Results (`step-000048` `T=1` vs. Stock `1214` `T=1`, `0` GPU Co-Residency)

| Sealed Holdout | Metric | Stock `1214` (`T=1`) | `xray_1214_step000048_t1` (`T=1`) | Delta |
|---|---|---:|---:|---:|
| **`val_m3_36`** (`36` Metal-3 tasks, 3-turn `metal-xray` AIR repair, scored on idle `Apple9` M4 Pro GPU) | Turn-1 / Turn-2 / Turn-3 `is_verified_fast` (`>= 1.1093×`) | `2/36` (`5.6%`) / — / `4/36` (`11.1%`) | **`11/36` (`30.6%`) / `17/36` (`47.2%`) / `18/36` (`50.0%`)** | **`+38.9 pp` (`4.50×` at T3)** |
| | Turn-1 -> Turn-3 Functionally Correct | `3/36` -> `6/36` (`16.7%`) | **`15/36` -> `22/36` (`61.1%`, `2.22×` geomean)** | **`+44.4 pp` (`3.67×`)** |
| **`cpu-xray` Multi-Language** (`12` tasks across C11, Safe Rust, C++20, Zig `0.17.1`, Python) | Turn-1 -> Turn-2 Verified Fast (ABBA cycle timing) | `4/12` (`33.3%`) -> `6/12` (`50.0%`) | **`7/12` (`58.3%`) -> `9/12` (`75.0%`, `13.15×` geomean)** | **`+25.0 pp` (`3/4` every suite)** |
| **`panel11` General Retention** (`11` general coding & anti-stall tasks) | Pass Rate / Incomplete / Total Tokens | `8/11` (`72.7%`) / `1` inc / `32,045` tok | **`9/11` (`81.8%`) / `0` inc / `27,351` tok** | **`+1` gain, `0` losses, `-14.6%` tok** |

### Production Serving & Validation Guardrails
1. **Preserve `CED` (`946 B/tok`) on `128 GiB` M1 Ultra (`Apple7`):**
   Serve exported `T=1` `--control` bundles via `sushi --serve --model <pack> --loop <export_dir> --loop-depth 1 --memory-budget-gb 101 --ssd-prefetch 0` (`101,390 MB <= 101,926 MB` `vm.user_wire_limit`, `167/256` wired expert slots/layer, `0.0 MB` unwired, `108.0 tok/s` Turn-2 prefill, `10.81 tok/s` decode). Avoid `--prefix-cache-mem` on `DeepSeek-V4.1`, which disables `CED` (`946 B/tok -> 4,730 B/tok` full 40-layer KV) and drops 2-turn throughput to `0.74×` (`6.92 tok/s`) under Palindromic ABBA verification.
2. **Recurrent MoE Router-Drift Telemetry (`deepseek_loops.py` + `PersistentStems`):**
   On looped runs (`T >= 2`), `deepseek_loops.py` passes `router_out` into `loop_sft.val_nll_multi` (backed by `p0_route_<L>` `int16` entries persisted inside `PersistentStems` `first.safetensors`) and logs `router` (`jaccard_vs_p0`, `load_entropy_norm`, `top_k_expert_share`, `weight_entropy_norm`) plus `router_warnings` on every validation event to catch expert-routing shift or mode collapse above `L20`.
3. **Adversarial Non-Benchmark Shape Canaries (`mlx-stq-trainer/tools/xray_canary_gate.py`):**
   Pair Palindromic ABBA timing with prime, sub-SIMD, unaligned-row-stride (`(5, 131)`), above-benchmark (`4099`), high-dynamic-range (`950.0` `fp16`-overflow), and 256-byte-aligned head/tail OOB guard-band canaries so speedups cannot game fixed benchmark grid dimensions.

---

## 4. Published General Reasoning & Coding Recurrent Release (`Looped-DeepSeek-V4.1-Flash-1214`)

Trained in `180` full-horizon steps (`5.5 hours` on 128 GB M5 Max, `524` `1×`-unique leak-free B20 traces, `0/524` 13-gram overlap across `383` eval items) with `7-site r=24` (`wo_a`-free) LoRAs across `L24–35` core + `L36–39` coda, differentiable train-time `LoopCD` (`ω=0.30`), `<think>`-only Phase-Gating (`FAST_T1` post-`</think>`), and a `10.5 KB` `L35` halting head (`0.925` pass-to-pass MoE top-6 expert Jaccard):

- **Weights & Hopper/Blackwell/SM121 `vllm_loop_next` Plugin:** [`sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214)
- **Blog Write-Up & Charts:** [`docs/blog/03-looped-deepseek-v41-1214.md`](blog/03-looped-deepseek-v41-1214.md) (`355/383` [`92.69%`] Looped `T=2+PG` vs `342/383` [`89.30%`, `-15.7%` tok] Unlooped `T=1` w/ Same Adapter vs `352/383` [`91.91%` fair / `349` strict, `-1.0%` tok] Stock `1214` @ uniform `64K`, including `19/19` [`100%`] on `Agentic19` and `23/26` [`88.5%`, `-21.1%` tok] on local M5 Max `STQ-2.7bpw` `panel26`).
- **Benchmark JSON Receipts:** [`docs/benchmarks/looped_deepseek_1214/`](benchmarks/looped_deepseek_1214/).
