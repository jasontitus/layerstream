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
