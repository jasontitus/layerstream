# Heterogeneous Apple Silicon Training Acceleration (`Metal-XRay` + `CPU-XRay` + `ANE`)

Empirical design, hardware benchmark receipts (`Apple M5 Max`, `128 GB`, `macOS 26C62`), and fleet rollout guide for `layerstream` and `mlx-stq-trainer` (`exl3_mlx`) across **M5 Max (`Apple10`)** and **Mac Studio M1 Ultra (`Apple7`)**.

---

## 1. Architecture Summary Across Four Compute Blocks

1. **Metal GPU (`exl3_mlx/metal_xray_kernels.py` + `exl3_mlx/stq_metal_xray.py`):**
   - **Dense STQ Trunk (`EXL3_METAL_XRAY_FAST=1`):** 1-simdgroup register `simd_shuffle_xor` FWHT-128 (`0 B` static TG SRAM, `1024` max threads/TG) + mixed `fp32 X @ fp16 W -> fp32 Y` `simdgroup_float8x8` MMA (`5,248 B < 8 KiB` TG SRAM) + analytic `@mx.custom_function` VJP (`1.494x` trunk speedup).
   - **H128-QMM Routed MoE (`EXL3_METAL_XRAY_QMM_HAD=1`):** Fuses `x_c[tok_of]` token gather, L2-cached expert-indexed `suh_{1,3}[sorted_e]` lookup, dual 7-stage register `simd_shuffle_xor` FWHT-128, and output cast into `qmm_tok_had128_dual_in` (`pso_max_threads_per_tg = 1024`, `pso_static_tg_bytes = 0`), paired with deterministic zero-atomic `inv_order` reduction VJP `qmm_had128_dual_in_bwd` and adjoint `qmm_had128_single_{in,out}`. Eliminates 12 dense `128x128` `@ _h128` GEMMs and 12 `[C*K, D]` scale-gather buffers per MoE chunk while upgrading Hadamard precision from MLX Metal's `1.87e-3` TF32 truncation to **`4.77e-7` true 24-bit IEEE-754 FP32** (matching Sushi's inference butterfly).
2. **CPU NEON + C Counting-Sort + Zero-Wired Prefetch (`layerstream/cpu_accel/` + `exl3_mlx/cpu_fastpath.py`):**
   - **`.lscache` Direct-to-BF16 NEON Codec + 1-Slot Async Prefetcher (`LAYERSTREAM_NEON_CODEC=1`, `LAYERSTREAM_PREFETCH_CACHE=1`, `LAYERSTREAM_CPU_OPTIM=1`):** Unpacks `int4` (`vzip_u8`) and `fp8` `.lscache` boundary activations directly in Arm64 NEON registers to `uint16` BF16 (`0-bit-diff` IEEE-754 RNE, `0 B` transient `float32` heap bounce buffer), overlapped 1 slot ahead of GPU compute.
   - **Zero-`udiv` C `O(N + E)` Counting-Sort MoE Router (`EXL3_FAST_ROUTING=1`):** Single-pass L1d stack counting sort (`ls_moe_counting_sort_prep_i32` & `ls_moe_expert_slots_i32`), removing `~960` GPU `mx.argsort` dispatches and lazy `Slice` stalls per step (`0-bit-diff` vs stable `argsort`).
   - **Zero-Wired-VRAM Page-Cache Warmer (`EXL3_QMM_PREFETCH=1`):** Warms upcoming `DiskStreamedQMMBank` `.safetensors` shards into clean OS page cache (`POSIX_MADV_WILLNEED`, `0 B` wired Metal VRAM, gated on `< 1 us` Mach `host_statistics64` `available_gb >= 14.0`).
3. **CPU Matrix Engines — Arm SME2 / Apple AMX (`EXL3_CPU_LORA_DW`, opt-in):**
   - Sharded single-threaded `BLASSetThreading(1u)` `cblas_sgemm` outer-product accumulator (`ls_cblas_lora_dw_accum`), dispatching automatically to **Arm SME2 (`FMOPA`)** on M4/M5 and **Apple AMX** on M1–M3 without `-mcpu=+sme2` `SIGILL` hazards.
4. **Apple Neural Engine (`layerstream/ane/` + `exl3_mlx/ane_teacher.py`, opt-in):**
   - Direct `_ANEInMemoryModel` + 64B-aligned `IOSurface` `MILBlob` v2 `1x1 conv` (`FP16` and `W8` `constexpr_affine_dequantize`), sharded across isolated worker processes (`<= 72` compiles/worker) with parent-lifeline pipes, Cauchy-Schwarz overflow-proof scaling, and Canary Top-128 aligned KLD verification (`EXL3_ANE_ASYNC_TEACHER` / `ane_rollout.json` and `LAYERSTREAM_ANE_HEAD`).

---

## 2. Measured Hardware Benchmark Receipts (`Apple M5 Max`, `128 GB`)

### 2.1 `cpu-xray` (`HEAD @ c2352de`) Memory Hierarchy & 5-Round A/A-Controlled PMU ABBA

- **M5 Max Cache Ladder (`cpu-xray host-status --mem-probe`):**
  - `16–128 KB` (Super-core L1D): **`1.31 ns/load` (`6.01 cycles`)**
  - `256–512 KB` (16 MB Super-core L2): **`3.23–3.30 ns/load` (`14.9–15.1 cycles`)**
  - `4–8 MB` (L2): **`8.06–8.79 ns/load` (`37.0–39.1 cycles`)**
  - `32 MB` (64 MB SLC / LPDDR5X, `92.1 GB/s` 1-core stream): **`32.04 ns/load` (`147.3 cycles`, `7.16x` MLP-8 speedup)**

| Kernel Mode (`c_xray_bench.c`) | Baseline Median | Candidate Median | Wall Speedup | Cycle Ratio | Insn Ratio (`Cand/Base`) | IPC (`Base -> Cand`) | `cpu-xray` Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `moe_router` (`4,800` `[1024, 6]` chunks, `E=384`, zero-`udiv`) | `2,390.74 ms` | **`45.50 ms`** | **`52.54x`** | **`54.13x`** | `0.0546x` (`-94.5%`) | `1.532 -> 4.534` | `VERIFIED_FASTER` |
| `codec_int4` (`[512, 4, 5120]` × 16, GCD NEON `vzip_u8`) | `117.04 ms` | **`51.05 ms`** | **`2.29x`** | **`1.39x`** | `0.3948x` (`-60.5%`) | `5.930 -> 3.259` | `VERIFIED_FASTER` |
| `codec_int4_1t` (`262,080` elems × 320, 1-thread L2 NEON) | `38.82 ms` | **`22.11 ms`** | **`1.76x`** | **`1.78x`** | `0.3376x` (`-66.2%`) | `8.364 -> 5.036` | `VERIFIED_FASTER` |
| `codec_fp8` (`[512, 4, 5120]` × 16, GCD NEON vs C `-O3`) | `72.21 ms` | **`49.94 ms`** | **`1.45x`** | `0.93x` | `0.9950x` | `3.414 -> 3.175` | Multi-thread wall win |
| `lora_dw` (`60` `[1024, 2048, r=16]` calls, SME2 `FMOPA`) | `360.95 ms` | **`20.83 ms`** | **`17.33x`** | **`18.26x`** | `0.0133x` (`-98.7%`) | `6.085 -> 1.475` | `17.3x` C kernel (`20.8 ms` near spawn floor) |

### 2.2 End-to-End Hardware Palindromic ABBA (`M5 Max`, Quiet `load1 = 1.69`, Exclusive `gpu-lock.sh`)

| End-to-End Workload | Baseline Median | Candidate Median | Speedup | Delta | Production Decision |
| --- | --- | --- | --- | --- | --- |
| **LayerStream `.lscache` (`int4` `[1024, 4, 2048]` × 6 rows) + NEON Codec + 1-Slot Prefetch + `CPU_OPTIM`** | `87.54 ms` | **`19.58 ms`** | **`4.471x`** | **`-67.96 ms/step` (`-77.6%`)** | **ENABLED** (`LAYERSTREAM_NEON_CODEC=1`, `LAYERSTREAM_PREFETCH_CACHE=1`, `LAYERSTREAM_CPU_OPTIM=1`) |
| **Real DeepSeek-1214 Layer 24 (`2x1536`, `h128_affine2_128`, rank-16 LoRA): `+ EXL3_METAL_XRAY_QMM_HAD=1`** | `1,389.13 ms` | **`1,339.99 ms`** | **`1.0367x`** | **`-49.14 ms/layer`** (`0` route flips, `4.77e-7` FP32 FWHT) | **ENABLED** on M5 Max & Mac Studio |
| **Real DeepSeek-1214 Layer 24: `+ EXL3_FAST_ROUTING=1`** | `1,431.16 ms` | **`1,425.82 ms`** | **`1.0037x`** | **`-5.34 ms/layer`** (`0`-bit-diff exact) | **ENABLED** on M5 Max & Mac Studio |
| **Real DeepSeek-1214 Layer 24: Combined (`QMM_HAD + FAST_ROUTING + SME2_DW`)** | `1,400.03 ms` | **`1,349.66 ms`** | **`1.0373x`** | **`-50.38 ms/layer`** (`0` route flips) | Enable `QMM_HAD + FAST_ROUTING`; keep `SME2_DW` **OFF** at `r=16` |
| **Real DeepSeek-1214 Layer 24: `+ EXL3_CPU_LORA_DW=1` alone (`r=16`)** | `1,418.21 ms` | `1,422.53 ms` | `0.9970x` | `+4.33 ms/layer` (Metal GPU faster than NumPy view handoff at `r=16`) | **DEFAULT OFF** (opt-in for `r >= 64`) |
| **Physical 16c ANE `FP16` Vocab Head (`32,768 × 5,120 × 512`)** | `~2–3 ms` (40c Metal GPU BF16) | `126.25 ms` (`8/8` ANE hw tiles, `0.000000` KLD) | `~0.02x` vs M5 GPU | M5 Max GPU is ~40x faster than 16c ANE on dense BF16 GEMM | **DEFAULT OFF** (opt-in sidecar via `ane_rollout.json`) |

---

## 3. Fleet Rollout: M5 Max vs. Mac Studio (`M1 Ultra`)

Use `EXL3_AUTO_ACCEL=1` (implemented in `exl3_mlx.apple_silicon_profile` and wired into both `tools/loop_sft_train.py` and `tools/r0_train.py`) to auto-configure each machine:

| Setting | `M5 Max` (`128 GB`, `Apple10`, `3x SME2`, `16c ANE`) | `Mac Studio M1 Ultra` (`192/512 GB`, `Apple7`, `4x AMX`, `32c ANE`) |
| --- | --- | --- |
| `EXL3_METAL_XRAY_FAST` | `1` | `1` |
| `EXL3_METAL_XRAY_QMM_HAD` | `1` (`pso_max_threads_per_tg=1024`, `0 B` TG SRAM) | `1` (`0 B` TG SRAM fits `Apple7` fixed register/SRAM partitions) |
| `EXL3_FAST_ROUTING` | `1` (local `-arch arm64` `.dylib`) | `1` (local `-arch arm64` `.dylib`, zero `FEAT_SME2` `SIGILL`) |
| `EXL3_QMM_MOE` | `h128_affine2_128` (20-layer B20) / `h128_affine3` (4-layer) | `h128_affine3` |
| `EXL3_QMM_ALL_LAYERS` | `0` (pins 12 core layers, streams 8 non-core) | `1` (pins all 20 layers in Unified Memory) |
| `EXL3_QMM_OFFLOAD_NONCORE` | `1` | `0` |
| `EXL3_QMM_PREFETCH` | `1` (zero-wired page-cache lookahead) | `0` (all banks RAM-pinned) |
| `MLX_METAL_GPU_ARCH` | Auto (`applegpu_g17s`) | **Unset / Auto (`applegpu_g13d`)** — auto-stripped if `g16/g17` leaked |

### Swapping In on Mac Studio (`M1 Ultra`)

```bash
git -C ~/experiments/layerstream pull
git -C ~/experiments/mlx-stq-trainer pull
~/experiments/layerstream/.venv/bin/python ~/experiments/mlx-stq-trainer/tools/studio_accel_check.py
# At next checkpoint boundary, resume with EXL3_AUTO_ACCEL=1:
EXL3_AUTO_ACCEL=1 tools/with_gpu_lock.sh studio-train -- python tools/loop_sft_train.py ... --resume <ckpt_dir>
```
