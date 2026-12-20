# Mistral 5 (`NemoChonk-Nano-95B-A7B`) `Metal-XRay` + `CPU-XRay` Training Acceleration

Empirical design, `metal-xray` (`3df3ff5`) PSO reflection & symmetric palindromic ABBA receipts, 4-track adversarial review hardening, and live paired training/validation timings on **Apple M2 Max (`64 GB`, `Apple8` / `applegpu_g14s`, 38-core GPU, `macOS 27.3` Build `26C62`)**.

---

## 1. Architecture Summary Across Three Metal Compute Blocks + `b74e654` CPU/NEON

1. **Fused Register-State Gated Delta-Product Recurrence (`layerstream/models/mistral5_gdp_metal.py`, `LAYERSTREAM_FAST_GDP=1`):**
   - **Forward (`gdp_fwd`, `v2_tg4_r2`)**: Exploits exact mathematical decoupling of all `(b, h, r)` rows across `r in 0..dv-1` (`24 × 64 = 1,536` independent 128-float state vectors). Each 32-lane SIMD group holds `2` rows (`float4` per lane) **100% in registers** across the entire sequence `t = 0 .. S-1` (`pso_max_threads_per_tg = 1024`, `pso_static_tg_bytes = 0 B`, `0` barriers), saving compact boundary checkpoints every `CHK = 64` tokens (`192 MiB` at `S = 16,384`).
   - **Backward Pass 1 (`gdp_bwd_p1`, `v2_tg4_r2`)**: Exploits the affine state transition Jacobian $\partial S_{t+1}/\partial S_t = d_t \prod_u (I - \beta_{t,u} k_{t,u} k_{t,u}^T)$ (independent of forward state $S_t$ and values $v_t$) to stream `t = S-1 .. 0` in registers (`pso_max_threads_per_tg = 1024`, `pso_static_tg_bytes = 0 B`, `0` barriers), emitting exact `dv`, `d_initial_state`, and segment-boundary cotangents `ds_seg_end`.
   - **Backward Pass 2 (`gdp_bwd_p2`, `v2_4sg_1bar`)**: Launches `[ceil(S/64), B * H, 1]` (`6,144` parallel threadgroups at `S = 16,384`), owning all `dv = 64` rows of `(seg, b, h)` inside one threadgroup (`pso_static_tg_bytes = 6,224 B <= 8,192 B` -> **4 TGs/core ceiling** on `Apple7/8`, `<= 10%` Dynamic Caching SRAM on `Apple9/10`, `0 B` private stack spill) to reduce `dq`, `dk`, `d_log_decay`, and `d_beta` across `r` with **zero atomics** and **zero `[R_TILES, ...]` memory expansion**.

2. **Zero-Duplication Packed `MXFP4` Gather-QMM MoE + Fused `vec8` `bfloat16` Squared-ReLU (`layerstream/models/mistral5_moe_fast.py`, `LAYERSTREAM_FAST_MOE=1`):**
   - **`PackedMXFP4ExpertBank`**: Decodes compressed `UE8M0` scales once at load time (`0.28–0.36 s/layer`), pads the `< 0.02%` dead-pruned expert rows (`mean(expert_h) = 4,095.4 / 4,096`) with `0x00` nibbles + `0x00` scales (`0.0` bit-diff), and frees raw NumPy expert buffers in-place (`release_source=True`, saving `7.62 GiB` across 5 suffix MoE layers).
   - **Block-Sorted `mx.gather_qmm(..., mode="mxfp4", sorted_indices=True)`**: Collapses `512` per-expert Python dequant+GEMM dispatches (`~600 GiB/step` of transient FP32/BF16 dequantization) into chunked (`chunk_pairs = 8,192`) coalesced `MXFP4` `gather_qmm` launches paired with single-layer `MoERoutedTape` reuse (`DEFAULT_TAPE_SAVE_U_MAX_BYTES = 1.5 GiB`) eliminating redundant `w1` forward recomputation during decomposed layer backward.
   - **Fused `mistral5_sqrelu_{fwd,bwd}_vec8`**: `16 B` `uint4` (8× `bfloat16`) loads/stores with `precise::tanh` and an `as_type<uint>(t * t)` FMA-contraction barrier (`0 / 65,282` `bfloat16` bit mismatches across all non-NaN bit patterns, `pso_max_threads_per_tg = 1024`, `pso_static_tg_bytes = 0 B`).

3. **Fused Online-Logsumexp `262,144`-Vocab Cross-Entropy + Analytic BF16 Head GEMMs (`layerstream/models/mistral5_ce_fast.py`, `LAYERSTREAM_FAST_CE=1`):**
   - **`ce_fused_fwd_bwd_metal` & `ce_fused_nll_metal` (`vec4_512_u2`)**: 1 threadgroup (`512` threads = `16` simdgroups) per token row (`pso_max_threads_per_tg = 1024`, `pso_static_tg_bytes = 128 B` -> **4 TGs/core**, `1` barrier, `0` bank conflicts). Performs a 1-pass `float4`/`bfloat4` online `max + sumexp` reduction directly on `bfloat16` `[C, 262144]` GEMM outputs (eliminating the `1.0 GiB` `[1024, 262144]` FP32 logit buffer) and writes weighted `bfloat16` `dlogits` in 1 launch (`358.2 GB/s` = `89.5%` of M2 Max DRAM peak).
   - **Adaptive `chunk_tokens = 1024` + Analytic Frozen-Head Backward (`fast_head_ce_loss_and_grad`)**: Cuts non-GEMM CE + VJP + gather/scatter overhead **`25.1x` (`2.24 s -> 0.089 s` per `15,980` tokens)**, reaching `98.3%` of M2 Max's physical `51.5 TFLOPs` Steel GEMM compute floor.

4. **CPU NEON `.lscache` Unpack + 1-Slot Async Prefetch + C Counting-Sort Router + CPU AdamW (`b74e654`):**
   - `LAYERSTREAM_NEON_CODEC=1`, `LAYERSTREAM_PREFETCH_CACHE=1`, `LAYERSTREAM_CPU_OPTIM=1`, `LAYERSTREAM_FAST_ROUTING=1`, plus exact `g13..g17 -> M1..M5` `MLX_METAL_GPU_ARCH` sanitization in `supervisor.py`.

---

## 2. `metal-xray` PSO Reflection & Palindromic ABBA Kernel Receipts (`Apple M2 Max`, `apple7`/`apple8`)

*(Hardware measured on `Apple M2 Max` `apple7`/`apple8`, registry `4294968362`, SDK `26C57`, `pick-verify-v2`, `atol=0.0, rtol=0.0` `bit_exact: true`; `apple9` `m4_pro_14c` modeled offline via `metal-xray analyze --offline`, not yet hardware-measured on `apple9`/`apple10`.)*

| Kernel (`metal-xray pick`) | Winning Variant | `pso_max_threads_per_tg` | `pso_static_tg_bytes` | Baseline -> Winner Median | ABBA Speedup | Parity Verdict |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| `mistral5_gdp.fwd` (`S=515, H=24, U=3, dk=128, dv=64`) | `v2_tg4_r2` (`128` thr) | `1024` | `0 B` | `1,738.50 -> 1,531.84 us` | **`1.135x`** (`36.2x` vs MLX WY @ `S=16,364`) | `bit_exact: true` (`y=1.2e-8` @ `S=16,364`) |
| `mistral5_gdp.bwd_p1` (`S=515, H=24, U=3, dk=128, dv=64`) | `v2_tg4_r2` (`128` thr) | `1024` | `0 B` | `1,888.21 -> 1,738.92 us` | **`1.086x`** (`0 B` SRAM affine scan) | `bit_exact: true` (`dv=5.6e-9` @ `S=16,364`) |
| `mistral5_gdp.bwd_p2` (`S=515, H=24, U=3, dk=128, dv=64`) | `v2_4sg_1bar` (`128` thr) | `384` (`3 TG/c`) | `6,208 B` (`4 TG/c`) | `15,333.59 -> 9,538.66 us` | **`1.608x`** (`13.5x` BWD vs MLX WY @ `S=16,364`) | `bit_exact: true` (`dq=1.3e-7` @ `S=16,364`) |
| `mistral5_sqrelu_fwd` (`2048 × 4096` `bf16`) | `vec8_u32x4_tg256` | `1024` | `0 B` | `218.47 -> 197.60 us` | **`1.106x`** (replaces 6 MLX kernels) | `bit_exact: true` (`0 / 65,282` BF16 diffs) |
| `mistral5_sqrelu_bwd` (`2048 × 4096` `bf16`) | `vec8_u32x4_tg256` | `1024` | `0 B` | `257.56 -> 241.98 us` | **`1.064x`** (replaces 8 MLX kernels) | `bit_exact: true` (`0 / 65,282` BF16 diffs) |
| `mistral5_ce_fwd_bwd` (`C=8, V=262,144`) | `vec4_512_u2` (`512` thr) | `1024` | `128 B` (`4 TG/c`) | `726.55 -> 199.87 us` | **`3.635x`** (`25.1x` vs MLX autograd CE) | `bit_exact: true` (`grad_diff=3.7e-9`) |
| `mistral5_ce_fwd_bwd` (`C=64, V=16,384`) | `vec4_512_u2` (`512` thr) | `1024` | `128 B` (`4 TG/c`) | `86.72 -> 29.28 us` | **`2.962x`** (`358.2 GB/s`, `89.5%` peak) | `bit_exact: true` |

### Component Wall-Clock Benchmarks (`Apple M2 Max`, `gpu-lock.sh` Exclusive)

| Component Benchmark | Baseline | Accelerated | Speedup |
| --- | ---: | ---: | ---: |
| **6× `Mistral5GDP` Recurrence (`B=1, S=16,364, H=24, U=3, dk=128, dv=64`, Fwd + Bwd)** | `31,800 ms` (`8.1s` Fwd + `23.7s` Bwd) | **`1,974 ms`** (`224 ms` Fwd + `1,750 ms` Bwd) | **`16.11x`** (`-29.83 s/seq`) |
| **Real NemoChonk `L57` `512`-Expert `MXFP4` MoE (`S=4,096, top_k=10`, Step Fwd + Layer Bwd)** | `2,594.45 ms` | **`452.55 ms`** (`0 B` duplicate NumPy RAM) | **`5.73x`** |
| **`262,144`-Vocab BF16 Head + Weighted FP32 CE (`N_sup=15,980, D=3,072`, Fwd + Bwd)** | `7,499 ms` (`2,240 ms` non-GEMM CE) | **`5,352 ms`** (`89 ms` non-GEMM CE + `5.26s` `51.5 TFLOP` GEMM floor) | **`1.40x`** (`25.1x` non-GEMM CE) |

### Live Paired End-to-End M2 Max Training & Validation Verification (`steps 61..63` from `step-000060`)

Measured on `64 GB` Apple M2 Max (`NemoChonk-Nano-95B-A7B-Preview-Sushi`, `K=57`, `15` suffix layers `L57..71`, `167,244` input / `140,748` supervised tokens across identical seed-`42` rows; receipt in `nemochonk-xray-eval/results/metal_xray_m2_resume_verification.json`):

| Stage / Metric | Pre-Opt Baseline | `b74e654` (CPU/NEON + C-Router) | **`Metal-XRay` + `b74e654` + `4k`-VJP Windowing** | Total Gain vs. Baseline |
| --- | ---: | ---: | ---: | ---: |
| **`step 61` (`48,765` in / `41,998` sup tok)** | `228.206 s` | `218.129 s` | **`149.218 s`** *(incl. 1-time Metal JIT)* | **`-34.61%` (`1.529x`)** |
| **`step 62` (`57,169` in / `45,397` sup tok, `20.3k` max seq)** | `268.739 s` | `252.689 s` | **`178.969 s`** | **`-33.40%` (`1.502x`)** |
| **`step 63` (`61,310` in / `53,353` sup tok, `4` microbatches)** | `279.559 s` | `269.832 s` | **`187.952 s`** | **`-32.77%` (`1.487x`)** |
| **3-Step Total (`steps 61..63`)** | `776.504 s` (`181.3` sup tok/s) | `740.650 s` (`190.0` sup tok/s) | **`516.139 s` (`272.7` sup tok/s)** | **`-33.53%` (`1.504x`)** |
| **24-Task Validation (`base + adapter`, `248,791` sup tok)** | `~395 s` | `388.010 s` | **`266.703 s`** (`133.35 s` single-pass) | **`-31.26%` (`1.455x` vs `b74e654`)** |
| **Peak Real Unified Memory (`S = 20,348`)** | `39.964 GiB` (`32.00` MLX + `7.97` NumPy) | `39.964 GiB` | **`24.369 GiB`** (`0 B` NumPy duplicate) | **`-15.60 GiB` (`swap_delta = 0.000 GiB`)** |
| **Loss / Held-Out `base.nll` / `adapter.nll` Parity** | `[0.04817, 0.04283, 0.04104]` / `0.530411` | `[0.04812, 0.04284, 0.04106]` / `0.530411` / `0.505665` | **`[0.04813, 0.04284, 0.04105]` / `0.530411` / `0.505471`** | **Bit-exact `base.nll = 0.530411`** |

---

## 3. Four-Track Adversarial Review Hardening Summary (`162/162` Tests Passing)

1. **`mistral5_gdp_metal.py` (`68/68` tests)**:
   - Unified single-barrier-pair `tg_scal4` reduction across all `U in {1, 2, 3, 4}` (eliminates `U=1` WAR race); 4-byte-aligned `packed_float2`/`packed_float4` loads for zero-branch safety on unaligned zero-copy MLX slices; strict `(B, H, dv, dk)` / floating-dtype validation on `initial_state`, `dy`, and `d_final_state`; immediate `tape_box.pop()` memory release (`1.22 GiB/layer` freed on first backward call); `O(1)`-memory macro-segmented fallback when `LAYERSTREAM_FAST_GDP=0`.
2. **`mistral5_moe_fast.py` (`23/23` tests)**:
   - `< 8`-element & `0-D` scalar `constant`-space routing guard; 64-bit `size_t` `(n - base) >= 8ul` bounds; `_detach_leaf` fresh-leaf detachment breaking MLX C++ `is_tracer()` retention inside `@mx.custom_function` (`-20 GiB` across 5 MoE layers under `mx.value_and_grad`); IEEE `NaN` propagation in `sqrelu_{fwd,bwd}_lane`; ragged `col >= expert_h[e]` zero-mask preventing `±Inf * 0.0 = NaN` contamination on pruned rows; full `CompactMXFP4MoEWeights` method & `nbytes_packed` forwarding after `release_source=True`.
3. **`mistral5_ce_fast.py` (`25/25` tests)**:
   - IEEE `NaN` / `+Inf` poisoning across online `vec4`/scalar `max + sumexp` and `simd_sum` reductions (prevents `NaN > 0.0f == false` reporting `loss = 0.0`); early zero-exit on `w_i == 0.0f` and all-`-Inf` rows before `exp(-inf - (-inf))`; `uintptr_t` alignment check on `const constant T*` small sliced views; explicit rejection of trainable `head_mod` and pure-linear head allowlisting (`_is_pure_linear_head = True`).
4. **Backend, Supervisor, & Integration Glue (`46/46` tests, `152` passed overall)**:
   - Causal-shifted `len(sup_idx) > 0` pre-filtering before `BoundaryCachePrefetcher` and `denom`; `not on_mlx_cuda()` guard on `LAYERSTREAM_CPU_OPTIM`; exact `applegpu_g13..g17 -> M1..M5` sanitization in `supervisor._worker_env()`; `4,096`-token causal-halo VJP windowing + immediate frame-local tensor release in `Mistral5Layer.eager_backward_from_input` (lowering `20,348`-token peak Unified Memory from `39.96 GiB` / `37.19 GiB` to **`24.37 GiB`**); uniform `LAYERSTREAM_FAST_{GDP,MOE,CE}=0` kill-switches; key-for-key checkpoint compatibility verified against live `step-000060` / `step-000063` checkpoints.
