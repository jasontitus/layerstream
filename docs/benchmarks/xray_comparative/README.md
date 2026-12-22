# Cross-Model X-Ray Comparative Benchmark Registry (`xray_comparative_v1`)

> [!TIP]
> **Which Local Model & Adapter Should You Run? (Pure Wall-Clock Benchmarks vs. Unmodified Stock Models)**
> - **#1 All-Around 5-Language CPU + GPU Optimizer (`128 GB+` Mac or `4× H200` `vLLM`):** **`DeepSeek-V4.1-Flash-1214 + XRay-T1` + `cpu-xray` / `metal-xray`** — **`75.0%` (`9/12`) faster on 5-language CPU code** (`C11`, `Safe Rust`, `C++20`, `Zig`, `Python` on idle 64 GB M2 Max; **`11.9×` wall-clock geomean** across 9 wins, e.g., `8.2×` Zig, `7.0×` & `5.0×` C `-O2`, `1.9×` Safe Rust `--release`, vs. `33.3%` 1-try / `50.0%` Turn-2 for unmodified **Stock DeepSeek-V4.1-Flash-1214 Cloud FP8**) AND **`72.5%` (`29/40`, `9.8×` median GPU wall-clock speedup)** on `kbench dev40` Metal shaders via zero-shot transfer to full `475 GiB` FP8 `vLLM` (`dsv41_loop`, vs. `50.0%` Matched Stock `T=1`).
> - **#1 Pure-Metal GPU Shader Optimizer (`32 GB+` Mac):** **`Inkling-2-Mini (26.4B total / 3.4B active MoE, 18.6 GB)` + `metal-xray optimize --k 12`** — **`80.0%` (`32/40`) verified-fast** (`95.0%` compile, **`6.4×` 40-shader GPU wall-clock geomean** on 38-core M2 Max GPU; `28 tok/s` on 32 GB M1 Pro, `42–58 tok/s` on 64 GB M2 Max, `84–96 tok/s` on M4 Max).
> - **#1 Interactive `64 GB` Single-Mac Full-Stack Agent (100% RAM-Resident):** **`Mistral 5 Nano (95B-A7B) + XRay Step-210`** (`47.5 GiB` resident, `41–55 tok/s` on 64 GB M2 Max; **`5.1×` Safe Rust `--release` wall-clock speedup** vs. `1.1×` Stock, **`9.5×–10.0×` C `-O2` wall-clock speedup**, **`57.5%` (`23/40`, `5.9×` median GPU wall-clock speedup)** on `kbench dev40` Metal shaders).

## Published Adapters, One-Line Installers, & Blog Writeups

- **Blog Post 1 (CPU Code Optimization):** <https://blog.tiltastech.com/projects/optimizing-code-with-cpu-xray/>
- **Blog Post 2 (Apple Silicon Metal Kernels):** <https://blog.tiltastech.com/projects/optimizing-metal-kernels-with-metal-xray/>

| Target Hardware | Recommended Stack & Published Hugging Face Adapter | One-Line Full-Stack Install (`Sushi` / `MLX` + X-Ray + Weights) |
| :--- | :--- | :--- |
| **`64 GB+` Mac** *(CPU + Metal)* | [`sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi`](https://huggingface.co/sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi) (`47.5 GiB` resident, `41–55 tok/s` on 64 GB M2 Max) | `curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh \| bash -s -- --with-mistral` |
| **`32 GB+` Mac** *(Metal GPU)* | [`sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit`](https://huggingface.co/sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit) (`26.4B-A3.4B` MoE, `18.6 GB` quantized checkpoint) | `curl -fsSL https://raw.githubusercontent.com/jasontitus/metal-xray/main/install.sh \| bash -s -- --with-inkling` |
| **`128 GB+` Mac** *(5-Lang CPU + Metal)* | [`sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi`](https://huggingface.co/sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi) (`Stage-1` root + `stage3_elite/`, `STQ 2.7 bpw` `T=1`) | `curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh \| bash -s -- --with-deepseek` |

Shared, git-trackable benchmark directory for comparing **Stock vs. Fine-Tuned** hardware-optimization performance across:
1. **Inkling-2-Mini (`26.4B-A3.4B`, `3p` Looped) & Qwen4-35B-A3B** (Stock vs. RFT / KL-GRPO / `LoopCD` / Best-of-`k=1..12` ABBA Ranking) — **Complete**
2. **DeepSeek-V4.1-Flash-1214** (Unmodified Stock Cloud FP8 & `STQ 2.7 bpw` `T=1` vs. `DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi` `step-000048` Stage-1 & `stage3_step-000072` Stage-3 Elite) — **Complete**
3. **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`)** (Stock vs. LayerStream `K=57` `step-000060` & `step-000210` X-Ray Fine-Tuned on 64 GB Apple M2 Max) — **Complete**

![CPU Wall-Clock Speedups](../../blog/assets/cpu_optimization_benefits.png)

![Metal GPU Wall-Clock Speedups](../../blog/assets/metal_kernel_optimization_benefits.png)

![Chart 1: Optimization Win Rates and Per-Model Speedups](assets/draft_chart1_optimization_speedups.png)

![Chart 2: Hardware Selection Guide and Architecture Fine-Tuning Lift](assets/draft_chart2_hardware_guide_and_tunability.png)

![Chart 3: Detailed 4-Panel Engineering Forensics](assets/draft_chart3_detailed_breakdown.png)

![Chart 4: Empirical k=1..12 Win-Rate and Speedup Scaling Curves](assets/draft_chart4_k12_scaling_curve.png)

---

## 1. Directory Layout & Canonical Schema

Each model family emits a normalized `<model_family>_stock_vs_xray*.json` at this root (`docs/benchmarks/xray_comparative/`) and places raw per-task `.jsonl` / `.json` hardware receipts in `<model_family>/`:

```text
docs/benchmarks/xray_comparative/
├── README.md
├── assets/
│   ├── chart1_finetuning_lift.png                   # Baseline -> Fine-Tuned optimization lift
│   └── chart2_model_vs_model_and_tunability.png     # 3-model ceiling vs. tunability & local speed
├── deepseek_1214_stock_vs_xray_t1.json              # Normalized xray_comparative_v1 summary (DeepSeek-1214 T=1)
├── deepseek_1214/                                   # Per-task & per-turn raw hardware receipts
│   ├── FINAL_BENCHMARK_REPORT_1214_XRAY_T1.json
│   ├── cpu_xray_12_stock_vs_ft_step000048.json
│   ├── panel11_stock_vs_ft_step000048.json
│   ├── val_m3_36_stock_turn1.jsonl .. turn3.jsonl
│   └── val_m3_36_ft_step000048_turn1.jsonl .. turn3.jsonl
├── inkling_stock_vs_xray.json                       # Normalized xray_comparative_v1 summary (Inkling-2-Mini 3p / Qwen4-35B)
├── inkling/
│   ├── pilot_v3_summary.json
│   └── headless_benchmarked_qwen4_35b.json
├── mistral_nano_stock_vs_xray.json                  # Normalized xray_comparative_v1 summary (Mistral 5 Nano 95B-A7B)
└── mistral_nano/
    ├── per_task_headless_stock_vs_s60_vs_s210.jsonl
    ├── headless_benchmarked_mistral_nano.json
    ├── headless_benchmarked_mistral_nano_finetuned.json
    ├── headless_benchmarked_mistral_nano_step210.json
    ├── uncontended_cpu_agent_confirm.json
    ├── uncontended_metal_agent_pick.json
    ├── b74e654_m2_resume_verification.json
    └── metal_xray_m2_resume_verification.json
```

*(Mirrored DeepSeek-1214 summary also written to `/Users/jasontitus/experiments/mlx-stq-trainer/docs/results/deepseek-1214-xray-t1-stock-vs-ft.json`.)*

---

## 2. Unified 3-Model Stock-vs-Fine-Tuned Comparative Table

| Model Family | Fine-Tune Recipe & Local Hardware Cost | Benchmark Suite | Stock Baseline | Fine-Tuned (`LayerStream` / `RFT`) | Fine-Tuning Lift & Key Takeaway |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **`DeepSeek-V4.1-Flash-1214`**<br>(`STQ 2.7 bpw` Local & `FP8` Cloud `T=1`) | LayerStream `b20` + `mlx-stq-trainer --control` (`L24–37` rank-16, `~31.5M` params, `48` steps Stage-1 + `72` steps Stage-3 Elite; M1 Ultra decode `8.6–9.6 tok/s`) | **`val_m3_36` Metal-3 GPU** (`36` tasks, 3-turn `metal-xray` AIR repair on idle M4 Pro, `>=1.1093×` wall) | T1: `2/36` (`5.6%`)<br>T3: `4/36` (`11.1%`)<br>Correct: `6/36` (`16.7%`) | **T1: `11/36` (`30.6%`)**<br>**T3: `18/36` (`50.0%`) Stage-1**<br>**`29/40` (`72.5%`, `9.8×` med wall) Stage-3 FP8 `dev40`** | **`+38.9 pp` (`4.50×`)** local T3 verified-fast; **`50.0% → 72.5%` (`+22.5 pp`)** zero-shot on `4× H200` `vLLM` FP8 |
| | | **`cpu-xray` 5-Lang Holdout** (`12` tasks: C11/Rust/C++20/Zig/Py, 2-turn ABBA on idle 64 GB M2 Max vs. **Stock Cloud FP8**) | T1: `4/12` (`33.3%`)<br>T2: `6/12` (`50.0%`) | **T1: `7/12` (`58.3%`)**<br>**T2: `9/12` (`75.0%`, `11.9×` wall gm / `13.15×` cycle gm)** | **`+25.0 pp` vs. Stock Cloud FP8** (`8.2×` Zig, `7.0×` & `5.0×` C `-O2`, `1.9×` Safe Rust; Rust/C++ `1/4 → 3/4`) |
| | | **`panel11` General & Anti-Stall** (`11` tasks) | `8/11` (`72.7%`), `1` stall, `32,045` tok | **`9/11` (`81.8%`), `0` stalls, `27,351` tok** | **`+9.1 pp`** (`+1` gain, `0` losses, **`-14.6%` tokens**) |
| **`Mistral 5 Nano`**<br>(`NemoChonk-95B-A7B`, `T=1`, Hybrid Mamba-2 + DSA + 512-MoE) | LayerStream MLX `K=57` FP8 `.lscache` + Metal-XRay fused GDP/CE/MXFP4 kernels (`L57–69` rank-16, `6.25M` params, `210` steps @ **`~148 s/step`**, **`24.37 GiB` peak RAM** on 64 GB M2 Max; decode **`40.7–55.2 tok/s`** MTP) | **Held-Out 24-Task X-Ray Val NLL** (`248,791` sup tokens) | `0.530411` (`ppl 1.700`) | **`0.503353`** (`step 180` best, `ppl 1.654`) | **`-5.10%` NLL** (`0` swap, `44%` faster step time) |
| | | **`C1` C11 `-O2`, `C2` Safe Rust `--release`, & `logproc` CLI** (Idle 64 GB M2 Max Wall-Clock ABBA) | `C1` raw: `7.59×` wall (`xray`: FAIL)<br>`C2` raw: `1.10×` wall (`xray`: `0.76×`) | **`C1`: `8.81×` raw / `9.98×` `cpu-xray` wall**<br>**`C2`: `5.13×` Safe Rust wall**<br>**`logproc` CLI: `9.51×` wall** (`500.5 → 52.6 ms`) | **`4.7×` Safe Rust wall-time jump** (`1.10× → 5.13×`); fixed `C1` `cpu-xray` compile slip (`0× → 9.98×` wall) |
| | | **`kbench dev40` & `M1–M3` Metal GPU** (Uncontended 64 GB M2 Max 38-Core GPU Wall-Clock ABBA) | `M1`: FAIL raw / `101.8×` `xray`<br>`M2`: FAIL raw / `1.48×` `xray`<br>`M3` fused: `0.41×` raw / `4.25×` `xray` | **`dev40`: `23/40` (`57.5%`, `5.9×` med wall)**<br>**`M1` raw: `3.61×`**, **`M2` `xray`: `1.80×`**<br>**`M3` fused raw: `2.59×`** (`grid=[32,1,1]`) | Baked 38-core M2 Max `S=1` parallel-expert dispatch (`0.41× → 2.59×`) directly into raw weights; **`57.5%`** on `dev40` |
| **`Inkling-2-Mini`**<br>(`26.4B-A3.4B` MoE, `18.6 GB`, `3p` Looped + `LoopCD`) & **`Qwen4-35B-A3B`** | Cloud A100 on-policy RFT / KL-GRPO (`--lora-skip-pass0`) + Inference-Time `metal-xray optimize --k 12` ABBA Ranking (`32 GB+` Mac) | **`kbench dev40` Metal-3 GPU** (`40` tasks on M2 Max 38-core GPU, `>=1.1463×` wall) — **Uncontrasted `3p OFF`** | `8/40` (`20.0%`, `11` comp) | **`14/40` (`35.0%`, `22` comp)** (`mini-rft-3p-skip0`) | **`+15.0 pp` (`1.75×`)** uncontrasted `pass@1` at `1.0×` inference FLOPs |
| | | **`kbench dev40` Metal-3 GPU** — **`LoopCD (w=0.5)` & `metal-xray` Best-of-`k=1..12` Scaling** | **`16/40` (`40.0%`)** `LoopCD` `k=1`<br>**`24/40` (`60.0%`)** `k=4`<br>**`28/40` (`70.0%`)** `k=8`<br>**`32/40` (`80.0%`, `6.4×` 40-task wall gm)** `k=12` | `13/40` (`32.5%`) RFT + `LoopCD` `k=1` | **Highest pure-Metal ceiling (`80.0%` faster, `6.4×` 40-shader wall-clock geomean at `k=12`)**; runs on `32 GB+` Macs (`18.6 GB` weights) |
| | | **`Qwen4-35B-A3B` Stock `C1–M3`** (M2 Max ABBA) | `C1` `xray`: **`13.38×`** (`C2` Rust: FAIL)<br>`M1` raw: `3.94×`, `M3` raw: `3.44×` | — | Strong C1 NEON & raw M1/M3, `0/2` on Rust `C2` & `M2` transpose |

---

## 3. Synthesis: Which Model Optimizes Best vs. Which Fine-Tunes Best?

1. **Best Out-of-the-Box Metal Kernel Specialist:** **`Inkling-2-Mini (3p)`**
   - `100%` of its compiled+correct `dev40` kernels are already verified-fast (`~4.0–4.2x` median speedup), hitting **`40.0%` single-call (`LoopCD`)** and **`62.5%` with static `xcrun metal` `k=4` + 1-turn MSL diagnostic repair** (vs. `32.5%` / `45.0%` for stock `DeepSeek-V4.1-Flash-1017` on the identical `dev40` panel).
   - However, it is the **hardest to improve beyond its `LoopCD` baseline via adapter fine-tuning**: even tiny `r=4` KL-regularized LoRA updates shift `3p` away from `1p`, degrading `1.5*z_3 - 0.5*z_1` contrastive cancellation (`40.0% → 30.0–32.5%`).
2. **Most Fine-Tunable Multi-Turn Optimizer (Highest `Δ pp` Breadth):** **`DeepSeek-V4.1-Flash-1214 (T=1)`**
   - As a non-looped `T=1` MoE without `LoopCD` coupling, LayerStream `b20` + `--control` (`48` steps on on-policy X-Ray repair traces) delivered **`+38.9 pp` (`11.1% → 50.0%`, `4.50x`)** on 36 Metal-3 kernels and **`+25.0 pp` (`50.0% → 75.0%`, `13.15x` geomean)** across 12 multi-language CPU tasks (`C11`, `Rust`, `C++20`, `Zig`, `Python`), while *reducing* reasoning token bloat by `-14.6%` on `panel11`.
3. **Best Single-Machine 64 GB Apple Silicon Optimizer & Raw-Weight Learner:** **`Mistral 5 Nano (NemoChonk-95B-A7B, T=1)`**
   - Fits **100% RAM-resident (`47.5 GiB` RSS)** on a 64 GB M2 Max and decodes at **`40.7–55.2 tok/s`** (`~5x` faster than streamed `DeepSeek-1214`'s `~9.1 tok/s`), while fine-tuning locally in **`24.37 GiB` peak unified memory** at **`~148 s/step`** (`2.1x` faster per step).
   - LayerStream `K=57` fine-tuning (`210` steps, `6.25M` LoRA params) dramatically upgraded raw single-shot weights: **Rust `C2` jumped `4.78x` (`1.10x → 5.26x`)**, **`M1` RMSNorm flipped `FAIL → 3.61x`**, **`M2` transpose climbed `1.48x → 1.64x → 1.80x`**, and **`M3` 3-kernel `S=1` router fusion flipped from a `0.41x` 1-threadgroup regression to a `2.59x` 32-threadgroup speedup** without needing the `metal-xray` guardrail prompt.
