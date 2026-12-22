# Mac Studio (`128+ GiB`) Cross-Model Same-Benchmark Completion Runbook (`xray_comparative_v1`)

Use this runbook on **Mac Studio (`192.168.68.104`)** (or from a local driver session once Mac Studio's active job finishes) so **all three model families (`DeepSeek-V4.1-Flash-1214`, `Mistral 5 Nano / NemoChonk-95B-A7B`, and `Inkling-2-Mini / Qwen4-35B-A3B`)** have **100% complete, uncontended scores on the exact same benchmark suites**.

---

## 1. Current Cross-Model Coverage Matrix (What Exists vs. What Mac Studio Fills)

| Shared Benchmark Suite | `DeepSeek-V4.1-Flash-1214` (Stock `T=1` & `+ XRay-T1` `step-000048`) | `Mistral 5 Nano` (Stock & `+ LayerStream K=57` `step-000210`) | `Inkling-2-Mini (3p)` / `Qwen4-35B-A3B` (Stock & `+ RFT/Loop`) |
| :--- | :---: | :---: | :---: |
| **1. `val_m3_36`** (`36` Metal-3 GPU kernels, 3-turn `metal-xray` AIR repair) | **DONE** (`11.1% → 50.0%` T3, `1.15× → 1.63×` net) | **RUN ON STUDIO** (Stock & Folded `step-000210`) | **RUN ON STUDIO** (Stock `3p+LoopCD` & `mini-rft-3p-skip0`) |
| **2. `cpu_xray_holdout_12`** (`12` CPU tasks: C11, Safe Rust, C++20, Zig `0.17.1`, Python; 2-turn PMU ABBA) | **DONE** (`50.0% → 75.0%` T2, `5.59× → 6.90×` net, `13.15×` gm) | **RUN ON STUDIO** (Stock & Folded `step-000210`) | **RUN ON STUDIO** (`Qwen4-35B-A3B` Stock / `Inkling-2-Mini`) |
| **3. `panel11`** (`11` general coding & anti-stall retention tasks) | **DONE** (`72.7% → 81.8%`, `-14.6%` tokens) | **RUN ON STUDIO** (Stock & Folded `step-000210`) | **RUN ON STUDIO** (`Qwen4-35B-A3B` / `Inkling-2-Mini`) |
| **4. `kbench dev40`** (`40` Metal-3 GPU kernels, `>= 1.1463×` M2 Max / calibrated Studio margin) | Stock `1017` **DONE** (`32.5%`); **RUN `1214` Stock & `+ XRay-T1` ON STUDIO** | **RUNNING NOW ON M2 MAX** (`PID 70724`: `Step-210` + `Stock`) | **DONE** (Stock `20%` OFF / `40%` LoopCD / `62.5%` `k=4`+repair; RFT `35%`) |
| **5. `C1–M3` 5-Task CPU+Metal ABBA** (`eval_headless_ab.py`: C11, Rust, 2× Metal, 3-Op `S=1` Fusion) | **RUN `1214` Stock & `+ XRay-T1` ON STUDIO** | **DONE** (Stock `1.54×` → `Step-210` **`3.86×` net**, `5/5` fast) | `Qwen4-35B` Stock **DONE** (`1.68×` raw / `2.83×` XRay) |

---

## 2. Exact Checkpoints & Serving Flags for All 3 Models on Mac Studio

> **Critical Co-Residency Rule:** Never run hardware timing (`metal-xray`, `eval_kbench.py score`, or `cpu-xray` PMU ABBA) while `sushi --serve` is resident on the same Mac. Either run `--phase generate` first, stop `sushi`, and then run `--phase benchmark` / `score`, or generate on Mac Studio (`192.168.68.104`) and score on an idle worker Mac (`192.168.70.210`).

### A. `Mistral 5 Nano` (`NemoChonk-Nano-95B-A7B`) — Stock & Fine-Tuned (`Step 210` Folded Pack)
1. **Sync the 3.9 GB modified shard (`consolidated-00001.safetensors`) from M2 Max (`Jason-M2-MacBook`) to Mac Studio** (shards `00002..00031` symlink directly to stock `beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi`):
   ```bash
   # Pull base pack once on Mac Studio if not already present (~49 GB, 100% RAM-resident):
   sushi pull beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi

   # Copy the Step-210 folded shard + metadata from M2 Max:
   mkdir -p ~/mistral5_s210_folded
   for f in ~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi/consolidated-*.safetensors \
            ~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi/tekken.json; do
     ln -sf "$f" ~/mistral5_s210_folded/
   done
   rm -f ~/mistral5_s210_folded/consolidated-00001.safetensors
   rsync -a /Users/jasontitus/experiments/nemochonk-xray-eval/runs/mistral5_nano_xray_m2max_v1/exported_adapters/sushi_folded_pack/{consolidated-00001.safetensors,consolidated.safetensors.index.json,params.json} ~/mistral5_s210_folded/
   ```
   *(Note: portable MLX/Sushi LoRA adapters are also saved at `/Users/jasontitus/experiments/nemochonk-xray-eval/runs/mistral5_nano_xray_m2max_v1/exported_adapters/{mlx_adapter,sushi_adapter,peft}`.)*

2. **Serve `Mistral 5 Nano` (`Stock` or `~/mistral5_s210_folded`) on `Sushi v1.11.1`**:
   - **Important `Sushi v1.11.1` Guardrails Discovered on M2 Max:**
     - Always pass `--prefix-cache-disk 0` when switching between Stock and Fine-Tuned packs so SSD prefix-cache entries do not cross-contaminate weights.
     - Pass `--no-mtp` (or always include `"reasoning_effort": "high", "reasoning_budget_tokens": 2048` on every request): `Sushi v1.11.1`'s MTP head throws `[scheduler] a row decode tick failed: InvalidMistral5Input` on Mistral 5 when `reasoning_effort="low"` is sent without `reasoning_budget_tokens`.
     - Supported `reasoning_effort` values on Mistral 5 are `"low" | "high" | "max"` (`"medium"` returns `HTTP 400`); use `"high"` with `"reasoning_budget_tokens": 2048` (or `3584` to match `v2_rbudget3584`).
   ```bash
   sushi --serve \
     --model ~/mistral5_s210_folded \
     --port 18421 --no-vision --no-mtp --ctx-size 49152 \
     --prefill-chunk-max 8192 --prefix-cache-disk 0 --gpu-warm-secs 0 --no-update-check
   ```

### B. `DeepSeek-V4.1-Flash-1214` — Stock (`--no-loop`) & Fine-Tuned (`XRay-T1` `step-000048`)
```bash
# Adapter already staged on M2 Max at:
# /Users/jasontitus/experiments/nemochonk-xray-eval/fixtures/deepseek_1214_xray_t1_adapter
# (or pull directly: hf download sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi --local-dir ~/DeepSeek-1214-XRay-T1)

# Fine-Tuned (T=1, "control": true):
sushi --serve \
  --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw \
  --loop ~/DeepSeek-1214-XRay-T1 --loop-depth 1 \
  --port 18421 --memory-budget-gb 101 --ssd-prefetch 0 \
  --no-vision --no-mtp --prefix-cache-disk 0 --no-update-check

# Stock (T=1): replace `--loop ... --loop-depth 1` with `--no-loop`
```

### C. `Inkling-2-Mini (3p)` / `Qwen4-35B-A3B`
- For `Qwen4-35B-A3B` on `Sushi`:
  ```bash
  sushi --serve \
    --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw \
    --port 18421 --no-vision --ctx-size 49152 --prefix-cache-disk 0 --no-update-check
  ```
- For `Inkling-2-Mini (3p + LoopCD w=0.5)` & `mini-rft-3p-skip0`: use the existing `varloop` / `with_passes.py` harness in `/Users/jasontitus/experiments/inkling-adaptive-loop` (`thinkingmachines/Inkling-2-Mini` and `sliderforthewin/inkling-2-mini-metal-loop-r{4,5,6}` are cached in `~/.cache/huggingface/hub`).

---

## 3. Exact Tasks to Execute on Mac Studio

1. **Run `Mistral 5 Nano` (`Stock` + `~/mistral5_s210_folded`) & `Qwen4-35B-A3B` / `Inkling` on Mac Studio's 3 Sealed Suites (`/Users/jasontitus/xray-1214-t1`)**:
   - `runs/week-loop/splits/val_m3_36.jsonl` (3-turn `metal-xray` AIR repair, scored uncontended with `strict_fast_threshold_x = 1.1093` or Studio-calibrated margin)
   - `val_holdout_{c11,rust_cpp20,zig_python}.jsonl` (`12` tasks, 2-turn `cpu-xray` PMU ABBA under `v2_rbudget3584`)
   - `eval_gen_vs_baseline_1214.py` (`panel11` general coding & anti-stall retention)
2. **Run `DeepSeek-V4.1-Flash-1214` (`Stock --no-loop` + `XRay-T1 --loop`) on M2 Max's 2 Shared Suites**:
   - **`kbench dev40`** (`40` Metal-3 tasks from `~/kforge-scorer/releases/d2a5b05160ba421a/kbench`, driver in `/Users/jasontitus/experiments/nemochonk-xray-eval/run_shared_kbench_mistral5.py`)
   - **`C1–M3` 5-Task CPU+Metal Suite** (`/Users/jasontitus/experiments/nemochonk-xray-eval/eval_headless_ab.py --phase generate` then stop `sushi` and run `--phase benchmark`)
3. **Export & Regenerate Unified Charts**:
   - Update `deepseek_1214_stock_vs_xray_t1.json`, `mistral_nano_stock_vs_xray.json`, and `inkling_stock_vs_xray.json` in `/Users/jasontitus/experiments/layerstream/docs/benchmarks/xray_comparative/` (including both **`% Verified-Fast`** and **`Net Suite Geomean Speedup ×`** where unsolved tasks = `1.0×`), update `README.md`, and re-run `render_comparative_charts.py` to refresh `assets/chart1_finetuning_lift.png` and `assets/chart2_model_vs_model_and_tunability.png`.
