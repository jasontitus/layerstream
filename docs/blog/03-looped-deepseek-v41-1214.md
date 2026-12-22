# Looped DeepSeek-V4.1-Flash-1214: Beating Both Stock and Unlooped Same-Adapter T=1 Under a Uniform 64K Window

Three weeks ago I published [**Looped DeepSeek-V4.1 (`1017`)**](/projects/looped-deepseek-v41-recurrent-depth/), wrapping the 12 middle decoder layers (`L24–35`) of frozen `552B` `DeepSeek-V4.1-Flash-1017` in a tiny `0.006%` recurrent loop adapter. Days later, independent replications of our [**Looped Qwen 4**](/projects/looped-qwen4-controlled-reanalysis/) release by [`@bojieli`](https://github.com/bojieli/looped-qwen-controlled), [`@chenjiel`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/discussions/8), and [`@LiRunGuo`](https://github.com/jasontitus/loopedqwen/issues/7) nailed the two methodological traps that every looped-model claim has to survive:

1. **No short token-cutoff illusions:** If you cap evaluation at `16K` or `32K` tokens, a looped or fine-tuned model that writes slightly briefer `<think>` traces can appear to "beat" stock simply because stock got cut off mid-thought at the token limit. Every arm has to get the **exact same `64K` (`65,536`-token) context ceiling**.
2. **Beat `T=1` on the *exact same fine-tuned adapter*, not just unmodified Stock:** If you attach LoRA adapters inside the looped layers and only compare `Looped (T=2/3 + LoRA)` against `Unmodified Stock (T=1, no LoRA)`, critics rightly ask: *"Did looping actually help, or did the extra fine-tuned LoRA parameters do all the work?"* To prove recurrence itself is carrying the gain, the looped model must beat **both** unmodified `Stock T=1` **and** **`Unlooped T=1` running the exact same fine-tuned adapter weights** (`DSV41_LOOP_CONTROL_T1=1`).

Meanwhile, DeepSeek released the stronger **`DeepSeek-V4.1-Flash-1214`** checkpoint (`475 GiB` native FP8 / `beamster` `2.7-bit STQ`), and **[`@0xmagnus`](https://huggingface.co/0xMagnus/Looped-DeepSeek-V4.1-Flash-1214)** built on our `1017` looping stack with three clean speed & architecture upgrades: **`<think>`-only Phase-Gating** (looping only inside `<think>` and dropping straight to 1-pass `FAST_T1` for code, JSON, and tool calls after `</think>`), **removing the slow `attn.wo_a` LoRA site** (keeping fused TileLang/FlashMLA kernels intact while freeing budget for `rank=24` and a 4-layer `L36–39` coda), and adding a **`10.5 KB` `L35` halting head**.

We brought all of those pieces together into [`LayerStream`](https://github.com/jasontitus/layerstream), [`mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer), [`Sushi 1.11.2`](https://github.com/jasontitus/sushi/tree/feat/dsv41-1214-loop-phasegate-halthead), and our Hopper/Blackwell `vllm_loop_next` plugin — adding **differentiable train-time `LoopCD`** (`loop_cd_vjp`), a separate **`entry_b` gradient-clipping & AdamW group**, and **pass-to-pass MoE top-6 router Jaccard telemetry (`0.925` overlap, zero router collapse)** — and trained a **`135 MiB` (`35.4M`-parameter, `0.0064%` of `552B`)** sidecar in **`180` steps (`5.5 hours`) locally on a single 128 GB M5 Max MacBook Pro (`$0` cloud training cost)** on `524` `1×`-unique full-horizon traces (`0/524` 13-gram overlap across all `383` evaluation items).

Then we ran the full **3-way, uniform-`64K` gauntlet** across **`383` cloud Native-FP8 tasks (`6` suites on `4× NVIDIA H200` + DeepInfra FP8)** and **local `2.7-bit STQ` on Apple Silicon**.

[![Looped DeepSeek-V4.1-Flash-1214 Beats Both Stock and Unlooped Same-Adapter T=1](assets/01_hero_dsv41_1214_benchmark.png)](assets/01_hero_dsv41_1214_benchmark.png)

### Headline Results: Better Than Both Stock *and* Unlooped `T=1` With the Same Adapter

- **Beats Unlooped `T=1` With the Exact Same Adapter by `+13` to `+16` net tasks (`+3.39 pp` / `+3.8%` relative pass-rate lift / `-31.7%` error reduction) in `-15.7%` fewer tokens (`2.17M` vs `2.58M`):** Across all `383` Native-FP8 tasks at `64K`, **`Looped T=2 + Phase-Gate` (`355/383`, `92.69%`)** wins **5 of 6 suites** over `T=1` running the exact same 7-site `r=24` adapter (`342/383` fair [`89.30%`] / `339/383` strict [`88.51%`]) — including **`+11` to `+14` tasks (`311/333` vs `300/333`, `-18.5%` tokens)** on the 4-suite public battery (`GPQA Diamond`, `LiveCodeBench 53`, `Olympiad Math 63`, `Agentic19`). Running the recurrently-trained LoRA weights for only 1 pass *hurts* base FP8 (`308 → 300/333`) and causes `+20.9%` extra rambling tokens; turning on Pass 2 + `LoopCD` completes the hidden-state refinement and eliminates a third of all remaining errors.
- **Beats Unmodified Stock `DeepSeek-V4.1-Flash-1214` (`T=1`) by `+3` to `+6` net tasks (`+0.78 pp` to `+1.57 pp` / `-9.7%` to `-17.6%` error reduction) in `-1.0%` fewer tokens under a uniform `64K` cap:** Scores **`355/383` (`92.69%`)** vs Stock's **`352/383` (`91.91%` fair; `349/383` = `91.12%` strict)** across all 6 suites (`311/333` vs `308/333` same-harness / `307/333` `@0xmagnus` unlooped base on the 4-suite battery, `-1.5%` tokens).
- **Perfect `19/19` (`100.0%`) on `Agentic19` multi-turn repository debugging (`+21.05 pp` / `+26.7%` relative lift over *both* baselines):** Both Stock `1214` (`15/19`, `78.95%`) and Unlooped `T=1` w/ Same Adapter (`15/19`, `78.95%`) miss 4 multi-file repo bug-fixes. Turning on the loop solves **all `19/19` (`100%`)** while cutting total tokens **`-33.8%` vs `T=1` Same-Adapter** (`162.6K` vs `245.5K`) and **`-16.8%` vs Stock** (`162.6K` vs `195.3K`), edging past `@0xmagnus`'s 450-step Blackwell v2 (`18/19`) by `+1` task.
- **Lifts `GPQA Diamond` (`n=198` graduate science) to `92.42%` (`183/198`):** Beats `T=1` w/ Same Adapter by **`+6` tasks (`+3.03 pp` / `+3.4%` relative / `-28.6%` errors) in `-17.9%` fewer tokens** (`844.1K` vs `1,028.3K`), and beats `64K` Stock (`182/198`, `+0.51 pp`) and `32K` Stock (`181/198`, `+1.01 pp`).
- **Big wins on `2.7-Bit STQ` local Macs (`5×` Stock on `disc6` Hard, `-30.6%` to `-35.8%` fewer tokens):** On our 128 GB M5 Max MacBook Pro (`Sushi 1.11.2`, `beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw`), looping lifts the 6 hardest diagnostic coding & anti-stall tasks from **`16.7%` (`1/6`) Stock** and **`50.0%` (`3/6`) `T=1` Same-Adapter** to **`83.3%` (`5/6`)** (`+66.7%` relative lift & **`-30.6%` fewer reasoning tokens** vs `T=1` Same-Adapter; `5.0×` pass rate & **`-35.8%` fewer tokens** vs Stock), and lifts full `26`-task `panel26` from `73.1%` (`19/26`) Stock and `76.9%` (`20/26`) `T=1` Same-Adapter to **`88.5%` (`23/26`, `+15.0%` relative vs `T=1`-Adapter / `+21.1%` vs Stock)**!

> **Weights, Code, & Raw Evaluation Receipts (MIT):**
> - **Hugging Face (`135 MiB` `sushi` + `vLLM` Sidecar, `L35` Halting Head, Hopper/Blackwell `vllm_loop_next`, & JSON Receipts):** [`sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214)
> - **Previous `1017` Release & Post:** [`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash) · [**Looped DeepSeek-V4.1 (`1017`) Post**](/projects/looped-deepseek-v41-recurrent-depth/)
> - **Trainer, `LayerStream` Eval Driver, & `Sushi` Branch:** [`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) · [`jasontitus/layerstream`](https://github.com/jasontitus/layerstream) · [`jasontitus/sushi` (`feat/dsv41-1214-loop-phasegate-halthead`)](https://github.com/jasontitus/sushi/tree/feat/dsv41-1214-loop-phasegate-halthead)

---

## 1. Full 3-Way Scorecard: Accuracy Lift (`%`) and Token Change (`%`)

Every cloud benchmark below ran at greedy decoding (`temperature=0.0`) with the **identical `65,536`-token (`64K`) window** across all three arms so no model could win or lose due to an earlier token cutoff:

| Benchmark Suite (`64K` Uniform Ceiling) | Unlooped Stock `1214` (`T=1`) | Unlooped `T=1` (Same Adapter) | **Our Looped (`T=2 + Phase-Gate`)** | **Lift & Token Δ vs. `T=1` Same Adapter** | **Lift & Token Δ vs. Stock `1214`** |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **`GPQA Diamond`** *(198 · Grad Science)* | `91.92%` (`182/198` · `820.0K` tok)\* | `89.39%` (`177/198` · `1,028.3K` tok) | **`92.42%` (`183/198` · `844.1K` tok)** | **`+3.03 pp` (`+3.4%` rel / `-28.6%` err) · `-17.9%` tok** | **`+0.51 pp` (`+1.01 pp` vs 32K) · `+2.9%` tok** |
| **`Agentic19`** *(19 · Multi-Turn Repo)* | `78.95%` (`15/19` · `195.3K` tok) | `78.95%` (`15/19` · `245.5K` tok) | **`100.0%` (`19/19` · `162.6K` tok)** | **`+21.05 pp` (`+26.7%` rel / `-100%` err) · `-33.8%` tok** | **`+21.05 pp` (`+26.7%` rel / `-100%` err) · `-16.8%` tok** |
| **`LiveCodeBench 53`** *(53 · Hard Code)* | `92.45%` (`49/53` · `441.5K` tok)\* | `88.68%` (`47/53` · `604.7K` tok) | **`92.45%` (`49/53` · `439.2K` tok)** | **`+3.77 pp` (`+4.3%` rel / `-33.3%` err) · `-27.4%` tok** | **`0.00 pp` tied (`+3.77 pp` vs Magnus base) · `-0.5%` tok** |
| **`Olympiad Math 63`** *(AIME25 + HMMT26)* | `98.41%` fair (`62/63` · `59` strict · `395.3K`) | `96.83%` fair (`61/63` · `58` strict · `360.1K`) | **`95.24%` (`60/63` · `378.0K` tok)** | `-1.59 pp` fair (**`+3.17 pp` strict**) · `+5.0%` tok | `-3.17 pp` fair (**`+1.59 pp` strict**) · **`-4.4%` tok** |
| **`panel26` Dev** *(26 · Code + Agents)* | `92.31%` (`24/26` · `172.6K` tok) | `88.46%` (`23/26` · `172.1K` tok) | **`92.31%` (`24/26` · `170.7K`–`195.2K`)\*\*** | **`+3.85 pp` (`+4.3%` rel / `-33.3%` err) · `-0.8%` tok\*\*** | **`0.00 pp` tied @ 64K** *(**`+7.69 pp` & `-20.6%` tok @ 16K**)* |
| **`blind_lcb24`** *(24 · Unseen Contest)* | `83.33%` (`20/24` · `172.7K` tok) | `79.17%` (`19/24` · `167.2K` tok) | **`83.33%` (`20/24` · `155.3K` tok)** | **`+4.17 pp` (`+5.3%` rel / `-20.0%` err) · `-7.1%` tok** | **`0.00 pp` tied @ 64K · `-10.1%` tok** *(`-15.7%` w/ `T=3+Halt`)* |
| **Public 4-Suite Total (`n = 333`)** | `92.49%` (`308/333` · `1,852.1K` tok)\* | `90.09%` (`300/333` · `297` strict · `2,238.6K`) | **`93.39%` (`311/333` · `1,823.9K` tok)** | **`+3.30 pp` (`+3.7%` rel / `-33.3%` err) · `-18.5%` tok** | **`+0.90 pp` (`+3` tasks; `+4` vs Magnus base) · `-1.5%` tok** |
| **All 6 FP8 Suites (`n = 383`)** | `91.91%` (`352/383` · `349` strict · `2,197.4K`) | `89.30%` (`342/383` · `339` strict · `2,577.9K`) | **`92.69%` (`355/383` · `2,174.4K` tok)** | **`+3.39 pp` (`+3.8%` rel / `-31.7%` err) · `-15.7%` tok** | **`+0.78 pp` fair / `+1.57 pp` strict (`+3`–`+6` tasks) · `-1.0%` tok** |

*\*Reference comparison with [`@0xmagnus`'s published `Looped-DeepSeek-V4.1-Flash-1214` v2](https://huggingface.co/0xMagnus/Looped-DeepSeek-V4.1-Flash-1214) (`450` steps / `26.5h` on RTX PRO 6000 Blackwell over a refusal-ablated `1214` base): `@0xmagnus`'s unlooped base scored `307/333` (`GPQA 181/198` @ 32K, `LCB53 47/53`, `Olympiad 61/63`, `Agentic19 18/19`) and his `v2 + HALT_TAU=0.50` scored `314/333` (`GPQA 185/198`, `LCB53 50/53`, `Olympiad 61/63`, `Agentic19 18/19`). On `Olympiad Math 63`, "fair" strips trailing `\approx ...` decimal annotations inside `\boxed{...}` identically across all arms (`Stock: 62/63`, `T=1-Adapter: 61/63`, `Looped: 60/63`), while "strict" grades exact closed-form `\boxed{}` expressions (`Stock: 59/63`, `T=1-Adapter: 58/63`, `Looped: 60/63`).*
*\*\*On `panel26` @ 64K, both `Looped T=2+PG` (`24/26`, `195.2K` tok) and `Looped T=3+PG+Halt0.50` (`24/26`, `170.7K` tok, `-0.8%` vs `T=1`-Adapter and `-1.1%` vs Stock) score `24/26`.*

### Local Apple Silicon `2.7-Bit STQ` (`Sushi 1.11.2` on 128 GB M5 Max)

| Local Mac Benchmark (`STQ-2.7bpw`) | Unlooped Stock `1214` (`T=1`) | Unlooped `T=1` (Same Adapter) | **Our Looped (`T=2 + Phase-Gate`)** | **Lift & Token Δ vs. `T=1` Same Adapter** | **Lift & Token Δ vs. Stock `1214`** |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **`disc6` Hardest Diagnostic Split** | `16.67%` (`1/6` · `65.7K` rtok) | `50.00%` (`3/6` · `60.8K` rtok) | **`83.33%` (`5/6` · `42.1K` rtok)** | **`+33.33 pp` (`+66.7%` rel) · `-30.6%` tok** | **`+66.67 pp` (`5.0×` pass rate) · `-35.8%` tok** |
| **`panel26` Full Dev Suite** *(26 tasks)* | `73.08%` (`19/26` · `144.3K` tok) | `76.92%` (`20/26` · `141.5K` tok) | **`88.46%` (`23/26` · `111.7K` tok)** | **`+11.54 pp` (`+15.0%` rel / `-50%` err) · `-21.1%` tok** | **`+15.38 pp` (`+21.1%` rel / `-57%` err) · `-22.6%` tok** |

---

## 2. Why "Isn't It Just the LoRA?" Fails Here — and When Looping Helps Most

[![Pure Recurrence Lift, Token Savings, and Architecture](assets/02_recurrence_lift_and_token_efficiency.png)](assets/02_recurrence_lift_and_token_efficiency.png)

Look closely at what happened when we forced **`Unlooped T=1` on the exact same fine-tuned adapter** (`DSV41_LOOP_CONTROL_T1=1`, running `core` `L24–35` LoRAs once + `coda` `L36–39` LoRAs once, bypassing the recurrent `WorkspaceEntry` gate and Pass 2):

1. **Without the second recurrent pass, the fine-tuned LoRAs *drop* Native-FP8 accuracy (`308/333 → 300/333`) and bloat token count by `+20.9%` (`1.85M → 2.24M` tokens).** On `LiveCodeBench 53`, `T=1` w/ Same Adapter spun all the way to `65,017` and `64,600` tokens and failed on AtCoder `abc388_e` and `arc196_d` — two problems that `Looped T=2+PG` solved cleanly in **`1,222`** and **`33,939`** tokens. Why? Because during recurrent training with differentiable `LoopCD`, the core (`L24–35`) and coda (`L36–39`) LoRAs co-adapt specifically to set up and read out a **two-pass refinement trajectory (`s_1 + ω(s_1 − s_0)`)**. Cutting off Pass 2 leaves the hidden state mid-rotation, causing the model to second-guess itself for hundreds of thousands of extra tokens (`1,028.3K` vs `844.1K` on `GPQA`; `604.7K` vs `439.2K` on `LCB53`; `245.5K` vs `162.6K` on `Agentic19`).
2. **Where looping wins on `64K` full-precision `475 GiB` FP8 vs. where `64K` chains of thought catch up:**
   - **Multi-turn repository engineering (`Agentic19`: `19/19` [100%] vs `15/19`, `+26.7%` lift, `-16.8%` to `-33.8%` tokens) and graduate science (`GPQA Diamond`: `183/198` vs `177/198` `T=1`-Adapter / `182/198` Stock):** Across 8-turn tool-use loops (`read_file`, `search_code`, `edit_file`, `run_tests`), writing a 40,000-token monologue on Turn 2 doesn't fix a misdiagnosed state invariant — sharper per-token latent representations inside `<think>` prevent bad edits before they happen.
   - **Single-turn competition coding (`LCB53`, `panel26`, `blind_lcb24`):** Under a **`16K` token budget**, Looped `T=2+PG` beats Stock **`22/26` vs `20/26` (`+7.7 pp` / `+10.0%` relative, `-20.6%` tokens)** because it reaches the right algorithm sooner. When you lift the cap to **`64K`** on unquantized `475 GiB` FP8, Stock `1214` catches up to a tie (`49/53`, `24/26`, `20/24`) by spending `26K–49K` tokens searching in text — **while still trailing Looped on `Agentic19` and `GPQA`, and while `T=1` Same-Adapter trails Looped on all three coding suites (`47/53`, `23/26`, `19/24`)**.
   - **Low-bit `2.7-bpw STQ` local Mac inference (`5/6` vs `3/6` vs `1/6`, and `23/26` vs `20/26` vs `19/26`):** Just as we saw on `1.75-bit` `1017`, quantization noise on a `552B` MoE compounds over `15,000+`-token derivations. A second pass through `L24–35` with `LoopCD (ω=0.30)` acts as an error-correcting latent step that text-space rambling cannot replicate.

---

## 3. What Changed From Our `1017` Adapter to `1214` (and How It Trained in `5.5h` on One Mac)

In our [**previous `1017` post**](/projects/looped-deepseek-v41-recurrent-depth/), our roadmap listed four open items: `STQ-2.7bpw` Apple Silicon evaluation, `GPQA Diamond`, `AIME 2025 / 2026`, and adaptive phase routing (`direct → T=1, reasoning → T=2/3`). This `1214` release delivers all four, combining `@0xmagnus`'s inference-speed insights with three training & runtime upgrades of our own:

1. **`<think>`-Only Phase-Gating (`FAST_T1` Post-`</think>`) Across Both `Sushi` and Hopper/Blackwell `vLLM`:**
   - Recurrent passes (`T=2` or `T=3` + `LoopCD ω=0.30`) run **only** while the model is thinking inside `<think> ... </think>`. The instant token `128822` (`</think>`) is emitted, the engine switches immediately to single-pass `FAST_T1` (while mirroring Pass-0 `128`-token SWA KV slots into skipped pass caches so multi-turn prefix caching stays 100% valid).
   - Because `@0xmagnus`'s `vllm_loop_next` release only wired `PhaseGateTracker`, `lora_addmm_masked`, `halt_head`, and `DualDepthCudaGraphDispatcher` on `SM121` DGX Spark TileLang, we ported all four hooks onto Hopper/Blackwell (`SM90` H200 / `SM100` B200) `DeepseekV41ModelState` + `ModelCudaGraphManager` (shipped in [`vllm_loop_next/`](https://github.com/jasontitus/mlx-stq-trainer/tree/main/vllm_loop_next)) and into [`Sushi 1.11.2`](https://github.com/jasontitus/sushi/tree/feat/dsv41-1214-loop-phasegate-halthead).
2. **Dropping `attn.wo_a` (`7-Site r=24` Core + 4-Layer `L36–39` Coda):**
   - Attaching a LoRA to `attn.wo_a` forces an unquantized materialization round-trip on every decode step. Dropping `wo_a` (adapting the 7 fast sites: `wq_a`, `wq_b`, `wkv`, `wo_b`, and shared-expert `w1`, `w2`, `w3` at `rank=24, α=48`) keeps `wo_a` fused while expanding coda capacity across `L36–39`.
3. **Differentiable Train-Time `LoopCD` (`loop_cd_vjp`) + Separate `entry_b` Optimizer Group + MoE Router Telemetry:**
   - In `1017`, `LoopCD` (`s_curr + ω(s_curr − s_prev)`) was only applied at inference time. Adding a custom MLX vector-Jacobian product (`loop_cd_vjp`) in [`mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) trains the `L24–35` core and `L36–39` coda *directly through* the contrastive `ω=0.30` combination (`rolling 25-step CE dropped -22.3%, 0.3371 → 0.2619`).
   - Because the `15,360` routed MoE experts and their router gates (`gate_w`) inside `L24–35` stay 100% frozen while attention + shared-expert LoRAs rotate the hidden state, a fair question is whether Pass 2 causes MoE expert selection to drift or collapse. Logging per-pass top-6 expert overlap confirmed **`Jaccard(picks_{p=0}, picks_{p=1}) = 0.925`** with flat router entropy (`ΔH < 0.0002` nats) across all `180` steps.
   - Using `LayerStream`'s cached `L20` boundary activations (`10 GB` stem cache) + `h128_affine2_128` streamed MoE banks (`82.3 GB` peak unified memory), all `180` full-horizon steps trained in **`5.5 hours` on a single 128 GB M5 Max MacBook Pro**.

---

## 4. Run It Yourself (Apple Silicon `Sushi` or NVIDIA Hopper/Blackwell `vLLM`)

### Option 1: Apple Silicon Mac (`128 GB+` Unified Memory · `Sushi` + `STQ-2.7bpw`)

If you already pulled `beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw` (for example from our [`cpu-xray`](/projects/optimizing-code-with-cpu-xray/) guide), **`0 GB` of base weights are re-downloaded** — you only pull the `135 MiB` sidecar:

```bash
# 1. Pull base 2.7-bit STQ model (skipped automatically if already in ~/.sushi/models)
sushi pull beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw

# 2. Download the 135 MiB Looped 1214 sidecar
hf download sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214 \
  --local-dir ~/.sushi/adapters/Looped-DeepSeek-V4.1-Flash-1214

# 3. Serve at T=2 + LoopCD (0.30) + <think>-only Phase-Gating
SUSHI_LOOP_PHASE_GATE=1 sushi serve \
  --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw \
  --loop ~/.sushi/adapters/Looped-DeepSeek-V4.1-Flash-1214 \
  --loop-depth 2 \
  --loop-cd-omega 0.30
```

*(Want dynamic 3-pass early-exit halting as well? Build [`jasontitus/sushi` branch `feat/dsv41-1214-loop-phasegate-halthead`](https://github.com/jasontitus/sushi/tree/feat/dsv41-1214-loop-phasegate-halthead) and add `SUSHI_LOOP_HALT_TAU=0.50 --loop-depth 3`.)*

### Option 2: NVIDIA Hopper / Blackwell GPUs (`4× H200` / `4× B200` `TP=4` or `8× H100` `TP=8` via `vLLM`)

> **Important:** `wo_a_groups == 8`, so `--tensor-parallel-size` must divide `8` (`TP=4` or `TP=8`, never `TP=6`).

```bash
# Install the Hopper/Blackwell + SM121 dsv41_loop plugin shipped inside the adapter repo
hf download sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214 --local-dir /workspace/adapters/looped_1214
pip install --no-build-isolation --no-deps /workspace/adapters/looped_1214/vllm_loop_next

export VLLM_PLUGINS=dsv41_loop
export VLLM_USE_RUST_FRONTEND=1
export VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION=1
export VLLM_LATE_ADMISSION_LAYER=-1
export DSV41_LOOP_DIR=/workspace/adapters/looped_1214
export DSV41_LOOP_DEPTH=2
export DSV41_LOOP_CD_OMEGA=0.30
export DSV41_LOOP_CD_REF=prev
export DSV41_LOOP_PHASE_GATE=1
export DSV41_LOOP_WO_B_FOLD=1
export DSV41_LOOP_DYNAMIC_DEPTH=1

vllm serve deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --tensor-parallel-size 4 \
  --language-model-only \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v41 \
  --kv-cache-dtype fp8_ds_mla \
  --engram-config '{"cpu_offload":true}' \
  --max-model-len 65536 \
  --no-swa-bounded-replay \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

With `DSV41_LOOP_DYNAMIC_DEPTH=1`, a single warm `vLLM` server can also switch between `loop_depth: 1` (bit-exact Stock `T=1`), `loop_depth: 2` (`T=2 + Phase-Gate`), and `loop_depth: 3` (`T=3 + Phase-Gate + HALT_TAU=0.50`) per request via `vllm_xargs` with zero server restart.

---

### Credits & Acknowledgements

Huge thanks to **[`@0xmagnus`](https://x.com/0xmagnus)** ([`0xMagnus/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/0xMagnus/Looped-DeepSeek-V4.1-Flash-1214)) for pioneering `<think>`-only Phase-Gating, the `wo_a`-free 7-site `r=24` + `L36–39` coda layout, and the `L35` halting head on `1214` (and for open-sourcing his `vllm_loop_next` runtime under MIT); **[`@bojieli`](https://github.com/bojieli/looped-qwen-controlled)**, **[`@chenjiel`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/discussions/8)**, **[`@LiRunGuo`](https://github.com/jasontitus/loopedqwen/issues/7)**, **[`@TDI782476773395`](https://x.com/TDI782476773395)**, and **[`@Daniel00Higgins`](https://x.com/Daniel00Higgins)** for the controlled-evaluation critiques that drove our uniform `64K` + same-adapter `T=1` protocol; **[`@beamivalice`](https://github.com/beamivalice)** for [`Sushi`](https://github.com/beamivalice/sushi) and Apple's **LoopCD** ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)); and **`beamster`** for the `DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw` quantization pack.
