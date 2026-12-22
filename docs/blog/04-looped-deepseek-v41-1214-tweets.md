# Public Release & X / Twitter Launch Thread — Looped DeepSeek-V4.1-Flash-1214

> **All 383 cloud Native-FP8 tasks evaluated under an identical `64K` (`65,536`-token) window across Unlooped Stock `1214`, Unlooped `T=1` w/ the Exact Same Adapter, and Looped `T=2 + <think> Phase-Gate`.**
> - **Blog Post:** https://blog.tiltastech.com/projects/looped-deepseek-v41-1214-recurrent-depth/
> - **Previous `1017` Post:** https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/
> - **Hugging Face Adapter & `vLLM` Plugin (MIT):** https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214
> - **Code (`LayerStream`, `mlx-stq-trainer`, `Sushi`):** https://github.com/jasontitus/layerstream · https://github.com/jasontitus/mlx-stq-trainer

---

## 1. X / Twitter Launch Thread (Long-Form / X Premium · Paired With 16:9 Cards)

### Tweet 1 (Hook + `docs/blog/assets/tweet_card_01_dsv41_1214_hero.png`)
Three weeks after our Looped DeepSeek-V4.1 (`1017`) post, we trained a new recurrent loop adapter for **DeepSeek-V4.1-Flash-1214** locally on one M5 Max MacBook Pro in **5.5 hours** — and gave every baseline the exact same **64K** token window.

Across **383 cloud tasks**, **Looped 1214** beats **BOTH**:
- **Unlooped `T=1` w/ the EXACT same adapter:** **`+3.4 pp` (`+3.8%` relative lift / `-31.7%` errors, `+13` tasks) in `15.7%` fewer tokens**
- **Unmodified Stock `1214`:** **`+0.8` to `+1.6 pp` (`+3` to `+6` tasks) in `1.0%` fewer tokens** — including **19/19 (100%)** on `Agentic19` repo bug-fixing (`+26.7%` lift, `-16.8%` tokens)! 🧵👇

---

### Tweet 2 (Refuting "Isn't It Just the LoRA?" + `docs/blog/assets/tweet_card_02_same_adapter_ablation.png`)
The #1 fair question on looped fine-tunes: *"Is looping actually doing the work, or is it just the fine-tuned LoRA + a short token cutoff?"*

So we gave every arm the full **64K** ceiling and ran the **exact same adapter at `T=1` (no loop)**:
- **`Agentic19` Repo Fixes:** `78.9% → 100.0%` (**`+21.1 pp` / `+26.7%` rel, `-33.8%` tokens**)
- **`LiveCodeBench 53`:** `88.7% → 92.5%` (**`+3.8 pp` / `-33%` errors, `-27.4%` tokens**)
- **`GPQA Diamond 198`:** `89.4% → 92.4%` (**`+3.0 pp` / `+6` tasks, `-17.9%` tokens**)
- **4-Suite Total (`n=333`):** `300 → 311/333` (**`+3.3 pp` / `+11` tasks, `-18.5%` tokens**)

Running a recurrently-trained adapter for just 1 pass actually *drops* accuracy (`308 → 300/333`) and bloats tokens `+21%`; Pass 2 completes the latent step.

---

### Tweet 3 (Local 2.7-Bit Apple Silicon STQ + Full Scorecard + `docs/blog/assets/01_hero_dsv41_1214_benchmark.png`)
On local **2.7-bit quantized Macs** (`Sushi` on a 128 GB M5 Max), looping shines even brighter because quantization noise compounds over long chains of thought:

- **`panel26` Full Dev (`26` tasks):** `73.1%` Stock → `76.9%` `T=1` Same-Adapter → **`88.5%` Looped (`23/26`)** — **`+15.0%` relative lift & `-21.1%` fewer tokens** vs. Same-Adapter (`+21.1%` lift & `-22.6%` tokens vs. Stock)
- **`disc6` Hardest Split (`6` tasks):** `16.7%` Stock → `50.0%` `T=1` Same-Adapter → **`83.3%` Looped (`5/6`)** — **`5×` Stock pass rate in `36%` fewer tokens**

---

### Tweet 4 (What Changed Since `1017` + `docs/blog/assets/02_recurrence_lift_and_token_efficiency.png`)
What changed from our `1017` loop to `1214`:

1. **Loop only inside `<think>`** (h/t `@0xmagnus`): drop straight back to single-pass speed after `</think>` for code, JSON, and tool calls — now working on both Apple Silicon `Sushi` and Hopper/Blackwell `vLLM` CUDA Graphs.
2. **Dropped the slow grouped projection** so fused Metal and Tensor-Core kernels stay fast.
3. **Trained directly through `LoopCD`** (`-22%` training loss) while verifying frozen MoE routers stay stable (`92.5%` top-6 expert overlap across passes).

---

### Tweet 5 (Open MIT Release)
Weights, Hopper/Blackwell/Spark `vLLM` plugin, `Sushi` phase-gate branch, and all 383-task `64K` JSON receipts are live under MIT (and `0 GB` of base weights re-downloaded if you already have `1214` `STQ-2.7bpw` on your Mac):

- Blog: https://blog.tiltastech.com/projects/looped-deepseek-v41-1214-recurrent-depth/
- Weights (HF): https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214
- Code: https://github.com/jasontitus/layerstream · https://github.com/jasontitus/mlx-stq-trainer

Thanks to `@0xmagnus`, `@beamivalice`, `beamster`, `@bojieli`, `@chenjiel`, & `@LiRunGuo`!

---

## 2. Strict `<=280`-Character X / Twitter Thread (6 Posts, Standard Limit Safe)

### Post 1/6 (`246` chars · attach `tweet_card_01_dsv41_1214_hero.png`)
Looped DeepSeek-V4.1-Flash-1214 (trained in 5.5h on one M5 Max Mac) beats BOTH Stock 1214 (+0.8–1.6 pp, -1.0% tok) AND Unlooped T=1 w/ the SAME adapter (+3.4 pp / -31.7% err, -15.7% tok) across 383 cloud tasks under a uniform 64K token window! 🧵👇

### Post 2/6 (`271` chars · attach `tweet_card_02_same_adapter_ablation.png`)
2/6 "Isn't it just the LoRA + a short cutoff?" Every arm got 64K tokens & we ran T=1 on the EXACT same adapter:
• Agentic19: 78.9%→100% (+21.1 pp, -33.8% tok)
• LCB53: 88.7%→92.5% (+3.8 pp, -27.4% tok)
• GPQA: 89.4%→92.4% (+3.0 pp, -17.9% tok)
• 4-Suite: +3.3 pp, -18.5% tok

### Post 3/6 (`257` chars · attach `01_hero_dsv41_1214_benchmark.png`)
3/6 Stopping a recurrently-trained adapter after 1 pass actually DROPS accuracy (308→300/333) & bloats tokens +20.9%. Pass 2 + LoopCD completes the latent step: 311/333 (-18.5% tok vs T=1-Adapter) & 19/19 (100%) on Agentic19 repo fixes (+26.7% vs Stock)!

### Post 4/6 (`263` chars)
4/6 On local 2.7-bit STQ Macs (Sushi on a 128 GB M5 Max), looping shines brightest:
• panel26 Dev: 73.1% Stock → 76.9% T=1-Adapter → 88.5% Looped (+15% rel, -21.1% tok)
• disc6 Hard: 16.7% Stock → 50.0% T=1-Adapter → 83.3% Looped (5× Stock, -30.6% to -35.8% tok)

### Post 5/6 (`261` chars · attach `02_recurrence_lift_and_token_efficiency.png`)
5/6 What's new since our 1017 post (h/t @0xmagnus & @beamivalice):
1. Loop only inside <think>, single-pass speed after </think> (Sushi & H200/B200 vLLM CUDA Graphs)
2. Dropped slow grouped projection to keep kernels fused
3. Train-time LoopCD (92.5% MoE overlap)

### Post 6/6 (`182` X-counted chars w/ 23-char `t.co` URLs)
6/6 MIT weights (0 GB base re-download on Sushi STQ-2.7bpw), H200/B200/Spark vLLM plugin, & 383-task 64K JSON receipts:
Blog: https://blog.tiltastech.com/projects/looped-deepseek-v41-1214-recurrent-depth/
HF: https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214

---

## 3. r/LocalLLaMA Post Draft

**Title:** `Looped DeepSeek-V4.1-Flash-1214 (trained in 5.5h on an M5 Max Mac): beats BOTH Stock 1214 and Unlooped T=1 w/ the exact same adapter (+13 tasks, -15.7% tokens) across 383 tasks @ uniform 64K — 19/19 (100%) on Agentic19 repo fixes & 88.5% (-21.1% tokens) on local 2.7-bit Mac STQ`

*(Use tables and tested quickstart commands from `docs/blog/03-looped-deepseek-v41-1214.md`.)*
