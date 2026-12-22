# Public Release & X / Twitter Launch Thread — Looped DeepSeek-V4.1-Flash-1214

> **All 383 cloud Native-FP8 tasks evaluated under an identical `65,536`-token (`64K`) ceiling across Unlooped Stock `1214` (`T=1`), Unlooped `T=1` w/ the Exact Same Adapter (`DSV41_LOOP_CONTROL_T1=1`), and Looped `T=2 + <think> Phase-Gate + LoopCD`.**
> - **Blog Post:** https://blog.tiltastech.com/projects/looped-deepseek-v41-1214-recurrent-depth/
> - **Previous `1017` Post:** https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/
> - **Hugging Face Weights (`135 MiB`, MIT):** https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214
> - **Code (`LayerStream`, `mlx-stq-trainer`, `Sushi`):** https://github.com/jasontitus/mlx-stq-trainer · https://github.com/jasontitus/layerstream

---

## 1. X / Twitter Launch Thread (Paired 1-to-1 With 16:9 Cards in `docs/blog/assets/`)

### Tweet 1 (Hook + `docs/blog/assets/tweet_card_01_dsv41_1214_hero.png`)
Three weeks after our Looped DeepSeek-V4.1 (`1017`) post, we trained a **135 MiB (`35.4M`-param, `0.006%`) recurrent loop sidecar** on frozen **DeepSeek-V4.1-Flash-1214** locally on a single M5 Max MacBook Pro in **5.5 hours** — and put it through a zero-excuses **uniform 64K** test.

Across **383 Native-FP8 tasks**, **Looped 1214 (`T=2 + <think> Phase-Gate`)** beats **BOTH**:
- **Unlooped `T=1` w/ the EXACT same adapter:** **`+3.4 pp` (`+3.8%` rel / `-31.7%` errors, `+13` tasks) in `-15.7%` fewer tokens**
- **Unlooped Stock `1214` (`T=1`):** **`+0.8` to `+1.6 pp` (`+3` to `+6` net tasks) in `-1.0%` fewer tokens** — including **19/19 (100%)** on `Agentic19` repo bug-fixing (`+26.7%` lift, `-16.8%` tokens)! 🧵👇

---

### Tweet 2 (Refuting "Isn't It Just the LoRA?" + `docs/blog/assets/tweet_card_02_same_adapter_ablation.png`)
The #1 fair critique of looped fine-tunes (h/t `@bojieli`, `@chenjiel`, `@LiRunGuo` on our Qwen 4 reanalysis): *"Is the loop actually helping, or is it just the fine-tuned LoRA + a short token cutoff?"*

So we gave every arm the full **64K** window and ran the **exact same 7-site `r=24` adapter at `T=1` (no loop)**:
- **`Agentic19` Repo Fixes:** `78.9% → 100.0%` (**`+21.1 pp` / `+26.7%` rel, `-33.8%` tokens**)
- **`LiveCodeBench 53`:** `88.7% → 92.5%` (**`+3.8 pp` / `-33%` errors, `-27.4%` tokens**)
- **`GPQA Diamond 198`:** `89.4% → 92.4%` (**`+3.0 pp` / `+6` tasks, `-17.9%` tokens**)
- **`panel26 + blind24`:** `84.0% → 88.0%` (**`+4.0 pp` / `-25%` errors**)
- **4-Suite Total (`n=333`):** `300 → 311/333` (**`+11` tasks, `-18.5%` tokens** [`2.24M → 1.82M`])

Running the recurrently-trained LoRA for 1 pass *hurts* base FP8 (`308 → 300/333`) and rambles; Pass 2 + `LoopCD` completes the refinement.

---

### Tweet 3 (Full 3-Way Scorecard vs Stock 1214 & Magnus v2 + `docs/blog/assets/01_hero_dsv41_1214_benchmark.png`)
How does a 5.5-hour local M5 Max train (`180` steps, `524` `1×`-unique leak-free traces) stack up against Unlooped Stock `1214` @ 64K (and `@0xmagnus`'s 26.5h Blackwell v2)?

- **`Agentic19` Repo Debugging:** **`19/19` (100%)** vs `15/19` Stock (**`+26.7%` lift, `-16.8%` tok**) vs `18/19` Magnus v2
- **`GPQA Diamond 198`:** **`183/198` (92.4%)** vs `182/198` 64K Stock (`181/198` @ 32K) vs `177/198` `T=1`-Adapter
- **`LiveCodeBench 53` @ 64K:** **`49/53` (92.5%)** — **`+2` over `T=1`-Adapter** (`47/53`, `-27.4%` tok), tied w/ 64K Stock (`+2` vs Magnus's 47/53 base)
- **Local Mac `2.7-Bit STQ` (`Sushi 1.11.2`):** **`5/6` (83.3%)** vs `3/6` `T=1`-Adapter (**`+66.7%` rel, `-30.6%` tok**) vs `1/6` Stock (**`5×` pass rate, `-35.8%` tok**) on `disc6` Hard, and **`23/26` (88.5%)** vs `20/26` `T=1`-Adapter (**`+15.0%` rel, `-21.1%` tok**) vs `19/26` Stock (**`+21.1%` rel, `-22.6%` tok**) on `panel26`!

---

### Tweet 4 (What Changed From `1017` -> `1214` + `docs/blog/assets/02_recurrence_lift_and_token_efficiency.png`)
Four engineering upgrades took us from our `1017` adapter to `1214`:

1. **`<think>`-only Phase-Gating** (inspired by `@0xmagnus`): loop `L24–35` only inside `<think>`, drop straight to `FAST_T1` after `</think>` — now wired into both Apple Silicon `Sushi 1.11.2` and Hopper/Blackwell (`SM90`/`SM100`) `vLLM` CUDA Graphs.
2. **Dropped slow `attn.wo_a` LoRA** -> `7-site r=24` + 4-layer `L36–39` coda.
3. **Differentiable train-time `LoopCD` (`loop_cd_vjp`)** in `mlx-stq-trainer` (`-22.3%` rolling CE).
4. **MoE router drift telemetry:** frozen `L24–35` routers hold **`0.925` top-6 expert Jaccard overlap** across passes with zero entropy collapse.

---

### Tweet 5 (Honest Trade-Offs + 1-Command Open MIT Release)
Honest trade-offs at 64K:
- On single-turn Olympiad Math (`60/63`: AIME25 `29/30`, HMMT26 `31/33`), Looped cuts tokens `-4.4%` and beats strict-graded Stock (`59/63`), though normalizing trailing `\approx` text puts Stock 1–2 problems ahead (`62/63`).
- On single-turn 64K contest coding, Stock catches up via `30K–49K`-token monologues, whereas under a 16K budget (`+10.0%` lift, `-20.6%` tok) or 2.7-bit local Mac quantization (`+21.1%` on `panel26`), looping wins decisively.

Everything is MIT-licensed — `135 MiB` sidecar (`0 GB` base re-download if you have `STQ-2.7bpw`), Hopper/Blackwell `vllm_loop_next`, `Sushi` phase-gate branch, and raw JSON receipts:
- Blog: https://blog.tiltastech.com/projects/looped-deepseek-v41-1214-recurrent-depth/
- Weights (HF): https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214
- Trainer & Eval: https://github.com/jasontitus/mlx-stq-trainer · https://github.com/jasontitus/layerstream

Huge thanks to `@0xmagnus`, `@beamivalice`, `beamster`, `@bojieli`, `@chenjiel`, & `@LiRunGuo`!

---

## 2. Strict `<=280`-Character X / Twitter Thread (6 Posts, Standard Limit Safe)

*(Every post below fits strictly inside X's standard `280`-character limit, with `16:9` card pairings indicated.)*

### Post 1/6 (`250` chars · attach `tweet_card_01_dsv41_1214_hero.png`)
Looped DeepSeek-V4.1-Flash-1214 (135 MiB, 0.006% sidecar trained in 5.5h on an M5 Max Mac) beats BOTH Stock 1214 (+0.8–1.6 pp, -1.0% tok) AND Unlooped T=1 w/ the SAME adapter (+3.4 pp / -31.7% err, -15.7% tok) across 383 FP8 tasks @ uniform 64K! 🧵👇

### Post 2/6 (`273` chars · attach `tweet_card_02_same_adapter_ablation.png`)
2/6 "Isn't it just the LoRA + a short cutoff?" Every arm got 64K tokens & we ran T=1 on the EXACT same adapter:
• Agentic19: 78.9%→100% (+21.1 pp, -33.8% tok)
• LCB53: 88.7%→92.5% (+3.8 pp, -27.4% tok)
• GPQA: 89.4%→92.4% (+3.0 pp, -17.9% tok)
• 4-Suite: +11 tasks, -18.5% tok

### Post 3/6 (`264` chars · attach `01_hero_dsv41_1214_benchmark.png`)
3/6 Without Pass 2, running the recurrent 7-site r=24 LoRA once DROPS FP8 accuracy (308→300/333) & bloats tokens +20.9%. Pass 2 + LoopCD (ω=0.30) completes the latent step: 311/333 (+3.3 pp, -18.5% tok vs T=1-Adapter) & 19/19 (100%) on Agentic19 (+26.7% vs Stock)!

### Post 4/6 (`269` chars)
4/6 On local 2.7-bit STQ Macs (Sushi 1.11.2, 128 GB M5 Max), recurrence shines brightest:
• disc6 Hard: 16.7% Stock → 50.0% T=1-Adapter → 83.3% Looped (5× Stock, -30.6% to -35.8% tok)
• panel26 Dev: 73.1% Stock → 76.9% T=1-Adapter → 88.5% Looped (+15% rel, -21.1% tok)

### Post 5/6 (`271` chars · attach `02_recurrence_lift_and_token_efficiency.png`)
5/6 What's new vs our 1017 loop (h/t @0xmagnus & @beamivalice):
1. <think>-only Phase-Gating (FAST_T1 post-</think> on Sushi & H200/B200 vLLM CUDA Graphs)
2. Dropped slow attn.wo_a → 7-site r=24 + L36–39 coda + L35 halt head
3. Train-time LoopCD VJP (0.925 router Jaccard)

### Post 6/6 (`187` X-counted chars w/ 23-char `t.co` URLs)
6/6 MIT weights (135 MiB, 0 GB base re-download on Sushi STQ-2.7bpw), H200/B200/Spark vLLM plugin, & 383-task 64K JSON receipts:
Blog: https://blog.tiltastech.com/projects/looped-deepseek-v41-1214-recurrent-depth/
HF: https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214

---

## 3. r/LocalLLaMA Post Draft

**Title:** `Looped DeepSeek-V4.1-Flash-1214 (135 MiB sidecar trained in 5.5h on an M5 Max Mac): beats BOTH Stock 1214 and Unlooped T=1 w/ the exact same adapter (+13 tasks, -15.7% tokens) across 383 FP8 tasks @ uniform 64K — 19/19 (100%) on Agentic19 repo fixes & 88.5% (-21.1% tokens) on local 2.7-bit Mac STQ`

*(Use full tables and quickstart commands from `docs/blog/03-looped-deepseek-v41-1214.md`.)*
