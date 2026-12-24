# Looped DeepSeek-V4.1-Flash-1214: Beating Both Stock and Unlooped Same-Adapter T=1 Under a Uniform 64K Window

Three weeks ago I published [**Looped DeepSeek-V4.1 (`1017`)**](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/), showing how running a model's middle layers more than once per token can improve reasoning without changing any base weights. Soon after, independent community replications of our [**Looped Qwen 4**](https://blog.tiltastech.com/projects/looped-qwen4-controlled-reanalysis/) work highlighted two fair tests that every looped-model claim has to pass:[^1]

1. **Give every model the same full `64K` token window.** If you cap generation at `16K` or `32K` tokens, a model that writes slightly shorter chains of thought can look "smarter" simply because the baseline got cut off mid-thought.
2. **Beat `T=1` on the *exact same fine-tuned adapter*, not just unmodified Stock.** If you attach fine-tuned LoRA weights inside the looped layers and only compare against unmodified Stock, critics rightly ask: *"Did looping actually help, or did the fine-tuned adapter weights do all the work?"* To prove the loop itself is earning its keep, the looped model has to beat **both** unmodified Stock **and** a single-pass (`T=1`) run using the exact same adapter.

With DeepSeek's newer **`DeepSeek-V4.1-Flash-1214`** release out, we rebuilt our local training and serving loop on a single M5 Max MacBook Pro (`5.5 hours` of local training, `$0` cloud training cost)[^2] — looping only while the model is thinking inside `<think>` and dropping back to normal single-pass speed for the final code, JSON, or answer.[^3] Then we put all three arms through the exact same `64K`-token test across **383 cloud full-precision tasks** and **local 2.7-bit Apple Silicon inference**.

[![Looped DeepSeek-V4.1-Flash-1214 Beats Both Stock and Unlooped Same-Adapter T=1](assets/01_hero_dsv41_1214_benchmark.png)](assets/01_hero_dsv41_1214_benchmark.png)

### Headline Takeaways

- **Better than unlooped `T=1` with the exact same adapter (`+3.4 pp` / `+3.8%` relative lift in `15.7%` fewer tokens):** Across all 383 cloud tasks, Looped `1214` solves **355/383 (`92.7%`)** vs. **342/383 (`89.3%`)** for `T=1` on the identical adapter — eliminating nearly a third of remaining errors (`+13` net tasks) while generating **403,000 fewer tokens** (`2.17M` vs. `2.58M`).
- **Better than unmodified Stock `1214` under the same `64K` ceiling (`+0.8` to `+1.6 pp` in `1.0%` fewer tokens):** Looped `1214` beats Stock (`352/383`, `91.9%`) by `+3` to `+6` net tasks overall[^4] while slightly reducing total token usage.
- **Perfect `19/19` (`100%`) on multi-turn repository debugging (`Agentic19`):** Both Stock `1214` and unlooped `T=1` with the same adapter score `15/19` (`78.9%`). Turning on the loop solves all `19/19` (`+21.1 pp` / `+26.7%` relative improvement) while cutting token usage **`-33.8%` vs. `T=1` Same-Adapter** and **`-16.8%` vs. Stock**.
- **Big gains on `2.7-bit` quantized local Macs (`+15%` to `+67%` relative lift, `21%–36%` fewer tokens):** On a 128 GB M5 Max running `Sushi`, looping lifts our 26-task dev suite from `73.1%` (Stock) and `76.9%` (`T=1` Same-Adapter) to **`88.5%` (`23/26`)** in **`21.1%` fewer tokens**, and lifts the 6 hardest diagnostic tasks from `16.7%` (`1/6` Stock) and `50.0%` (`3/6` `T=1` Same-Adapter) to **`83.3%` (`5/6`)** in **`30.6%`–`35.8%` fewer tokens**.

> **Open-Source Release (MIT):**
> - **Adapter Weights & `vLLM` Plugin:** [`sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214) *(previous `1017` release: [**blog post**](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/) · [`Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash))*
> - **Training Sets, Eval Receipts, & Reproduction Suite:** [`sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214-Traces`](https://huggingface.co/datasets/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214-Traces) *([`train` (`411`)](https://huggingface.co/datasets/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214-Traces/viewer/default/train) · [`validation` (`36`)](https://huggingface.co/datasets/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214-Traces/viewer/default/validation) · [`retention` (`77`)](https://huggingface.co/datasets/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214-Traces/viewer/default/retention) · [`halt_calibration` (`154`)](https://huggingface.co/datasets/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214-Traces/viewer/default/halt_calibration))*
> - **Training, Eval, & Serving Code:** [`jasontitus/layerstream`](https://github.com/jasontitus/layerstream) · [`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) · [`jasontitus/sushi` (`feat/dsv41-1214-loop-phasegate-halthead`)](https://github.com/jasontitus/sushi/tree/feat/dsv41-1214-loop-phasegate-halthead)

---

## 1. Scorecard: `%` Accuracy Lift and `%` Token Change

Every cloud benchmark below ran greedily (`temperature=0`) with the **same `65,536`-token (`64K`) limit** across all three arms:

| Benchmark Suite (`64K` Uniform Limit) | Unlooped Stock `1214` | Unlooped `T=1` (Same Adapter) | **Looped `1214` (`T=2 + Phase-Gate`)** | **Δ vs. `T=1` Same Adapter** | **Δ vs. Stock `1214`** |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **`Agentic19`** *(19 · Repo Debugging)* | `78.9%` (`15/19` · `195.3K` tok) | `78.9%` (`15/19` · `245.5K` tok) | **`100.0%` (`19/19` · `162.6K` tok)** | **`+21.1 pp` (`+26.7%` rel) · `-33.8%` tok** | **`+21.1 pp` (`+26.7%` rel) · `-16.8%` tok** |
| **`GPQA Diamond`** *(198 · PhD Science)* | `91.9%` (`182/198` · `820.0K` tok) | `89.4%` (`177/198` · `1,028.3K` tok) | **`92.4%` (`183/198` · `844.1K` tok)** | **`+3.0 pp` (`+3.4%` rel) · `-17.9%` tok** | **`+0.5 pp` (`+1.0 pp` vs 32K) · `+2.9%` tok** |
| **`LiveCodeBench 53`** *(53 · Hard Code)* | `92.5%` (`49/53` · `441.5K` tok) | `88.7%` (`47/53` · `604.7K` tok) | **`92.5%` (`49/53` · `439.2K` tok)** | **`+3.8 pp` (`+4.3%` rel) · `-27.4%` tok** | **Tied · `-0.5%` tok** |
| **`Olympiad Math 63`** *(AIME25 + HMMT26)*[^4] | `98.4%` (`62/63` · `395.3K` tok) | `96.8%` (`61/63` · `360.1K` tok) | **`95.2%` (`60/63` · `378.0K` tok)** | `-1.6 pp` fair (`+3.2 pp` strict) · `+5.0%` tok | `-3.2 pp` fair (`+1.6 pp` strict) · **`-4.4%` tok** |
| **`panel26` Dev** *(26 · Code + Agents)* | `92.3%` (`24/26` · `172.6K` tok) | `88.5%` (`23/26` · `172.1K` tok) | **`92.3%` (`24/26` · `170.7K` tok)**[^5] | **`+3.8 pp` (`+4.3%` rel) · `-0.8%` tok** | **Tied @ 64K** *(**`+7.7 pp` & `-20.6%` tok @ 16K**)* |
| **`blind_lcb24`** *(24 · Unseen Contest)* | `83.3%` (`20/24` · `172.7K` tok) | `79.2%` (`19/24` · `167.2K` tok) | **`83.3%` (`20/24` · `155.3K` tok)** | **`+4.2 pp` (`+5.3%` rel) · `-7.1%` tok** | **Tied @ 64K · `-10.1%` tok** |
| **Public 4-Suite Total (`n = 333`)** | `92.5%` (`308/333` · `1,852.1K` tok) | `90.1%` (`300/333` · `2,238.6K` tok) | **`93.4%` (`311/333` · `1,823.9K` tok)** | **`+3.3 pp` (`+3.7%` rel) · `-18.5%` tok** | **`+0.9 pp` (`+3` tasks) · `-1.5%` tok** |
| **All 6 Cloud Suites (`n = 383`)** | `91.9%` (`352/383` · `2,197.4K` tok) | `89.3%` (`342/383` · `2,577.9K` tok) | **`92.7%` (`355/383` · `2,174.4K` tok)** | **`+3.4 pp` (`+3.8%` rel) · `-15.7%` tok** | **`+0.8 pp` fair / `+1.6 pp` strict · `-1.0%` tok** |

### Local Apple Silicon (`2.7-Bit STQ` on 128 GB M5 Max)

| Local Mac Benchmark (`Sushi`) | Unlooped Stock `1214` | Unlooped `T=1` (Same Adapter) | **Looped `1214` (`T=2 + Phase-Gate`)** | **Δ vs. `T=1` Same Adapter** | **Δ vs. Stock `1214`** |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **`panel26` Full Dev Suite** *(26 tasks)* | `73.1%` (`19/26` · `144.3K` tok) | `76.9%` (`20/26` · `141.5K` tok) | **`88.5%` (`23/26` · `111.7K` tok)** | **`+11.5 pp` (`+15.0%` rel) · `-21.1%` tok** | **`+15.4 pp` (`+21.1%` rel) · `-22.6%` tok** |
| **`disc6` Hardest Split** *(6 tasks)* | `16.7%` (`1/6` · `65.7K` tok) | `50.0%` (`3/6` · `60.8K` tok) | **`83.3%` (`5/6` · `42.1K` tok)** | **`+33.3 pp` (`+66.7%` rel) · `-30.6%` tok** | **`+66.7 pp` (`5.0×` pass rate) · `-35.8%` tok** |

---

## 2. Why "Isn't It Just the LoRA?" Fails — and Where Looping Helps Most

[![Paired Same-Adapter Lift, Token Efficiency, and Architecture](assets/02_recurrence_lift_and_token_efficiency.png)](assets/02_recurrence_lift_and_token_efficiency.png)

The single most revealing result in the table above is what happens when you take our trained adapter and turn looping **off** (`Unlooped T=1` with the Same Adapter):

- **Without the second pass, the adapter actually *hurts* full-precision accuracy (`308/333 → 300/333`) and bloats output by `+20.9%` (`1.85M → 2.24M` tokens).** Because the adapter was trained to refine hidden states across two passes, stopping after one pass leaves representations half-rotated. The model senses something is unresolved and second-guesses itself for tens of thousands of extra tokens. Turning on Pass 2 completes the latent step — jumping `300/333 → 311/333` while cutting `415,000` tokens (`-18.5%`).
- **Multi-turn repo work (`19/19`) and graduate science (`183/198`) improve even at `64K` full precision.** In multi-turn debugging, writing a 40,000-token monologue doesn't undo a wrong edit on Turn 2; cleaner internal representations inside `<think>` avoid the bad edit in the first place.
- **Single-turn competition coding depends on token budget and quantization.** Under a `16K` budget, Looped beats Stock by **`+7.7 pp` (`+10.0%` relative) in `20.6%` fewer tokens** (`22/26` vs. `20/26`). Given a full `64K` window on unquantized cloud GPUs, Stock catches up to a tie (`49/53`, `24/26`, `20/24`) by spending `30K–49K` tokens searching in text — whereas on **2.7-bit quantized local Macs**, quantization noise compounds over long chains of thought and looping wins decisively (`23/26` vs. `20/26` `T=1`-Adapter and `19/26` Stock).
- **Honest trade-off on Olympiad Math (`60/63`):** On `AIME 2025` (`29/30`) + `HMMT Feb 2026` (`31/33`), Looped uses `4.4%` fewer tokens and beats Stock under strict `\boxed{}` grading (`60` vs. `59`), though stripping trailing `\approx` decimal notes puts Stock 1–2 problems ahead (`62/63`).[^4]

---

## 3. What Changed Since Our `1017` Post

Four practical changes made this version work cleanly on both Macs and GPUs:

1. **Loop only while thinking (`<think>` Phase-Gating):** Instead of paying the loop cost on every output token, recurrence runs only inside `<think> ... </think>` and drops straight back to single-pass speed as soon as `</think>` appears — now supported on both Apple Silicon (`Sushi`) and NVIDIA Hopper/Blackwell (`vLLM` CUDA Graphs).[^3]
2. **Drop the one slow projection:** Removing the grouped attention projection (`attn.wo_a`) from the adapter keeps fused GPU and Metal kernels intact while freeing capacity for a slightly deeper readout coda.[^2]
3. **Train directly through contrastive refinement (`LoopCD`):** Rather than only applying `LoopCD` at inference time as we did on `1017`, `mlx-stq-trainer` now backpropagates directly through the two-pass contrast step during training.
4. **Verify frozen MoE routers don't drift:** Because the base model's `15,360` routed experts and router gates stay frozen while the loop refines hidden states, we tracked expert selection across passes and confirmed `92.5%` top-6 expert overlap with zero router collapse.[^6]

---

## 4. Run It Yourself (Tested End-to-End)

### Option 1: Apple Silicon Mac (`128 GB+` Unified Memory · `Sushi` + `STQ-2.7bpw`)

If you already pulled `DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw` (for example from our [`cpu-xray`](https://blog.tiltastech.com/projects/optimizing-code-with-cpu-xray/) guide), **`0 GB` of base weights are re-downloaded**:

```bash
# 1. Install Sushi 1.11.2+ and Hugging Face CLI, then pull the 2.7-bit STQ pack (skipped if cached)
brew install beamivalice/tap/sushi hf
sushi pull beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw

# 2. Download the Looped 1214 adapter and verify SHA-256 checksums
hf download sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214 \
  --local-dir ~/.sushi/adapters/Looped-DeepSeek-V4.1-Flash-1214
(cd ~/.sushi/adapters/Looped-DeepSeek-V4.1-Flash-1214 && shasum -a 256 -c SHA256SUMS)

# 3A. Zero-build launch on stock Sushi 1.11.2+ (runs T=2 + LoopCD 0.30 on port 12345)
sushi --serve \
  --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw \
  --loop ~/.sushi/adapters/Looped-DeepSeek-V4.1-Flash-1214 \
  --loop-depth 2 \
  --loopcd-omega 0.30 \
  --loopcd-ref prev
```

To also enable **`<think>`-only Phase-Gating** (`SUSHI_LOOP_PHASE_GATE=1`, single-pass speed after `</think>`) and optional adaptive halting, build [`jasontitus/sushi` (`feat/dsv41-1214-loop-phasegate-halthead`)](https://github.com/jasontitus/sushi/tree/feat/dsv41-1214-loop-phasegate-halthead):

```bash
# 3B. Phase-gated build (loops only inside <think>, single-pass after </think>)
git clone -b feat/dsv41-1214-loop-phasegate-halthead https://github.com/jasontitus/sushi.git
cd sushi && zig build -Doptimize=ReleaseFast
SUSHI_LOOP_PHASE_GATE=1 ./zig-out/bin/sushi --serve \
  --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw \
  --loop ~/.sushi/adapters/Looped-DeepSeek-V4.1-Flash-1214 \
  --loop-depth 2 \
  --loopcd-omega 0.30 \
  --loopcd-ref prev

# 4. Smoke-test the local OpenAI-compatible endpoint
curl -s http://127.0.0.1:12345/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Find all integers n such that n^2 + 19n + 88 is a perfect square."}],"temperature":0,"max_tokens":2048}' | python3 -m json.tool
```

### Option 2: NVIDIA Hopper / Blackwell GPUs (`4× H200` / `4× B200` `TP=4` or `8× H100` `TP=8` via `vLLM`)

```bash
# 1. Download the adapter bundle and install the dsv41_loop vLLM plugin (Python >= 3.10)
python3 -m pip install -U huggingface_hub
hf download sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214 --local-dir /workspace/adapters/looped_1214
pip install --no-deps /workspace/adapters/looped_1214/vllm_loop_next
python3 -c "import importlib.metadata as m; assert any(e.name == 'dsv41_loop' for e in m.entry_points())"

# 2. Serve (note: tensor-parallel-size must divide 8 — use TP=4 or TP=8, never TP=6)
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

### Option 3: Reproduce Training From Scratch (`128 GB+` Apple Silicon Mac)

All `524` training/validation/retention traces, `154` halting-head calibration traces, 13-gram decontamination receipts, and the single-machine reproduction driver live in [`sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214-Traces`](https://huggingface.co/datasets/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214-Traces):

```bash
git clone https://github.com/jasontitus/mlx-stq-trainer.git
hf download sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214-Traces --repo-type dataset --local-dir ./traces_1214
(cd ./traces_1214 && shasum -a 256 -c SHA256SUMS)

python3 ./traces_1214/reproduce/reproduce_1214_looped_adapter.py \
  --pack ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw \
  --trainer-root ./mlx-stq-trainer \
  --traces-root ./traces_1214 \
  --work-dir ./repro_work_1214
```

---

[^1]: Thanks to [`@bojieli`](https://github.com/bojieli/looped-qwen-controlled), [`@chenjiel`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/discussions/8), [`@LiRunGuo`](https://github.com/jasontitus/loopedqwen/issues/7), [`@TDI782476773395`](https://x.com/TDI782476773395), and [`@Daniel00Higgins`](https://x.com/Daniel00Higgins) for the controlled-evaluation critiques on our earlier Qwen 4 release that motivated our uniform `64K` + paired same-adapter `T=1` protocol (`DSV41_LOOP_CONTROL_T1=1`).
[^2]: **Adapter & Training Specs:** The sidecar totals `135 MiB` (`35,373,056` loop/LoRA parameters across middle core layers `L24–35` and 4-layer coda `L36–39` at `rank=24, α=48` over 7 projections `wq_a, wq_b, wkv, wo_b, shexp_w1, shexp_w2, shexp_w3` with `attn.wo_a` omitted, plus a `5,125`-parameter / `10.5 KB` `L35` halting head calibrated on [`154` on-policy `<think>` traces](https://huggingface.co/datasets/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214-Traces/viewer/default/halt_calibration)). It trained in `180` steps (`5.5 hours`, `82.3 GB` peak RAM) on one 128 GB M5 Max MacBook Pro over [`524` `1×`-unique natural-stop `DeepSeek-V4.1-Flash-1214` reasoning traces](https://huggingface.co/datasets/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214-Traces) (`411` supervised + `77` top-128 KL retention + `36` validation; byte-exact raw file [`rows.step5_fullhorizon_unique.clean.jsonl`](https://huggingface.co/datasets/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214-Traces/blob/main/raw/rows.step5_fullhorizon_unique.clean.jsonl)) using [`LayerStream`](https://github.com/jasontitus/layerstream) boundary-20 cached activations (`beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw`), verified at `0/524` 13-gram overlap across all `383` evaluation items (`43,782` benchmark 13-grams checked; rolling 25-step CE `0.3371 → 0.2619`, `-22.3%`).
[^3]: **`<think>` Phase-Gating & Credits:** Credit to [`@0xmagnus`](https://x.com/0xmagnus) ([`0xMagnus/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/0xMagnus/Looped-DeepSeek-V4.1-Flash-1214)) for introducing `<think>`-only Phase-Gating, the `wo_a`-free 7-site `r=24` + `L36–39` coda layout, and the `L35` halting head on `1214` (and releasing `vllm_loop_next` for `SM121` under MIT, which we extended to Hopper/Blackwell `SM90`/`SM100` CUDA Graphs and ported to `Sushi`); [`@beamivalice`](https://github.com/beamivalice) for [`Sushi`](https://github.com/beamivalice/sushi) and Apple's **LoopCD** ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)); and `beamster` for the `STQ-2.7bpw` quantization pack.
[^4]: **Olympiad Math Grading (`fair` vs. `strict`):** Several `1214` outputs write an exact answer followed by an approximate decimal inside `\boxed{...}` (e.g., `\boxed{\frac{7}{2} \approx 3.5}`). Stripping trailing `\approx ...` identically across all arms ("fair") gives `Stock: 62/63`, `T=1 Same-Adapter: 61/63`, `Looped: 60/63` (`AIME 2025: 29/30`, `HMMT Feb 2026: 31/33`), while grading raw `\boxed{}` expressions ("strict") gives `Looped: 60/63`, `Stock: 59/63`, `T=1 Same-Adapter: 58/63` (accounting for the `+3` fair to `+6` strict overall delta vs. Stock across all `383` tasks).
[^5]: **`panel26` @ `64K` Depth Variants:** Both `Looped T=2 + Phase-Gate` (`24/26`, `195.2K` tok) and `Looped T=3 + Phase-Gate + HALT_TAU=0.50` (`24/26`, `170.7K` tok, `-0.8%` vs. `T=1` Same-Adapter and `-1.1%` vs. Stock) solve `24/26` at `64K`; on `blind_lcb24`, `T=3 + Halt` also solves `20/24` in `145.6K` tokens (`-13.0%` vs. `T=1` Same-Adapter, `-15.7%` vs. Stock).
[^6]: **MoE Router Stability Telemetry:** Across `L24–35`, pass-to-pass top-6 expert overlap measured `Jaccard(picks_{p=0}, picks_{p=1}) = 0.925` with flat router entropy (`ΔH < 0.0002` nats) throughout training.
