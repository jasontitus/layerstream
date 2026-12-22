# Making Real Code 5x to 10x Faster in Wall-Clock Time With `cpu-xray` and Fine-Tuned Local Models

We wanted to see how much faster local open-weight models could make real compiled code across **C, Safe Rust, C++, Zig, and Python** when paired with compiler diagnostics and automated runtime verification — compared head-to-head against the **unmodified stock models** (`Stock DeepSeek-V4.1-Flash-1214` running in full FP8 on DeepInfra, and `Stock Mistral 5 Nano` locally).

After fine-tuning two local adapters (`Mistral 5 Nano` `95B-A7B` for `64 GB+` Macs and `DeepSeek-V4.1-Flash-1214` for `128 GB+` Macs) and pairing them with **[`cpu-xray`](https://github.com/jasontitus/cpu-xray)**, here is what we measured in **wall-clock runtime on an idle 64 GB Apple M2 Max**[^1]:

- **5.1x faster Safe Rust parsers in wall-clock time** (where unmodified `Stock Mistral 5 Nano` only managed `1.1x`), **8.2x faster Zig (`101.0 ms → 12.4 ms`)**, and **7.0x–10.0x faster compiled C (`-O2`) scanners and CLI tools** (cutting an end-to-end C log tool from `500.5 ms → 52.6 ms`, a **`9.5x` wall-clock speedup**).
- **75% of tasks (`9/12`) got faster in wall-clock time** across all five languages — **more than double** the `33%` 1-try hit rate of cloud `Stock DeepSeek-V4.1-Flash-1214`, and **3x more wins** on Safe Rust and C++ (`25% → 75%`). *(Across all 9 verified tasks the wall-clock geometric mean was `11.9x`; a couple of Python/C++ bit-manipulation tasks with naive scalar baselines jumped 85x+, while already-compiled `-O2` / `--release` systems code consistently landed in the `1.9x–10.0x` wall-time range.)*
- **Zero broken edge cases:** Every candidate is automatically stress-tested on awkward input sizes and unaligned memory before it is even timed, so fast-but-buggy edits get thrown out or repaired automatically[^2].

Everything below is MIT-licensed, runs locally on Apple Silicon (or Linux), and installs in one command.

![Wall-Clock Code Speedups: Stock vs. Fine-Tuned Models + cpu-xray](assets/cpu_optimization_benefits.png)

---

## Get Rolling in One Line (`cpu-xray` + `Sushi` + Our Fine-Tuned Adapters)

Pick the command that matches your machine:

### Option 1: `64 GB+` Mac (`Sushi` + `Mistral 5 Nano` + Our Fine-Tuned Adapter)
Fits **100% in RAM (`47.5 GiB`) and generates at `41–55 tok/s` on a 64 GB Apple M2 Max** (faster on M3/M4/M5 Max) with zero cloud API cost. One line installs `cpu-xray`, links the coding-agent skill, installs [`Sushi`](https://github.com/beamivalice/sushi), pulls `Mistral 5 Nano`, and applies our `24 MB` fine-tuned adapter[^3]:

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash -s -- --with-mistral
```

Prefer running each step yourself? Here are the exact commands:

```bash
brew install beamivalice/tap/sushi
curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash
sushi pull beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi
hf download sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi --local-dir ~/.sushi/adapters/Mistral-5-Nano-XRay
python3 ~/.sushi/adapters/Mistral-5-Nano-XRay/fold_into_sushi.py
```

Then start the local server and open Claude Code (or `codex` / `agy`) connected directly to it:

```bash
# Terminal 1:
sushi serve --model ~/.sushi/models/Mistral-5-Nano-95B-A7B-XRay

# Terminal 2:
sushi launch claude
```

---

### Option 2: `128 GB+` Mac Studio (`Sushi` + `DeepSeek-V4.1-Flash-1214` + Our Fine-Tuned Adapter)
Our highest-scoring setup across all five languages (`75%` wall-time win rate vs. `33%` for 1-try cloud `Stock DeepSeek-V4.1-Flash-1214`; streams locally at `~9 tok/s` on a **128 GB M1 Ultra Mac Studio**, or runs fully resident on `512 GB` M3 Ultra):

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash -s -- --with-deepseek
```

Or step by step:

```bash
brew install beamivalice/tap/sushi
curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash
sushi pull beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw
hf download sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi --local-dir ~/.sushi/adapters/DeepSeek-1214-XRay-T1

# Terminal 1:
sushi serve \
  --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw \
  --loop ~/.sushi/adapters/DeepSeek-1214-XRay-T1 \
  --loop-depth 1

# Terminal 2:
sushi launch claude
```

---

### Option 3: Already Using Claude Code, Antigravity, or Codex? (Tool + Skill Only)
If you just want to add `cpu-xray` to your existing coding agent setup:

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash
```

---

## How to Use It: Just Ask in One Sentence

Once your agent is open, you don't need to know profiler flags, assembly, or SIMD intrinsics. Just say:

> *"Use `cpu-xray` to optimize my code."*

Or point it at a specific tool or benchmark command:

> *"Use `cpu-xray` to speed up `./my_tool` on `sample_input.json`."*

Behind the scenes, `cpu-xray` handles the parts that usually trip up AI-generated optimizations:
1. **Finds the real wall-clock bottleneck first** so the model doesn't waste time rewriting code that accounts for `< 2%` of runtime.
2. **Shows the model what the compiler actually produced** (missed vectorization, bounds checks in Rust, cache bottlenecks) instead of making it guess from source code alone.
3. **Catches bugs and noisy benchmarks automatically** — stress-testing tricky input sizes before timing, reverting anything that breaks or slows down, and only keeping changes with a repeatable wall-clock speedup[^2].

*(Want to optimize a single function directly from a script or CI without an interactive agent? Run `cpu-xray optimize src/parser.c --function parse_frame --baseline-file src/parser.c --api-base http://127.0.0.1:12345/v1 --model Mistral-5-Nano-95B-A7B-XRay --k 8 --apply`.)*

---

## Which Setup Should You Pick?

| Your Machine | One-Line Flag | Fine-Tuned Adapter | Measured Wall-Clock Results |
| :--- | :--- | :--- | :--- |
| **`64 GB+` Mac (`M1–M5 Max`)** | `--with-mistral` | [`Mistral-5-Nano-95B-A7B-XRay-Sushi`](https://huggingface.co/sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi) | `41–55 tok/s` on a **64 GB M2 Max** (100% in RAM); **`5.1x`** faster Safe Rust (`vs 1.1x` stock), **`9.5x–10.0x`** faster C (`-O2`) on M2 Max. |
| **`128 GB+` Mac Studio** *(or cloud GPUs)* | `--with-deepseek` | [`DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi`](https://huggingface.co/sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi) | `~9 tok/s` streamed on a **128 GB M1 Ultra** (`2,250 tok/s` batch on `4x H200`); **`75%` verified speedup rate** across 5 languages (`1.9x–8.2x` wall time on compiled code, `11.9x` 9-task geomean). |

Code and documentation: **[github.com/jasontitus/cpu-xray](https://github.com/jasontitus/cpu-xray)**.

---

### Methodology & Benchmark Notes

[^1]: **Baseline models & benchmark suite:** The baseline comparison model in Chart A is unmodified **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (full `475 GiB` FP8 served via DeepInfra API), evaluated on the exact same 12-task held-out multi-language suite (`C11`, `Safe Rust`, `C++20`, `Zig`, `Python` — zero overlap with training traces) and timed on the same idle **64 GB Apple M2 Max** as our local `2.7 bpw STQ` fine-tune (`DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi`, `step-000048`). Similarly, `Mistral-5-Nano-95B-A7B-XRay-Sushi` (`step-000210`) is compared directly against unmodified `beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi` on the same M2 Max. All charted speedups in Panel B are **median wall-clock runtimes (`wall_ms`)**.
[^2]: **How wall-clock speedups & correctness are verified:** Before timing, `cpu-xray` runs differential micro-fuzzing across prime and SIMD-lane boundary lengths (`1..131071`, including `4099`), sub-16-byte unaligned pointer offsets (`+1..+7` bytes), `NaN`/`-0.0` float edge cases, and pre-poisoned output buffers. Surviving candidates are timed in interleaved `A-B-B-A` order with `A/A` noise controls; in addition to wall-clock milliseconds, `cpu-xray` cross-checks hardware CPU cycle counters (`proc_pid_rusage`) and P-core residency (`>= 90%`) under the hood so temporary CPU turbo/frequency shifts cannot masquerade as a wall-clock win.
[^3]: **Single-Mac timing tip:** When running final benchmark confirmation on the same Mac serving `Sushi`, keep `Sushi` idle between requests (or stop the server during `cpu-xray confirm`) so background unified-memory traffic does not add noise to cache-bound CPU timings.
