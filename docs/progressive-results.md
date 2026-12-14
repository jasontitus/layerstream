# Progressive DeepSeek coding results

## Round two · 14 December 2026

**Both models solved the same four of eight development problems.** T=6 gained zero passes and lost zero passes against stock on the public examples. The eight holdout questions stayed closed. A tie on eight selected tasks gives little information about the general difference between the models.

| Hard LiveCodeBench Lite v6 development set | Stock | T=6 with LoopCD |
|---|---:|---:|
| Passed the public tests | 4 | 4 |
| Finished but failed public tests | 0 | 1 |
| Reached the completion limit | 4 | 2 |
| Repetitive final answer cut short | 0 | 1 |
| Reached the reasoning cap, including some passes | 5 | 5 |
| Generated tokens | 215,399 | 203,308 |
| Generation time | 5 h 32 min | 10 h 28 min |

Both arms ran the same 1.75 bpw pack, Sushi revision `81f6adee`, serial greedy decoding, 46 GiB budget, 36,864 context and 32,768 completion tokens including up to 28,672 reasoning tokens. T=6 used all six passes and previous-pass LoopCD with weight 0.30. The runner, data and budgets changed between rounds. The change in stock's score illustrates why comparing the two training recipes across rounds would be misleading.

The continuation made 15 updates at T=6 with nine contest solutions and six original method exercises. All five recurrent transitions received updates. Training including validation took 2 h 25 min of active time, with a peak of 30.6 GiB reported by MLX. T=6 loss on four separate validation tasks fell from 0.5169 to 0.5123. This did not produce a new development pass. Generating and grading the answers took 16 h, about 87% of combined active time.

On the eighth tuned answer, Sushi stopped a repetitive tail inside an open Python block. The original grader saw a normal stop and reported a public-test failure. The table above uses the corrected classification and retains the original pass count. On the fifth answer, Sushi detected repetitive reasoning, closed the thinking channel, and the program still reached the completion limit.

### Checking the cost of a repeat

We replayed the saved responses through the [development screen](progressive-coding.md#screen-a-change-before-a-long-comparison) and regraded them in Docker. The eight stock answers passed the reuse checks. After all four stock misses also failed at T=6, even four more T=6 passes would only tie stock. The screen correctly skipped those four remaining generations. Reusing the stock answers would save 5 h 32 min and skipping the remaining T=6 generations would save another 3 h 55 min. At the recorded rates, a new checkpoint with this same pattern of failures would still need about 6 h 33 min for those four full-length answers. These are estimates from a replay. The replay itself generated no new tokens.

### Short diagnostic excluded

The first code-only retry of the fifth problem used a rendered chat prompt as plain text at Sushi's raw completions endpoint. On this build the server treats template markers in raw text as user input. Stock received 872 prompt tokens instead of the 853 produced by the training encoder. We excluded this retry. The full comparisons above used the chat endpoint and were unaffected.

Both short-test scripts now pass token IDs and check the returned prompt count. On the three loop diagnostics and eight development items, all 11 DeepSeek input sequences matched the training encoder exactly. We also checked Qwen's control tokens on those prompts. The corrected path still needs a new generation check. The new cache lives under `quick-check/token-ids/`, separate from the excluded run.

## Round one · 13 December 2026

**The trained T=6 adapter did not beat stock.** On eight hard LiveCodeBench Lite v6 development questions, both passed four, stock alone passed one and neither passed three. The only discordant pair favored stock. The paired two-sided exact sign test gives p = 1.0. This small public-test comparison cannot establish a general accuracy gap. The eight independent holdout questions remain unused. No private results enter training.

| Generated programs | Stock | T=6 with LoopCD |
|---|---:|---:|
| Public tests passed | 5/8 | 4/8 |
| Finished but failed a public test | 0 | 1 |
| Hit completion limit | 3 | 3 |
| Reached reasoning cap, including some passes | 7 | 4 |
| Generated tokens | 104,029 | 89,301 |
| End-to-end generation | 2 h 36 min | 4 h 34 min |
| Test execution | 2.81 s | 2.86 s |

Stock passed all four method tasks and one of four standard-input tasks. T=6 passed three method tasks and one standard-input task. The two arms used the same 1.75 bpw Flash 1017 pack on a 64 GiB M2 Max. The local Sushi 1.9.3 build reported revision 0b32741d with local changes. Its binary SHA-256 was `ab7fa431d13dad78870f3543fd15586e52b91152bd0eb849bdbd9da4331d1938`. Each answer began in a new process at greedy high effort, 46 GiB memory budget, 16,384 completion tokens and a 12,288 reasoning limit. DSpark was disabled. The tuned arm used all six passes with LoopCD 0.30 against the previous pass. See the [study protocol](progressive-coding.md) for sampling and selection rules.

### Training diagnostics

| Depth | Updates | Input positions | Stage time | Validation loss at stage depth |
|---|---:|---:|---:|---:|
| 3 | 6 | 1,224 | 20m 52s | 0.4553 |
| 4 | 6 | 1,543 | 24m 09s | 0.3986 |
| 5 | 6 | 1,689 | 30m 20s | 0.3636 |
| 6 | 6 | 1,734 | 35m 40s | 0.3209 |

The four stages took 1 h 51 min in total. The highest reported MLX peak was 16.9 GiB, excluding other process and OS memory. On four separate short training-style exercises the final checkpoint scored 0.5497 at stock depth, 0.3457 at T=3 and 0.3209 at T=6. This loss improved while generated program accuracy failed to improve. All 48 training solutions were standalone functions. They lacked both benchmark interfaces and long problem-solving contexts.

### What to change

- **Data.** The next curriculum has nine standard-input contest tasks and six original class methods. Two of each format stay separate for validation. The 19 programs passed 259 sample and independent small-instance checks. The training split contains 33,837 sequence tokens with 6,779 selected supervision targets. All examples cleared a new screen after the final development answer. Screened data can still have conceptual overlap.
- **Reasoning.** Preserve native reasoning spans so the trainer can apply its stopping guard. Balance supervision between the long context and final program. Raise both arms to 32,768 completion tokens, including up to 28,672 reasoning tokens.
- **Evaluation.** Prompt processing consumed approximately 146 seconds of 25,615 server seconds across the 16 answers, based on logged prefill rates. Full response reuse for unchanged controls and verified speculative decoding are higher priorities than prompt caching alone. On the first seven pairs, a 16-token suffix lookup from stock predicted 282 of 9,785 retokenized T=6 final-answer tokens. This measures neither reasoning overlap nor reuse between adjacent tuned checkpoints.
- **Attribution.** Generate both arms again when the runner or budget changes. Compare LoopCD on and off at fixed T=6. Compare three and six passes with the same weights on separately authored single-file and multi-file repairs. Keep these diagnostics separate from model selection. This study uses one quantization and cannot determine whether a higher precision pack would perform better.

### Where the time went

Of the 9 h 01 min recorded across training and evaluation, training took 20.5% and evaluation took 79.5%. This excludes constructing the data and external experiments. If the same stock answers could be used again, removing only stock generation would leave 6 h 25 min of work. Evaluation would still account for about 71%. The next run changes both the engine and token budget so the control must be regenerated.

## Sushi upgrade and speculative decoding probes

Two independent coding prompts used high effort with a deliberately short cap of 341 reasoning tokens and 512 completion tokens. The 36,864 context and 46 GiB memory budget matched between arms. Each process booted once per prompt and setting. These are short diagnostic runs, one observation per cell. The numbers are server-reported decode rates, excluding startup, prompt processing and test execution.

| Prompt and model | 0b32741d serial | 81f6adee serial | 81f6adee with DSpark | Same output with drafting on the new build |
|---|---:|---:|---:|---|
| 1 · stock | 9.0 | 10.5 | 10.8 | Yes |
| 1 · T=6 | 5.8 | 5.8 | 6.3 | Yes |
| 2 · stock | 9.3 | 9.7 | 10.0 | No |
| 2 · T=6 | 5.8 | 6.0 | 6.4 | No |

All four serial outputs changed across builds. This small sample suggests very little improvement from the engine update alone at T=6. With drafting on the newer build, both first-prompt digests matched. Both second-prompt digests differed and the T=6 answer ran out of tokens with DSpark. A separate check kept DSpark loaded and switched drafting per request. The stock reasoning matched for the first 270 retokenized tokens and the final code matched. At T=6 the reasoning matched for 330 tokens and the program for only three. The disagreement began before the reasoning limit. The one-token difference in the old forced-close log message also appeared on matched outputs. That log included different amounts of forced text and cannot identify the cause. Use serial decoding for the scored comparison.

Run `scripts/probe-speculation.py` with `--serial-only` on the older binary, then with the default settings on the new binary, then with `--loaded --start 1` for the final diagnostic. Use different output files. These are separate from the scored development and holdout sets.

## DeepSeek routed expert probe

On a 38-core M2 Max (Apple8), MLX 0.32.5 and trainer revision `96dfadf`, we checked the vectorized decoder against the trainer on 12 expert matrices, one trunk matrix and a head slice. All 152,248,320 values matched bitwise at FP16 and after widening to FP32. The sample covers expert rates 24, 26, 32 and 40 and trunk rates 64 and 96.

The [routed expert probe](progressive-coding.md#profiling-the-deepseek-trainer-on-apple-silicon) used 256 synthetic token positions and 32 real layer-24 experts. Output and gradient digests matched across all three modes. Median uninstrumented wall time for forward and backward together over ten measured passes per mode was 465 ms with the original decoder, 474 ms with vectorized half output and 391 ms with direct FP32 expert output. This is a 15.9% reduction for this slice. The full optimizer step also reads many more experts, handles attention and updates the loop.

Metal X-Ray `8d4deea` reported a 1,024-thread pipeline limit and 256 bytes of static threadgroup memory for the vectorized decoder. Direct FP32 output removed 192 conversion dispatches and reduced total dispatches from 4,132 to 3,940. Several command buffers lacked valid timestamps, so the wall times above come from separate runs. The study switched to `metal-f32` after the fourth update, retaining all five transition states, Adam step 4 and 19 cached inputs. Different update lengths preclude a clean whole-step speed comparison.
