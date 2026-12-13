# Progressive DeepSeek coding results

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
