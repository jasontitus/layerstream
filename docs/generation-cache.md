# Compare generated answers on one Mac

Use this for MLX Qwen4, Inkling 2 Mini and supported dense Llama and Qwen2 supervised LoRA runs with a frozen prefix. Keep all model shards available. Test a few short questions first. One answer taking an unfamiliar path can hold up the bank.

## In Studio

1. Open **Evaluations** and select a completed run. Choose the built-in engine and **Answers only**. Select the final adapter or up to six saved checkpoints. The base is included.
2. Leave the dataset blank for validation, or enter the path to an independent JSONL file. Each line can be as simple as `{"prompt":"Reply with just the capital of Peru."}`. Add an optional string `answer` for comparison. Existing supervised chat records and prompt/completion pairs also work. The independent bank is checked for matching rendered prompts in training and validation.
3. Choose all selected questions or the first few, set a per-answer token limit and run. Watch the first 32 previews and page through the finished answers. **Token limit reached** marks incomplete output. Open the reference separately if you want it.
4. To see the effect of changing examples, open **Experiments**, keep the validation bank, update count and seed fixed, and enable **Compare generated answers after each trial**. Select a question to compare its actual outputs. Hold back separate test questions when choosing a winning dataset.

The direct mode closes Qwen4’s initial empty `<think>` block before decoding. This can change the answer. For the original prompt including the open reasoning block, use **Scores and answers** with labeled data. Both modes generate greedily from the model's own prior tokens. The labeled scores use the reference as context and can disagree with the free response.

## CLI

```bash
layerstream eval runs/EXAMPLE --engine builtin --fresh --answers-only --tokens 16 --limit 32
layerstream eval runs/EXAMPLE --engine builtin --fresh --answers-only --dataset my-questions.jsonl --tokens 32
layerstream eval runs/EXAMPLE --engine builtin --fresh --generate all --tokens 16
```

The first two commands skip scoring. The third retains the original prompt and also computes scores. The default limit is 32 rows. Use `--generate N` for a subset and `--tokens 1` through `--tokens 128` to bound decoding. To generate at the end of training, add `--generate-bank --answer-tokens 16` to the train command. That uses the validation sample limit. Results are in the training report or in `evaluations/<job>/report.json` for a fresh job. Fresh generation results have a `comparisons` array per model with prompt, optional reference, output, token count including the stop token if reached, and truncation flag.

## What gets reused

- Each distinct prompt gets one set of per-layer attention or recurrent state snapshots and an unquantized boundary tensor. A training cache alone does not include this state.
- A frozen boundary tensor for a continuation is reusable only after exactly the same token history. The decoder evaluates the changed suffix under the selected adapter. When it chooses an unseen continuation, the engine replays from the saved prompt state or the live branch and streams the frozen layers again. Questions that need a new token share a layer sweep in bounded groups.
- Finished answers are reusable across sessions with the same prompt IDs, model identity, adapter content and settings. A shorter preview can reuse either a complete or a longer partial answer. Changing adapter weights forces new decoding even when the frozen histories all match. Changing the frozen boundary or pack invalidates reuse.
- Cache identity uses local file metadata, model configuration and engine versions for the base and a SHA-256 of the actual adapter file. This assumes trusted local weights. Protect the run reports, previews and private `generation-v1` directory inside the boundary cache like the dataset. Each cache entry has a checksum. Its size counts against the boundary cache quota. Stop all users of the cache before removing that subdirectory to reclaim space.

## Measured behavior

M2 Max with 64 GB unified memory, 24 GiB configured budget, 20 GiB MLX allowance, Sushi Qwen4 35B A3B STQ 4 bpw, boundary 38 of 40, rank 4. These are local measurements for short numeric questions. They exclude training.

| Evaluation | Elapsed | Frozen sweeps |
| --- | ---: | ---: |
| First 20 questions, base and final, 4-token limit | 191.62 s | 6 |
| Switch from step 100 to 75, same bank, 4-token limit | 24.92 s | 3 |
| Switch to step 50 with both prior histories present | 12.38 s | 1 |
| Extend base and final from 4 to 16 tokens | 248.56 s | 12 |
| Regenerate 20 final answers from saved histories with answer lookup disabled, suffix loaded | 5.53 s | 0 |
| Reopen 40 answers in a fresh process, evaluation job time | 1.40 s | 0 |
| Reopen 80 answers in a running process, four variants at 16 tokens | 0.28 s | 0 |

The 20-question cold cache wrote about 1.36 GB. All 60 adapter answers finished within 16 tokens. Of 20 base outputs, 17 hit that limit. Two final outputs agreed token for token with ordinary uncached decoding. Regenerating all 20 final outputs from histories reproduced the saved IDs. A longer conversation can be far slower, especially if the adapter changes early tokens.

Two further 12-step runs used identical settings and eight shared questions. One trained on 16 graph examples and the other on 16 register examples. The evaluations took 28.08 and 35.81 seconds with a warm history cache and an eight-token limit. Four previews differed. All 16 tuned outputs reached the cap, so these previews cannot establish which dataset produced better complete responses. After adding reuse of longer partial answers, a separate seven-token request for the 20-question base and final bank reused all 40 outputs without loading frozen layers.

Inkling Mini streams the recurrent prefix for new token histories. See [measured training and generation times](single-machine.md). DeepSeek uses a separate generation path. See the [DeepSeek generation design](deepseek-generation-design.md) for the required engine changes and checks.
