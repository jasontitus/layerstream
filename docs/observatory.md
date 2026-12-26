# Comparing training data in Observatory

Start `uv run layerstream ui --workspace "$PWD" --port 8765` on a trusted computer. Open [the local dashboard](http://127.0.0.1:8765). Keep the UI on loopback. It can read local files, start processes and execute an explicitly supplied evaluation command. Treat the workspace, configuration files and every worker as trusted.

## Make a dataset

1. In **Data**, choose a name. Import a path or add examples. Use a local model path under **Model and split settings** for accurate token counts. A fallback byte count is approximate.
2. Choose **Check data**. Inspect the supervised text, fix flagged rows, and check the split counts. A question bank is a validation set used repeatedly during tuning. Reserve a separate test for the end.
3. **Save version** writes JSONL splits, hashes, split assignments and notes under `datasets/<name>/<version>/`. Open **Edit copy** to make changes. Unsaved edits live in the browser. Keep the same dataset name to preserve previous group assignments. Choose **Train** to load the saved paths into the training form.

| Goal | Example data | What gets scored |
|---|---|---|
| Teach a response or structured output | Prompt and completion, question and answer, instruction and output | Completion tokens |
| Teach conversational behavior | A list of messages ending with an assistant response | Last assistant turn with prior turns as context |
| Adapt to document text | Text or Markdown files, text records | Next tokens in the text |
| Teach a preference | One prompt with chosen and rejected responses | A DPO pair in a supported backend |
| Test specific behaviors | Held-out prompts and reviewed reference answers | Per-question loss and exact matches in standard SFT |

Looped SFT uses supervised examples. Qwen4's native chat formatting expects text-only `messages`. Inspect supervision if using another format. The editor handles up to 10,000 records and 4 MiB. Use file paths directly in Training for larger corpora. For a directory containing a train file the importer reads that file. Otherwise it reads text documents. A single imported document keeps its paragraphs together.

Use at least three independent groups. Assign examples to training, the question bank or the final test in the composer, or use a `split` field with `train`, `val` or `test`. Unassigned groups in a new dataset default to roughly 80/10/10. Repeated prompts and shared source, document or group IDs stay together. Additional groups normally go to training on later versions. Exact duplicate and conflicting targets are flagged. These checks cannot detect paraphrases, factually wrong answers or contamination in the base model. Review the examples and remove sensitive material before sharing files.

## Compare two versions

Choose one change, such as replacing graph examples with arithmetic examples. Hold the model, bank, initialization, seed, optimizer, training budget and tokenizer fixed. Avoid warm-starting just one variant. Record the change in the version note.

* **Quick comparison** requests a fresh LoRA SFT run with four single-row updates and scores up to eight validation rows before training and after steps 2 and 4. It skips free generation. A larger dataset will be sampled and a changed row may never be used. Use a small controlled slice or enough normal training steps to cover your data. The shortcut's end-to-end latency has not been measured.
* **Evaluations** tracks the first 32 validation examples at most, subject to the validation row limit. Choose another run with the same model path and matching bank, then select a step. The view compares token sequences and supervision boundaries, reports changes in the training rows for sets up to 10,000, and warns about other setting differences. It falls back to the other run's latest score when no corresponding step exists. The comparison is observational. Use multiple seeds before relying on a small difference.
* Loss measures how likely the reference tokens became. Exact match requires every greedy next-token prediction along the reference to agree, including the end token. Chat formatting can account for much of the loss change. Use **New evaluation** for separate base, checkpoint and export scoring, answer-only loss or optional generated samples. Leave the path blank for validation. Use the final test only after selecting a candidate. Fresh scoring supports standard MLX and Torch suffix LoRA SFT and needs the original training files and compatible weights. Each fresh job writes a separate report under the run's `evaluations/` folder.
* Filter **Question bank**, **Generated answers**, **Auto-tune → Answers**, and **Lab → Compare** by outcome (**Lost**, **Missed**, **Fixed**, **Token cap**, or **Trials / Candidates differ**) to isolate regressions immediately. Generated answer views group misses into deterministic failure modes (token-limit truncation, empty replies, invalid JSON syntax, missing JSON keys, wrapper text, case/whitespace differences, and value mismatches), support side-by-side trial-vs-trial comparisons in **Auto-tune**, and link directly to **Trace in Attribution** (with **Find in Data** jumping to the exact training row) or **Add correction** in **Lab → Feedback**.

## How quickly does feedback arrive?

Earlier Qwen4 Sushi STQ trials used a 64 GiB M2 Max with a 24 GiB target, rank 4, two adapted layers and BF16 cache storage. These figures start at the first worker telemetry sample and exclude browser launch, queue and refresh delays.

| Training set | Cached rows reused | Base scores | Updated scores at step 4 | Step 12 scores | Export and final evaluation complete |
|---|---:|---:|---:|---:|---:|
| 16 graph-distance examples | 24 | 4.5 s | 13.3 s | 37.0 s | 40.7 s |
| 16 register-arithmetic examples | 24 | 4.8 s | 16.6 s | 45.1 s | 49.5 s |

Both runs used the same eight bank questions and two rows per update. Switching to register examples reduced mean validation NLL from 3.997 to 3.636. Six questions had lower loss and two had higher loss. Neither adapter matched a complete response. The [local comparison](http://127.0.0.1:8765/?run=question-bank-register&view=Evaluations&compare=question-bank-distance) requires those two runs in the workspace.

The separate 100-step cold run took 847 seconds, including 658 seconds to build the cache. Reusing all rows would remove most of that cache cost. The remaining 189 seconds are an arithmetic breakdown of the cold run. Full-size training times for Inkling 2 Mini, Qwen3.8 Flash Next and DeepSeek V4.1 Flash 1017 remain unknown.

## Monitoring and distribution

**Dashboard** shows progress, validation history and a safe stop during optimization. **Performance** shows device allocations where available, process RSS, host RAM, swap, I/O and throughput. Host counters include other processes. Device allocation and RSS can overlap on unified memory. New training jobs sample about every two seconds. The display uses a bounded history and retains the measured peak. Raw logs remain in the run directory.

The ETA separates cache readiness from optimization. It needs at least two observations, uses recent step times and estimates evaluation and checkpoint costs from observed events. Optional generation and external engines have unpredictable duration. The estimate then covers optimization only. In a retrospective replay of the 100-step run, the estimator predicted 98 seconds at step 50 with 101 seconds remaining and 58 at step 75 with 57 remaining. A busy machine or different sequence lengths can change this substantially.

For parallel comparisons, start one worker per capable computer with `uv run layerstream node --name worker-1 --workspace "$PWD"`. Use unique names and the same absolute paths on a trusted shared filesystem with locking, hard links and atomic rename. Use one coordinator. Check the selected worker's memory and backend in **Cluster**. Assigned workers accept built-in evaluation and JSONL tracking, with shard deletion disabled.

Build the union of candidate training rows and validation questions once with **Cache only**. Use the same cache path, model, boundary, precision and tokenizer for each trial. **Require cache** checks all rows and fails on a miss. New or rewritten text changes the token sequence and needs new cached activations. Reordering, removing or recombining existing rows can reuse them. Keep different variants in separate output directories. Workers can run variants concurrently. They do not share optimizer state, synchronize gradients or split an individual training step. A remote worker polls every one to three seconds. See [network workers](network-workers.md) for resident processes, transfer estimates and the separate experimental browser protocol. Stale assignments need inspection before retrying, especially if a worker lost its network connection.

## Local runners

[Serving and evaluations](runners.md) covers sequential comparisons, model IDs, GGUF disk settings and rescoring DeepSeek validation states. External evaluations measure the serving endpoint. Process-level memory readings for an evaluation client do not include a separate server.

## Review notes

The review found and corrected wrong-worker fit estimates, excessive automatic RAM cache sizing, mislabeled validation previews, double counting of dropped independent rows and omitted in-progress validation costs in ETA calculations. Regression coverage includes interrupted log writes, duplicate jobs, path restrictions, stale workers, edited splits, cross-set overlap, adapter reloads and a worker subprocess. The worker test used one physical host. Multi-host performance, physical low-memory hardware and other full-size checkpoints remain unverified.
