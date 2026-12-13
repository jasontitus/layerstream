# Observatory Lab

Lab reuses run records in the current workspace. Opening Lab, comparing runs and saving reviews do not start inference or training.

## Compare final adapters

1. Finish a supervised LoRA run with validation questions. To compare data changes, keep the base model, questions, reference answers, masking, seed and training settings fixed. Change one set of examples at a time.
2. Open **Lab → Compare**. Select a reference run and up to seven others. The selector matches the configured model name or path and ordered tokenized question bank. Replacing files under the same model path can invalidate the comparison.
3. Choose **Compare**. Expand a question to see its recorded text and reference. Each cell compares the frozen base with that run’s final adapter. A lost match means the base got every supervised next token right and the adapter missed at least one. Check **Protect** to block this regression for that question.
4. Adjust **Acceptance rules** and compare again. Use **Download report** for a JSON snapshot with the rules, per-question scores, training paths and run summaries. This report includes the recorded questions and reference text. Treat it as private.

These are teacher-forced measurements on up to the first 32 validation examples. Each prediction sees earlier reference tokens. Exact match requires all supervised tokens, including supervised ending tokens. Mean loss change is the average across questions of final minus frozen negative log likelihood, with equal weight per question. Smaller is better. The default rules require at least 50% exact matches and no increase in mean question loss. An overlap flagged in the bank blocks promotion. A run must have a complete frozen baseline and a validation record at the final exported step.

Repeatedly tuning against these questions turns them into a development set. Reserve a different file for a final check. In Evaluation, score **final** on that file. Enable the independent score requirement in Lab to apply the same percentage threshold to the most recent independent job and verify its adapter SHA-256. Use the same independent data and sample limit across runs. The gate checks the scored sample only. A missing, failed, stale or incomplete job blocks this check. The report must still be available among the recent evaluation results. The independent check is optional. With it off, the gate relies on validation history and cannot establish that an on-disk export still contains the weights scored during training.

## Serve a local model

Open **Adapters → Serve on this computer** to review and launch one local runner. To compare base and tuned replies sequentially use [Evaluations](runners.md). For opt-in deployment reports see [feedback collection](feedback.md). For training row evidence see [Attribution](attribution.md).

## Try actual responses

**Playground** sends one question to two already running OpenAI-compatible chat services. Configure their model IDs and local URLs, for example `http://127.0.0.1:8000/v1`. You can compare the base with a loaded adapter or use a teacher to draft a correction.

Only **Send to local models** requests generation. Each request uses temperature zero and a reply limit of 1–1024 tokens. The API must support non-streaming `/v1/chat/completions` without authentication. Use trusted loopback services on the Observatory host. No redirects or proxy settings are followed. Check which weights each service actually loads and whether it forwards or logs requests. A model ID alone cannot confirm adapter identity.

Choose a grader under **Grade the answers**.

- **Exact text** compares case-sensitive text after trimming the ends.
- **Contains text** checks a case-insensitive substring.
- **Numeric tolerance** expects one finite number and uses absolute error.
- **JSON object** optionally requires comma-separated top-level keys.
- **Local rubric judge** sends the question, candidate, optional reference and your rubric to a configured judge model for each successful reply. It expects JSON with a boolean `passed` and a string `reason`. Model judgments can be wrong or manipulated by the candidate. Review them yourself.

Playground grades apply only to the generated replies. They never authorize a release. Use **Review this answer** to open a draft in Feedback.

## Review production feedback

Bring a redacted question and answer directly into **Feedback**, or review a Playground draft. Add the reviewer, source and note. A note stays in the review log. A training correction needs a good answer. A preference pair needs a distinct rejected answer as well. A regression question is reserved for validation. Check the text before **Save review**. Records are local plaintext in `runs/.lab/feedback`, with no automatic expiry.

Export each reviewed collection separately. **Use path in Data** fills in the import path. **Import** appends rows to the current draft. Add regression questions to a supervised dataset and preferences to a preference dataset. Review splits and duplicates in Data before saving a new version. JSONL exports under `runs/.lab/exports` contain reviewed examples, feedback IDs and split labels. They omit review notes.

Lab checks training corrections and preference prompts against known validation and test prompts on save and again on export. It blocks test prompts from becoming regression questions and rejects duplicate reviewed examples across collections. Matching ignores case and whitespace. Checks cover saved Data versions, recorded questions and available evaluation files. They can miss paraphrases, implicit splits, moved files and truncated or templated prompts. They cannot guarantee separation from every historical training source. Verify the final dataset yourself and keep the independent test file separate.

## Promote and restore

Choose **Promote** on a passing comparison, select a local MLX, PEFT or Sushi export and add release notes. When independent scoring is required, only the evaluated native format qualifies. Lab rechecks the gates, the run revision and the previous active version. A stale tab must refresh.

Promotion copies adapter weights and configuration into `runs/.lab/models/<version>/adapter`. The adjacent `release.json` records checksums, selected settings, available dataset and cache identifiers, notes, scores and gates. **Adapters** shows the active folder per configured base model and recent history. Download a manifest or restore the previous version after a checksum check. Restoring again toggles back to the version you just replaced.

The active pointer in `runs/.lab/registry.json` is local. Load the selected folder in a compatible runtime yourself. Changing this pointer does not reload a service, convert a model or verify inference compatibility. Keep the workspace private. Local checksums detect accidental changes and do not authenticate a manifest against an attacker with write access.
