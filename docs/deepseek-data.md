# DeepSeek V4.1 Flash 1017 training data

The optional layer 39 STQ backend and fresh final-adapter scoring use the single-turn encoder in `exl3_mlx.dsv41_chat`. Make the compatible local trainer checkout available to the process that starts training or Studio. See [low-memory training](low-memory-training.md) for the pack requirements.

```sh
export PYTHONPATH="$PWD/../mlx-stq-trainer/src${PYTHONPATH:+:$PYTHONPATH}"
```

## Choose a format

Use one object per line in JSONL. These examples show the supported forms.

```jsonl
{"prompt":"When does the library open?","completion":"At nine in the morning.","source_id":"library-hours"}
{"question":"Which bus serves the park?","answer":"Route 12.","source_id":"bus-map"}
{"messages":[{"role":"system","content":"Answer briefly."},{"role":"user","content":"Where is the pickup desk?"},{"role":"assistant","content":"By the main entrance."}],"source_id":"store-guide"}
{"text":"Seals rest on the rocks near the headland.","document_id":"coast-notes"}
```

* A conversation contains one user message followed by one assistant reply. An initial system message is optional. The encoder also accepts ShareGPT `conversations` with `from` and `value`, `prompt` with `answer`, `input` with `output`, or `instruction` with optional `input` and an `output`.
* For direct answers the native encoder includes the assistant opener and closing think marker in the masked prompt. To supervise an existing reasoning trace, provide `reasoning_content` separately on the assistant message. The native encoder chooses the effort level from the trace length and supervises the trace, its closing marker, the answer and the end token.
* Raw `text` teaches document continuation. Only the beginning token is masked. A text or Markdown file splits at blank lines, with paragraphs from the same file kept together. An empty `prompt` with a `completion` also represents raw text.
* Leave template markers out of your content. Multi-turn conversations, tools, multimodal inputs and preference pairs are unsupported on this backend.

Select the local 40-layer DeepSeek V4.1 pack in Studio for **Check data** and the training preview to use the same native encoder as training. Start Studio with the trainer checkout on `PYTHONPATH`. Check data flags overlong rows before saving. Training preview and training drop overlong rows whole and show the retained counts. A preset name alone cannot provide the pack's tokenizer.

## Preserve the evaluation set

Prefer separate training and validation files. Without a validation file, the trainer uses a deterministic split of independent groups. It respects explicit `train` and `val` assignments. Keep `test` rows separate for fresh evaluation. A single source or a split with no usable examples stops training. For example, a lone Markdown file needs an independent validation document.

Questions are compared after Unicode normalization, case folding and whitespace normalization. Matching token sequences, contexts or shared `source_id`, `document_id` and `group_id` values also connect rows. Fresh test scoring checks for overlap with both training and validation before applying the row limit. Use stable source labels and inspect paraphrases yourself.

Training records the native encoding version, ordered token and label digests, grouping digest and state checksums in `deepseek_states.json`. Keep the original data files and this receipt. Fresh evaluation rejects a changed split or a missing or legacy encoding receipt. For a run made with the older generic tokenizer, use its saved report or start a fresh run with native encoding. Scores from different encodings need separate baselines.

For cached training on a pool of examples and a separate bank of programming questions, see [DeepSeek and LiveCodeBench v6](deepseek-livecodebench.md). The question bank is for generation and testing only.
