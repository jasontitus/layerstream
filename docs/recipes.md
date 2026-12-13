# Turning documents into reviewed examples

Open **Data → Documents, quality checks and team review** in Studio. You can inspect an existing draft immediately. To make new examples, open **Make examples from a document**.

## Start from a source

Choose a path on the machine running Studio, or paste plain text and give it a stable source name. Use material you have permission to train on. Preview the passages, then pick one of two routes.

* **Add all passages as text** teaches the model to continue the document. For code, check that the boundaries make sense. The splitter prefers paragraph, line and word boundaries and can divide long functions.
* **Generate examples with a local teacher** drafts answers from a selected passage. Choose questions and answers for chat training, paraphrases to practice the same answer with different questions, or preference pairs to compare a chosen answer with a deliberately worse alternative. Store preference pairs in a separate DPO dataset. Check that the rejected answer is actually worse.

Each DPO run computes fresh base-model reference scores for the chosen and rejected responses. Even with a complete activation cache, allow for this extra work before the first update. Scores stay in memory for that run and account for which tokens belong to the answer. Changing the prompt boundary can therefore change a score even when the combined tokens are identical.

Studio reads UTF-8 text, Markdown, code, saved HTML, Word DOCX paragraphs and text in unlocked PDFs of up to 250 pages. Save web pages locally first. The HTML importer drops scripts and styles and does not fetch resources. Scanned documents need OCR first. Check extracted text for missing tables, broken formulas and changes in reading order. Only open trusted documents. Parsers run in the Studio process and compressed documents can expand considerably in memory. For PDF support, launch with the optional reader once your machine is free.

```sh
uv run --with 'pypdf>=6' layerstream ui
```

An input file can be up to 16 MiB. Each draft can have up to 10,000 rows or 4 MiB of serialized examples, whichever comes first. The default passage length is 1,200 characters. Adjust it to fit the target tokenizer, then use **Check data** to verify actual sequence lengths.

Each extracted example includes the source filename or label, content digest, page number for PDFs, passage number and passage digest. Generated examples also retain the teacher model label, method, supporting quote and answer digest. The label and content digest tie related rows together when splitting. Reusing the same filename for different documents groups them together. Use distinct stable names and at least three independent source groups for training, the question bank and the final test.

## Use a teacher privately

Start a trusted local server that accepts JSON chat completions. Enter its model name and port. **Generate from selected passage** sends that one passage and generation instructions to `127.0.0.1` at `/v1/chat/completions`. Check the teacher's own logging and forwarding settings before using private data. Studio accepts no remote URLs, redirects or API keys here. Other preparation steps make no teacher requests.

Ask for one to six examples at a time. A response must be a JSON object such as

```json
{"examples":[{"question":"How many wheels are on the cart?","answer":"Four.","quote":"The cart has four wheels."}]}
```

For a preference pair each object also needs a `rejected` string. Studio skips suggestions without a verbatim supporting quote and paraphrases whose answers differ from the first accepted answer. A quote alone cannot establish correctness. Compare each suggestion with its original passage, especially facts, numbers and negation. Generated candidates are separate from your draft until you review and copy them. Save candidates for review before leaving the page.

## Find weak examples

**Inspect quality** checks the current draft or pending candidates without loading model weights. Filter to warnings and use **Edit in draft** to fix existing rows. Checks include malformed records, placeholders, repeated prompts, conflicting answers, unusually similar wording, edits since extraction or review, and weak support from a quote. Similarity uses approximate word-pair overlap in the first 256 words. It can miss paraphrases. Conflicting answers can be legitimate alternatives.

Topics use your `topic`, `category` or `task` labels first, then simple text patterns. Estimated effort uses context and target length, with short examples up to 40 words and medium examples up to 160 words. Scores start at 100, lose 25 per quality warning and 50 for any privacy warning, and stop at zero. They help prioritize review and do not predict training gains.

The privacy scan looks for email addresses, phone numbers, identifier patterns and some common credentials. A match in a selected passage blocks teacher generation. Remove sensitive content before saving or sharing. The scan misses some data and can flag benign numbers. Inspect originals, rejected responses, quotes and metadata yourself.

## Review with others

1. For an existing draft run **Check data** to preserve the current train, bank and test assignments. Small or incomplete drafts can go to review before splitting. For generated candidates the source groups travel with the examples and split assignment happens later.
2. Give the review a name and click **Save for review**. Others using the same trusted workspace can open it in **Review inbox**. Click **Refresh** to find new reviews.
3. Enter your name, correct the JSON if necessary and add a note. **Approve**, **Request edits** or **Reject** saves the decision. If someone else updated that example first, reopen the review and reconcile the changes. The original and decision history are available beneath the editor.
4. Copy approved rows to a new draft or append to an existing draft. Use **Replace draft** when the current draft is the one you submitted for review to avoid duplicating it. Check quality and run **Check data** again. Save the version before using it for training.

Review copies, originals, latest corrections and decision notes remain in `datasets/.review/` in the workspace. Delete the relevant review JSON file when it is no longer needed and no one is editing it. A copied row carries a review reference, revision number and content digest. Notes and reviewer names stay in the review file. Later decisions do not change copies already made. Names are self-reported. Use local access controls and keep Studio on loopback. This workflow assumes trusted collaborators with access to the same workspace and provides no user authentication or enforced approval policy.
