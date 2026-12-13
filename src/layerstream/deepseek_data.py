"""Single-span text supervision using the DeepSeek V4.1 release chat encoder."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .data import IGNORE_INDEX, PreparedDataset, TokenizedExample, _read_raw_records
from .quant_cache import token_row_key

ENCODING = "dsv41-chat-single-turn-v1"


@dataclass
class Example(TokenizedExample):
    identities: tuple[str, ...] = ()
    split: str = ""


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty {field} text")
    if any(
        token in value
        for token in ("<｜", "</｜", "<think>", "</think>", "<|im_start|>", "<|im_end|>")
    ):
        raise ValueError(
            "Supply plain text without template markers. Use reasoning_content separately."
        )
    return value


def _fields(record):
    if not isinstance(record, dict) or any(
        k in record for k in ("chosen", "rejected", "tools", "tool_calls", "images")
    ):
        raise ValueError("Expected one text SFT example without tools, images or preferences")
    formats = {"messages", "conversations", "question", "prompt", "instruction", "text"}
    if "instruction" not in record:
        formats.add("input")
    if len(formats.intersection(record)) > 1 or {"completion", "answer"} <= record.keys():
        raise ValueError("Use one DeepSeek record format per row")
    system, reasoning = (
        record.get("system"),
        record.get("reasoning_content", record.get("reasoning")),
    )
    if "messages" in record or "conversations" in record:
        turns = record.get("messages", record.get("conversations"))
        if not isinstance(turns, list) or len(turns) not in (2, 3):
            raise ValueError(
                "Use one user and assistant turn, optionally preceded by a system message"
            )
        roles = []
        bodies = []
        for msg in turns:
            if not isinstance(msg, dict) or msg.get("tool_calls") or msg.get("function_call"):
                raise ValueError("Only text messages are supported")
            role = msg.get("role", msg.get("from"))
            roles.append({"human": "user", "bot": "assistant", "gpt": "assistant"}.get(role, role))
            bodies.append(msg.get("content", msg.get("value")))
        if roles == ["system", "user", "assistant"]:
            if system is not None:
                raise ValueError("Duplicate system message")
            system = _text(bodies[0], "system")
        elif roles != ["user", "assistant"]:
            raise ValueError("Expected a single user turn followed by the assistant")
        prompt, answer = bodies[-2:]
        reasoning = turns[-1].get("reasoning_content", turns[-1].get("reasoning", reasoning))
    elif "text" in record or (record.get("prompt") == "" and "completion" in record):
        if system or reasoning:
            raise ValueError("Raw text cannot include separate system or reasoning fields")
        return None, _text(record.get("text", record.get("completion")), "document"), None, None
    elif "instruction" in record:
        prompt, answer = _text(record["instruction"], "instruction"), record.get("output")
        if record.get("input"):
            prompt += "\n\n" + _text(record["input"], "input")
    elif "input" in record:
        prompt, answer = record["input"], record.get("output")
    elif "question" in record or "prompt" in record:
        prompt = record.get("question", record.get("prompt"))
        answer = record.get("answer", record.get("completion"))
    else:
        raise ValueError("Use messages, prompt/completion, question/answer or raw text")
    return (
        _text(prompt, "user"),
        _text(answer, "assistant"),
        _text(system, "system") if system not in (None, "") else None,
        _text(reasoning, "reasoning") if reasoning not in (None, "") else None,
    )


class Encoder:
    def __init__(self, root):
        try:
            from exl3_mlx import dsv41_chat
        except ImportError as exc:
            raise ImportError(
                "Add mlx-stq-trainer/src to PYTHONPATH for the native DeepSeek encoder"
            ) from exc
        self.chat = dsv41_chat
        self.encoder = self.chat.Encoder(root)
        self.bos = self.encoder.single(self.chat.BOS)

    def encode(self, record, example_id):
        prompt, answer, system, reasoning = _fields(record)
        if prompt is None:
            content = self.encoder.ids(answer)
            if not content:
                raise ValueError("Empty tokenized document")
            ids = [self.bos, *content, self.encoder.eos]
            start, context, response = 1, "", answer
        else:
            ids, start, info = self.encoder.row(prompt, answer, system=system, reasoning=reasoning)
            context = self.chat.prompt_text(
                prompt, system=system, thinking=reasoning is not None, effort=info["effort"]
            )
            response = self.chat.continuation_text(answer, reasoning=reasoning)
        if not (1 <= start < len(ids) - 1 and ids[0] == self.bos and ids[-1] == self.encoder.eos):
            raise ValueError("Invalid native DeepSeek supervision span")
        cache_key = token_row_key(ids)
        content = " ".join(unicodedata.normalize("NFKC", prompt or answer).casefold().split())
        identities = {"content:" + _digest(content), "tokens:" + cache_key}
        if prompt:
            identities.add("context:" + token_row_key(ids[:start]))
        for name in ("document_id", "group_id", "source_id"):
            if record.get(name) is not None and str(record[name]).strip():
                identities.add("source:" + _digest(str(record[name]).strip()))
        split = record.get("split", "")
        if split not in ("", "train", "val", "test"):
            raise ValueError("Expected train, val or test for split")
        return Example(
            example_id=example_id,
            cache_key=cache_key,
            group_id=_digest(content),
            input_ids=ids,
            labels=[IGNORE_INDEX] * start + ids[start:],
            prompt_text=context,
            response_text=response,
            identities=tuple(sorted(identities)),
            split=split,
        )


def _records(path):
    if path.is_dir():
        for name in ("train.jsonl", "train.json", "train.csv"):
            if (path / name).is_file():
                yield from _read_raw_records(path / name)
                return
        for child in sorted(path.iterdir()):
            if child.suffix.lower() in (".txt", ".md") and child.is_file():
                yield from _records(child)
    elif path.suffix.lower() in (".txt", ".md"):
        raw = path.read_text(encoding="utf-8")
        source = _digest(raw)
        for block in raw.split("\n\n"):
            if block.strip():
                yield {"text": block, "source_id": source}
    else:
        yield from _read_raw_records(path)


def _read(path, encoder, prefix, limit, splits):
    examples = []
    dropped = 0
    for index, record in enumerate(_records(Path(path).expanduser())):
        try:
            ex = encoder.encode(record, f"{prefix}_{index}")
            if ex.split and ex.split not in splits:
                raise ValueError(
                    f"Row explicitly reserved for {ex.split}, incompatible with this split"
                )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"DeepSeek {path}, row {index + 1}. {exc}") from exc
        if ex.seq_len > limit:
            dropped += 1
        else:
            examples.append(ex)
    if not examples:
        raise ValueError(f"No usable DeepSeek rows in {path} within {limit} tokens")
    return examples, dropped


def check_overlap(prior, held):
    seen = {key for ex in prior for key in ex.identities}
    if any(seen.intersection(ex.identities) for ex in held):
        raise ValueError(
            "DeepSeek held-out rows overlap a prior split by question, tokens or source"
        )


def _split(rows, seed):
    # Connect repeated questions and source aliases transitively before splitting.
    parent = list(range(len(rows)))
    owners = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        for key in row.identities:
            parent[root(i)] = root(owners.setdefault(key, i))
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(root(i), []).append(row)
    validation = set()
    movable = []
    for i, group in groups.items():
        fixed = {x.split for x in group if x.split}
        if len(fixed) > 1:
            raise ValueError("DeepSeek train and validation overlap by question or source")
        if "val" in fixed:
            validation.add(i)
        elif not fixed:
            movable.append(i)
    if not validation and movable:
        movable.sort(key=lambda i: _digest(f"{seed}:{groups[i][0].group_id}"))
        validation.update(movable[: max(1, round(len(groups) * 0.15))])
    train, val = [], []
    for i, row in enumerate(rows):
        (val if root(i) in validation else train).append(row)
    if not train or not val:
        raise ValueError(
            "DeepSeek needs independent training and validation groups. Supply a separate validation file."
        )
    return train, val


def prepare_dataset(path, encoder, *, val_data_path=None, max_seq_len, seed, split_validation=True):
    if not split_validation:
        held, dropped = _read(path, encoder, "test", max_seq_len, {"test"})
        return PreparedDataset(held, [], dropped, "sft")
    allowed = {"train"} if val_data_path else {"train", "val"}
    train, dropped = _read(path, encoder, "row", max_seq_len, allowed)
    if val_data_path:
        val, extra = _read(val_data_path, encoder, "val", max_seq_len, {"val"})
        dropped += extra
    else:
        train, val = _split(train, seed)
    check_overlap(train, val)
    return PreparedDataset(train, val, dropped, "sft")


def provenance(ds):
    groups = [[ex.identities for ex in split] for split in (ds.train, ds.val)]
    return dict(encoding=ENCODING, groups_sha256=_digest(json.dumps(groups, separators=(",", ":"))))


def verify_receipt(record, ds, key):
    if not isinstance(record, dict) or record.get("encoding") != ENCODING:
        raise ValueError(
            "Missing native DeepSeek receipt. Legacy validation cannot be reinterpreted safely."
        )
    if (
        record.get("train") != [key(x) for x in ds.train]
        or record.get("validation") != [key(x) for x in ds.val]
        or record.get("groups_sha256") != provenance(ds)["groups_sha256"]
    ):
        raise ValueError("Training or validation tokens, labels or sources changed")
