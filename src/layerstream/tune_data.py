"""Turn user-selected examples into a versioned, model-specific short-answer dataset."""

from __future__ import annotations

import csv
import io
import json
import re
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing
from pathlib import Path

from . import datasets, recipes
from .data import SimpleTokenizerAdapter
from .datasets import digest
from .eval_guard import words
from .local_chat import render
from .local_model import family

QUESTIONS = (
    "prompt",
    "question",
    "instruction",
    "input",
    "message",
    "text",
    "request",
    "query",
    "ticket",
)
ANSWERS = (
    "completion",
    "answer",
    "output",
    "response",
    "label",
    "reply",
    "target",
    "category",
    "class",
)
ROLES = {
    "": "",
    "auto": "",
    "train": "train",
    "training": "train",
    "validation": "val",
    "val": "val",
    "dev": "val",
    "test": "test",
    "holdout": "test",
}


def parse(name, text):
    """Read browser uploads and CLI files with identical rules."""
    if not isinstance(text, str) or len(text.encode()) > datasets.LIMIT:
        raise ValueError("Choose a UTF-8 file up to 4 MiB")
    text = text.lstrip("\ufeff")
    ext = Path(name).suffix.lower()
    if ext in (".csv", ".tsv"):
        reader = csv.DictReader(
            io.StringIO(text, newline=""), delimiter="\t" if ext == ".tsv" else ",", strict=True
        )
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not all(x.strip() for x in fields):
            raise ValueError("Give each column a distinct heading")
        try:
            rows = list(reader)
        except csv.Error as e:
            raise ValueError(f"Check {name}, line {reader.line_num} — {e}") from e
    elif ext == ".json":
        rows = json.loads(text)
        if isinstance(rows, dict):
            rows = rows.get("data", [rows])
    elif ext in (".jsonl", ".ndjson"):
        rows = []
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError as e:
                    raise ValueError(f"{name}, line {i} is not valid JSON") from e
    elif ext in (".txt", ".md"):
        rows = []
        for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip()):
            match = re.fullmatch(r"Q:\s*(.+?)\nA:\s*(.+)", block, re.S | re.I)
            if not match:
                raise ValueError(
                    "Use Q: and A: on separate lines with a blank line between pairs. For documents, use Data → Recipes."
                )
            rows.append(dict(question=match[1], answer=match[2]))
    else:
        raise ValueError("Choose CSV, TSV, JSON, JSONL, or text with Q: and A: pairs")
    if (
        not isinstance(rows, list)
        or not rows
        or not all(isinstance(r, dict) and r and None not in r for r in rows)
    ):
        raise ValueError(f"Check the columns in {name}. Expected one record per row.")
    return describe(Path(name).name, datasets._bounded(rows))


def describe(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    if len(fields) > 128:
        raise ValueError("Choose up to 128 columns")
    lookup = {k.strip().lower(): k for k in fields}

    def guess(keys):
        return next((lookup[x] for x in keys if x in lookup), "")

    return dict(
        name=name, rows=rows, fields=fields, question=guess(QUESTIONS), answer=guess(ANSWERS)
    )


def saved(workspace, version):
    opened = datasets.open_version(workspace, version)
    info = opened["info"]
    if info["objective"] != "sft":
        raise ValueError("Choose a dataset with one desired answer per question")
    rows = iter(opened["rows"])
    # open_version reads in train, val, test order. Never reshuffle a saved bank.
    return describe(
        info["name"],
        [dict(next(rows), split=s) for s in datasets.SPLITS for _ in range(info["counts"][s])],
    )


def sample():
    from .practice import examples

    return [
        describe(
            "Support tickets",
            [
                dict(r, split=ROLES[s])
                for s in ("train", "validation", "test")
                for r in examples("routing", s)
            ],
        )
    ]


def _plain(value):
    if isinstance(value, (dict, list, bool)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return "" if value is None else str(value).strip()


def _pair(row, q, a):
    if "chosen" in row or "rejected" in row:
        raise ValueError("Use Data for preference pairs")
    if q and a:
        if q == a:
            raise ValueError("Choose two different columns")
        prompt = _plain(row.get(q))
        if q == "instruction" and row.get("input"):
            prompt += "\n" + _plain(row["input"])
        return prompt, _plain(row.get(a))
    chat = row.get("messages", row.get("conversations"))
    if isinstance(chat, list) and len(chat) == 2 and all(isinstance(m, dict) for m in chat):
        prompt, reply = chat
        if (
            prompt.get("role", prompt.get("from")) in ("user", "human")
            and reply.get("role", reply.get("from")) in ("assistant", "gpt", "bot")
            and all(
                not m.get("tool_calls") and isinstance(m.get("content", m.get("value")), str)
                for m in chat
            )
        ):
            return _plain(prompt.get("content", prompt.get("value"))), _plain(
                reply.get("content", reply.get("value"))
            )
    raise ValueError("Pick a question and answer column, or supply one user and assistant turn")


def _wrap(kind, prompt):
    if kind == "qwen4":
        return render([dict(role="user", content=prompt)])
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        + prompt
        + "<|end_message|><|message_model|><|content_text|>"
    )


def _normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def clean(files, instruction="", style="plain"):
    if not files or len(files) > 16:
        raise ValueError("Choose 1 to 16 files")
    if style not in ("plain", "label", "json") or len(instruction) > 2000:
        raise ValueError(
            "Check the answer format and keep the task instruction under 2,000 characters"
        )
    rows, origins, seen = [], [], {}
    duplicates = 0
    for file in files:
        name = file["name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Name each source")
        for i, item in enumerate(file["rows"], 1):
            location = f"{name}, row {i}"
            try:
                q, a = _pair(item, file.get("question"), file.get("answer"))
                if not q or not a:
                    raise ValueError("Missing question or answer")
                if any(
                    token in q + a + instruction
                    for token in ("<|im_", "<|message_", "<|end_message|>", "<|content_", "<think>")
                ):
                    raise ValueError("Use the original example without model chat markers")
                if style == "json":
                    try:
                        a = json.dumps(
                            json.loads(a),
                            ensure_ascii=False,
                            allow_nan=False,
                            separators=(",", ":"),
                        )
                    except ValueError as e:
                        raise ValueError(
                            "Invalid JSON answer. Correct it or use the original answers."
                        ) from e
                if style == "label" and "\n" in a:
                    raise ValueError("Use one label per row")
                role = str(item.get("split") or "").strip().lower()
                override = file.get("role") or ""
                if (
                    role not in ROLES
                    or override not in ROLES
                    or (ROLES[role] and ROLES[override] and ROLES[role] != ROLES[override])
                ):
                    raise ValueError("Check the training, development or test assignment")
                split = ROLES[role] or ROLES[override]
                source = _plain(item.get("source")) or name
                if len(source) > 150 or "\n" in source:
                    raise ValueError("Use a short source name")
                key = _normalize(q)
                group = str(
                    item.get("group_id")
                    or item.get("source_id")
                    or item.get("document_id")
                    or item.get("family")
                    or ""
                )
                if group == "raw-" + digest(key):
                    group = ""
                if key in seen:
                    prev, expected, assigned, family_id, origin = seen[key]
                    if expected != a:
                        raise ValueError(f"Conflicting answer for the question at {prev}")
                    if split != assigned or group != family_id:
                        raise ValueError(f"Question overlaps a different split or family at {prev}")
                    if source != origin:
                        raise ValueError(
                            f"Also found in another source at {prev}. Keep one copy for a fair comparison."
                        )
                    duplicates += 1
                    continue
                seen[key] = location, a, split, group, source
                rows.append(
                    dict(
                        prompt=q,
                        completion=a,
                        source=source,
                        split=split,
                        source_id="raw-" + digest(key),
                        group_id=group,
                    )
                )
                origins.append(location)
            except (TypeError, ValueError, AttributeError) as e:
                raise ValueError(f"{location} — {e}") from e
    if not rows:
        raise ValueError("Add examples first")
    datasets._bounded(rows)
    return rows, origins, duplicates


def split_history(workspace, rows, *, reserve=False):
    """Keep the same raw question or family on one side of each comparison across projects."""
    folder = workspace / "runs/autotune"
    path = folder / "exposure.sqlite3"
    if path.resolve() != path:
        raise ValueError("Use local Auto-tune history")
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS roles (digest TEXT PRIMARY KEY, role TEXT)")
        for row in rows:
            keys = [row["source_id"]]
            if row["group_id"]:
                keys.append("group-" + digest(_normalize(row["group_id"])))
            for key in keys:
                past = db.execute("SELECT role FROM roles WHERE digest=?", (key,)).fetchone()
                if past:
                    if row["split"] and row["split"] != past[0]:
                        raise ValueError(
                            f"This question or family was previously assigned to {past[0]}. "
                            "Keep its original split or provide new examples."
                        )
                    row["split"] = past[0]
                elif reserve:
                    if row["split"] not in datasets.SPLITS:
                        raise ValueError("Missing split assignment")
                    db.execute("INSERT INTO roles VALUES (?,?)", (key, row["split"]))


def snapshot(workspace, body):
    model = Path(body["model"]).expanduser().resolve(strict=True)
    kind = family(model)
    style = body.get("format", "plain")
    instruction = body.get("instruction", "").strip()
    raw, origins, duplicates = clean(body["files"], instruction, style)
    if style == "label":
        instruction += "\nReply with just the label."
    elif style == "json":
        instruction += "\nReturn only compact JSON."
    instruction = instruction.strip()
    rows = [dict(r) for r in raw]
    split_history(workspace, rows)
    name = body["name"].strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,55}", name):
        raise ValueError("Give this project a short name using letters, digits, spaces or dashes")
    # Use the raw prompt digest as well as the family ID for stable split assignments after reformatting.
    request = dict(
        rows=rows,
        model=str(model),
        name="tune-" + name.replace(" ", "-"),
        limit=512,
        val=15,
        test=15,
        notes="Auto-tune · " + style,
    )
    audit = datasets.review(workspace, request)
    if audit["issues"]:
        item = audit["issues"][0]
        raise ValueError(f"{origins[item['row'] - 1]} — {item['message']}")
    if "counts" not in audit or audit["counts"]["train"] < 2:
        raise ValueError(
            "Supply at least two training examples and two independent questions for checks."
        )
    if audit["approximate"]:
        raise ValueError("The model tokenizer could not be loaded")
    bank = set(audit["bank"])
    final = set(audit["test"])
    split = [
        ("test" if i in final else "val" if i in bank else "train") for i in range(1, len(rows) + 1)
    ]
    audit_key = {}
    for r, s, loc in zip(raw, split, origins, strict=True):
        key = words(r["prompt"])
        if key and audit_key.setdefault(key, s) != s:
            raise ValueError(
                f"{loc} — near-identical question across splits. Remove it or group related examples."
            )
    counts = Counter(r["source"] for r, s in zip(rows, split) if s == "train")
    if len(counts) > 8:
        raise ValueError("Group the training material into up to eight sources")
    tok = SimpleTokenizerAdapter.load(model)
    max_answer = max(len(tok.encode(r["completion"])) for r, s in zip(rows, split) if s != "test")
    # Pick a common budget independently of the final answers. Check all references fit.
    requested = body.get("tokens")
    tokens = min(128, max(16, max_answer + 4)) if requested in (None, "") else int(requested)
    if not 1 <= tokens <= 128:
        raise ValueError("Choose an answer limit between 1 and 128 tokens")
    if any(len(tok.encode(r["completion"])) >= tokens for r in rows):
        raise ValueError(
            "Increase the answer limit to fit every answer and a stop token. Use Training above 127 answer tokens."
        )
    for s, r in zip(split, rows, strict=True):
        r["split"] = s
    train = [
        r for s, r in zip(split, raw) if s == "train" and r["source"] not in body.get("exclude", [])
    ]
    if len(train) < 2:
        raise ValueError("Keep at least two training examples")
    # Show every source before filling any remaining preview slots.
    examples = list({r["source"]: r for r in reversed(train)}.values())[::-1]
    examples.extend(r for r in train[:3] if r not in examples and len(examples) < 3)
    check = recipes.inspect(train)
    preview = [
        dict(
            question=r["prompt"],
            answer=r["completion"],
            source=r["source"],
            formatted=(instruction + "\n" if instruction else "") + r["prompt"],
        )
        for r in examples
    ]
    info = datasets.review(workspace, request, save=True)
    return dict(
        name=name,
        model=str(model),
        kind=kind,
        version=info["version"],
        counts=info["counts"],
        sources=dict(counts),
        duplicates=duplicates,
        flags=check["flags"],
        preview=preview,
        longest=audit["longest"],
        tokens=tokens,
        format=style,
        instruction=instruction,
        original_instruction=body.get("instruction", "").strip(),
        sha256=info["sha256"],
    )


def load_rows(workspace, plan):
    opened = datasets.open_version(workspace, plan["version"])
    if opened["info"]["sha256"] != plan["sha256"]:
        raise ValueError("The reviewed data changed. Create another plan.")
    instruction = plan["instruction"]
    result = {s: [] for s in datasets.SPLITS}
    for r in opened["rows"]:
        text = (instruction + "\n" if instruction else "") + r["prompt"]
        result[r["split"]].append(dict(r, prompt=_wrap(plan["kind"], text), preserve_prompt=True))
    return result
