"""Local dataset drafts, supervision audits and reproducible split snapshots."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from . import deepseek_data
from .config import VALID_OBJECTIVES, text_model_type
from .data import (
    IGNORE_INDEX,
    SimpleTokenizerAdapter,
    TokenizedExample,
    _check_pair_prompt,
    _ByteFallbackTokenizer,
    _extract_sft_pair,
    _read_raw_records,
    prepare_dataset,
    tokenize_records,
)
from .loss import ordered_pairs, shifted_span_tags
from .quant_cache import token_row_key
from .telemetry import json_file

SPLITS = ("train", "val", "test")
LIMIT = 4 * 1024 * 1024
METRICS = (
    "nll", "nll_sum", "supervised_tokens", "dpo_score", "dpo_anchor_nll",
    "code_nll", "code_head_nll", "code_top1_miss", "exact",
)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def encode(rows):
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows
    )


def _bounded(rows):
    if len(rows) > 10000 or len(encode(rows).encode()) > LIMIT:
        raise ValueError(
            "The row editor supports 10,000 records and 4 MiB. Use Training for larger files."
        )
    return rows


def load_source(workspace, source):
    if not source:
        raise ValueError("Choose a file or folder")
    path = (workspace / Path(source).expanduser()).resolve()
    files = (
        [path]
        if path.is_file()
        else [
            f
            for f in path.iterdir()
            if f.suffix.lower() in (".md", ".txt", ".jsonl", ".json", ".csv")
        ]
    )
    if any(not f.is_file() for f in files) or sum(f.stat().st_size for f in files) > LIMIT:
        raise ValueError("Import a regular file or small document folder up to 4 MiB")
    rows = _read_raw_records(path)
    if path.suffix.lower() in (".md", ".txt") and path.is_file():
        for r in rows:
            r["source_id"] = path.name
    return dict(rows=_bounded(rows))


def library(workspace):
    result = []
    for p in (workspace / "datasets").glob("*/*/manifest.json"):
        if p.parent.name.startswith(".") or p.resolve() != p:
            continue
        m = json_file(p)
        if m and m.get("version") == p.parent.name and m.get("name") == p.parent.parent.name:
            result.append(dict(m, paths={k: str(p.parent / (k + ".jsonl")) for k in SPLITS}))
    return sorted(result, key=lambda x: x["created"], reverse=True)


def open_version(workspace, version):
    item = next((x for x in library(workspace) if x["version"] == version), None)
    if not item:
        raise ValueError("Unknown dataset version")
    rows = []
    for split, path in item["paths"].items():
        p = Path(path)
        if p.is_symlink() or digest(p.read_text()) != item["sha256"][split]:
            raise ValueError(f"Saved {split} data changed on disk")
        rows.extend(_read_raw_records(p))
    return dict(rows=_bounded(rows), info=item)


def _check_row(row, objective):
    if not isinstance(row, dict):
        raise ValueError("Expected a JSON object")
    if objective == "dpo":
        a, b = row.get("chosen"), row.get("rejected")
        if isinstance(a, str) and isinstance(b, str):
            if not row.get("prompt", "").strip() or not a.strip() or not b.strip():
                raise ValueError("Supply a prompt and both responses")
        elif not (isinstance(a, list) and isinstance(b, list)):
            raise ValueError("Use two strings or two complete conversations")
    else:
        if "chosen" in row or "rejected" in row:
            raise ValueError("Select DPO for preference pairs")
        for k in (
            "prompt",
            "completion",
            "answer",
            "text",
            "input",
            "output",
            "instruction",
            "question",
        ):
            if k in row and not isinstance(row[k], str):
                raise ValueError(f"{k} must be text")
    for key in ("messages", "conversations", "chosen", "rejected"):
        chat = row.get(key)
        if isinstance(chat, list):
            if len(chat) < 2 or not all(
                isinstance(m, dict) and isinstance(m.get("content", m.get("value")), str)
                for m in chat
            ):
                raise ValueError("Use text messages with context and a final assistant reply")
            if not chat[-1].get("content", chat[-1].get("value", "")).strip():
                raise ValueError("Empty assistant reply")
            if any(m.get("tool_calls") for m in chat):
                raise ValueError("Structured tool calls require an explicit text format")


def _encoder(workspace, model, objective):
    local = workspace / Path(model).expanduser()
    raw = json_file(local / "config.json", {})
    cfg = raw.get("text_config") or raw
    kind = text_model_type(raw)
    if kind.startswith("deepseek_v41") and objective == "dpo":
        raise ValueError("DPO is unsupported by the native DeepSeek V4.1 STQ trainer")
    if kind.startswith("deepseek_v41") and cfg.get("num_hidden_layers") == 40:
        if objective != "sft":
            raise ValueError("DeepSeek V4.1 Flash 1017 requires SFT")
        return deepseek_data.Encoder(local), True
    return SimpleTokenizerAdapter.load(str(local) if local.is_dir() else model), False


def preview(workspace, model, data, *, objective, **options):
    tok, native = _encoder(workspace, model, objective)
    if native:
        return deepseek_data.prepare_dataset(data, tok, **options)
    return prepare_dataset(data, tok, objective=objective, **options)


def _audit(rows, tok, objective, limit, *, native=False):
    seen, answers, owners = {}, {}, {}
    previews, issues, duplicates = [], [], []
    stats = dict(tokens=0, targets=0, longest=0, overlong=0)
    parent = list(range(len(rows)))
    identities = []

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pre_errors: dict[int, Exception] = {}
    batched_by_row: dict[int, list] | None = None
    if not native and rows:
        valid_indices: list[int] = []
        valid_rows: list[dict] = []
        for idx, row in enumerate(rows):
            try:
                _check_row(row, objective)
            except (TypeError, ValueError, KeyError, AttributeError, IndexError) as exc:
                pre_errors[idx] = exc
            else:
                valid_indices.append(idx)
                valid_rows.append(row)
        if valid_rows:
            try:
                all_exs, _ = tokenize_records(tok, objective, 10**9, valid_rows, "preview")
            except (TypeError, ValueError, KeyError, AttributeError, IndexError):
                batched_by_row = None
            else:
                batched_by_row = {idx: [] for idx in valid_indices}
                if objective == "dpo":
                    for ex in all_exs:
                        k = int((ex.pair_id or "preview_pair_0").rsplit("_", 1)[1])
                        batched_by_row[valid_indices[k]].append(ex)
                else:
                    for ex in all_exs:
                        k = int(ex.example_id.rsplit("_", 1)[1])
                        batched_by_row[valid_indices[k]].append(ex)

    for i, row in enumerate(rows):
        try:
            if i in pre_errors:
                raise pre_errors[i]
            if native:
                _check_row(row, objective)
                examples = [tok.encode(row, f"preview_{i}")]
            elif batched_by_row is not None:
                examples = batched_by_row.get(i, [])
            else:
                _check_row(row, objective)
                examples, _ = tokenize_records(tok, objective, 10**9, [row], "preview")
            if not examples or any(not e.response_text.strip() for e in examples):
                raise ValueError("Empty target")
            ex = examples[0]
            prompt = ex.prompt_text.strip()
            targets = tuple(e.response_text.strip() for e in examples)
            if len(targets) == 2 and targets[0] == targets[1]:
                raise ValueError("Chosen and rejected answers are identical")
            # Raw text has no common prompt. Its contents identify the example.
            key = digest("prompt:" + prompt if prompt else "text:" + targets[0])
            keys = {key, digest("group:" + ex.group_id)}
            if native:
                keys.update(digest("native:" + k) for k in ex.identities)
                # Preserve assignments from saved versions using generic chat formatting.
                try:
                    old_prompt, old_answer, old_group = _extract_sft_pair(row)
                except ValueError:
                    pass  # No previous generic schema for prompt/answer pairs.
                else:
                    keys.add(digest("group:" + old_group))
                    keys.add(
                        digest(
                            "prompt:" + old_prompt.strip()
                            if old_prompt.strip()
                            else "text:" + old_answer.strip()
                        )
                    )
            for name in ("source_id", "group_id", "document_id"):
                if row.get(name):
                    keys.add(digest("group:" + str(row[name])))
            identities.append(keys)
            for ident in keys:
                parent[root(i)] = root(owners.setdefault(ident, i))
            pair = (key, targets)
            if pair in seen:
                duplicates.append(i)
                issues.append((i, f"Duplicate of row {seen[pair] + 1}"))
            elif key in answers and answers[key] != targets:
                issues.append((i, "Same prompt with different answers. Review before saving."))
            seen.setdefault(pair, i)
            answers[key] = targets
            n = max(e.seq_len for e in examples)
            stats["longest"] = max(stats["longest"], n)
            stats["tokens"] += sum(e.seq_len for e in examples)
            stats["targets"] += sum(sum(x != -100 for x in e.labels[1:]) for e in examples)
            if n > limit:
                stats["overlong"] += 1
                issues.append(
                    (i, f"{n} tokens exceeds {limit}. Shorten the row or raise the limit.")
                )
            if len(previews) < 4:
                previews.append(
                    dict(
                        row=i + 1,
                        context=ex.prompt_text[:500],
                        targets=[e.response_text[:500] for e in examples],
                        length=n,
                    )
                )
        except (TypeError, ValueError, KeyError, AttributeError, IndexError) as exc:
            issues.append((i, str(exc)))
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    return (
        dict(
            stats,
            groups=len(groups),
            rows=len(rows),
            issues=[dict(row=i + 1, message=x) for i, x in issues[:100]],
            issue_count=len(issues),
            duplicates=duplicates,
            previews=previews,
        ),
        list(groups.values()),
        identities,
    )


def _assign(groups, identities, previous, recipe, rows):
    # Preserve every prior split assignment, including examples removed and later re-added.
    known = {}
    for f in previous:
        mapping = json.loads(f.read_text())
        known.update(mapping)
    sets = {s: [] for s in SPLITS}
    unseen = []
    mapping = {}
    for group in groups:
        keys = set().union(*(identities[i] for i in group))
        fixed = {known[k] for k in keys if k in known}
        fixed.update(rows[i]["split"] for i in group if rows[i].get("split"))
        if fixed.difference(SPLITS):
            raise ValueError("Use train, val or test for split")
        if len(fixed) > 1:
            raise ValueError("A source now joins previously separate splits. Fix the source IDs.")
        if fixed:
            sets[fixed.pop()].append((group, keys))
        else:
            unseen.append((group, keys))
    unseen.sort(key=lambda pair: digest(str(recipe["seed"]) + min(pair[1])))
    for split in ("test", "val"):
        # Keep the bank and final holdout fixed while adding training examples.
        wanted = 1 if known or sets[split] else max(1, round(len(groups) * recipe[split] / 100))
        take = max(
            0,
            min(
                wanted - len(sets[split]),
                len(unseen) - int(not sets["train"]) - int(split == "test" and not sets["val"]),
            ),
        )
        sets[split].extend(unseen[:take])
        unseen = unseen[take:]
    sets["train"].extend(unseen)
    if any(not part for part in sets.values()):
        raise ValueError(
            "Each split needs an independent group. Add examples or restore missing groups."
        )
    indices = {}
    for split, part in sets.items():
        indices[split] = sorted(i for group, _ in part for i in group)
        for _, keys in part:
            mapping.update(dict.fromkeys(keys, split))
    return indices, mapping


def review(workspace, body, save=False):
    rows = _bounded(body["rows"])
    if not rows:
        raise ValueError("Add examples first")
    name = body["name"].strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Use a dataset name with letters, numbers, underscores or dashes")
    objective = body.get("objective", "sft")
    limit = int(body.get("limit", 512))
    recipe = {k: int(body.get(k, d)) for k, d in [("seed", 42), ("val", 10), ("test", 10)]}
    if (
        objective not in VALID_OBJECTIVES
        or limit < 2
        or min(recipe["val"], recipe["test"]) <= 0
        or recipe["val"] + recipe["test"] >= 100
    ):
        raise ValueError("Check the objective, sequence limit and split percentages")
    model = body.get("model", "").strip()
    tok, native = _encoder(workspace, model, objective)
    audit, groups, ids = _audit(rows, tok, objective, limit, native=native)
    audit["approximate"] = not native and isinstance(tok.impl, _ByteFallbackTokenizer)
    if audit["issue_count"] or len(groups) < 3:
        if save:
            raise ValueError(
                "Resolve the flagged rows and provide at least three independent groups"
            )
        return audit
    dest = workspace / "datasets" / name
    if dest.resolve() != dest:
        raise ValueError("Dataset folder cannot be a symbolic link")

    def split():
        return _assign(
            groups,
            ids,
            [f for f in dest.glob("*/groups.json") if not f.parent.name.startswith(".")],
            recipe,
            rows,
        )

    parts, _ = split()
    audit["counts"] = {s: len(part) for s, part in parts.items()}
    audit["bank"] = [i + 1 for i in parts["val"]]
    audit["test"] = [i + 1 for i in parts["test"]]
    if not save:
        return audit
    dest.mkdir(parents=True, exist_ok=True)
    # Native replay workers on Windows only import the tokenizer and question bank.
    import fcntl

    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        parts, mapping = split()
        files = {s: encode([rows[i] for i in part]) for s, part in parts.items()}
        info = dict(
            name=name,
            model=model,
            objective=objective,
            limit=limit,
            recipe=recipe,
            notes=str(body.get("notes", ""))[:1000],
            sha256={k: digest(v) for k, v in files.items()},
        )
        version = digest(json.dumps(info, sort_keys=True))[:16]
        folder = dest / version
        if not folder.exists():
            info.update(
                version=version,
                created=time.time(),
                approximate=audit["approximate"],
                counts={s: len(part) for s, part in parts.items()},
                tokens=audit["tokens"],
                targets=audit["targets"],
            )
            with tempfile.TemporaryDirectory(dir=dest, prefix=".draft-") as tmp:
                for s, v in files.items():
                    (Path(tmp) / (s + ".jsonl")).write_text(v)
                (Path(tmp) / "groups.json").write_text(json.dumps(mapping, sort_keys=True))
                (Path(tmp) / "manifest.json").write_text(json.dumps(info, indent=2))
                Path(tmp).rename(folder)
        return open_version(workspace, version)["info"]


def row_key(ex: TokenizedExample) -> str:
    """Versioned identity of the scored row, independent of split and file position."""
    role = "sft"
    if getattr(ex, "pair_id", None) is not None:
        role = "chosen" if ex.is_chosen else "rejected"
    renderer = deepseek_data.ENCODING if isinstance(ex, deepseek_data.Example) else getattr(ex, "renderer", "generic-v2")
    mask = getattr(ex, "span_mask", None)
    end = getattr(ex, "think_end_ids", ())
    # Native evaluation can supply only the content-addressed input key. With
    # tokenized rows hash the actual IDs, even if a caller reused a stale key.
    inputs = token_row_key(ex.input_ids) if hasattr(ex, "input_ids") else ex.cache_key
    metadata = (
        "row-v2", METRICS, renderer, role, inputs, token_row_key(ex.labels),
        mask is not None, end, getattr(ex, "eos_ids", ()),
    )
    h = hashlib.sha256(json.dumps(metadata, separators=(",", ":")).encode())
    h.update(shifted_span_tags(ex.labels, mask, end))
    return h.hexdigest()


def pair_key(chosen: TokenizedExample, rejected: TokenizedExample) -> str:
    """One attribution unit per ordered preference, even when the gold response repeats."""
    return digest("pair-v2:" + row_key(chosen) + row_key(rejected))


def validation_pairs(examples):
    """Validate held-out preferences, including those beyond the evaluation cap."""
    ids, keys = set(), set()
    for chosen, rejected in ordered_pairs(examples):
        _check_pair_prompt(chosen, rejected)
        key = pair_key(chosen, rejected)
        if chosen.pair_id in ids or key in keys:
            raise ValueError("Duplicate DPO validation pair or pair_id")
        ids.add(chosen.pair_id)
        keys.add(key)
        yield chosen, rejected, key


def _prompt_key(ex):
    first = next(i for i, label in enumerate(ex.labels) if label != IGNORE_INDEX)
    return token_row_key(ex.input_ids[:first])


def question_bank(train, questions):
    """Store one prompt and chosen answer per question, bound to both scored DPO rows."""
    dpo = any(getattr(ex, "pair_id", None) is not None for split in (questions, train) for ex in split)
    if dpo:
        train_pairs = ordered_pairs(train) if train else []
        seen = set()
        seen_tokens = set()
        train_ids = [] if len(train_pairs) <= 10000 else None
        for c, r in train_pairs:
            _check_pair_prompt(c, r)
            seen.add(c.prompt_text.strip())
            seen_tokens.add(_prompt_key(c))
            if train_ids is not None:
                train_ids.append(pair_key(c, r)[:24])
        rows = []
        for c, _, key in validation_pairs(questions):
            rows.append(dict(
                id=key, pair_id=c.pair_id, example_id=c.example_id,
                prompt=c.prompt_text[:2000], answer=c.response_text[:600],
                overlap=c.prompt_text.strip() in seen or _prompt_key(c) in seen_tokens,
            ))
        train_count = len(train_pairs)
    else:
        seen = {ex.prompt_text.strip() or ex.cache_key for ex in train}
        rows = [
            dict(
                id=row_key(ex), example_id=getattr(ex, "example_id", ex.cache_key),
                prompt=ex.prompt_text[:2000],
                answer=ex.response_text[:600],
                overlap=(ex.prompt_text.strip() or ex.cache_key) in seen,
            )
            for ex in questions
        ]
        train_count = len(train)
        train_ids = [row_key(ex)[:24] for ex in train] if train_count <= 10000 else None
    return dict(
        version=2,
        id=digest("".join(x["id"] for x in rows)),
        rows=rows,
        train_count=train_count,
        train_ids=train_ids,
    )


def matches_question_bank(recorded, rows) -> bool:
    """Use the historical first-target digest only for unversioned SFT exports."""
    if "version" not in recorded:
        if any(getattr(ex, "pair_id", None) is not None for ex in rows):
            return False
        keys = []
        for ex in rows:
            first = next((i for i, label in enumerate(ex.labels) if label != IGNORE_INDEX), None)
            if first is None:
                return False
            keys.append(digest(f"{ex.cache_key}:{first}"))
        return recorded.get("id") == digest("".join(keys))
    return recorded["version"] == 2 and recorded.get("id") == question_bank([], rows)["id"]
