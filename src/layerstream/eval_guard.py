"""Conservative lexical checks for accidental contamination of text SFT inputs."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .deepseek_data import _fields, _records


class Contamination(ValueError):
    """A suspected match. Never include protected text or its answer in the message."""


def words(text):
    clean = unicodedata.normalize("NFKC", text).casefold()
    clean = "".join(c for c in clean if unicodedata.category(c) != "Cf")
    return tuple(re.findall(r"[^\W_]+", clean))


def spans(tokens, n):
    return {tokens[i : i + n] for i in range(len(tokens) - n + 1)}


class Guard:
    def __init__(self, rows):
        self.ids = set()
        self.methods = set()
        self.short = set()
        self.answers = set()
        self.windows = set()
        self.index = defaultdict(list)
        self.sizes = []
        self.count = 0
        for row in rows:
            self.count += 1
            if row.get("question_id"):
                self.ids.add(words(str(row["question_id"])))
            if row.get("family"):
                self.ids.add(words(row["family"]))
            for name in re.findall(r"\bdef\s+(\w+)\s*\(", row.get("starter_code", "")):
                if len(name) >= 7 and name not in {"solution", "__init__"}:
                    self.methods.add(name.casefold())
            self.protect(row["question_content"])
            if row.get("reference"):
                self.protect(row["reference"], answer=True)

    def protect(self, text, *, answer=False):
        tokens = words(text)
        if not tokens or (answer and len(tokens) < 8):
            return
        if answer:
            if tokens in self.answers:
                return
            self.answers.add(tokens)
        if len(tokens) < 14:
            self.short.add(tokens)
        self.windows.update(spans(tokens, 14))
        if len(tokens) >= 10:
            gram = spans(tokens, 3)
            for key in gram:
                self.index[key].append(len(self.sizes))
            self.sizes.append(len(gram))

    def match(self, text):
        tokens = words(text)
        if not tokens:
            return False
        for n in {len(s) for s in self.short}:
            if not self.short.isdisjoint(spans(tokens, n)):
                return True
        if not self.windows.isdisjoint(spans(tokens, 14)):
            return True
        if len(tokens) < 10:
            return False
        gram = spans(tokens, 3)
        counts = Counter(i for key in gram for i in self.index.get(key, ()))
        return any(
            hits >= 7 and hits >= 0.58 * min(len(gram), self.sizes[i]) for i, hits in counts.items()
        )

    def check(self, record, location):
        parts = [x for x in _fields(record) if x]
        reason = None
        for key in ("source_id", "question_id", "document_id", "group_id", "family", "id"):
            name = words(str(record.get(key, "")))
            if (name and name in self.ids) or (
                name
                and name[0] in ("livecodebench", "lcb")
                and any(name[-len(ident) :] == ident for ident in self.ids if ident)
            ):
                reason = "protected identifier"
        combined = " ".join(parts)
        if self.methods.intersection(re.findall(r"\b\w+\b", combined.casefold())):
            reason = "protected method"
        if any(self.match(t) for t in dict.fromkeys([*parts, combined])):
            reason = "text or answer overlap"
        if reason:
            raise Contamination(
                f"Protected evaluation or LiveCodeBench question at {location} ({reason}). Replace this row."
            )

    def scan_path(self, path, role):
        count = 0
        for count, rec in enumerate(_records(Path(path).expanduser()), 1):
            self.check(rec, f"{role} row {count}")
        return count

    def scan(self, cfg):
        counts = {
            role: self.scan_path(path, role)
            for role, path in (("training", cfg.data), ("validation", cfg.val_data))
            if path
        }
        return dict(
            protected_questions=self.count,
            protected_answers=len(self.answers),
            checked=counts,
            policy="lexical-v1",
        )


def main():
    """Allow an agent to screen a candidate pool before preparing frozen states."""
    from .livecodebench import load
    from .use_cases import load_suite

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bank", type=Path)
    source.add_argument("--suite", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--validation", dest="val_data", type=Path)
    args = parser.parse_args()
    if args.suite:
        dev, hold = load_suite(args.suite)
        guard = Guard(dev + hold)
    else:
        guard = Guard(load(args.bank, entire=True))
    try:
        report = guard.scan(args)
    except Contamination as exc:
        parser.error(str(exc))
    if not all(report["checked"].values()):
        parser.error("Empty data file")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
