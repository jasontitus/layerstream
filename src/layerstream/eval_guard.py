"""Lexical, structural, and code-skeleton contamination checks for tuning & evaluation splits."""

from __future__ import annotations

import argparse
import ast
import builtins
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .data import _read_raw_records


class Contamination(ValueError):
    """A suspected match. Never include protected text or its answer in the message."""


_METADATA_KEYS = frozenset(
    {
        "id",
        "split",
        "source",
        "source_id",
        "question_id",
        "document_id",
        "group_id",
        "family",
        "use_case",
        "kind",
        "role",
        "from",
        "preserve_prompt",
        "feedback_id",
    }
)

_GENERIC_METHOD_NAMES = frozenset(
    {
        "solution",
        "__init__",
        "__call__",
        "main",
        "solve",
        "helper",
        "run",
        "test",
        "answer",
        "handler",
        "process",
        "execute",
        "compute",
        "evaluate",
        "example",
    }
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "array",
        "as",
        "at",
        "be",
        "by",
        "calculate",
        "can",
        "choose",
        "classify",
        "compute",
        "determine",
        "do",
        "does",
        "each",
        "every",
        "find",
        "following",
        "for",
        "from",
        "get",
        "give",
        "given",
        "has",
        "have",
        "how",
        "i",
        "identify",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "list",
        "my",
        "of",
        "on",
        "one",
        "only",
        "or",
        "our",
        "out",
        "output",
        "please",
        "print",
        "provide",
        "reply",
        "return",
        "returning",
        "select",
        "should",
        "show",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "those",
        "to",
        "use",
        "using",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whose",
        "will",
        "with",
        "would",
        "write",
        "you",
        "your",
    }
)

_BUILTINS = frozenset(dir(builtins))


def words(text: str) -> tuple[str, ...]:
    clean = unicodedata.normalize("NFKC", text).casefold()
    clean = "".join(c for c in clean if unicodedata.category(c) != "Cf")
    return tuple(re.findall(r"[^\W_]+", clean))


def spans(tokens: tuple[str, ...], n: int) -> set[tuple[str, ...]]:
    return {tokens[i : i + n] for i in range(len(tokens) - n + 1)}


def _split_identifier(name: str) -> tuple[str, ...]:
    """Normalize camelCase, PascalCase, and snake_case identifiers into canonical subtokens."""
    norm = unicodedata.normalize("NFKC", name)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", norm)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", spaced)
    return tuple(part.casefold() for part in re.findall(r"[A-Za-z0-9]+", spaced) if part)


def _extract_signatures(text: str) -> list[str]:
    if not text:
        return []
    found = re.findall(r"\b(?:def|class|fn|function)\s+([A-Za-z_][A-Za-z0-9_]*)\b", text)
    return [
        name
        for name in found
        if len(name.replace("_", "")) >= 7 and name.casefold() not in _GENERIC_METHOD_NAMES
    ]


def _stem(token: str) -> str:
    if any(ch.isdigit() for ch in token) or len(token) <= 3:
        return token
    if token.endswith("ing") and len(token) > 5:
        base = token[:-3]
        return base[:-1] if len(base) >= 4 and base[-1] == base[-2] else base
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("es") and len(token) > 4 and token[-3] in "sxzho":
        return token[:-2]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and len(token) > 4 and not token.endswith("ss"):
        return token[:-1]
    return token


def _content_stems(tokens: tuple[str, ...]) -> list[str]:
    return [_stem(t) for t in tokens if t not in _STOPWORDS and (len(t) >= 2 or t.isdigit())]


def _is_structured_short_answer(text: str, tokens: tuple[str, ...]) -> bool:
    """Protect distinctive structured short answers (SQL, tool calls, multi-key JSON) while ignoring labels."""
    if len(tokens) < 4:
        return False
    stripped = text.strip()
    if any(ch in stripped for ch in ("(", "{", "[", "=", ";")) and len(set(tokens)) >= 4:
        return True
    if re.search(r"\b(?:SELECT|INSERT|UPDATE|DELETE)\b.*\bFROM\b", stripped, re.I):
        return True
    return False


def _ast_skeleton_shingles(code: str) -> set[tuple[str, ...]]:
    """Build variable-name-invariant AST 4-gram shingles for Python code blocks (>= 10 AST nodes)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return set()

    shingles: set[tuple[str, ...]] = set()
    targets: list[ast.AST] = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if not targets:
        targets = [tree]

    for root in targets:
        var_map: dict[str, str] = {}
        seq: list[str] = []

        def canon_var(name: str) -> str:
            if name in _BUILTINS or name in ("self", "cls"):
                return f"B:{name}"
            return var_map.setdefault(name, f"V{len(var_map)}")

        for node in ast.walk(root):
            kind = type(node).__name__
            if isinstance(node, (ast.Load, ast.Store, ast.Del, ast.expr_context)):
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                seq.append("FnDef")
                for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                    canon_var(a.arg)
            elif isinstance(node, ast.arg):
                seq.append(f"Arg:{canon_var(node.arg)}")
            elif isinstance(node, ast.Name):
                seq.append(f"Name:{canon_var(node.id)}")
            elif isinstance(node, ast.Attribute):
                seq.append(f"Attr:{node.attr}")
            elif isinstance(node, ast.Constant):
                if isinstance(node.value, (int, float, bool)) or node.value is None:
                    seq.append(f"Const:{node.value!r}")
                elif isinstance(node.value, str) and len(node.value) <= 24:
                    seq.append(f"Str:{len(node.value)}")
                else:
                    seq.append("Const")
            else:
                seq.append(kind)

        if len(seq) >= 12:
            shingles.update(tuple(seq[i : i + 4]) for i in range(len(seq) - 3))
    return shingles


def _extract_code_candidates(text: str) -> list[str]:
    if not text:
        return []
    blocks = re.findall(r"```(?:[A-Za-z0-9_+-]+)?[ \t]*\r?\n(.*?)```", text, re.S)
    out = [b.strip() for b in blocks if b.strip()]
    if re.search(r"(?:^|\n)[ \t]*(?:async\s+def|def|class)\s+\w+", text):
        out.append(text.strip())
    return out


def _extract_turn_texts(turn: Any) -> Iterable[str]:
    if isinstance(turn, str):
        if turn.strip():
            yield turn
        return
    if not isinstance(turn, dict):
        return
    for k in ("content", "value", "reasoning", "reasoning_content", "text"):
        val = turn.get(k)
        if isinstance(val, str) and val.strip():
            yield val
    fc = turn.get("function_call")
    if isinstance(fc, dict):
        for k in ("name", "arguments"):
            val = fc.get(k)
            if isinstance(val, str) and val.strip():
                yield val
    tcs = turn.get("tool_calls")
    if isinstance(tcs, list):
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function", tc)
            if isinstance(fn, dict):
                name = fn.get("name", "")
                args = fn.get("arguments", "")
                if isinstance(args, (dict, list)):
                    args = json.dumps(args, ensure_ascii=False, sort_keys=True)
                piece = " ".join(str(x) for x in (name, args) if x)
                if piece.strip():
                    yield piece


def extract_record_fields(record: Any) -> list[str]:
    """Schema-agnostic text extractor supporting SFT, multi-turn chat, tool-calls, DPO, and CSV rows."""
    if not isinstance(record, dict) or not record:
        raise ValueError("Expected a non-empty JSON/dictionary record")
    parts: list[str] = []
    seen_keys: set[str] = set()

    for chat_key in ("messages", "conversations", "chosen", "rejected"):
        val = record.get(chat_key)
        if isinstance(val, list):
            seen_keys.add(chat_key)
            for turn in val:
                parts.extend(_extract_turn_texts(turn))
        elif isinstance(val, str) and val.strip():
            seen_keys.add(chat_key)
            parts.append(val)

    tools = record.get("tools")
    if isinstance(tools, list):
        seen_keys.add("tools")
        for tool in tools:
            if isinstance(tool, dict):
                fn = tool.get("function", tool)
                if isinstance(fn, dict):
                    for k in ("name", "description"):
                        v = fn.get(k)
                        if isinstance(v, str) and v.strip():
                            parts.append(v)

    priority_keys = (
        "system",
        "instruction",
        "prompt",
        "question",
        "input",
        "request",
        "query",
        "ticket",
        "message",
        "text",
        "reasoning_content",
        "reasoning",
        "completion",
        "answer",
        "output",
        "response",
        "reply",
        "target",
        "label",
        "category",
        "class",
        "starter_code",
        "reference",
    )
    for k in priority_keys:
        if k in seen_keys:
            continue
        val = record.get(k)
        if isinstance(val, str) and val.strip():
            seen_keys.add(k)
            parts.append(val)

    for k, val in record.items():
        if k in seen_keys or k in _METADATA_KEYS:
            continue
        if isinstance(val, str) and val.strip():
            parts.append(val)

    return parts


def _read_scan_records(path: Path) -> Iterable[dict[str, Any]]:
    if path.is_dir():
        for name in ("train.jsonl", "train.json", "train.csv"):
            if (path / name).is_file():
                yield from _read_raw_records(path / name)
                return
        for child in sorted(path.iterdir()):
            if child.suffix.lower() in (".txt", ".md") and child.is_file():
                yield from _read_scan_records(child)
    elif path.suffix.lower() in (".txt", ".md"):
        raw = path.read_text(encoding="utf-8")
        for block in raw.split("\n\n"):
            if block.strip():
                yield {"text": block}
    else:
        yield from _read_raw_records(path)


def _shared_affixes(token_lists: list[tuple[str, ...]]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Identify shared task-instruction prefix/suffix tokens across >=2 protected prompts."""
    valid = [t for t in token_lists if len(t) >= 5]
    if len(valid) < 2:
        return (), ()
    prefix = list(valid[0])
    for t in valid[1:]:
        n = 0
        limit = min(len(prefix), len(t))
        while n < limit and prefix[n] == t[n]:
            n += 1
        prefix = prefix[:n]
        if not prefix:
            break
    # Ensure stripping prefix leaves >= 3 question-specific tokens on every prompt
    max_pref = min(max(0, len(t) - 3) for t in valid)
    prefix_t = tuple(prefix[:max_pref]) if len(prefix[:max_pref]) >= 3 else ()

    trimmed = [t[len(prefix_t) :] for t in valid]
    suffix = list(trimmed[0])
    for t in trimmed[1:]:
        n = 0
        limit = min(len(suffix), len(t))
        while n < limit and suffix[-1 - n] == t[-1 - n]:
            n += 1
        suffix = suffix[len(suffix) - n :] if n else []
        if not suffix:
            break
    max_suf = min(max(0, len(t) - 3) for t in trimmed)
    suffix_t = tuple(suffix[max(0, len(suffix) - max_suf) :]) if max_suf > 0 and len(suffix) >= 1 else ()
    return prefix_t, suffix_t


class Guard:
    def __init__(
        self,
        rows: Iterable[dict[str, Any]],
        *,
        boilerplate: Iterable[str] = (),
        corpus_prompts: Iterable[str] = (),
    ):
        row_list = list(rows)
        self.ids: set[tuple[str, ...]] = set()
        self.methods: set[str] = set()
        self.method_subtokens: set[tuple[str, ...]] = set()
        self.short: set[tuple[str, ...]] = set()
        self.short_prompts: list[tuple[tuple[str, ...], frozenset[str], frozenset[str]]] = []
        self.answers: set[tuple[str, ...]] = set()
        self.windows: set[tuple[str, ...]] = set()
        self.index: defaultdict[tuple[str, ...], list[int]] = defaultdict(list)
        self.sizes: list[int] = []
        self.index_stems: list[frozenset[str]] = []
        self.content_sets: list[tuple[frozenset[str], int]] = []
        self.content_index: defaultdict[str, list[int]] = defaultdict(list)
        self.code_skeletons: list[set[tuple[str, ...]]] = []
        self.count = 0

        self._boilerplate_spans: list[tuple[str, ...]] = [
            t for b in boilerplate if isinstance(b, str) and (t := words(b))
        ]
        affix_tokens = [words(str(p)) for p in corpus_prompts if isinstance(p, str) and p.strip()]
        if len(affix_tokens) < 2:
            affix_tokens = [
                words(str(r.get("question_content", "")))
                for r in row_list
                if r.get("question_content")
            ]
        self._shared_prefix, self._shared_suffix = _shared_affixes(affix_tokens)

        for row in row_list:
            self.count += 1
            if row.get("question_id"):
                self.ids.add(words(str(row["question_id"])))
            if row.get("family"):
                self.ids.add(words(str(row["family"])))
            for sig_src in (
                row.get("starter_code", ""),
                row.get("question_content", ""),
                row.get("reference", ""),
            ):
                if isinstance(sig_src, str):
                    for name in _extract_signatures(sig_src):
                        self.methods.add(name.casefold())
                        sub = _split_identifier(name)
                        if len(sub) >= 2 or (sub and len(sub[0]) >= 7):
                            self.method_subtokens.add(sub)
            q_text = row["question_content"]
            self.protect(q_text)
            if row.get("reference"):
                self.protect(str(row["reference"]), answer=True)

    def _strip_boilerplate_tokens(self, tokens: tuple[str, ...]) -> tuple[str, ...]:
        cur = tokens
        for bp in self._boilerplate_spans:
            if len(cur) > len(bp) + 2 and cur[: len(bp)] == bp:
                cur = cur[len(bp) :]
        if self._shared_prefix and len(cur) > len(self._shared_prefix) + 2:
            if cur[: len(self._shared_prefix)] == self._shared_prefix:
                cur = cur[len(self._shared_prefix) :]
        if self._shared_suffix and len(cur) > len(self._shared_suffix) + 2:
            if cur[-len(self._shared_suffix) :] == self._shared_suffix:
                cur = cur[: -len(self._shared_suffix)]
        return cur

    def protect(self, text: str, *, answer: bool = False) -> None:
        for block in _extract_code_candidates(text):
            skel = _ast_skeleton_shingles(block)
            if len(skel) >= 8 and skel not in self.code_skeletons:
                self.code_skeletons.append(skel)

        raw_tokens = words(text)
        tokens = raw_tokens if answer else self._strip_boilerplate_tokens(raw_tokens)
        if not tokens:
            return
        if answer and len(tokens) < 8 and not _is_structured_short_answer(text, tokens):
            return
        if answer:
            if tokens in self.answers:
                return
            self.answers.add(tokens)
        stems = list(dict.fromkeys(_content_stems(tokens)))
        stem_set = frozenset(stems)
        if len(tokens) < 14:
            self.short.add(tokens)
            if not answer and 5 <= len(tokens) <= 13:
                payload_stems: frozenset[str] = frozenset()
                if ":" in text:
                    tail_toks = words(text.rsplit(":", 1)[-1])
                    if 0 < len(tail_toks) < len(tokens):
                        t_stems = frozenset(_content_stems(tail_toks)) or frozenset(tail_toks)
                        if 1 <= len(t_stems) <= 3:
                            payload_stems = t_stems
                self.short_prompts.append((tokens, stem_set, payload_stems))
        self.windows.update(spans(tokens, 14))
        if len(tokens) >= 10:
            gram = spans(tokens, 3)
            if gram:
                idx = len(self.sizes)
                for key in gram:
                    self.index[key].append(idx)
                self.sizes.append(len(gram))
                self.index_stems.append(stem_set)
        if len(stems) >= (7 if answer else 6):
            c_idx = len(self.content_sets)
            self.content_sets.append((stem_set, len(tokens)))
            for st in stem_set:
                self.content_index[st].append(c_idx)

    def _matches_code_skeleton(self, text: str) -> bool:
        if not self.code_skeletons:
            return False
        for block in _extract_code_candidates(text):
            cand = _ast_skeleton_shingles(block)
            if len(cand) < 8:
                continue
            for ref in self.code_skeletons:
                inter = len(cand & ref)
                if inter >= 8 and inter >= 0.72 * min(len(cand), len(ref)):
                    return True
        return False

    def match(self, text: str) -> bool:
        raw_tokens = words(text)
        if not raw_tokens:
            return False
        for tokens in dict.fromkeys((raw_tokens, self._strip_boilerplate_tokens(raw_tokens))):
            if not tokens:
                continue
            for n in {len(s) for s in self.short}:
                if len(tokens) >= n and not self.short.isdisjoint(spans(tokens, n)):
                    return True
            if len(tokens) >= 14 and not self.windows.isdisjoint(spans(tokens, 14)):
                return True
            cand_stem_set = frozenset(_content_stems(tokens))
            if len(tokens) >= 10:
                gram = spans(tokens, 3)
                counts = Counter(i for key in gram for i in self.index.get(key, ()))
                for i, hits in counts.items():
                    size_i = self.sizes[i]
                    if hits >= 7 and hits >= 0.6 * min(len(gram), size_i):
                        if size_i < 12:
                            ref_st = self.index_stems[i]
                            req_st = len(ref_st) if len(ref_st) < 5 else len(ref_st) - 1
                            if ref_st and len(ref_st & cand_stem_set) < req_st:
                                continue
                        return True
            for sp, sp_stems, payload_stems in self.short_prompts:
                m = len(sp)
                if len(tokens) < m - 1:
                    continue
                win = min(len(tokens), m + 2)
                sp_counts = Counter(sp)
                sp_nums = {t for t in sp if any(c.isdigit() for c in t)}
                req = m - 1 if m <= 9 else math.ceil(0.82 * m)
                for start in range(len(tokens) - win + 1):
                    seg = tokens[start : start + win]
                    if sp_nums and not sp_nums.issubset(seg):
                        continue
                    seg_stems = frozenset(_content_stems(seg))
                    if payload_stems and not payload_stems.issubset(seg_stems | frozenset(seg)):
                        continue
                    if len(sp_stems) < 5:
                        if not sp_stems or not sp_stems.issubset(seg_stems):
                            continue
                    else:
                        if len(sp_stems & seg_stems) < len(sp_stems) - 1:
                            continue
                    shared = sum((Counter(seg) & sp_counts).values())
                    if shared >= req:
                        return True
            if self.content_sets:
                cand_stems = _content_stems(tokens)
                if len(cand_stems) >= 5:
                    uniq_cand = frozenset(cand_stems)
                    hits_by_c = Counter(
                        ci for st in uniq_cand for ci in self.content_index.get(st, ())
                    )
                    for ci, inter in hits_by_c.items():
                        ref_set, ref_tok_len = self.content_sets[ci]
                        needed = max(5, math.ceil(0.72 * len(ref_set)))
                        if inter < needed:
                            continue
                        # Verify within a local token window so long multi-topic documents don't false-match
                        win_len = max(ref_tok_len * 2, ref_tok_len + 12)
                        if len(tokens) <= win_len:
                            if inter >= 0.72 * min(len(ref_set), len(uniq_cand)):
                                return True
                        else:
                            for pos in range(0, len(tokens) - ref_tok_len + 1, max(1, ref_tok_len // 2)):
                                seg_stems = frozenset(_content_stems(tokens[pos : pos + win_len]))
                                loc_inter = len(ref_set & seg_stems)
                                if loc_inter >= needed and loc_inter >= 0.72 * min(
                                    len(ref_set), max(1, len(seg_stems))
                                ):
                                    return True
        return False

    def _matches_method(self, text: str) -> bool:
        if not self.methods and not self.method_subtokens:
            return False
        for ident in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{5,}\b", text):
            low = ident.casefold()
            if low in _GENERIC_METHOD_NAMES:
                continue
            if low in self.methods:
                return True
            if self.method_subtokens:
                sub = _split_identifier(ident)
                if sub in self.method_subtokens:
                    return True
        return False

    def check(self, record: Any, location: str) -> None:
        parts = [x for x in extract_record_fields(record) if x]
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
        if not reason and self._matches_method(combined):
            reason = "protected method"
        if not reason and any(self._matches_code_skeleton(t) for t in dict.fromkeys([*parts, combined])):
            reason = "code structure overlap"
        if not reason and any(self.match(t) for t in dict.fromkeys([*parts, combined])):
            reason = "text or answer overlap"
        if reason:
            raise Contamination(
                f"Protected evaluation or LiveCodeBench question at {location} ({reason}). Replace this row."
            )

    def scan_path(self, path: str | Path, role: str) -> int:
        count = 0
        for count, rec in enumerate(_read_scan_records(Path(path).expanduser()), 1):
            self.check(rec, f"{role} row {count}")
        return count

    def scan(self, cfg: Any) -> dict[str, Any]:
        counts = {
            role: self.scan_path(path, role)
            for role, path in (("training", cfg.data), ("validation", cfg.val_data))
            if path
        }
        return dict(
            protected_questions=self.count,
            protected_answers=len(self.answers),
            checked=counts,
            policy="lexical-structural-v2",
        )


def main() -> None:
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
