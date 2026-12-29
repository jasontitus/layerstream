"""Multi-format Data Recipes, tokenization, context/supervision masking, and group-safe splitting.

Supports:
- Multi-turn `messages` chat (preserving `<think>...</think>` reasoning & tool results, supervising assistant responses)
- `ShareGPT` (`conversations` with `from`/`value`)
- `Alpaca` (`instruction`, `input`, `output`)
- `prompt`/`completion` or `question`/`answer` (JSON, JSONL, CSV)
- Raw text / Markdown files or folders (`.txt`, `.md`)
- `DPO` preference pairs (`prompt` + `chosen` + `rejected`), paired cleanly for boundary caching
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import local_text_config
from .quant_cache import token_row_key

IGNORE_INDEX = -100


@dataclass
class TokenizedExample:
    """Single tokenized training/validation row with causal supervision mask (`labels`)."""

    example_id: str
    cache_key: str
    group_id: str
    input_ids: list[int]
    labels: list[int]          # -100 on frozen prompt/context positions; token_id on supervised positions
    prompt_text: str
    response_text: str
    pair_id: str | None = None  # Non-None for DPO pairs (links chosen & rejected examples)
    is_chosen: bool = True
    span_mask: list[int] | None = None  # Rendered spans: 0=ignore, 1=think, 2=think end, 3=answer
    renderer: str = field(default="generic-v2", kw_only=True)
    eos_ids: tuple[int, ...] = ()  # Include template-only tokens for code diagnostics.
    think_end_ids: tuple[int, ...] = ()  # One token sequence, not a set of alternatives.

    @property
    def seq_len(self) -> int:
        return len(self.input_ids)

    @property
    def supervised_tokens(self) -> int:
        n = len(self.labels)
        if n <= 1:
            return 0
        ignored_in_tail = self.labels.count(IGNORE_INDEX) - (1 if self.labels[0] == IGNORE_INDEX else 0)
        return (n - 1) - ignored_in_tail


def prepare_hf_tokenizer(tk: Any) -> Any:
    """Clear serialized truncation/padding on `tokenizers.Tokenizer` and return its compiled runner."""
    if callable(getattr(tk, "no_truncation", None)):
        tk.no_truncation()
    elif getattr(tk, "truncation", None) is not None:
        try:
            tk.truncation = None
        except AttributeError:
            pass
    if callable(getattr(tk, "no_padding", None)):
        tk.no_padding()
    elif getattr(tk, "padding", None) is not None:
        try:
            tk.padding = None
        except AttributeError:
            pass
    return tk.compile() if callable(getattr(tk, "compile", None)) else tk


class SimpleTokenizerAdapter:
    """Unified wrapper over HuggingFace `tokenizers.Tokenizer` (including v1 `CompiledTokenizer`),
    `AutoTokenizer`, or deterministic byte fallback."""

    def __init__(
        self,
        impl: Any,
        eos_token_id: int = 2,
        bos_token_id: int | None = 1,
        *,
        fast_impl: Any | None = None,
    ):
        self.impl = impl
        self._fast = fast_impl if fast_impl is not None else prepare_hf_tokenizer(impl)
        self.eos_token_id = int(eos_token_id)
        self.bos_token_id = int(bos_token_id) if bos_token_id is not None else None
        self.eos_ids = (self.eos_token_id,)
        self.model_type = ""
        self._encode_kw: bool | str | None = None
        self._batch_kw: bool | None = None

    @classmethod
    def load(cls, model_path_or_id: str | Path, vocab_size_hint: int = 32000) -> "SimpleTokenizerAdapter":
        p = Path(model_path_or_id).expanduser()
        tok_json = p / "tokenizer.json"
        if not tok_json.exists() and (p / "tokenizer-compat/tokenizer.json").exists():
            tok_json = p / "tokenizer-compat/tokenizer.json"
        kind, metadata = local_text_config(p)
        raw = metadata or {}
        tc = raw.get("text_config") or raw
        vocab = int(tc.get("vocab_size", raw.get("vocab_size", vocab_size_hint)))
        production = metadata is not None and vocab > 4096
        eos_id = 2
        bos_id: int | None = 1
        raw_eos = tc.get("eos_token_id", raw.get("eos_token_id"))
        if raw_eos is not None:
            eos_val = raw_eos[0] if (isinstance(raw_eos, list) and raw_eos) else raw_eos
            if eos_val is not None:
                eos_id = int(eos_val)
        raw_bos = tc.get("bos_token_id", raw.get("bos_token_id"))
        if raw_bos is not None:
            bos_val = raw_bos[0] if (isinstance(raw_bos, list) and raw_bos) else raw_bos
            bos_id = int(bos_val) if bos_val is not None else None

        if not 0 <= eos_id < vocab:
            raise ValueError("EOS token ID outside the model vocabulary")

        def configured(adapter: SimpleTokenizerAdapter) -> SimpleTokenizerAdapter:
            adapter.model_type = kind
            if isinstance(raw_eos, list):
                adapter.eos_ids = tuple(dict.fromkeys((adapter.eos_token_id, *map(int, raw_eos))))
            if production:
                try:
                    adapter._validate_production(vocab, tc.get("unpadded_vocab_size"))
                except ValueError as exc:
                    raise ValueError(f"Missing working tokenizer for {kind} in {p}: {exc}") from exc
            return adapter

        tekken_json = p if (p.is_file() and p.name == "tekken.json") else (p / "tekken.json")
        if tok_json.is_file() and not (kind == "mistral5" and tekken_json.is_file()):
            from tokenizers import Tokenizer

            tk = Tokenizer.from_file(str(tok_json))
            fast_tk = prepare_hf_tokenizer(tk)
            lookup = fast_tk if hasattr(fast_tk, "token_to_id") else tk
            if kind.startswith("qwen4"):
                controls = ("<|im_start|>", "<|im_end|>", "<think>")
                ids = [lookup.token_to_id(token) for token in controls]
                if None in ids or len(set(ids)) != len(ids) or any(
                    list(fast_tk.encode(token, add_special_tokens=False).ids) != [tid]
                    for token, tid in zip(controls, ids, strict=True)
                ):
                    raise ValueError("Qwen4 requires distinct native <|im_start|>, <|im_end|> and <think> tokens")
                close = fast_tk.encode("</think>", add_special_tokens=False)
                if "".join(close.tokens) != "</think>" or not set(ids).isdisjoint(close.ids):
                    raise ValueError("Qwen4 requires a verifiable </think> token sequence")
                if any(not 0 <= tid < vocab for tid in (*ids, *close.ids)):
                    raise ValueError("Qwen4 chat marker outside the model vocabulary")
                eos_id = ids[1]
                bos_id = None
            if kind.startswith("inkling2"):
                bos_id = None
            adapter = cls(tk, eos_token_id=eos_id, bos_token_id=bos_id, fast_impl=fast_tk)
            adapter.qwen4 = kind.startswith("qwen4")
            return configured(adapter)

        if kind.startswith("qwen4"):
            raise ValueError(f"Missing native Qwen4 chat tokenizer.json in {p}")

        if tekken_json.is_file():
            from .mistral5_tekken import TekkenV15Tokenizer

            tk = TekkenV15Tokenizer.from_file(tekken_json)
            eos_raw = getattr(tk, "eos_token_id", getattr(tk, "eos_id", 2))
            eos_tok = int(eos_raw) if eos_raw is not None else 2
            bos_raw = getattr(tk, "bos_token_id", getattr(tk, "bos_id", 1))
            bos_tok = int(bos_raw) if bos_raw is not None else None
            adapter = cls(tk, eos_token_id=eos_tok, bos_token_id=bos_tok, fast_impl=tk)
            adapter.tekken = True
            ts_raw = getattr(tk, "think_start_id", None)
            te_raw = getattr(tk, "think_end_id", None)
            adapter.think_start_id = int(ts_raw) if ts_raw is not None else 34
            adapter.think_end_id = int(te_raw) if te_raw is not None else 35
            return configured(adapter)

        has_local_tok_files = (not p.is_dir()) or any(
            (p / fname).is_file()
            for fname in (
                "tokenizer.json",
                "tokenizer.model",
                "vocab.json",
                "merges.txt",
                "spiece.model",
                "tiktoken.model",
            )
        )
        if has_local_tok_files:
            try:
                from transformers import AutoTokenizer

                at = AutoTokenizer.from_pretrained(str(model_path_or_id), trust_remote_code=False)
                if at.encode("a"):
                    return configured(cls(
                        at,
                        eos_token_id=at.eos_token_id if at.eos_token_id is not None else eos_id,
                        bos_token_id=at.bos_token_id,
                    ))
            except Exception:
                pass
        if production:
            raise ValueError(f"Missing working tokenizer for {kind} in {p}")
        # Deterministic UTF-8 byte-level fallback for synthetic/unit-test models without remote download
        return configured(cls(_ByteFallbackTokenizer(vocab), eos_token_id=eos_id, bos_token_id=bos_id))

    def _validate_production(self, vocab: int, unpadded: int | None) -> None:
        tekken = getattr(self, "tekken", False)
        if tekken:
            # The v15 loader already checks every rank below the declared cutoff.
            size = self.impl.vocab_size
            lookup = self.impl.special_token_id
        else:
            runner = self._fast if hasattr(self._fast, "get_vocab") else self.impl
            tokens = runner.get_vocab()  # Includes added chat tokens.
            size = len(tokens)
            lookup = tokens.get
            seen = bytearray(size)
            for tid in tokens.values():
                if not 0 <= tid < size or seen[tid]:
                    raise ValueError("tokenizer vocabulary has missing or duplicate IDs")
                seen[tid] = 1

        # Qwen checkpoints can pad their embedding tables past the last chat token.
        padded_qwen = (self.model_type.startswith("qwen") and unpadded is None
                       and vocab % 128 == 0 and 0 < vocab - size < 512)
        expected = vocab if unpadded is None else int(unpadded)
        if not padded_qwen and (size != expected or size > vocab):
            raise ValueError(f"tokenizer vocabulary has {size} IDs, expected {expected}")
        if any(tid is not None and not 0 <= tid < size for tid in (self.bos_token_id, *self.eos_ids)):
            raise ValueError("BOS or EOS outside the tokenizer vocabulary")

        if self.model_type == "mistral5" or tekken:
            controls = ("<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
                        "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]")
            ids = tuple(map(lookup, controls))
            if (None in ids or len(set(ids)) != len(ids) or ids[:2] != (self.bos_token_id, self.eos_token_id)
                    or not tekken and any(self.encode(token) != [tid] for token, tid in zip(controls, ids, strict=True))):
                raise ValueError("missing or incompatible native Mistral 5 chat controls")
            # Without tekken.json the Mistral 5 backend uses the v15 default ranks.
            if not tekken and ids[6:8] != (34, 35):
                raise ValueError("incompatible Mistral 5 reasoning controls")

        for text in ("Test 0123456789: x != 'Y';\n  return x + 1", "café 中 文"):
            ids = self.encode(text)
            if not ids or any(not 0 <= tid < size for tid in ids) or self.decode(ids) != text:
                raise ValueError("text does not round-trip losslessly")

    @staticmethod
    def _to_id_list(res: Any) -> list[int]:
        if hasattr(res, "ids"):
            ids = res.ids
            return list(ids)
        if isinstance(res, (list, tuple)):
            return [int(i) for i in res]
        return [int(i) for i in res]

    def encode(self, text: str) -> list[int]:
        runner = self._fast
        if hasattr(runner, "encode"):
            if self._encode_kw is None:
                try:
                    res = runner.encode(text, add_special_tokens=False)
                    self._encode_kw = "hf"
                except TypeError:
                    try:
                        res = runner.encode(text, bos=False, eos=False)
                        self._encode_kw = "bos_eos"
                    except TypeError:
                        res = runner.encode(text)
                        self._encode_kw = False
            elif self._encode_kw in (True, "hf"):
                res = runner.encode(text, add_special_tokens=False)
            elif self._encode_kw == "bos_eos":
                res = runner.encode(text, bos=False, eos=False)
            else:
                res = runner.encode(text)
            return self._to_id_list(res)
        raise TypeError(f"Unsupported tokenizer implementation: {type(self.impl)}")

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        if not texts:
            return []
        runner = self._fast
        if hasattr(runner, "encode_batch"):
            if self._batch_kw is None:
                try:
                    batch_res = runner.encode_batch(texts, add_special_tokens=False)
                    self._batch_kw = True
                except TypeError:
                    batch_res = runner.encode_batch(texts)
                    self._batch_kw = False
            elif self._batch_kw:
                batch_res = runner.encode_batch(texts, add_special_tokens=False)
            else:
                batch_res = runner.encode_batch(texts)
            return [self._to_id_list(r) for r in batch_res]
        return [self.encode(t) for t in texts]

    def decode(self, ids: list[int]) -> str:
        clean = [int(i) for i in ids if i >= 0]
        runner = self._fast if hasattr(self._fast, "decode") else self.impl
        if hasattr(runner, "decode"):
            return str(runner.decode(clean))
        return ""


class _ByteFallbackTokenizer:
    """Zero-dependency deterministic UTF-8 byte tokenizer used when a synthetic model folder has no tokenizer.json."""

    def __init__(self, vocab_size: int = 1024):
        self.vocab_size = max(16, int(vocab_size))

    def encode(self, text: str) -> list[int]:
        span = max(1, self.vocab_size - 4)
        return [4 + (b % span) for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        raw = bytes(max(0, min(255, i - 4)) for i in ids if i >= 4)
        return raw.decode("utf-8", errors="replace")


def _read_raw_records(path: Path) -> list[dict[str, Any]]:
    if path.is_dir():
        # Support split folder or Markdown/text document folder (Unsloth Data Recipe style!)
        for candidate in ("train.jsonl", "train.json", "train.csv"):
            if (path / candidate).is_file():
                return _read_raw_records(path / candidate)
        docs: list[dict[str, Any]] = []
        for doc in sorted(path.glob("*")):
            if doc.suffix.lower() in (".txt", ".md"):
                content = doc.read_text(encoding="utf-8", errors="replace").strip()
                if content:
                    docs.append({"prompt": f"Document: {doc.stem}\n\n", "completion": content, "source_id": doc.stem})
        if docs:
            return docs
        raise ValueError(f"No recognized dataset files in directory {path}")

    suf = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suf == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if suf == ".json":
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and "data" in parsed and isinstance(parsed["data"], list):
            return parsed["data"]
        raise ValueError(f"JSON dataset {path} must contain a list of records")
    if suf == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    if suf in (".txt", ".md"):
        paragraphs = [blk.strip() for blk in text.split("\n\n") if blk.strip()]
        return [{"prompt": "", "completion": p, "source_id": f"chunk_{i}"} for i, p in enumerate(paragraphs)]
    raise ValueError(f"Unsupported dataset extension {suf!r} for {path}")


def _normalize_chat_messages(messages: list[dict[str, Any]]) -> tuple[str, str]:
    """Render chat messages into (context_prefix, final_supervised_assistant_turn) preserving <think>."""
    role_map = {"human": "user", "gpt": "assistant", "bot": "assistant"}
    norm: list[tuple[str, str]] = []
    for m in messages:
        role = str(m.get("role", m.get("from", "user"))).strip().lower()
        role = role_map.get(role, role)
        reasoning = str(m.get("reasoning_content", "") or "").strip()
        content = str(m.get("content", m.get("value", "")) or "")
        if reasoning and "<think>" not in content:
            body = f"<think>\n{reasoning}\n</think>\n{content}"
        else:
            body = content
        norm.append((role, body))

    if not norm or norm[-1][0] != "assistant":
        raise ValueError("Chat record must end with an assistant message to supervise")

    ctx_parts: list[str] = []
    for role, body in norm[:-1]:
        ctx_parts.append(f"<|{role}|>\n{body}\n")
    ctx_parts.append("<|assistant|>\n")
    return "".join(ctx_parts), norm[-1][1]


def _qwen4_pair(messages: list[dict]) -> tuple[str, str]:
    """Text-only default high-effort Qwen4 chat, with assistant prefill masked."""
    prefix = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("Expected a final assistant turn")
    for i, msg in enumerate(messages):
        role = msg["role"]
        body = msg.get("content", "")
        if msg.get("reasoning_content") and msg.get("reasoning"):
            raise ValueError("Ambiguous Qwen4 reasoning: supply only one reasoning field")
        reason = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if (not isinstance(body, str) or not isinstance(reason, str)
                or role not in ("user", "system", "developer", "assistant") or msg.get("tool_calls")):
            raise ValueError("Qwen4 chat supports text turns only")
        if any(mark in body + reason for mark in ("<|im_start|>", "<|im_end|>")):
            raise ValueError("Unexpected chat delimiter in message text")
        prefix += "<|im_start|>" + ("system" if role == "developer" else role) + "\n"
        if role == "assistant":
            body = body.strip()
            if not reason and body.startswith("<think>"):
                reason, sep, body = body[len("<think>"):].partition("</think>")
                if not sep:
                    raise ValueError("Unclosed Qwen4 <think> block")
            if any(mark in body or mark in reason for mark in ("<think>", "</think>")):
                raise ValueError("Ambiguous Qwen4 reasoning: use one leading <think> block or reasoning_content")
            prefix += "<think>"
            body = reason.strip() + "</think>" + body.strip()
            if i == len(messages) - 1:
                return prefix, body
        prefix += body + "<|im_end|>\n"
    raise ValueError("No assistant completion")


def _extract_sft_pair(rec: dict[str, Any]) -> tuple[str, str, str]:
    """Return `(prompt_text, response_text, group_key)` from any supported SFT schema."""
    group = str(rec.get("source_id") or rec.get("group_id") or rec.get("document_id") or "")
    if "messages" in rec and isinstance(rec["messages"], list):
        p, r = _normalize_chat_messages(rec["messages"])
        return p, r, group or hashlib.sha1(p.encode()).hexdigest()[:12]
    if "conversations" in rec and isinstance(rec["conversations"], list):
        p, r = _normalize_chat_messages(rec["conversations"])
        return p, r, group or hashlib.sha1(p.encode()).hexdigest()[:12]
    if "instruction" in rec and "output" in rec:
        inst = str(rec["instruction"]).strip()
        inp = str(rec.get("input", "") or "").strip()
        prompt = f"### Instruction:\n{inst}\n\n### Input:\n{inp}\n\n### Response:\n" if inp else f"### Instruction:\n{inst}\n\n### Response:\n"
        return prompt, str(rec["output"]), group or hashlib.sha1(inst.encode()).hexdigest()[:12]
    for pk, rk in (("prompt", "completion"), ("question", "answer"), ("input", "output"), ("text", "")):
        if pk in rec and (not rk or rk in rec):
            p = "" if not rk else str(rec[pk])
            r = str(rec[pk]) if not rk else str(rec[rk])
            if p and not p.endswith(("\n", " ")) and rec.get("preserve_prompt") is not True:
                p = p + "\n"
            return p, r, group or hashlib.sha1((p or r[:64]).encode()).hexdigest()[:12]
    raise ValueError(f"Unrecognized SFT record keys: {sorted(rec.keys())}")


def _render_metadata(tokenizer: SimpleTokenizerAdapter, *, has_think: bool) -> dict[str, Any]:
    """Resolve the tokenizer's actual delimiter sequence once per batch, not per row."""
    impl = getattr(tokenizer, "impl", tokenizer)
    cls = type(impl)
    package = sys.modules.get(cls.__module__.split(".")[0])
    version = getattr(impl, "version", getattr(package, "__version__", "1"))
    renderer = f"{cls.__module__}.{cls.__name__}:{version}"
    eos = getattr(tokenizer, "eos_ids", (tokenizer.eos_token_id,))
    if callable(getattr(impl, "encode_chat_for_sft", None)):
        renderer += ":tekken-chat-v2"
        eos = tuple(dict.fromkeys((*eos, *getattr(impl, "template_ids", ()))))
        end = getattr(impl, "think_end_id", None)
        marker = (end,) if end is not None else ()
    else:
        renderer += ":qwen4-chat-v1" if getattr(tokenizer, "qwen4", False) else ":generic-v2"
        lookup = getattr(impl, "token_to_id", None)
        marker = tuple(tokenizer.encode("</think>")) if has_think else ()
        unk = getattr(impl, "unk_token_id", None)
        if callable(lookup):
            unk_token = getattr(getattr(impl, "model", None), "unk_token", None)
            if unk_token is not None:
                unk = lookup(unk_token)
            template = (lookup(tok) for tok in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"))
            eos = tuple(dict.fromkeys((*eos, *(tid for tid in template if tid is not None))))
        if unk in marker:
            marker = ()
    return dict(renderer=renderer, eos_ids=eos, think_end_ids=marker)


def _think_span(
    tokenizer: SimpleTokenizerAdapter, response: str, ids: list[int], marker: tuple[int, ...],
) -> tuple[int, int]:
    """Locate the rendered transition, never interpreting a failed match as a direct answer."""
    reason, _, answer = response.partition("</think>")
    if not marker or "</think>" in answer:
        raise ValueError("Missing or ambiguous </think> token sequence")
    lookup = getattr(getattr(tokenizer, "impl", None), "token_to_id", None)
    if len(marker) == 1 and callable(lookup) and lookup("</think>") == marker[0]:
        if ids.count(marker[0]) == 1:
            start = ids.index(marker[0])
            return start, start + 1
    else:
        # A tokenizer without an atomic control can merge across either edge.
        # Verify both cuts against the original unmodified continuation.
        before = tokenizer.encode(reason) if reason else []
        after = tokenizer.encode(answer) if answer else []
        start = len(before)
        end = start + len(marker)
        if len(ids) == end + len(after) and ids == [*before, *marker, *after]:
            return start, end
    raise ValueError("Cannot verify </think> token boundaries in the rendered continuation")


def _build_example_from_ids(
    tokenizer: SimpleTokenizerAdapter,
    p_ids: list[int],
    r_ids: list[int],
    prompt: str,
    response: str,
    *,
    example_id: str,
    group_id: str,
    max_seq_len: int,
    pair_id: str | None = None,
    is_chosen: bool = True,
    render: dict[str, Any],
    allow_empty: bool = False,
    qwen_chat: bool = False,
) -> TokenizedExample | None:
    transition = None
    if "</think>" in response:
        transition = _think_span(tokenizer, response, r_ids, render["think_end_ids"])
    elif "<think>" in response or prompt.endswith("<think>"):
        raise ValueError("Missing </think> in reasoning continuation")
    elif render["think_end_ids"]:
        # Keep identity independent of unrelated rows staged in the same batch.
        render = dict(render, think_end_ids=())

    if not r_ids:
        if pair_id is None:
            return None
        if not allow_empty:
            raise ValueError("Empty DPO continuation")
        r_ids = [tokenizer.eos_token_id]
    if tokenizer.bos_token_id is not None and (not p_ids or p_ids[0] != tokenizer.bos_token_id):
        p_ids = [tokenizer.bos_token_id] + p_ids
    if r_ids[-1] != tokenizer.eos_token_id:
        r_ids = r_ids + [tokenizer.eos_token_id]

    full_ids = p_ids + r_ids
    if len(full_ids) > max_seq_len or len(full_ids) < 2:
        # Mirror mlx-stq-trainer / Looped-Qwen v3 rule: drop over-long examples rather than corrupting mid-answer
        return None

    if pair_id is not None and not p_ids:
        raise ValueError("DPO requires prompt tokens before the continuation")
    labels = [IGNORE_INDEX] * len(p_ids) + r_ids
    labels[0] = IGNORE_INDEX
    # Require at least 1 supervised target after causal shift (labels[1:])
    if all(y == IGNORE_INDEX for y in labels[1:]):
        if len(labels) > 1:
            labels[-1] = full_ids[-1]

    if qwen_chat:
        lookup = getattr(tokenizer._fast, "token_to_id", None) or tokenizer.impl.token_to_id
        if (not p_ids or p_ids[-1] != lookup("<think>")
                or p_ids.count(lookup("<|im_start|>")) != prompt.count("<|im_start|>")
                or p_ids.count(tokenizer.eos_token_id) != prompt.count("<|im_end|>")):
            raise ValueError("Qwen4 tokenizer did not preserve the native chat markers in context")
    span_mask = None
    if transition is not None:
        start, end = transition
        if not p_ids and not start:
            raise ValueError("No context before the supervised </think> token sequence")
        span_mask = [0] * len(p_ids) + [1] * start + [2] * (end - start) + [3] * (len(r_ids) - end)
        span_mask[0] = 0
    if pair_id is not None and not allow_empty and not any(
        tid not in render["eos_ids"] and (span_mask is None or span_mask[i] != 2)
        for i, tid in enumerate(r_ids, len(p_ids))
    ):
        raise ValueError("Empty or template-only DPO continuation")

    ckey = token_row_key(full_ids)
    return TokenizedExample(
        example_id=example_id,
        cache_key=ckey,
        group_id=group_id,
        input_ids=full_ids,
        labels=labels,
        prompt_text=prompt,
        response_text=response,
        pair_id=pair_id,
        is_chosen=is_chosen,
        span_mask=span_mask,
        **render,
    )


def _tokenize_pair(
    tokenizer: SimpleTokenizerAdapter,
    prompt: str,
    response: str,
    *,
    example_id: str,
    group_id: str,
    max_seq_len: int,
    pair_id: str | None = None,
    is_chosen: bool = True,
) -> TokenizedExample | None:
    p_ids = tokenizer.encode(prompt) if prompt else []
    r_ids = tokenizer.encode(response)
    return _build_example_from_ids(
        tokenizer,
        p_ids,
        r_ids,
        prompt,
        response,
        example_id=example_id,
        group_id=group_id,
        max_seq_len=max_seq_len,
        pair_id=pair_id,
        is_chosen=is_chosen,
        render=_render_metadata(tokenizer, has_think="</think>" in response),
    )


@dataclass
class PreparedDataset:
    train: list[TokenizedExample]
    val: list[TokenizedExample]
    dropped_overlong: int
    objective: str

    def summary(self) -> dict[str, Any]:
        all_ex = self.train + self.val
        max_tok = max((e.seq_len for e in all_ex), default=0)
        total_tok = sum(e.seq_len for e in all_ex)
        sup_tok = sum(e.supervised_tokens for e in all_ex)
        previews = [
            {
                "split": "train" if i < min(3,len(self.train)) else "val",
                "example_id": ex.example_id,
                "total_tokens": ex.seq_len,
                "supervised_tokens": ex.supervised_tokens,
                "context_preview": ex.prompt_text[:400],
                "supervised_preview": ex.response_text[:400],
                "is_chosen": ex.is_chosen,
            }
            for i, ex in enumerate((self.train[:3] + self.val[:1]))
        ]
        return {
            "objective": self.objective,
            "train_count": len(self.train),
            "val_count": len(self.val),
            "total_tokens": total_tok,
            "supervised_tokens": sup_tok,
            "max_observed_tokens": max_tok,
            "dropped_overlong": self.dropped_overlong,
            "previews": previews,
        }


def _record_to_chat_messages(rec: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Convert a chat or prompt/completion SFT record into normalized `messages` for Tekken v15."""
    role_map = {"human": "user", "gpt": "assistant", "bot": "assistant"}
    raw_msgs = rec.get("messages") if isinstance(rec.get("messages"), list) else None
    if raw_msgs is None and isinstance(rec.get("conversations"), list):
        raw_msgs = rec["conversations"]
    if raw_msgs is not None:
        out: list[dict[str, Any]] = []
        for m in raw_msgs:
            item = dict(m)
            raw_role = str(item.get("role", item.get("from", "user"))).strip().lower()
            item["role"] = role_map.get(raw_role, raw_role)
            if "content" not in item and "value" in item:
                item["content"] = str(item.get("value") or "")
            out.append(item)
        return out
    if rec.get("preserve_prompt") is True:
        return None
    if "instruction" in rec and "output" in rec:
        inst = str(rec["instruction"]).strip()
        inp = str(rec.get("input", "") or "").strip()
        user_txt = f"{inst}\n\n{inp}" if inp else inst
        return [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": str(rec["output"])},
        ]
    for pk, rk in (("prompt", "completion"), ("question", "answer"), ("input", "output")):
        if pk in rec and rk in rec and str(rec[pk]).strip():
            return [
                {"role": "user", "content": str(rec[pk])},
                {"role": "assistant", "content": str(rec[rk])},
            ]
    return None


def _encode_with_tekken(
    encode_chat_fn: Any,
    messages: list[dict[str, Any]],
    *,
    render: dict[str, Any],
    allow_empty: bool = False,
    prompt_preview: str,
    response_preview: str,
    example_id: str,
    group_id: str,
    max_seq_len: int,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    pair_id: str | None = None,
    is_chosen: bool = True,
) -> TokenizedExample | None:
    kwargs: dict[str, Any] = {"allow_empty": allow_empty} if pair_id is not None else {}
    try:
        sig = inspect.signature(encode_chat_fn)
        if (
            "max_seq_len" in sig.parameters
            and sig.parameters["max_seq_len"].default is inspect.Parameter.empty
        ):
            kwargs["max_seq_len"] = max_seq_len
        if tools is not None and "tools" in sig.parameters:
            kwargs["tools"] = tools
        if reasoning_effort is not None and "reasoning_effort" in sig.parameters:
            kwargs["reasoning_effort"] = reasoning_effort
    except (TypeError, ValueError):
        pass

    try:
        encoded_res = encode_chat_fn(messages, **kwargs)
    except ValueError as exc:
        if "exceeds max_seq_len" in str(exc):
            return None
        raise
    if encoded_res is None:
        return None
    span_mask: list[int] | None = None
    if isinstance(encoded_res, dict):
        full_ids = [int(x) for x in encoded_res["input_ids"]]
        labels = [int(x) for x in encoded_res["labels"]]
        if encoded_res.get("span_mask") is not None:
            span_mask = encoded_res["span_mask"]
    elif hasattr(encoded_res, "input_ids") and hasattr(encoded_res, "labels"):
        full_ids = [int(x) for x in encoded_res.input_ids]
        labels = [int(x) for x in encoded_res.labels]
        if getattr(encoded_res, "span_mask", None) is not None:
            span_mask = encoded_res.span_mask
    else:
        ids_raw, lbl_raw = encoded_res
        full_ids = [int(x) for x in ids_raw]
        labels = [int(x) for x in lbl_raw]

    if len(full_ids) != len(labels):
        raise ValueError(
            f"Tekken chat renderer returned mismatched lengths: "
            f"len(input_ids)={len(full_ids)} vs len(labels)={len(labels)}"
        )
    if span_mask is not None and len(span_mask) != len(full_ids):
        raise ValueError("Tekken span_mask must align with input_ids")
    if len(full_ids) > max_seq_len or len(full_ids) < 2:
        return None
    if all(y == IGNORE_INDEX for y in labels[1:]):
        return None

    return TokenizedExample(
        example_id=example_id,
        cache_key=token_row_key(full_ids),
        group_id=group_id,
        input_ids=full_ids,
        labels=labels,
        prompt_text=prompt_preview,
        response_text=response_preview,
        pair_id=pair_id,
        is_chosen=is_chosen,
        span_mask=span_mask,
        **render,
    )


def _check_pair_prompt(chosen: TokenizedExample, rejected: TokenizedExample) -> None:
    """Compare rendered prefixes, not display text (which can omit tools or reasoning)."""
    c = next(i for i, y in enumerate(chosen.labels) if y != IGNORE_INDEX)
    r = next(i for i, y in enumerate(rejected.labels) if y != IGNORE_INDEX)
    if c != r or c == 0 or chosen.input_ids[:c] != rejected.input_ids[:r]:
        raise ValueError(f"Chosen and rejected have different prompts or supervision boundaries in {chosen.pair_id}")


def tokenize_records(tokenizer: SimpleTokenizerAdapter, objective: str, max_seq_len: int, records: list[dict[str, Any]], prefix: str) -> tuple[list[TokenizedExample], int]:
    out: list[TokenizedExample] = []
    dropped = 0
    if objective == "dpo":
        from .deepseek_data import Encoder

        if isinstance(tokenizer, Encoder) or getattr(tokenizer, "model_type", "").startswith("deepseek_v41"):
            raise ValueError("DPO is unsupported by the native DeepSeek V4.1 STQ trainer")
    if not records:
        return out, dropped

    _tok_impl = getattr(tokenizer, "impl", None)
    tekken_sft_fn = getattr(_tok_impl, "encode_chat_for_sft", None) or getattr(
        tokenizer, "encode_chat_for_sft", None
    )

    tekken_dpo_fn = getattr(_tok_impl, "encode_chat_for_dpo", None) or getattr(
        tokenizer, "encode_chat_for_dpo", None
    )
    render = _render_metadata(tokenizer, has_think=False) if callable(tekken_sft_fn) else None

    # Stage all strings for a single multi-core Rust/CompiledTokenizer `encode_batch` pass.
    texts: list[str] = []
    staged_dpo: list[tuple[int, str, str, str, str, int | None, int, int, bool, bool, bool]] = []
    pairs: dict[int, tuple[TokenizedExample, TokenizedExample]] = {}
    staged_sft: list[tuple[int, str, str, str, int | None, int]] = []
    direct_examples: list[tuple[int, TokenizedExample | None]] = []

    def stage_nonempty(s: str) -> int | None:
        if not s:
            return None
        slot = len(texts)
        texts.append(s)
        return slot

    def stage_always(s: str) -> int:
        slot = len(texts)
        texts.append(s)
        return slot

    is_qwen4 = bool(getattr(tokenizer, "qwen4", False))
    if getattr(tokenizer, "model_type", "").startswith("qwen4") and not is_qwen4:
        raise ValueError("Qwen4 requires a native chat tokenizer")
    for idx, rec in enumerate(records):
        if objective == "dpo":
            if "chosen" not in rec or "rejected" not in rec:
                raise ValueError(f"DPO objective requires 'chosen' and 'rejected' fields in row {idx}")
            prompt = str(rec.get("prompt", "") or "")
            chosen, rejected = rec["chosen"], rec["rejected"]
            if isinstance(chosen, str) and isinstance(rejected, str):
                if (is_qwen4 or callable(tekken_sft_fn)) and rec.get("preserve_prompt") is not True:
                    user = {"role": "user", "content": prompt}
                    chosen = [user, {"role": "assistant", "content": chosen}]
                    rejected = [user, {"role": "assistant", "content": rejected}]
                elif prompt and not prompt.endswith(("\n", " ")) and rec.get("preserve_prompt") is not True:
                    prompt += "\n"
            elif not (isinstance(chosen, list) and isinstance(rejected, list)):
                raise ValueError(f"DPO requires two strings or two complete conversations in row {idx}")

            allow_c = allow_r = rec.get("allow_empty") is True
            qwen_chat = is_qwen4 and isinstance(chosen, list)
            if isinstance(chosen, list):
                formatter = _qwen4_pair if qwen_chat else _normalize_chat_messages
                prompt, r_c = formatter(chosen)
                p_r, r_r = formatter(rejected)
                if p_r != prompt and not callable(tekken_sft_fn):
                    raise ValueError(f"Chosen and rejected conversations have different prompts in row {idx}")
                allow_c |= chosen[-1].get("allow_empty") is True
                allow_r |= rejected[-1].get("allow_empty") is True
            else:
                r_c, r_r = chosen, rejected
            gid = str(rec.get("group_id") or hashlib.sha1(prompt.encode()).hexdigest()[:12])
            if callable(tekken_sft_fn) and isinstance(chosen, list):
                if not callable(tekken_dpo_fn):
                    raise ValueError("Tekken DPO requires a continuation-only chat renderer")
                pid = f"{prefix}_pair_{idx}"
                common = dict(
                    render=render, prompt_preview=prompt, group_id=gid, max_seq_len=max_seq_len,
                    pair_id=pid, tools=rec.get("tools"), reasoning_effort=rec.get("reasoning_effort"),
                )
                ex_c = _encode_with_tekken(
                    tekken_dpo_fn, chosen, response_preview=r_c, example_id=f"{pid}_chosen",
                    is_chosen=True, allow_empty=allow_c, **common,
                )
                ex_r = _encode_with_tekken(
                    tekken_dpo_fn, rejected, response_preview=r_r, example_id=f"{pid}_rejected",
                    is_chosen=False, allow_empty=allow_r, **common,
                )
                if ex_c is None or ex_r is None:
                    dropped += 1
                else:
                    _check_pair_prompt(ex_c, ex_r)
                    pairs[idx] = (ex_c, ex_r)
                continue

            for response, allow in ((r_c, allow_c), (r_r, allow_r)):
                if not allow and not response.replace("<think>", "").replace("</think>", "").strip():
                    raise ValueError(f"Empty DPO continuation in row {idx}")
            staged_dpo.append((
                idx, prompt, r_c, r_r, gid, stage_nonempty(prompt), stage_always(r_c), stage_always(r_r),
                allow_c, allow_r, qwen_chat,
            ))
        else:
            prompt, resp, gid = _extract_sft_pair(rec)
            if callable(tekken_sft_fn):
                chat_msgs = _record_to_chat_messages(rec)
                if chat_msgs is not None:
                    ex_tk = _encode_with_tekken(
                        tekken_sft_fn,
                        chat_msgs,
                        render=render,
                        prompt_preview=prompt,
                        response_preview=resp,
                        example_id=f"{prefix}_{idx}",
                        group_id=gid,
                        max_seq_len=max_seq_len,
                        tools=rec.get("tools") if isinstance(rec.get("tools"), list) else None,
                        reasoning_effort=rec.get("reasoning_effort") if isinstance(rec.get("reasoning_effort"), str) else None,
                    )
                    direct_examples.append((idx, ex_tk))
                    continue
            if is_qwen4 and ("messages" in rec or "conversations" in rec):
                prompt, resp = _qwen4_pair(_record_to_chat_messages(rec))
            staged_sft.append((idx, prompt, resp, gid, stage_nonempty(prompt), stage_always(resp)))

    if texts:
        if render is None:
            render = _render_metadata(tokenizer, has_think=any("</think>" in text for text in texts))
        _enc_batch = getattr(tokenizer, "encode_batch", None)
        encoded = _enc_batch(texts) if _enc_batch is not None else [tokenizer.encode(t) for t in texts]
    else:
        encoded = []

    if objective == "dpo":
        for idx, prompt, r_c, r_r, gid, p_slot, c_slot, r_slot, allow_c, allow_r, qwen_chat in staged_dpo:
            pid = f"{prefix}_pair_{idx}"
            p_ids = encoded[p_slot] if p_slot is not None else []
            ex_c = _build_example_from_ids(
                tokenizer,
                p_ids,
                encoded[c_slot],
                prompt,
                r_c,
                render=render,
                allow_empty=allow_c,
                qwen_chat=qwen_chat,
                example_id=f"{pid}_chosen",
                group_id=gid,
                max_seq_len=max_seq_len,
                pair_id=pid,
                is_chosen=True,
            )
            ex_r = _build_example_from_ids(
                tokenizer,
                p_ids,
                encoded[r_slot],
                prompt,
                r_r,
                render=render,
                allow_empty=allow_r,
                qwen_chat=qwen_chat,
                example_id=f"{pid}_rejected",
                group_id=gid,
                max_seq_len=max_seq_len,
                pair_id=pid,
                is_chosen=False,
            )
            if ex_c is None or ex_r is None:
                dropped += 1
            else:
                pairs[idx] = (ex_c, ex_r)
        for idx in sorted(pairs):
            out.extend(pairs[idx])
    else:
        by_idx: dict[int, TokenizedExample | None] = dict(direct_examples)
        for idx, prompt, resp, gid, p_slot, r_slot in staged_sft:
            p_ids = encoded[p_slot] if p_slot is not None else []
            by_idx[idx] = _build_example_from_ids(
                tokenizer,
                p_ids,
                encoded[r_slot],
                prompt,
                resp,
                render=render,
                qwen_chat=is_qwen4 and ("messages" in records[idx] or "conversations" in records[idx]),
                example_id=f"{prefix}_{idx}",
                group_id=gid,
                max_seq_len=max_seq_len,
            )
        for idx in sorted(by_idx):
            ex = by_idx[idx]
            if ex is None:
                dropped += 1
            else:
                out.append(ex)
    return out, dropped


def _legacy_preferences(records, tokenizer):
    """v1 batched raw strings separately, after any directly encoded Tekken chats."""
    direct, staged = [], []
    for rec in records:
        chosen, rejected = rec["chosen"], rec["rejected"]
        if isinstance(chosen, list):
            prompt, chosen_text = _normalize_chat_messages(chosen)
            other, rejected_text = _normalize_chat_messages(rejected)
            if prompt != other:
                raise ValueError("Incompatible legacy DPO prompts")
            if getattr(tokenizer, "tekken", False):
                # v1 used SFT supervision for every assistant turn and ignored
                # per-row tools/effort. Never silently change that target mask.
                if any(m["role"] == "assistant" for side in (chosen, rejected) for m in side[:-1]):
                    raise ValueError("Incompatible legacy Tekken DPO: historical assistant supervision")
                direct.append({k: rec[k] for k in ("chosen", "rejected", "group_id") if k in rec})
                continue
            chosen, rejected = chosen_text, rejected_text
        else:
            prompt = str(rec.get("prompt") or "")
            if prompt and not prompt.endswith(("\n", " ")):
                prompt += "\n"
        staged.append(dict(rec, prompt=prompt, chosen=chosen, rejected=rejected, preserve_prompt=True))
    return direct + staged


def prepare_dataset(
    data_path: str | Path,
    tokenizer: SimpleTokenizerAdapter,
    *,
    val_data_path: str | Path | None = None,
    objective: str = "sft",
    max_seq_len: int = 4096,
    val_fraction: float = 0.15,
    split_validation: bool = True,
    seed: int = 42,
    legacy_v1: bool = False,
) -> PreparedDataset:
    """Load, normalize, tokenize, and group-split SFT / Looped-SFT / DPO datasets."""
    raw_train = _read_raw_records(Path(data_path).expanduser())
    raw_val = _read_raw_records(Path(val_data_path).expanduser()) if val_data_path else None
    if legacy_v1 and objective == "dpo":
        raw_train = _legacy_preferences(raw_train, tokenizer)
        if raw_val is not None:
            raw_val = _legacy_preferences(raw_val, tokenizer)

    examples, dropped = tokenize_records(tokenizer, objective, max_seq_len, raw_train, "row")
    if not examples:
        raise ValueError(f"No valid examples remained within max_seq_len={max_seq_len} from {data_path}")

    if raw_val is not None:
        val_examples, val_dropped = tokenize_records(tokenizer, objective, max_seq_len, raw_val, "val")
        return PreparedDataset(
            train=examples,
            val=val_examples,
            dropped_overlong=dropped + val_dropped,
            objective=objective,
        )

    if not split_validation:
        return PreparedDataset(train=examples, val=[], dropped_overlong=dropped, objective=objective)

    # Deterministic group-preserving split (keeps identical prompts & DPO pairs together)
    groups: dict[str, list[TokenizedExample]] = {}
    for ex in examples:
        groups.setdefault(ex.group_id, []).append(ex)

    if objective == "dpo" and not legacy_v1 and len(groups) == 1:
        # Cache-only callers may still use the train split. Never fabricate a held-out pair.
        return PreparedDataset(train=examples, val=[], dropped_overlong=dropped, objective=objective)

    if (objective != "dpo" or legacy_v1) and len(groups) < 3:
        # Tiny fitting / demo dataset: keep all in train and evaluate on train/demo subset
        return PreparedDataset(train=examples, val=list(examples[: min(2, len(examples))]), dropped_overlong=dropped, objective=objective)

    sorted_gids = sorted(
        groups.keys(),
        key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest(),
    )
    n_val_groups = max(1, int(round(len(sorted_gids) * val_fraction)))
    val_gids = set(sorted_gids[:n_val_groups])

    train_split = [ex for g, items in groups.items() if g not in val_gids for ex in items]
    val_split = [ex for g, items in groups.items() if g in val_gids for ex in items]
    return PreparedDataset(
        train=train_split,
        val=val_split,
        dropped_overlong=dropped,
        objective=objective,
    )
