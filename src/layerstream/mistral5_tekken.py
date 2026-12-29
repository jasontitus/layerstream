"""Exact Mistral 5 Tekken v15 tokenizer & chat template SFT encoder matching `sushi v1.11.0`.

Authoritative references:
- `sushi v1.11.0` `src/text/tokenizer_tekken.zig` (Tekken v15 JSON schema, pre-tokenization regex,
  `default_num_special_tokens = 1000` ID offset, priority-queue BPE rank merge order, origin-aware
  `encodeSpans`, and UTF-8 byte stream decoding).
- `sushi v1.11.0` `src/mistral5/mistral5_chat.zig` (`release_template`, `reasoning_effort` in
  `{'low', 'high', 'max'}`, `[MODEL_SETTINGS]` & `[AVAILABLE_TOOLS]` strictly on the first user turn,
  `[THINK]...[/THINK]` reasoning blocks, ID-less `[TOOL_CALLS]name[ARGS]{...}` tool calls, and
  `[TOOL_RESULTS]...[/TOOL_RESULTS]` tool replies).
"""

from __future__ import annotations

import base64
import heapq
import json
from pathlib import Path
from typing import Any, Literal, NamedTuple, Sequence

import regex

IGNORE_INDEX = -100

TEKKEN_V15_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
    r"|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

VALID_REASONING_EFFORTS = frozenset(("low", "high", "max"))
VALID_ROLES = frozenset(("system", "user", "assistant", "tool"))

Origin = Literal["template", "assistant", "input"]


class SpanPiece(NamedTuple):
    """Origin- and span-labeled byte piece for exact `sushi` `encodeSpans` tokenization."""

    data: bytes
    origin: Origin
    span_tag: int  # 0 = ignored (-100), 1 = [THINK] + reasoning, 2 = [/THINK], 3 = post-[/THINK] answer/tool + </s>


def effort_for_think_tokens(think_tokens: int, *, low_max: int = 2048, high_max: int = 8192) -> str:
    """Bucket a thinking trace's token count into Mistral 5's three supported effort levels."""
    if think_tokens < low_max:
        return "low"
    if think_tokens < high_max:
        return "high"
    return "max"


def split_assistant_thinking(
    content: str | None,
    reasoning_content: str | None = None,
) -> tuple[str | None, str]:
    """Extract `(reasoning_content, answer_content)` from an assistant message.

    Matches `mistral5_chat.zig:splitThinking` while also converting inline `<think>...</think>`
    (or `[THINK]...[/THINK]`) prefixes and failing closed if an initial think opener is unclosed.
    """
    text = "" if content is None else str(content)
    explicit_reason = None if reasoning_content is None else str(reasoning_content)
    if explicit_reason:
        # Reject leaked think delimiters inside explicit reasoning_content
        if "<think>" in explicit_reason or "</think>" in explicit_reason:
            raise ValueError("Nested <think> or </think> marker inside explicit reasoning_content")
        return explicit_reason, text

    trimmed = text.lstrip(" \t\r\n")
    for open_tag, close_tag in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
        if trimmed.startswith(open_tag):
            rest = trimmed[len(open_tag) :]
            close_idx = rest.find(close_tag)
            if close_idx < 0:
                raise ValueError(f"Unclosed {open_tag} block in assistant message")
            reason = rest[:close_idx]
            answer = rest[close_idx + len(close_tag) :]
            return reason, answer

    # Catch stray `<think>` opened after non-whitespace preamble without a closing `</think>`
    if "<think>" in text and "</think>" not in text:
        raise ValueError("Unclosed <think> tag in assistant message")
    return None, text


def _normalize_tool_arguments_json(raw_args: Any) -> str:
    """Match `mistral5_chat.zig`: `(args | fromjson if args is string else args) | tojson(ensure_ascii=false)`."""
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except ValueError as exc:
            raise ValueError(f"Malformed tool_call function.arguments JSON: {raw_args!r}") from exc
    elif raw_args is None:
        parsed = {}
    else:
        parsed = raw_args
    if not isinstance(parsed, dict):
        parsed = {}
    return json.dumps(parsed, ensure_ascii=False)


class TekkenV15Tokenizer:
    """Exact Python implementation of Mistral 5's Tekken v15 BPE tokenizer & SFT chat encoder."""

    def __init__(
        self,
        *,
        version: str,
        vocab_size: int,
        num_special_tokens: int,
        pattern: str,
        id_to_bytes: list[bytes],
        bytes_to_id: dict[bytes, int],
        special_to_id: dict[str, int],
        special_bytes_to_id: dict[bytes, int],
        is_control: list[bool],
        source_path: Path | None = None,
    ) -> None:
        if version != "v15":
            raise ValueError(f"Unsupported Tekken version {version!r}; expected 'v15'")
        self.version = version
        self.vocab_size = int(vocab_size)
        self.num_special_tokens = int(num_special_tokens)
        self.pattern = pattern
        self.source_path = source_path

        self._regex = regex.compile(pattern)
        self._id_to_bytes = id_to_bytes
        self._bytes_to_id = bytes_to_id
        self._special_to_id = special_to_id
        self._special_bytes_to_id = special_bytes_to_id
        self._is_control = is_control
        self._piece_cache: dict[bytes, tuple[int, ...]] = {}

        # Precompute per-first-byte descending lengths of special tokens (sushi `special_max` scan)
        by_first: dict[int, set[int]] = {}
        for sb in special_bytes_to_id:
            if sb:
                by_first.setdefault(sb[0], set()).add(len(sb))
        self._special_lens_by_first: dict[int, tuple[int, ...]] = {
            b0: tuple(sorted(lengths, reverse=True)) for b0, lengths in by_first.items()
        }

        # Exact special token IDs from tekken.json (None only on tiny synthetic unit-test fixtures)
        self.unk_token_id: int = self._special_id_or("<unk>", 0)
        self.bos_token_id: int = self._special_id_or("<s>", 1)
        self.eos_token_id: int = self._special_id_or("</s>", 2)
        self.inst_start_id: int | None = special_to_id.get("[INST]")
        self.inst_end_id: int | None = special_to_id.get("[/INST]")
        self.available_tools_start_id: int | None = special_to_id.get("[AVAILABLE_TOOLS]")
        self.available_tools_end_id: int | None = special_to_id.get("[/AVAILABLE_TOOLS]")
        self.tool_results_start_id: int | None = special_to_id.get("[TOOL_RESULTS]")
        self.tool_results_end_id: int | None = special_to_id.get("[/TOOL_RESULTS]")
        self.tool_calls_id: int | None = special_to_id.get("[TOOL_CALLS]")
        self.img_token_id: int | None = special_to_id.get("[IMG]")
        self.pad_token_id: int = self._special_id_or("<pad>", 11)
        self.system_start_id: int | None = special_to_id.get("[SYSTEM_PROMPT]")
        self.system_end_id: int | None = special_to_id.get("[/SYSTEM_PROMPT]")
        self.args_id: int | None = special_to_id.get("[ARGS]")
        self.call_id_token_id: int | None = special_to_id.get("[CALL_ID]")
        self.think_start_id: int | None = special_to_id.get("[THINK]")
        self.think_end_id: int | None = special_to_id.get("[/THINK]")
        self.model_settings_start_id: int | None = special_to_id.get("[MODEL_SETTINGS]")
        self.model_settings_end_id: int | None = special_to_id.get("[/MODEL_SETTINGS]")
        # Structural tokens can be supervised (e.g. tool framing), but are not answer text.
        self.template_ids = tuple(
            tid for tid in (
                self.eos_token_id, self.bos_token_id, self.think_start_id, self.think_end_id,
                self.tool_calls_id, self.args_id, self.call_id_token_id,
            ) if tid is not None
        )

    def _special_id_or(self, token_str: str, fallback: int) -> int:
        tid = self._special_to_id.get(token_str)
        return int(tid) if tid is not None else fallback

    @classmethod
    def from_file(cls, path: str | Path) -> "TekkenV15Tokenizer":
        """Load Tekken v15 from either a model directory containing `tekken.json` or a `tekken.json` path."""
        p = Path(path).expanduser()
        tekken_path = p / "tekken.json" if p.is_dir() else p
        if not tekken_path.is_file():
            raise FileNotFoundError(f"Tekken v15 tokenizer file not found: {tekken_path}")
        raw = json.loads(tekken_path.read_text(encoding="utf-8"))
        return cls.from_dict(raw, source_path=tekken_path)

    @classmethod
    def from_json_str(cls, raw_json: str) -> "TekkenV15Tokenizer":
        """Parse Tekken v15 directly from a JSON string (used for unit-test fixtures)."""
        return cls.from_dict(json.loads(raw_json), source_path=None)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source_path: Path | None = None) -> "TekkenV15Tokenizer":
        if not isinstance(data, dict) or "config" not in data:
            raise ValueError("Invalid tekken.json: missing 'config' object")
        cfg = data["config"]
        version = str(cfg.get("version", ""))
        if version != "v15":
            raise ValueError(f"Unsupported Tekken version {version!r}; expected 'v15'")
        pattern = str(cfg.get("pattern", ""))
        if pattern != TEKKEN_V15_PATTERN:
            raise ValueError("Unsupported Tekken pre-tokenization pattern in config.pattern")

        vocab_size = int(cfg["default_vocab_size"])
        offset = int(cfg["default_num_special_tokens"])
        if offset < 0 or offset >= vocab_size:
            raise ValueError(f"Invalid default_num_special_tokens={offset} for vocab_size={vocab_size}")
        max_bpe_ranks = vocab_size - offset

        special_entries = data.get("special_tokens")
        vocab_entries = data.get("vocab")
        if not isinstance(special_entries, list) or not isinstance(vocab_entries, list):
            raise ValueError("Invalid tekken.json: 'special_tokens' and 'vocab' must be lists")
        if len(special_entries) > offset:
            raise ValueError(
                f"special_tokens length ({len(special_entries)}) exceeds default_num_special_tokens ({offset})"
            )

        id_to_bytes: list[bytes] = [b""] * vocab_size
        seen_id = [False] * vocab_size
        is_control = [True] * offset
        special_to_id: dict[str, int] = {}
        special_bytes_to_id: dict[bytes, int] = {}

        for sp in special_entries:
            rk = int(sp["rank"])
            tok_str = str(sp["token_str"])
            if rk < 0 or rk >= offset or not tok_str or seen_id[rk]:
                raise ValueError(f"Invalid or duplicate special token rank={rk} token_str={tok_str!r}")
            if tok_str in special_to_id:
                raise ValueError(f"Duplicate special token string {tok_str!r}")
            tok_bytes = tok_str.encode("utf-8")
            seen_id[rk] = True
            id_to_bytes[rk] = tok_bytes
            is_control[rk] = bool(sp.get("is_control", True))
            special_to_id[tok_str] = rk
            special_bytes_to_id[tok_bytes] = rk

        # Fill any unpopulated special slots < offset deterministically with `<SPECIAL_{i}>` as Tekken specifies
        for rk in range(offset):
            if not seen_id[rk]:
                placeholder = f"<SPECIAL_{rk}>"
                if placeholder in special_to_id:
                    raise ValueError(f"Missing special rank {rk} collides with {placeholder}")
                pb = placeholder.encode("utf-8")
                seen_id[rk] = True
                id_to_bytes[rk] = pb
                is_control[rk] = True
                special_to_id[placeholder] = rk
                special_bytes_to_id[pb] = rk

        bytes_to_id: dict[bytes, int] = {}
        loaded_bpe = 0
        for item in vocab_entries:
            rk = int(item["rank"])
            if rk < 0:
                raise ValueError(f"Negative BPE rank {rk}")
            # Respect `default_vocab_size - default_num_special_tokens` cutoff if untrimmed ranks exist
            if rk >= max_bpe_ranks:
                continue
            tid = offset + rk
            if seen_id[tid]:
                raise ValueError(f"Duplicate BPE rank {rk} (token id {tid})")
            tok_bytes = base64.b64decode(item["token_bytes"])
            if not tok_bytes:
                raise ValueError(f"Empty token_bytes at rank {rk}")
            if tok_bytes in bytes_to_id:
                raise ValueError(f"Duplicate token_bytes at rank {rk}")
            seen_id[tid] = True
            id_to_bytes[tid] = tok_bytes
            bytes_to_id[tok_bytes] = tid
            loaded_bpe += 1

        if loaded_bpe != max_bpe_ranks:
            raise ValueError(
                f"Expected {max_bpe_ranks} BPE tokens below cutoff, loaded {loaded_bpe}"
            )

        return cls(
            version=version,
            vocab_size=vocab_size,
            num_special_tokens=offset,
            pattern=pattern,
            id_to_bytes=id_to_bytes,
            bytes_to_id=bytes_to_id,
            special_to_id=special_to_id,
            special_bytes_to_id=special_bytes_to_id,
            is_control=is_control,
            source_path=source_path,
        )

    def special_token_id(self, token_str: str) -> int | None:
        """Return the exact special token ID for `token_str`, or `None` if not a special token."""
        return self._special_to_id.get(token_str)

    def is_special_id(self, token_id: int) -> bool:
        return 0 <= token_id < self.num_special_tokens

    def is_control_id(self, token_id: int) -> bool:
        return 0 <= token_id < self.num_special_tokens and self._is_control[token_id]

    def id_to_bytes(self, token_id: int) -> bytes:
        if not 0 <= token_id < self.vocab_size:
            raise ValueError(f"Token ID {token_id} out of range [0, {self.vocab_size})")
        return self._id_to_bytes[token_id]

    def _bpe_merge_word(self, word: bytes) -> tuple[int, ...]:
        """Exact Tekken v15 priority-queue BPE merge matching `tokenizer_tekken.zig:Bpe.merge`.

        Ranks override leftmost position; ties in rank choose leftmost `start` (`(id, start)` ordering).
        """
        direct = self._bytes_to_id.get(word)
        if direct is not None:
            return (direct,)
        cached = self._piece_cache.get(word)
        if cached is not None:
            return cached

        n = len(word)
        if n == 0:
            return ()
        bytes_to_id = self._bytes_to_id
        prv = [i - 1 for i in range(n)]
        nxt = [i + 1 for i in range(n)]
        hq: list[tuple[int, int, int]] = []
        for i in range(n - 1):
            tid = bytes_to_id.get(word[i : i + 2])
            if tid is not None:
                hq.append((tid, i, i + 2))
        if hq:
            heapq.heapify(hq)
            while hq:
                tid, left, end = heapq.heappop(hq)
                right = nxt[left]
                # A neighbour may have grown or absorbed this pair since insertion.
                if right >= end or nxt[right] != end:
                    continue
                nxt[right] = n
                nxt[left] = end
                if end < n:
                    prv[end] = left
                if left != 0:
                    prev_left = prv[left]
                    prev_id = bytes_to_id.get(word[prev_left:end])
                    if prev_id is not None:
                        heapq.heappush(hq, (prev_id, prev_left, end))
                if end < n:
                    next_end = nxt[end]
                    next_id = bytes_to_id.get(word[left:next_end])
                    if next_id is not None:
                        heapq.heappush(hq, (next_id, left, next_end))

        out: list[int] = []
        i = 0
        while i < n:
            seg = word[i : nxt[i]]
            seg_id = bytes_to_id.get(seg)
            if seg_id is None:
                raise ValueError(f"Missing byte sequence in Tekken vocabulary: {seg!r}")
            out.append(seg_id)
            i = nxt[i]

        res = tuple(out)
        if len(self._piece_cache) < 262_144:
            self._piece_cache[word] = res
        return res

    def _encode_ordinary_str(self, text: str, out: list[int]) -> None:
        if not text:
            return
        for piece in self._regex.findall(text):
            out.extend(self._bpe_merge_word(piece.encode("utf-8")))

    def encode_spans(self, pieces: Sequence[SpanPiece]) -> tuple[list[int], list[int]]:
        """Origin-aware Tekken v15 `encodeSpans` matching `tokenizer_tekken.zig:TekkenTokenizer.encodeSpans`.

        - Specials are confined strictly to a single origin run:
          * `origin == "input"`: zero special tokens recognised (untrusted client/tool bytes stay BPE).
          * `origin == "assistant"`: only non-control specials (`is_control == False`, i.e. `[THINK]`, `[/THINK]`)
            can match; control framing tokens (`[INST]`, `[TOOL_CALLS]`, `<s>`, `</s>`, etc.) stay BPE.
          * `origin == "template"`: all special tokens match (longest match at each byte offset).
        - Ordinary BPE segments between recognised specials run across adjacent non-special bytes, and each
          emitted token inherits the `span_tag` of its first byte.
        """
        non_empty = [p for p in pieces if p.data]
        if not non_empty:
            return [], []

        raw = b"".join(p.data for p in non_empty)
        # Build merged origin runs `[run_start, run_end, origin]` and piece byte boundaries for span_tag lookup
        runs: list[list[Any]] = []
        piece_starts: list[int] = []
        piece_tags: list[int] = []
        cursor = 0
        for p in non_empty:
            plen = len(p.data)
            if runs and runs[-1][2] == p.origin:
                runs[-1][1] = cursor + plen
            else:
                runs.append([cursor, cursor + plen, p.origin])
            piece_starts.append(cursor)
            piece_tags.append(p.span_tag)
            cursor += plen

        ids: list[int] = []
        token_byte_starts: list[int] = []
        lens_by_first = self._special_lens_by_first
        special_bytes_to_id = self._special_bytes_to_id
        is_control = self._is_control

        def flush_ordinary(b_start: int, b_end: int) -> None:
            if b_end <= b_start:
                return
            chunk_bytes = raw[b_start:b_end]
            chunk_str = chunk_bytes.decode("utf-8")
            off = b_start
            for piece_str in self._regex.findall(chunk_str):
                wb = piece_str.encode("utf-8")
                merged = self._bpe_merge_word(wb)
                if len(merged) == 1:
                    ids.append(merged[0])
                    token_byte_starts.append(off)
                    off += len(wb)
                else:
                    for tid in merged:
                        ids.append(tid)
                        token_byte_starts.append(off)
                        off += len(self._id_to_bytes[tid])

        seg_start = 0
        i = 0
        for _, run_end, origin in runs:
            if origin == "input":
                i = run_end
                continue
            while i < run_end:
                cand_lens = lens_by_first.get(raw[i])
                if cand_lens is not None:
                    rem = run_end - i
                    matched_id: int | None = None
                    matched_len = 0
                    for length in cand_lens:
                        if length > rem:
                            continue
                        tid = special_bytes_to_id.get(raw[i : i + length])
                        if tid is None:
                            continue
                        if origin == "assistant" and is_control[tid]:
                            continue
                        matched_id = tid
                        matched_len = length
                        break
                    if matched_id is not None:
                        flush_ordinary(seg_start, i)
                        ids.append(matched_id)
                        token_byte_starts.append(i)
                        i += matched_len
                        seg_start = i
                        continue
                i += 1

        flush_ordinary(seg_start, len(raw))

        # Map each token's starting byte offset to its piece's span_tag monotonically
        span_mask: list[int] = []
        p_idx = 0
        n_pieces = len(piece_starts)
        for b_pos in token_byte_starts:
            while p_idx + 1 < n_pieces and piece_starts[p_idx + 1] <= b_pos:
                p_idx += 1
            span_mask.append(piece_tags[p_idx])
        return ids, span_mask

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special_tokens: bool = False,
    ) -> list[int]:
        """Encode `text` into Tekken v15 token IDs.

        By default (`allow_special_tokens=False`), untrusted text is encoded with pure byte-level BPE
        (`Origin = 'input'`), matching `mistral-common`'s `Tekkenizer.encode` and `sushi`'s
        `encodeByteLevel`. Pass `allow_special_tokens=True` to match template specials (`Origin = 'template'`).
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected str for encode(), got {type(text).__name__}")
        # Clean lone UTF-16 surrogates identically to sushi `chat.zig:utf8Text`
        try:
            text_bytes = text.encode("utf-8")
        except UnicodeEncodeError:
            text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
            text_bytes = text.encode("utf-8")

        out: list[int] = []
        if add_bos:
            out.append(self.bos_token_id)
        if allow_special_tokens:
            body, _ = self.encode_spans([SpanPiece(text_bytes, "template", 0)])
            out.extend(body)
        else:
            self._encode_ordinary_str(text, out)
        if add_eos:
            out.append(self.eos_token_id)
        return out

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        """Decode Tekken v15 token IDs back into a UTF-8 string.

        Concatenates raw token byte strings before UTF-8 decoding so multi-byte UTF-8 codepoints split
        across adjacent BPE tokens reassemble losslessly, and replaces any incomplete trailing sequence
        with U+FFFD (`tokenizer_tekken.zig:StreamDecoder`).
        """
        offset = self.num_special_tokens
        vocab_size = self.vocab_size
        id_to_bytes = self._id_to_bytes
        chunks: list[bytes] = []
        for raw_id in ids:
            tid = int(raw_id)
            if not 0 <= tid < vocab_size:
                raise ValueError(f"Invalid Tekken token id {tid} (vocab_size={vocab_size})")
            if skip_special_tokens and tid < offset:
                continue
            chunks.append(id_to_bytes[tid])
        return b"".join(chunks).decode("utf-8", errors="replace")

    def _build_chat_pieces(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        reasoning_effort: str = "high",
        tools: Sequence[dict[str, Any]] | None = None,
        dpo: bool = False,
        allow_empty: bool = False,
    ) -> list[SpanPiece]:
        """Render `messages` into origin- and span-tagged byte pieces per `mistral5_chat.zig`."""
        level = "high" if not reasoning_effort else str(reasoning_effort)
        if level not in VALID_REASONING_EFFORTS:
            raise ValueError(f"Unsupported Mistral reasoning effort: {reasoning_effort!r}")
        if not isinstance(messages, Sequence) or not messages:
            raise ValueError("messages must be a non-empty sequence of message dicts")

        def _utf8_bytes(val: Any) -> bytes:
            s = "" if val is None else str(val)
            try:
                return s.encode("utf-8")
            except UnicodeEncodeError:
                return s.encode("utf-16", "surrogatepass").decode("utf-16", "replace").encode("utf-8")

        # Normalize messages & determine supervision per assistant turn
        parsed_msgs: list[dict[str, Any]] = []
        any_assistant_has_reasoning = False
        for idx, m in enumerate(messages):
            if not isinstance(m, dict):
                raise ValueError(f"Message {idx} must be a dict, got {type(m).__name__}")
            role = str(m.get("role", ""))
            if role not in VALID_ROLES:
                raise ValueError(f"Unsupported Mistral role: {role!r}")

            content = m.get("content")
            if content is not None and not isinstance(content, str):
                raise ValueError(f"Message {idx} content must be str or None")

            if role == "assistant":
                raw_reason = m.get("reasoning_content")
                if not raw_reason:
                    raw_reason = m.get("reasoning")
                reason, clean_content = split_assistant_thinking(content, raw_reason)
                if dpo:
                    # Only a single leading reasoning block has an unambiguous boundary.
                    if any(
                        tag in (reason or "") or tag in clean_content
                        for tag in ("<think>", "</think>", "[THINK]", "[/THINK]")
                    ):
                        raise ValueError("Unexpected or nested think marker in DPO assistant message")
                    if (
                        idx == len(messages) - 1
                        and not ((reason or "").strip() or clean_content.strip() or m.get("tool_calls"))
                        and allow_empty is not True and m.get("allow_empty") is not True
                    ):
                        raise ValueError("Empty DPO assistant continuation; use allow_empty=True for length caps")
                if reason:
                    any_assistant_has_reasoning = True
                raw_calls = m.get("tool_calls") or []
                if not isinstance(raw_calls, list):
                    raise ValueError(f"Message {idx} tool_calls must be a list")
                norm_calls: list[tuple[str, str]] = []
                for c_idx, tc in enumerate(raw_calls):
                    if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
                        raise ValueError(f"Message {idx} tool_call {c_idx} missing function object")
                    fn = tc["function"]
                    fn_name = fn.get("name")
                    if not isinstance(fn_name, str) or not fn_name or any(ch in fn_name for ch in "[] \t\r\n"):
                        raise ValueError(f"Message {idx} tool_call {c_idx} has invalid function name {fn_name!r}")
                    norm_calls.append((fn_name, _normalize_tool_arguments_json(fn.get("arguments"))))
                parsed_msgs.append(
                    {
                        "role": role,
                        "reasoning_content": reason,
                        "content": clean_content,
                        "tool_calls": norm_calls,
                        "supervise": m.get("supervise"),
                    }
                )
            else:
                parsed_msgs.append(
                    {
                        "role": role,
                        "content": "" if content is None else content,
                    }
                )

        last_asst_idx = max(
            (i for i, pm in enumerate(parsed_msgs) if pm["role"] == "assistant"),
            default=-1,
        )

        pieces: list[SpanPiece] = [SpanPiece(b"<s>", "template", 0)]
        first_user = True

        for idx, pm in enumerate(parsed_msgs):
            role = pm["role"]
            if role == "system":
                pieces.append(SpanPiece(b"[SYSTEM_PROMPT]", "template", 0))
                if pm["content"]:
                    pieces.append(SpanPiece(_utf8_bytes(pm["content"]), "input", 0))
                pieces.append(SpanPiece(b"[/SYSTEM_PROMPT]", "template", 0))
            elif role == "user":
                if first_user:
                    if tools:
                        tools_json = json.dumps(list(tools), ensure_ascii=False)
                        pieces.append(SpanPiece(b"[AVAILABLE_TOOLS]", "template", 0))
                        pieces.append(SpanPiece(_utf8_bytes(tools_json), "input", 0))
                        pieces.append(SpanPiece(b"[/AVAILABLE_TOOLS]", "template", 0))
                    settings_str = f'[MODEL_SETTINGS]{{"reasoning_effort":"{level}"}}[/MODEL_SETTINGS]'
                    pieces.append(SpanPiece(settings_str.encode("utf-8"), "template", 0))
                    first_user = False
                pieces.append(SpanPiece(b"[INST]", "template", 0))
                if pm["content"]:
                    pieces.append(SpanPiece(_utf8_bytes(pm["content"]), "input", 0))
                pieces.append(SpanPiece(b"[/INST]", "template", 0))
            elif role == "tool":
                pieces.append(SpanPiece(b"[TOOL_RESULTS]", "template", 0))
                if pm["content"]:
                    pieces.append(SpanPiece(_utf8_bytes(pm["content"]), "input", 0))
                pieces.append(SpanPiece(b"[/TOOL_RESULTS]", "template", 0))
            elif role == "assistant":
                explicit_sup = pm["supervise"]
                reason = pm["reasoning_content"]
                if dpo:
                    supervise = idx == len(messages) - 1
                elif explicit_sup is not None:
                    supervise = bool(explicit_sup)
                elif reason:
                    supervise = True
                elif not any_assistant_has_reasoning and idx == last_asst_idx:
                    # Synthetic direct-answer conversation with no reasoning on any turn
                    supervise = True
                else:
                    # Historical Turn-1 attempt whose reasoning was stripped (asst_history): context only
                    supervise = False

                t_think = 1 if supervise else 0
                t_stop = 2 if supervise else 0
                t_post = 3 if supervise else 0

                if reason:
                    pieces.append(SpanPiece(b"[THINK]", "template", t_think))
                    pieces.append(SpanPiece(_utf8_bytes(reason), "assistant", t_think))
                    pieces.append(SpanPiece(b"[/THINK]", "template", t_stop))
                if pm["content"]:
                    pieces.append(SpanPiece(_utf8_bytes(pm["content"]), "assistant", t_post))
                for fn_name, args_json in pm["tool_calls"]:
                    pieces.append(SpanPiece(b"[TOOL_CALLS]", "template", t_post))
                    pieces.append(SpanPiece(_utf8_bytes(fn_name), "assistant", t_post))
                    pieces.append(SpanPiece(b"[ARGS]", "template", t_post))
                    pieces.append(SpanPiece(_utf8_bytes(args_json), "assistant", t_post))
                pieces.append(SpanPiece(b"</s>", "template", t_post))

        return pieces

    def render_chat_text(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        reasoning_effort: str = "high",
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        """Render the exact Mistral 5 Tekken v15 chat string matching `mistral5_chat.zig:release_template`."""
        pieces = self._build_chat_pieces(messages, reasoning_effort=reasoning_effort, tools=tools)
        return b"".join(p.data for p in pieces).decode("utf-8")

    def _require_chat_tokens(self) -> None:
        for req_name, req_id in (
            ("<s>", self.bos_token_id),
            ("</s>", self.eos_token_id),
            ("[INST]", self.inst_start_id),
            ("[/INST]", self.inst_end_id),
            ("[SYSTEM_PROMPT]", self.system_start_id),
            ("[/SYSTEM_PROMPT]", self.system_end_id),
            ("[THINK]", self.think_start_id),
            ("[/THINK]", self.think_end_id),
            ("[MODEL_SETTINGS]", self.model_settings_start_id),
            ("[/MODEL_SETTINGS]", self.model_settings_end_id),
        ):
            if req_id is None:
                raise ValueError(f"Tokenizer is missing required Mistral 5 special token {req_name}")

    def encode_chat_for_dpo(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "high",
        max_seq_len: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        allow_empty: bool = False,
    ) -> dict[str, Any]:
        """Supervise only the final assistant continuation, never a shorter historical turn."""
        self._require_chat_tokens()
        if not messages or not isinstance(messages[-1], dict) or messages[-1].get("role") != "assistant":
            raise ValueError("DPO chat must end with an assistant continuation")
        pieces = self._build_chat_pieces(
            messages, reasoning_effort=reasoning_effort, tools=tools, dpo=True, allow_empty=allow_empty
        )
        ids, tags = self.encode_spans(pieces)
        if max_seq_len is not None and len(ids) > max_seq_len:
            raise ValueError(f"Encoded Mistral 5 chat sequence length {len(ids)} exceeds max_seq_len={max_seq_len}")
        if not any(tag and tid not in self.template_ids for tid, tag in zip(ids, tags)):
            if allow_empty is not True and messages[-1].get("allow_empty") is not True:
                raise ValueError("Empty or template-only DPO assistant continuation")
        return self._chat_encoding(ids, tags, reasoning_effort, False)

    def encode_chat_for_sft(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "high",
        max_seq_len: int | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Format multi-turn Mistral 5 chat into Tekken v15 `input_ids`, `labels`, and `span_mask`.

        Span mask values (for LayerStream vNext Fixed-Share Span Loss `0.45 think / 0.05 [/THINK] / 0.50 code`):
        - `0`: ignored prompt/history token (`labels[i] == -100`)
        - `1`: `[THINK]` opener + reasoning tokens inside `[THINK]...[/THINK]`
        - `2`: `[/THINK]` stop-think token (`think_end_id == 35`)
        - `3`: post-`[/THINK]` answer / code / `[TOOL_CALLS]...[ARGS]...` + `</s>` (`eos_token_id == 2`)
        """
        self._require_chat_tokens()

        if max_seq_len is not None and int(max_seq_len) <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")

        # Trim any trailing non-assistant turns when building an SFT target row
        trimmed_msgs = list(messages)
        while trimmed_msgs and trimmed_msgs[-1].get("role") != "assistant":
            trimmed_msgs.pop()
        if not trimmed_msgs:
            raise ValueError("SFT chat record must contain at least one assistant turn")

        asst_indices = [i for i, m in enumerate(trimmed_msgs) if m.get("role") == "assistant"]

        def _encode_prefix(end_msg_idx: int) -> tuple[list[int], list[int], bool]:
            sub_msgs = trimmed_msgs[: end_msg_idx + 1]
            pieces = self._build_chat_pieces(sub_msgs, reasoning_effort=reasoning_effort, tools=tools)
            ids, span_mask = self.encode_spans(pieces)
            return ids, span_mask, end_msg_idx != asst_indices[-1]

        chosen: tuple[list[int], list[int], bool] | None = None
        candidates = [asst_indices[-1]]
        if max_seq_len is not None:
            candidates = list(reversed(asst_indices))

        for end_idx in candidates:
            ids, span_mask, is_trunc = _encode_prefix(end_idx)
            if max_seq_len is not None and len(ids) > int(max_seq_len):
                continue
            if not any(s != 0 for s in span_mask):
                continue
            chosen = (ids, span_mask, is_trunc)
            break

        if chosen is None:
            full_ids, _, _ = _encode_prefix(asst_indices[-1])
            if max_seq_len is not None and len(full_ids) > int(max_seq_len):
                raise ValueError(
                    f"Encoded Mistral 5 chat sequence length {len(full_ids)} exceeds max_seq_len={max_seq_len}"
                )
            raise ValueError("No supervised assistant tokens found in chat messages")

        input_ids, span_mask, truncated = chosen
        return self._chat_encoding(input_ids, span_mask, reasoning_effort, truncated)

    @staticmethod
    def _chat_encoding(
        input_ids: list[int], span_mask: list[int], reasoning_effort: str, truncated: bool
    ) -> dict[str, Any]:
        labels = [IGNORE_INDEX if s == 0 else tid for tid, s in zip(input_ids, span_mask, strict=True)]
        loss_mask = [0 if s == 0 else 1 for s in span_mask]

        think_spans: list[tuple[int, int]] = []
        for idx, s in enumerate(span_mask):
            if s == 2:
                start = idx
                while start > 0 and span_mask[start - 1] == 1:
                    start -= 1
                think_spans.append((start, idx))

        n_think = sum(1 for s in span_mask if s == 1)
        n_stop = sum(1 for s in span_mask if s == 2)
        n_code = sum(1 for s in span_mask if s == 3)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "span_mask": span_mask,
            "loss_mask": loss_mask,
            "reasoning_effort": "high" if not reasoning_effort else str(reasoning_effort),
            "seq_len": len(input_ids),
            "supervised_tokens": n_think + n_stop + n_code,
            "think_tokens": n_think,
            "stop_think_tokens": n_stop,
            "code_tokens": n_code,
            "think_spans": think_spans,
            "truncated": truncated,
        }
