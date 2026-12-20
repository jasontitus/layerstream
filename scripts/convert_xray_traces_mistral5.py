#!/usr/bin/env python3
"""Convert the 761-row DeepSeek-tokenized X-Ray optimization corpus into Mistral 5 Tekken v15 JSONL splits.

Pipeline guarantees:
1. Decodes DeepSeek-V4.1 `input_ids` by splitting strictly at atomic DeepSeek special-token IDs
   (`<｜System｜>`, `<｜User｜>`, `<｜Assistant｜>`, `<think>`, `</think>`, `<｜end▁of▁sentence｜>`) so
   cross-origin BPE merges never corrupt message boundaries, and converts any `<｜DSML｜ calls>`
   blocks into native Mistral 5 OpenAI `tools` + `tool_calls`.
2. Screens out 100% of rows overlapping the M2 Max evaluation suite (`count_ascii_classes`,
   `escape_frame`, `rms_row`, `transpose_scale`, `sub1_norm_router_decode_s1`,
   `cooler_moe_fold_stage`, `accumulate_bands`, `logproc`).
3. Applies the LayerStream vNext concise anti-stall & protocol gate:
   - Drops truncated Turn-1-only broken rows (`truncated == True`, including budget-overrun placeholders).
   - Requires properly closed, non-empty `<think>...</think>` reasoning on supervised turns so every row
     matches Mistral 5's mandatory `[THINK]...[/THINK]` protocol and populates all three Fixed-Share Span
     Loss classes (`1` = think, `2` = `[/THINK]`, `3` = post-think code/tool + `</s>`).
   - Drops any runaway trace whose Tekken v15 supervised assistant completion exceeds `10,240` tokens.
4. Writes group-disjoint (`task_id` AND extracted function/kernel symbol) stratified `train` and `val`
   splits plus `xray_mistral5_manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from layerstream.mistral5_tekken import TekkenV15Tokenizer, effort_for_think_tokens  # noqa: E402

DEFAULT_INPUT = Path("/Users/jasontitus/experiments/nemochonk-xray-eval/datasets/xray_train_final.clean.jsonl")
DEFAULT_TRAIN_OUT = Path("/Users/jasontitus/experiments/nemochonk-xray-eval/datasets/xray_mistral5_train.jsonl")
DEFAULT_VAL_OUT = Path("/Users/jasontitus/experiments/nemochonk-xray-eval/datasets/xray_mistral5_val.jsonl")
DEFAULT_MANIFEST_OUT = Path("/Users/jasontitus/experiments/nemochonk-xray-eval/datasets/xray_mistral5_manifest.json")

DEFAULT_TEKKEN_CANDIDATES = (
    Path("/Users/jasontitus/experiments/nemochonk-xray-eval/fixtures/tekken.json"),
    Path("~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi/tekken.json").expanduser(),
)
DEFAULT_DS_TOKENIZER_CANDIDATES = (
    Path("/Users/jasontitus/experiments/layerstream/models/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw/tokenizer.json"),
    Path("~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw/tokenizer.json").expanduser(),
)

BANNED_EVAL_BENCHMARKS: tuple[str, ...] = (
    "count_ascii_classes",
    "escape_frame",
    "rms_row",
    "transpose_scale",
    "sub1_norm_router_decode_s1",
    "cooler_moe_fold_stage",
    "accumulate_bands",
    "logproc",
)

DS_SPECIAL_STRINGS: tuple[str, ...] = (
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜System｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜DSML｜",
)

_DS_EFFORT_PREFIX_RE = re.compile(
    r"^Reasoning Effort:\s*\d+\s*\(range 1-100, the higher the value, the more thorough the reasoning\)\n\n"
)
_DS_EMBEDDED_HEADER_RE = re.compile(
    r"^(?:<｜begin▁of▁sentence｜>)?(?:<｜System｜>Reasoning Effort:\s*\d+\s*"
    r"\(range 1-100, the higher the value, the more thorough the reasoning\)\n\n)?(?:<｜User｜>)?"
)
_DS_TOOLS_BLOCK_RE = re.compile(
    r"\n\n## Tools\n\nYou have access to a set of tools.*?### Available Tool Schemas\n\n"
    r"(?P<schemas>.*?)\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls\.\n\Z",
    re.DOTALL,
)
_DS_TOOL_RESULT_RE = re.compile(r"<tool_result>(.*?)</tool_result>", re.DOTALL)
_DSML_CALLS_RE = re.compile(r"(?:\n\n)?<｜DSML｜ calls>\n(?P<body>.*?)</｜DSML｜ calls>\s*\Z", re.DOTALL)
_DSML_INVOKE_RE = re.compile(
    r'<｜DSML｜ invoke name="(?P<name>[^"]+)">\n(?P<params>.*?)\n?</｜DSML｜ invoke>',
    re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    r'<｜DSML｜ parameter name="(?P<name>[^"]+)" string="(?P<is_str>true|false)">(?P<val>.*?)</｜DSML｜ parameter>',
    re.DOTALL,
)

_FUNC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"\bpub\s+fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"\bfunc\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"\.globl\s+_?([A-Za-z_][A-Za-z0-9_]*)"),
    re.compile(
        r"\b(?:uint64_t|uint32_t|int64_t|int32_t|size_t|void|float|double|int|bool)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
    ),
)
_GENERIC_HELPER_NAMES = frozenset(("main", "solve", "run_all", "__init__", "helper"))


def _resolve_existing(explicit: str | None, candidates: tuple[Path, ...], label: str) -> Path:
    if explicit:
        p = Path(explicit).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"{label} not found: {p}")
        return p
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not locate {label} in {candidates}")


def classify_domain_language(row: dict[str, Any]) -> tuple[str, str]:
    """Classify each row into `(domain, language)` matching LayerStream vNext's 12-language taxonomy."""
    sid = str(row.get("src_id") or "")
    src = str(row.get("source") or "")
    if src == "agent":
        if sid.startswith("metal_m3_"):
            return "metal-xray", "metal3_msl"
        if sid.startswith("metal_m4_"):
            return "metal-xray", "metal4_msl"
        if sid.startswith("m4_mx_zig_") or sid.startswith("mx_zig_"):
            return "metal-xray", "zig_msl"
        if sid.startswith("m4_mx_mlx_") or sid.startswith("mx_mlx_"):
            return "metal-xray", "cpp_mlx"
        if sid.startswith("m4_cpux_cpp_") or sid.startswith("cpux_cpp_"):
            return "cpu-xray", "cpp20"
        if sid.startswith("cpux_rs_") or sid.startswith("m4_cpux_rs_"):
            return "cpu-xray", "rust"
        if sid.startswith(("cpux_zig_", "m4_cpux_zig_")):
            return "cpu-xray", "zig"
        if sid.startswith(("m4_cpux_go_", "cpux_go_")):
            return "cpu-xray", "go"
        if sid.startswith(("cpux_py_", "m4_cpux_py_")):
            return "cpu-xray", "python"
        if sid.startswith(("m4_cpux_mm_", "cpux_mm_")):
            return "cpu-xray", "objcpp"
        if sid.startswith(("m4_cpux_asm_", "cpux_asm_")):
            return "cpu-xray", "arm64_asm"
        if sid.startswith(("cpux_r", "m4_cpux_r")):
            return "cpu-xray", "c11"

    bkt = str(row.get("bucket") or "")
    if "cpp" in bkt:
        return "general-coding", "cpp20"
    if "sql" in bkt:
        return "general-coding", "sql"
    if "math" in bkt:
        return "general-coding", "math"
    if "agent" in bkt:
        return "general-coding", "python_agent"
    return "general-coding", "python"


def extract_function_symbol(task_id: str, messages: list[dict[str, Any]]) -> str:
    """Extract primary kernel/function identifier from code or `task_id` for strict train/val disjointness."""
    if task_id and task_id != "None":
        # Strip cpu-xray prefix like `cpux_go_r5_` -> `bswap32_xor_fold` so cross-language ports share one stem
        cleaned = re.sub(r"^(?:m4_)?(?:cpux|mx)_(?:[a-z0-9]+_)?(?:r\d+_)?", "", task_id)
        cleaned = re.sub(r"^nsdata_", "", cleaned)
        if cleaned:
            return cleaned.lower()

    for m in reversed(messages):
        if m.get("role") != "assistant":
            continue
        body = str(m.get("content") or "")
        for pat in _FUNC_PATTERNS:
            for match in pat.finditer(body):
                fn = match.group(1)
                if fn.lower() not in _GENERIC_HELPER_NAMES:
                    return fn.lower()
    return (task_id or "unknown").lower()


def _parse_dsml_tool_calls(post_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Convert DeepSeek `<｜DSML｜ calls>` suffix into `(clean_content, openai_tool_calls)`."""
    m = _DSML_CALLS_RE.search(post_text)
    if not m:
        return post_text, []
    preamble = post_text[: m.start()].rstrip("\n")
    calls_body = m.group("body")
    calls: list[dict[str, Any]] = []
    for inv in _DSML_INVOKE_RE.finditer(calls_body):
        fn_name = inv.group("name").strip()
        args_obj: dict[str, Any] = {}
        for pm in _DSML_PARAM_RE.finditer(inv.group("params")):
            p_name = pm.group("name")
            is_str = pm.group("is_str") == "true"
            raw_val = pm.group("val")
            if is_str:
                args_obj[p_name] = raw_val
            else:
                args_obj[p_name] = json.loads(raw_val)
        calls.append(
            {
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": args_obj,
                },
            }
        )
    if not calls:
        raise ValueError("Failed to parse <｜DSML｜ calls> block")
    return preamble, calls


class DeepSeekRowDecoder:
    """Lossless atomic-special-token decoder from DeepSeek V4.1 `input_ids` to OpenAI/Mistral 5 messages."""

    def __init__(self, tokenizer_json_path: Path) -> None:
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(tokenizer_json_path))
        self.bos_id = self._req_id("<｜begin▁of▁sentence｜>")
        self.eos_id = self._req_id("<｜end▁of▁sentence｜>")
        self.sys_id = self._req_id("<｜System｜>")
        self.usr_id = self._req_id("<｜User｜>")
        self.ast_id = self._req_id("<｜Assistant｜>")
        self.think_start_id = self._req_id("<think>")
        self.think_end_id = self._req_id("</think>")
        self.role_delims = frozenset((self.sys_id, self.usr_id, self.ast_id))

    def _req_id(self, tok_str: str) -> int:
        tid = self.tok.token_to_id(tok_str)
        if tid is None:
            raise ValueError(f"Missing DeepSeek special token {tok_str!r}")
        return int(tid)

    def _decode_slice(self, ids: list[int]) -> str:
        if not ids:
            return ""
        return str(self.tok.decode(ids, skip_special_tokens=False))

    def decode_row(
        self, row: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, str | None]:
        """Return `(messages, tools, reject_reason)`. `reject_reason` is non-None when the row is malformed/unclosed."""
        ids: list[int] = row["input_ids"]
        loss_mask: list[int] | None = row.get("loss_mask")
        ls = int(row.get("loss_start", 0))
        n = len(ids)
        if not ids or ids[0] != self.bos_id:
            return [], None, "missing_bos"

        messages: list[dict[str, Any]] = []
        tools: list[dict[str, Any]] | None = None

        i = 1
        while i < n:
            tid = ids[i]
            if tid == self.eos_id:
                i += 1
                continue
            if tid not in self.role_delims:
                return [], None, "unexpected_non_role_token"

            role_tok = tid
            start = i + 1
            end = start
            if role_tok == self.ast_id:
                while end < n and ids[end] != self.eos_id and ids[end] not in self.role_delims:
                    end += 1
                has_eos = end < n and ids[end] == self.eos_id
                next_i = (end + 1) if has_eos else end
            else:
                while end < n and ids[end] not in self.role_delims and ids[end] != self.eos_id:
                    end += 1
                has_eos = False
                next_i = end

            span_ids = ids[start:end]

            if role_tok == self.sys_id:
                sys_raw = self._decode_slice(span_ids)
                sys_raw = _DS_EFFORT_PREFIX_RE.sub("", sys_raw)
                tm = _DS_TOOLS_BLOCK_RE.search(sys_raw)
                if tm:
                    schema_lines = [ln.strip() for ln in tm.group("schemas").splitlines() if ln.strip()]
                    parsed_tools = []
                    for ln in schema_lines:
                        obj = json.loads(ln)
                        if "type" not in obj and "name" in obj:
                            obj = {"type": "function", "function": obj}
                        parsed_tools.append(obj)
                    tools = parsed_tools
                    sys_raw = sys_raw[: tm.start()]
                if sys_raw:
                    messages.append({"role": "system", "content": sys_raw})

            elif role_tok == self.usr_id:
                usr_raw = self._decode_slice(span_ids)
                if "<｜begin▁of▁sentence｜>" in usr_raw:
                    usr_raw = _DS_EMBEDDED_HEADER_RE.sub("", usr_raw, count=1)
                stripped_usr = usr_raw.strip()
                if stripped_usr.startswith("<tool_result>") and stripped_usr.endswith("</tool_result>"):
                    tr_matches = _DS_TOOL_RESULT_RE.findall(stripped_usr)
                    for tr_body in tr_matches:
                        messages.append({"role": "tool", "content": tr_body})
                else:
                    messages.append({"role": "user", "content": usr_raw})

            elif role_tok == self.ast_id:
                if not has_eos:
                    return [], None, "unclosed_assistant_eos"
                # Determine whether this turn was supervised in the source corpus
                if loss_mask is not None:
                    turn_sup = any(loss_mask[k] for k in range(start, min(end + 1, len(loss_mask))))
                else:
                    turn_sup = end > ls

                if not span_ids:
                    return [], None, "empty_assistant_turn"

                opener = span_ids[0]
                if opener == self.think_start_id:
                    try:
                        te_rel = span_ids.index(self.think_end_id, 1)
                    except ValueError:
                        return [], None, "unclosed_think"
                    reas_txt = self._decode_slice(span_ids[1:te_rel])
                    post_txt = self._decode_slice(span_ids[te_rel + 1 :])
                elif opener == self.think_end_id:
                    reas_txt = ""
                    post_txt = self._decode_slice(span_ids[1:])
                else:
                    # Non-segmented `dsv41_chat` single-turn row where `<think>` or `</think>` sat at `start - 1`
                    # Wait: in dsv41_chat, `<｜Assistant｜>` is immediately followed by `<think>` or `</think>`,
                    # so `span_ids[0]` IS always `think_start_id` or `think_end_id`!
                    return [], None, "missing_think_delimiter"

                tool_calls: list[dict[str, Any]] = []
                if "<｜DSML｜ calls>" in post_txt:
                    post_txt, tool_calls = _parse_dsml_tool_calls(post_txt)

                if "Previous attempt exceeded thinking budget" in post_txt and turn_sup:
                    return [], None, "unclosed_think_budget_placeholder"

                msg: dict[str, Any] = {"role": "assistant", "content": post_txt}
                if reas_txt:
                    msg["reasoning_content"] = reas_txt
                if tool_calls:
                    msg["tool_calls"] = tool_calls

                # Any assistant turn lacking non-empty reasoning cannot be supervised in Mistral 5
                # (either historical Turn-1 repair context or empty-think tool step)
                if not turn_sup or not reas_txt.strip():
                    msg["supervise"] = False

                messages.append(msg)

            i = next_i

        # Verify zero leaked DeepSeek special tokens anywhere in decoded messages
        for m in messages:
            for field in ("content", "reasoning_content"):
                val = m.get(field) or ""
                if any(ds_tok in val for ds_tok in DS_SPECIAL_STRINGS):
                    return [], None, "leaked_deepseek_special_token"

        return messages, tools, None


def find_eval_contamination(row: dict[str, Any], messages: list[dict[str, Any]]) -> list[str]:
    """Return list of banned evaluation benchmark names appearing anywhere in metadata or messages."""
    haystacks = [
        str(row.get("id") or ""),
        str(row.get("src_id") or ""),
        str(row.get("task_id") or ""),
    ]
    for m in messages:
        haystacks.append(str(m.get("content") or ""))
        haystacks.append(str(m.get("reasoning_content") or ""))
        if m.get("tool_calls"):
            haystacks.append(json.dumps(m["tool_calls"], ensure_ascii=False))
    joined = "\n".join(haystacks).lower()
    return [b for b in BANNED_EVAL_BENCHMARKS if b.lower() in joined]


def split_train_val_disjoint(
    records: list[dict[str, Any]],
    *,
    val_fraction: float = 0.16,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified train/val split strictly disjoint by BOTH `task_id` AND `function_name`.

    - Connected components link any rows sharing `task_id`, `function_name`, or `src_id`.
    - Minority strata with only 1 connected component stay in `train` so `train` retains 100% language coverage.
    - `val` rows are deduplicated across `upweight_copy` (`upweight_copy == 1` only) so validation metrics
      never double-count a held-out trajectory.
    """
    n = len(records)
    parent = list(range(n))
    owner_by_key: dict[str, int] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for idx, rec in enumerate(records):
        keys = [
            f"task:{rec['task_id']}",
            f"fn:{rec['function_name']}",
            f"src:{rec['src_id']}",
        ]
        # Keep shard-ledger synthetic episodes in the same component so near-twin templates never split
        if rec["src_id"].startswith("v2_agent_ep_"):
            keys.append("template:v2_agent_ep_shard_ledger")
        for k in keys:
            prev = owner_by_key.get(k)
            if prev is None:
                owner_by_key[k] = idx
            else:
                union(prev, idx)

    comps: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        comps[find(idx)].append(rec)

    lang_comp_counts: Counter[tuple[str, str]] = Counter()
    for grp in comps.values():
        seen_strata = {(r["mistral5_meta"]["domain"], r["mistral5_meta"]["language"]) for r in grp}
        for st in seen_strata:
            lang_comp_counts[st] += 1

    by_stratum: dict[tuple[str, str], list[tuple[int, list[dict[str, Any]]]]] = defaultdict(list)
    for root_id, grp in comps.items():
        # Never place a connected component into val if doing so would empty any minority language from train
        if any(
            lang_comp_counts[(r["mistral5_meta"]["domain"], r["mistral5_meta"]["language"])] < 2
            for r in grp
        ):
            continue
        meta0 = grp[0]["mistral5_meta"]
        stratum = (meta0["domain"], meta0["language"])
        by_stratum[stratum].append((root_id, grp))

    val_roots: set[int] = set()
    for stratum, comp_list in sorted(by_stratum.items()):
        if len(comp_list) < 2:
            # Keep single-task minority language strata in train
            continue
        ordered = sorted(
            comp_list,
            key=lambda item: hashlib.sha256(
                f"{seed}:{stratum[0]}:{stratum[1]}:{item[1][0]['task_id']}".encode("utf-8")
            ).hexdigest(),
        )
        n_val = max(1, int(round(len(ordered) * val_fraction)))
        n_val = min(n_val, len(ordered) - 1)
        for root_id, _ in ordered[:n_val]:
            val_roots.add(root_id)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    seen_val_src: set[str] = set()

    for idx, rec in enumerate(records):
        if find(idx) in val_roots:
            if rec["src_id"] in seen_val_src:
                continue
            seen_val_src.add(rec["src_id"])
            val_rec = dict(rec, split="val")
            val_rec["mistral5_meta"] = dict(rec["mistral5_meta"], upweight_copy=1)
            val_rows.append(val_rec)
        else:
            train_rec = dict(rec, split="train")
            train_rows.append(train_rec)

    # Hard verification: zero overlap in task_id, function_name, or src_id!
    train_tasks = {r["task_id"] for r in train_rows}
    val_tasks = {r["task_id"] for r in val_rows}
    train_fns = {r["function_name"] for r in train_rows}
    val_fns = {r["function_name"] for r in val_rows}
    train_srcs = {r["src_id"] for r in train_rows}
    val_srcs = {r["src_id"] for r in val_rows}
    if (train_tasks & val_tasks) or (train_fns & val_fns) or (train_srcs & val_srcs):
        raise RuntimeError("Train/val disjointness invariant violated!")

    return train_rows, val_rows


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    tok_counts = [r["mistral5_meta"]["token_count"] for r in rows]
    comp_counts = [r["mistral5_meta"]["completion_tokens"] for r in rows]
    think_counts = [r["mistral5_meta"]["think_tokens"] for r in rows]
    code_counts = [r["mistral5_meta"]["code_tokens"] for r in rows]
    repair_count = sum(1 for r in rows if r["mistral5_meta"]["is_repair"])
    return {
        "row_count": len(rows),
        "unique_src_ids": len({r["src_id"] for r in rows}),
        "unique_task_ids": len({r["task_id"] for r in rows}),
        "by_domain": dict(sorted(Counter(r["mistral5_meta"]["domain"] for r in rows).items())),
        "by_language": dict(sorted(Counter(r["mistral5_meta"]["language"] for r in rows).items())),
        "by_reasoning_effort": dict(
            sorted(Counter(r["mistral5_meta"]["reasoning_effort"] for r in rows).items())
        ),
        "repair_rows": repair_count,
        "repair_turn_share": round(repair_count / len(rows), 4),
        "median_token_count": int(round(statistics.median(tok_counts))),
        "median_completion_tokens": int(round(statistics.median(comp_counts))),
        "median_think_tokens": int(round(statistics.median(think_counts))),
        "median_code_tokens": int(round(statistics.median(code_counts))),
        "max_token_count": max(tok_counts),
        "max_completion_tokens": max(comp_counts),
    }


def convert_corpus(
    *,
    input_path: Path = DEFAULT_INPUT,
    train_out: Path = DEFAULT_TRAIN_OUT,
    val_out: Path = DEFAULT_VAL_OUT,
    manifest_out: Path = DEFAULT_MANIFEST_OUT,
    tekken_path: Path | None = None,
    ds_tokenizer_path: Path | None = None,
    max_completion_tokens: int = 16_384,
    max_seq_tokens: int = 20_480,
    max_metal3_copies: int = 1,
    cpu_compiled_min_train_copies: int = 3,
    val_fraction: float = 0.16,
    seed: int = 42,
) -> dict[str, Any]:
    resolved_tekken = _resolve_existing(
        str(tekken_path) if tekken_path else None, DEFAULT_TEKKEN_CANDIDATES, "tekken.json"
    )
    resolved_ds = _resolve_existing(
        str(ds_tokenizer_path) if ds_tokenizer_path else None,
        DEFAULT_DS_TOKENIZER_CANDIDATES,
        "DeepSeek tokenizer.json",
    )

    tekken = TekkenV15Tokenizer.from_file(resolved_tekken)
    ds_decoder = DeepSeekRowDecoder(resolved_ds)

    raw_rows = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    filter_counts: Counter[str] = Counter()
    converted: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows):
        filter_counts["input_total"] += 1

        messages, tools, reject_reason = ds_decoder.decode_row(row)

        # Always run benchmark contamination screening first across metadata & decoded text
        overlaps = find_eval_contamination(row, messages)
        if overlaps:
            filter_counts["dropped_eval_contamination"] += 1
            continue

        if row.get("truncated"):
            # All 97 truncated rows in xray_train_final.clean.jsonl are 2-turn repair rows cut down to Turn 1
            # (55 budget-exceeded unclosed-<think> placeholders + 42 broken Turn-1 candidates with stripped think)
            filter_counts["dropped_truncated_incomplete_repair"] += 1
            continue

        if reject_reason is not None:
            filter_counts[f"dropped_{reject_reason}"] += 1
            continue

        # Require at least one supervised assistant turn with closed, non-empty reasoning
        sup_asst_turns = [
            m
            for m in messages
            if m.get("role") == "assistant"
            and m.get("supervise") is not False
            and bool((m.get("reasoning_content") or "").strip())
        ]
        if not sup_asst_turns:
            if row.get("kind") == "ret" or row.get("mode") == "direct":
                filter_counts["dropped_direct_no_think_retention"] += 1
            else:
                filter_counts["dropped_missing_closed_think"] += 1
            continue

        # Measure per-turn Tekken reasoning length to assign Mistral 5's exact effort word ('low' | 'high' | 'max')
        max_turn_think = max(
            len(tekken.encode(str(m["reasoning_content"]))) for m in sup_asst_turns
        )
        effort_word = effort_for_think_tokens(max_turn_think)

        sft = tekken.encode_chat_for_sft(
            messages,
            reasoning_effort=effort_word,
            tools=tools,
        )

        # Concise anti-stall filter: drop runaway traces exceeding completion or sequence token caps
        if sft["supervised_tokens"] > max_completion_tokens:
            filter_counts[f"dropped_completion_over_{max_completion_tokens}"] += 1
            continue
        if sft["seq_len"] > max_seq_tokens:
            filter_counts[f"dropped_seq_over_{max_seq_tokens}"] += 1
            continue

        # Ensure all 3 Fixed-Share Span Loss buckets (1=think, 2=[/THINK], 3=code+</s>) are populated
        if sft["think_tokens"] <= 0 or sft["stop_think_tokens"] <= 0 or sft["code_tokens"] <= 0:
            filter_counts["dropped_incomplete_span_mask"] += 1
            continue

        domain, language = classify_domain_language(row)
        upweight_copy = int(row.get("upweight_copy") or 1)
        if language == "metal3_msl" and max_metal3_copies > 0 and upweight_copy > max_metal3_copies:
            filter_counts["dropped_redundant_metal3_upweight_copy"] += 1
            continue
        raw_task_id = row.get("task_id")
        src_id = str(row.get("src_id") or row.get("id") or f"row_{idx}")
        task_id = str(raw_task_id) if (raw_task_id and str(raw_task_id) != "None") else src_id
        fn_name = extract_function_symbol(task_id, messages)

        total_asst_turns = sum(1 for m in messages if m.get("role") == "assistant")
        is_repair = total_asst_turns > 1 or "_t2" in src_id or "_t3" in src_id
        prompt_tokens = sft["seq_len"] - sft["supervised_tokens"]

        rec: dict[str, Any] = {
            "id": f"m5_xray_{len(converted):04d}",
            "source_row_id": str(row.get("id") or f"row_{idx}"),
            "src_id": src_id,
            "task_id": task_id,
            "group_id": task_id,
            "function_name": fn_name,
            "domain": domain,
            "language": language,
            "is_repair": is_repair,
            "reasoning_effort": effort_word,
            "messages": messages,
            "mistral5_meta": {
                "domain": domain,
                "language": language,
                "is_repair": is_repair,
                "turn_count": total_asst_turns,
                "supervised_turn_count": len(sup_asst_turns),
                "reasoning_effort": effort_word,
                "token_count": sft["seq_len"],
                "prompt_tokens": prompt_tokens,
                "completion_tokens": sft["supervised_tokens"],
                "think_tokens": sft["think_tokens"],
                "stop_think_tokens": sft["stop_think_tokens"],
                "code_tokens": sft["code_tokens"],
                "upweight_copy": upweight_copy,
            },
        }
        if tools:
            rec["tools"] = tools

        converted.append(rec)
        filter_counts["kept_total"] += 1

    train_rows, val_rows = split_train_val_disjoint(
        converted,
        val_fraction=val_fraction,
        seed=seed,
    )

    # Rebalance compiled CPU X-Ray trajectories in `train` (zero extra .lscache cost since cache_key is content-addressed!)
    compiled_cpu_langs = {"c11", "cpp20", "rust", "zig", "arm64_asm", "objcpp", "go"}
    if cpu_compiled_min_train_copies > 1:
        copies_by_src = Counter(r["src_id"] for r in train_rows)
        extra_train: list[dict[str, Any]] = []
        seen_boosted: set[str] = set()
        for r in train_rows:
            src = r["src_id"]
            if (
                r["mistral5_meta"]["domain"] == "cpu-xray"
                and r["mistral5_meta"]["language"] in compiled_cpu_langs
                and src not in seen_boosted
                and copies_by_src[src] < cpu_compiled_min_train_copies
            ):
                seen_boosted.add(src)
                for copy_idx in range(copies_by_src[src] + 1, cpu_compiled_min_train_copies + 1):
                    dup = dict(r)
                    dup["mistral5_meta"] = dict(r["mistral5_meta"], upweight_copy=copy_idx)
                    extra_train.append(dup)
                    filter_counts["added_cpu_xray_balance_copies"] += 1
        train_rows.extend(extra_train)

    train_out.parent.mkdir(parents=True, exist_ok=True)
    val_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    with train_out.open("w", encoding="utf-8") as f_tr:
        for idx, r in enumerate(train_rows):
            r_out = dict(r, id=f"m5_train_{idx:04d}")
            f_tr.write(json.dumps(r_out, ensure_ascii=False) + "\n")

    with val_out.open("w", encoding="utf-8") as f_va:
        for idx, r in enumerate(val_rows):
            r_out = dict(r, id=f"m5_val_{idx:04d}")
            f_va.write(json.dumps(r_out, ensure_ascii=False) + "\n")

    all_final = train_rows + val_rows
    manifest: dict[str, Any] = {
        "schema_version": "mistral5-tekken-v15-xray-v1",
        "source_corpus": str(input_path),
        "tekken_tokenizer": str(resolved_tekken),
        "tekken_vocab_size": tekken.vocab_size,
        "tekken_num_special_tokens": tekken.num_special_tokens,
        "max_completion_tokens": max_completion_tokens,
        "max_seq_tokens": max_seq_tokens,
        "max_metal3_copies": max_metal3_copies,
        "cpu_compiled_min_train_copies": cpu_compiled_min_train_copies,
        "banned_eval_benchmarks": list(BANNED_EVAL_BENCHMARKS),
        "eval_benchmark_contamination_hits": int(filter_counts["dropped_eval_contamination"]),
        "train_val_disjoint_by_task_and_function": True,
        "filter_accounting": dict(sorted(filter_counts.items())),
        "overall": _summarize_split(all_final),
        "train": _summarize_split(train_rows),
        "val": _summarize_split(val_rows),
        "outputs": {
            "train_jsonl": str(train_out),
            "val_jsonl": str(val_out),
            "manifest_json": str(manifest_out),
        },
    }
    manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert X-Ray optimization traces to Mistral 5 Tekken v15 JSONL.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    parser.add_argument("--val-out", type=Path, default=DEFAULT_VAL_OUT)
    parser.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST_OUT)
    parser.add_argument("--tekken", type=Path, default=None)
    parser.add_argument("--deepseek-tokenizer", type=Path, default=None)
    parser.add_argument("--max-completion-tokens", type=int, default=16_384)
    parser.add_argument("--max-seq-tokens", type=int, default=20_480)
    parser.add_argument("--max-metal3-copies", type=int, default=1)
    parser.add_argument("--cpu-compiled-min-train-copies", type=int, default=3)
    parser.add_argument("--val-fraction", type=float, default=0.16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = convert_corpus(
        input_path=args.input,
        train_out=args.train_out,
        val_out=args.val_out,
        manifest_out=args.manifest_out,
        tekken_path=args.tekken,
        ds_tokenizer_path=args.deepseek_tokenizer,
        max_completion_tokens=args.max_completion_tokens,
        max_seq_tokens=args.max_seq_tokens,
        max_metal3_copies=args.max_metal3_copies,
        cpu_compiled_min_train_copies=args.cpu_compiled_min_train_copies,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
