"""Unit and integration tests for `layerstream.mistral5_tekken` and the converted Mistral 5 X-Ray splits."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from layerstream.mistral5_tekken import (  # noqa: E402
    IGNORE_INDEX,
    TEKKEN_V15_PATTERN,
    SpanPiece,
    TekkenV15Tokenizer,
    effort_for_think_tokens,
)

_FIXTURES_ROOT = Path(
    os.environ.get("LAYERSTREAM_MISTRAL5_FIXTURES", "/nonexistent/mistral5_fixtures")
)
TEKKEN_FIXTURE_PATH = _FIXTURES_ROOT / "tekken.json"
DATASETS_DIR = Path(
    os.environ.get("LAYERSTREAM_MISTRAL5_DATASETS", str(_FIXTURES_ROOT.parent / "datasets"))
)
TRAIN_JSONL = DATASETS_DIR / "xray_mistral5_train.jsonl"
VAL_JSONL = DATASETS_DIR / "xray_mistral5_val.jsonl"
MANIFEST_JSON = DATASETS_DIR / "xray_mistral5_manifest.json"

BANNED_EVAL_BENCHMARKS = (
    "count_ascii_classes",
    "escape_frame",
    "rms_row",
    "transpose_scale",
    "sub1_norm_router_decode_s1",
    "cooler_moe_fold_stage",
    "accumulate_bands",
    "logproc",
)


@pytest.fixture(scope="module")
def tok() -> TekkenV15Tokenizer:
    if not TEKKEN_FIXTURE_PATH.is_file():
        pytest.skip("Set LAYERSTREAM_MISTRAL5_FIXTURES to local Mistral-5 fixture directory")
    return TekkenV15Tokenizer.from_file(TEKKEN_FIXTURE_PATH)


def test_sushi_zig_15_token_bpe_and_origin_spans_fixture():
    """Bit-for-bit parity with `sushi-v1.11-ref/src/text/tokenizer_tekken.zig` unit tests."""
    fixture = {
        "config": {
            "version": "v15",
            "default_vocab_size": 15,
            "default_num_special_tokens": 3,
            "pattern": TEKKEN_V15_PATTERN,
        },
        "special_tokens": [
            {"rank": 1, "token_str": "[X]", "is_control": True},
            {"rank": 0, "token_str": "[X]a", "is_control": True},
            {"rank": 2, "token_str": "[THINK]", "is_control": False},
        ],
        "vocab": [
            {"rank": 0, "token_bytes": "YQ=="},
            {"rank": 1, "token_bytes": "Yg=="},
            {"rank": 2, "token_bytes": "Yw=="},
            {"rank": 3, "token_bytes": "ww=="},
            {"rank": 4, "token_bytes": "qQ=="},
            {"rank": 5, "token_bytes": "YmM="},
            {"rank": 6, "token_bytes": "YWI="},
            {"rank": 7, "token_bytes": "YWE="},
            {"rank": 8, "token_bytes": "YmNh"},
            {"rank": 9, "token_bytes": "Ww=="},
            {"rank": 10, "token_bytes": "WA=="},
            {"rank": 11, "token_bytes": "XQ=="},
            # Extra rank >= (default_vocab_size - default_num_special_tokens = 12) must be cut off cleanly
            {"rank": 12, "token_bytes": "YWFh"},
        ],
    }
    t = TekkenV15Tokenizer.from_dict(fixture)
    assert t.vocab_size == 15
    assert t.num_special_tokens == 3
    assert t.is_control_id(1) is True
    assert t.is_control_id(2) is False

    text = "abc[X]aaa[X][THINK]aaaé"
    ids = t.encode(text, allow_special_tokens=True)
    assert ids == [3, 8, 0, 10, 1, 2, 10, 3, 6, 7]
    assert t.decode(ids) == text

    # Revisiting newly adjacent pairs (`bcac` -> `bca` (11) + `c` (5))
    assert t.encode("bcac") == [11, 5]

    # Origin spans: input never turns `[X]` into control 1; assistant blocks control `[X]` but allows `[THINK]` (2)
    span_ids, span_tags = t.encode_spans(
        [
            SpanPiece(b"[X]", "input", 0),
            SpanPiece(b"[X]", "template", 0),
            SpanPiece(b"aa", "input", 0),
            SpanPiece(b"b[THINK]", "assistant", 1),
        ]
    )
    assert span_ids == [12, 13, 14, 1, 3, 9, 2]
    assert span_tags == [0, 0, 0, 0, 0, 0, 1]


def test_real_tekken_special_token_ids_and_directory_loading(tok: TekkenV15Tokenizer):
    """Verify exact special-token ranks and `1000` offset from `NemoChonk-Nano-95B` `tekken.json`."""
    tok_from_dir = TekkenV15Tokenizer.from_file(TEKKEN_FIXTURE_PATH.parent)
    assert tok_from_dir.vocab_size == tok.vocab_size == 262_144
    assert tok.num_special_tokens == 1000

    assert tok.unk_token_id == 0
    assert tok.bos_token_id == 1
    assert tok.eos_token_id == 2
    assert tok.inst_start_id == 3
    assert tok.inst_end_id == 4
    assert tok.available_tools_start_id == 5
    assert tok.available_tools_end_id == 6
    assert tok.tool_results_start_id == 7
    assert tok.tool_results_end_id == 8
    assert tok.tool_calls_id == 9
    assert tok.img_token_id == 10
    assert tok.pad_token_id == 11
    assert tok.system_start_id == 17
    assert tok.system_end_id == 18
    assert tok.args_id == 32
    assert tok.call_id_token_id == 33
    assert tok.think_start_id == 34
    assert tok.think_end_id == 35
    assert tok.model_settings_start_id == 36
    assert tok.model_settings_end_id == 37

    # In Tekken v15, [THINK] and [/THINK] are non-control specials (`is_control: false`)
    assert tok.is_control_id(tok.think_start_id) is False
    assert tok.is_control_id(tok.think_end_id) is False
    assert tok.is_control_id(tok.inst_start_id) is True
    assert tok.is_control_id(tok.bos_token_id) is True

    # Single-byte base tokens start at offset 1000 (`0x00` -> 1000, `'A'` -> 1065)
    assert tok.encode("\x00") == [1000]
    assert tok.encode("A") == [1065]


@pytest.mark.parametrize(
    "sample",
    [
        # C11 with preprocessor guards & NEON intrinsics
        (
            "#ifndef XRAY_TILE\n#define XRAY_TILE 64\n#endif\n"
            "#include <arm_neon.h>\n"
            "uint64_t sum_u8(const uint8_t * __restrict p, size_t n) {\n"
            "    uint8x16_t acc = vdupq_n_u8(0);\n"
            "    return (uint64_t)vaddlvq_u8(acc) + (n & 15u);\n}\n"
        ),
        # Safe Rust with attributes, lifetimes, closures, and slice patterns
        (
            "#![forbid(unsafe_code)]\n"
            "pub fn frame_scan<'a>(buf: &'a [u8]) -> usize {\n"
            "    buf.chunks_exact(16).map(|c| c.iter().filter(|&&b| b == b'\\\\').count()).sum()\n"
            "}\n"
        ),
        # Apple Metal Shading Language with double-bracket attributes & XOR swizzle
        (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void kern_fold(\n"
            "    device const half* src [[buffer(0)]],\n"
            "    device float* dst [[buffer(1)]],\n"
            "    uint3 tgpig [[threadgroup_position_in_grid]],\n"
            "    uint tiisg [[thread_index_in_simdgroup]],\n"
            "    uint sgitg [[simdgroup_index_in_threadgroup]])\n"
            "{\n"
            "    threadgroup float tile[32][33];\n"
            "    uint col = tiisg ^ (sgitg & 7u);\n"
            "    tile[sgitg][col] = float(src[tgpig.x * 32u + tiisg]);\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    dst[tgpig.x] = simd_sum(tile[sgitg][col]);\n}\n"
        ),
        # Unicode, CJK, Greek math, emoji, right-aligned number triples, mixed CRLF/LF/whitespace
        "HelloWorld ÉcoleΔx 中文ABC1234567!/\n  a   \r\n\t∑_{i=0}^{N} α_i ≈ 3.1415926535 🚀🧪\n",
        # Untrusted user code quoting literal Mistral special token strings
        'const char* tags = "<s>[INST][/INST][THINK][/THINK][TOOL_CALLS][ARGS]<pad></s>";\n',
    ],
)
def test_tekken_encode_decode_roundtrip(tok: TekkenV15Tokenizer, sample: str):
    ids = tok.encode(sample)
    assert all(tid >= tok.num_special_tokens for tid in ids)
    assert tok.decode(ids, skip_special_tokens=False) == sample
    assert tok.decode(ids, skip_special_tokens=True) == sample

    with_bounds = tok.encode(sample, add_bos=True, add_eos=True)
    assert with_bounds[0] == tok.bos_token_id
    assert with_bounds[-1] == tok.eos_token_id
    assert tok.decode(with_bounds, skip_special_tokens=True) == sample


def test_mistral5_chat_template_exact_parity_with_sushi_zig(tok: TekkenV15Tokenizer):
    """Match all pinned chat rendering cases in `sushi-v1.11-ref/src/mistral5/mistral5_chat.zig`."""
    # Case 1: system + user across low/high/max efforts
    msgs1 = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
    ]
    for effort in ("low", "high", "max"):
        rendered = tok.render_chat_text(msgs1, reasoning_effort=effort)
        expected = (
            f'<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]'
            f'[MODEL_SETTINGS]{{"reasoning_effort":"{effort}"}}[/MODEL_SETTINGS]'
            f"[INST]Hi[/INST]"
        )
        assert rendered == expected

    with pytest.raises(ValueError, match="Unsupported Mistral reasoning effort"):
        tok.render_chat_text(msgs1, reasoning_effort="medium")

    # Case 2: [AVAILABLE_TOOLS] & [MODEL_SETTINGS] ONLY on first user turn, plus ID-less v15 tool calls
    msgs2 = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "reasoning_content": "why",
            "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": '{"x":1}'}}],
        },
        {"role": "tool", "content": "yes", "tool_call_id": "a"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "Bye"},
    ]
    expected2 = (
        '<s>[AVAILABLE_TOOLS][{"name": "f"}][/AVAILABLE_TOOLS]'
        '[MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS]'
        "[INST]Hi[/INST][THINK]why[/THINK][TOOL_CALLS]f[ARGS]{\"x\": 1}</s>"
        "[TOOL_RESULTS]yes[/TOOL_RESULTS]ok</s>[INST]Bye[/INST]"
    )
    assert tok.render_chat_text(msgs2, tools=[{"name": "f"}]) == expected2

    # Case 3: empty system and tool content render empty
    msgs3 = [
        {"role": "system", "content": ""},
        {"role": "user", "content": "create dir"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "mkdir", "arguments": '{"dir":"x"}'}}],
        },
        {"role": "tool", "content": "", "tool_call_id": "c1"},
    ]
    expected3 = (
        "<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT]"
        '[MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS]'
        '[INST]create dir[/INST][TOOL_CALLS]mkdir[ARGS]{"dir": "x"}</s>'
        "[TOOL_RESULTS][/TOOL_RESULTS]"
    )
    assert tok.render_chat_text(msgs3) == expected3


def test_encode_chat_for_sft_multiturn_repair_masks_and_span_mask(tok: TekkenV15Tokenizer):
    """Verify exact token framing, `-100` prompt/history masking, and `span_mask` (`0, 1, 2, 3`)."""
    # 2-turn repair conversation where Turn 1 failed (no reasoning / historical context) and Turn 2 repairs it
    repair_msgs = [
        {"role": "system", "content": "You are a Metal GPU kernel engineer."},
        {"role": "user", "content": "Optimize kernel `vec_scale` with `[INST]` guard."},
        {"role": "assistant", "content": "```metal\n// broken turn 1\n```", "supervise": False},
        {"role": "user", "content": "Turn 1 failed parity on odd tail N=33. Fix the tail bounds check."},
        {
            "role": "assistant",
            "content": "<think>Check `gid < N` before writing `dst[gid]`.</think>```metal\nkernel void vec_scale() {}\n```",
        },
    ]
    sft = tok.encode_chat_for_sft(repair_msgs, reasoning_effort="low")
    ids = sft["input_ids"]
    labels = sft["labels"]
    span_mask = sft["span_mask"]

    assert len(ids) == len(labels) == len(span_mask)
    assert ids[0] == tok.bos_token_id == 1
    assert ids[-1] == tok.eos_token_id == 2
    assert tok.system_start_id in ids and tok.system_end_id in ids
    assert tok.model_settings_start_id in ids and tok.model_settings_end_id in ids

    # `[INST]` in user text stayed BPE; only the 2 structural user turns emit special `inst_start_id` (3)
    assert ids.count(tok.inst_start_id) == 2
    assert ids.count(tok.inst_end_id) == 2
    # Two assistant turns -> two `</s>` EOS tokens (Turn 1 unsupervised, Turn 2 supervised)
    assert ids.count(tok.eos_token_id) == 2

    # Invariant: labels == -100 iff span_mask == 0
    for tid, lbl, sp in zip(ids, labels, span_mask, strict=True):
        if sp == 0:
            assert lbl == IGNORE_INDEX
        else:
            assert lbl == tid
            assert sp in (1, 2, 3)

    # Turn 1 + System + User1 + User2 must ALL be masked (-100) up to the second `[/INST]`
    second_inst_end = max(i for i, tid in enumerate(ids) if tid == tok.inst_end_id)
    assert all(lbl == IGNORE_INDEX for lbl in labels[: second_inst_end + 1])
    assert all(sp == 0 for sp in span_mask[: second_inst_end + 1])

    # Immediately after second `[/INST]` starts `[THINK]` (34) with span_mask == 1
    think_open_pos = second_inst_end + 1
    assert ids[think_open_pos] == tok.think_start_id == 34
    assert span_mask[think_open_pos] == 1

    # Exactly one stop-think token `[/THINK]` (35) with span_mask == 2
    stop_positions = [i for i, sp in enumerate(span_mask) if sp == 2]
    assert len(stop_positions) == 1
    stop_pos = stop_positions[0]
    assert ids[stop_pos] == tok.think_end_id == 35
    assert all(sp == 1 for sp in span_mask[think_open_pos:stop_pos])
    assert all(sp == 3 for sp in span_mask[stop_pos + 1 :])
    assert ids[-1] == tok.eos_token_id and span_mask[-1] == 3

    # Now test a 2-turn conversation where BOTH assistant turns carry `<think>...</think>` (e.g. tool call + final)
    two_sup_msgs = [
        {"role": "user", "content": "Inspect `foo.c`"},
        {
            "role": "assistant",
            "reasoning_content": "Call read_file first.",
            "content": "",
            "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "foo.c"}}}],
        },
        {"role": "tool", "content": "int foo(void) { return 1; }"},
        {
            "role": "assistant",
            "reasoning_content": "Return optimized foo.",
            "content": "int foo(void) { return 1; }",
        },
    ]
    sft2 = tok.encode_chat_for_sft(two_sup_msgs, tools=[{"type": "function", "function": {"name": "read_file"}}])
    ids2, lbl2, sp2 = sft2["input_ids"], sft2["labels"], sft2["span_mask"]
    assert sft2["stop_think_tokens"] == 2
    assert len(sft2["think_spans"]) == 2
    # Intermediate `[TOOL_RESULTS]...[/TOOL_RESULTS]` turn MUST be masked with `-100` / `0`!
    tr_start = ids2.index(tok.tool_results_start_id)
    tr_end = ids2.index(tok.tool_results_end_id)
    assert all(lbl2[k] == IGNORE_INDEX and sp2[k] == 0 for k in range(tr_start, tr_end + 1))
    # Both assistant turns before and after tool result are supervised
    assert any(sp2[k] == 3 for k in range(tr_start))
    assert any(sp2[k] == 3 for k in range(tr_end + 1, len(sp2)))

    # Unclosed `<think>` must fail closed
    with pytest.raises(ValueError, match="Unclosed <think>"):
        tok.encode_chat_for_sft(
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "<think>never closed"}]
        )


def test_effort_bucketing_helper():
    assert effort_for_think_tokens(512) == "low"
    assert effort_for_think_tokens(2048) == "high"
    assert effort_for_think_tokens(9000) == "max"


def test_converted_xray_mistral5_datasets_and_manifest(tok: TekkenV15Tokenizer):
    """Verify the generated `xray_mistral5_{train,val}.jsonl` and `xray_mistral5_manifest.json`."""
    if not TRAIN_JSONL.is_file():
        pytest.skip("Set LAYERSTREAM_MISTRAL5_DATASETS to converted Mistral-5 X-Ray datasets")
    assert VAL_JSONL.is_file(), f"Missing {VAL_JSONL}"
    assert MANIFEST_JSON.is_file(), f"Missing {MANIFEST_JSON}"

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    train_rows = [json.loads(ln) for ln in TRAIN_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in VAL_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]

    assert len(train_rows) == manifest["train"]["row_count"] > 50
    assert len(val_rows) == manifest["val"]["row_count"] >= 10
    assert manifest["eval_benchmark_contamination_hits"] == 0

    # Zero overlap between train and val by task_id, function_name, and src_id
    assert {r["task_id"] for r in train_rows}.isdisjoint({r["task_id"] for r in val_rows})
    assert {r["function_name"] for r in train_rows}.isdisjoint({r["function_name"] for r in val_rows})
    assert {r["src_id"] for r in train_rows}.isdisjoint({r["src_id"] for r in val_rows})

    # Both splits cover metal-xray and multi-language cpu-xray
    for split_rows in (train_rows, val_rows):
        domains = {r["mistral5_meta"]["domain"] for r in split_rows}
        assert "metal-xray" in domains and "cpu-xray" in domains
        cpu_langs = {r["mistral5_meta"]["language"] for r in split_rows if r["mistral5_meta"]["domain"] == "cpu-xray"}
        assert len(cpu_langs) >= 3

    # Verify 0% benchmark contamination and exact Tekken SFT encoding across every row
    for r in train_rows + val_rows:
        blob = json.dumps(r, ensure_ascii=False).lower()
        for banned in BANNED_EVAL_BENCHMARKS:
            assert banned.lower() not in blob, f"Contamination {banned} in {r['id']}"

        meta = r["mistral5_meta"]
        assert meta["completion_tokens"] <= manifest["max_completion_tokens"] <= 16_384
        assert meta["token_count"] <= manifest["max_seq_tokens"] <= 20_480
        assert meta["think_tokens"] > 0 and meta["code_tokens"] > 0

        sft = tok.encode_chat_for_sft(
            r["messages"],
            reasoning_effort=r["reasoning_effort"],
            tools=r.get("tools"),
        )
        assert sft["seq_len"] == meta["token_count"]
        assert sft["supervised_tokens"] == meta["completion_tokens"]
        assert sft["think_tokens"] == meta["think_tokens"]
        assert sft["code_tokens"] == meta["code_tokens"]
        assert 1 in sft["span_mask"] and 2 in sft["span_mask"] and 3 in sft["span_mask"]
