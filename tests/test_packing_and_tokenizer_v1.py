"""Tests for O(1) 3-level hierarchical bitset BFD packing and tokenizers v1 / batch encoding."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from layerstream.data import (
    IGNORE_INDEX,
    SimpleTokenizerAdapter,
    TokenizedExample,
    _ByteFallbackTokenizer,
    _tokenize_pair,
    tokenize_records,
)
from layerstream.optimizations import TokenBudgetScheduler
from layerstream.packing import (
    MAX_BITSET_CAPACITY,
    HierarchicalBitset262K,
    pack_bfd_bitset,
    pack_examples_into_sequences,
)


def test_hierarchical_bitset_exact_boundaries() -> None:
    bs = HierarchicalBitset262K()
    assert bs.find_best_fit(1) == 0

    # Boundary capacities spanning all 3 tree levels (l0=64, l1=4096, l2=262144)
    caps = [1, 63, 64, 65, 4095, 4096, 4097, 65536, MAX_BITSET_CAPACITY]
    for c in caps:
        bs.insert_capacity(c)

    assert bs.find_best_fit(1) == 1
    assert bs.find_best_fit(2) == 63
    assert bs.find_best_fit(64) == 64
    assert bs.find_best_fit(65) == 65
    assert bs.find_best_fit(66) == 4095
    assert bs.find_best_fit(4096) == 4096
    assert bs.find_best_fit(4097) == 4097
    assert bs.find_best_fit(4098) == 65536
    assert bs.find_best_fit(65537) == MAX_BITSET_CAPACITY

    for c in caps:
        bs.remove_capacity(c)
    assert bs.l2 == 0
    assert bs.find_best_fit(1) == 0

    for bad in (0, -1, MAX_BITSET_CAPACITY + 1):
        with pytest.raises(ValueError):
            bs.insert_capacity(bad)
        with pytest.raises(ValueError):
            bs.remove_capacity(bad)


def test_pack_bfd_bitset_saves_passes_over_next_fit() -> None:
    # Next-fit at budget=4096 produces 3 bins: [2500], [2000, 1500], [2000].
    # BFD packs into 2 bins: [2500, 1500] and [2000, 2000], plus keeps oversized 5000 alone.
    items = [
        ("a", 2500),
        ("b", 2000),
        ("c", 1500),
        ("d", 2000),
        ("over", 5000),
    ]
    bins = pack_bfd_bitset(items, lambda x: x[1], 4096)
    assert [[k for k, _ in b] for b in bins] == [["a", "c"], ["b", "d"], ["over"]]


def test_pack_bfd_bitset_50k_throughput() -> None:
    sizes = [(i % 3800) + 64 for i in range(50_000)]
    t0 = time.perf_counter()
    bins = pack_bfd_bitset(sizes, int, 4096)
    elapsed = time.perf_counter() - t0
    assert sum(len(b) for b in bins) == 50_000
    assert all(sum(b) <= 4096 for b in bins)
    assert elapsed < 1.0  # Pure Python O(1) bitset completes in tens of ms


def test_pack_examples_into_sequences_masks_subdoc_starts() -> None:
    exs = [
        TokenizedExample("e0", "k0", "g0", [1, 10, 11, 2], [IGNORE_INDEX, IGNORE_INDEX, 11, 2], "p0", "r0"),
        TokenizedExample("e1", "k1", "g1", [1, 20, 21, 2], [20, 20, 21, 2], "p1", "r1"),
    ]
    packed = pack_examples_into_sequences(exs, max_seq_len=16)
    assert len(packed) == 1
    b = packed[0]
    assert b.input_ids == [1, 10, 11, 2, 1, 20, 21, 2]
    assert b.position_ids == [0, 1, 2, 3, 0, 1, 2, 3]
    assert b.doc_ids == [0, 0, 0, 0, 1, 1, 1, 1]
    # Sub-document 1's index 0 (global index 4) must be masked to IGNORE_INDEX
    assert b.labels[4] == IGNORE_INDEX
    assert b.labels[5:] == [20, 21, 2]

    # Reject pre-shifted labels (len != len(input_ids)) loudly
    bad_ex = TokenizedExample("bad", "k", "g", [1, 10, 11, 2], [10, 11, 2], "p", "r")
    with pytest.raises(ValueError, match="unshifted labels"):
        pack_examples_into_sequences([bad_ex], max_seq_len=16)


def test_scheduler_bfd_packs_non_adjacent_rows_and_preserves_dpo_pairs() -> None:
    units = [
        [TokenizedExample(f"e{i}", f"k{i}", f"g{i}", [1] * n, [1] * n, "p", "r")]
        for i, n in enumerate([2500, 2000, 1500, 2000])
    ]
    sched = TokenBudgetScheduler(units, seed=7, pass_tokens=4096, pack_bfd=True)
    mbs, _ = sched.next_step_microbatches(1, 4, max_train_passes=2)
    assert len(mbs) == 2
    assert sorted(len(mb) for mb in mbs) == [2, 2]
    assert all(sum(ex.seq_len for ex in mb) <= 4096 for mb in mbs)

    # Multi-example DPO units must never have chosen/rejected split across microbatches
    dpo_units = [
        [
            TokenizedExample(f"p{i}_c", f"kc{i}", f"g{i}", [1] * 1200, [1] * 1200, "p", "rc", pair_id=f"p{i}", is_chosen=True),
            TokenizedExample(f"p{i}_r", f"kr{i}", f"g{i}", [1] * 900, [1] * 900, "p", "rr", pair_id=f"p{i}", is_chosen=False),
        ]
        for i in range(3)
    ]
    dpo_sched = TokenBudgetScheduler(dpo_units, seed=3, pass_tokens=4096, pack_bfd=True)
    dpo_mbs, _ = dpo_sched.next_step_microbatches(1, 3, max_train_passes=2)
    for mb in dpo_mbs:
        pids = [ex.pair_id for ex in mb]
        for pid in set(pids):
            assert pids.count(pid) == 2


def test_compiled_tokenizer_shim_and_batch_encode_parity() -> None:
    compiled_calls = {"compile": 0, "encode_batch": 0}

    class FakeV1Tokenizer:
        def compile(self):
            compiled_calls["compile"] += 1
            return self

        def encode(self, text: str, add_special_tokens: bool = True):
            assert add_special_tokens is False
            return SimpleNamespace(ids=[4 + (b % 120) for b in text.encode("utf-8")])

        def encode_batch(self, texts: list[str], add_special_tokens: bool = True):
            assert add_special_tokens is False
            compiled_calls["encode_batch"] += 1
            return [self.encode(t, add_special_tokens=False) for t in texts]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(max(32, min(126, i))) for i in ids)

    adapter = SimpleTokenizerAdapter(FakeV1Tokenizer(), eos_token_id=2, bos_token_id=1)
    assert compiled_calls["compile"] == 1

    records = [
        {"prompt": "def add(a, b):", "completion": "    return a + b"},
        {"question": "What is 6 * 7?", "answer": "42"},
        {"prompt": "", "completion": "raw document text"},
    ]
    batched_exs, dropped = tokenize_records(adapter, "sft", 512, records, "row")
    assert dropped == 0
    assert compiled_calls["encode_batch"] == 1

    # Verify 100% bit-exact parity with serial _tokenize_pair
    fallback = SimpleTokenizerAdapter(_ByteFallbackTokenizer(124), eos_token_id=2, bos_token_id=1)
    for idx, ex in enumerate(batched_exs):
        serial = _tokenize_pair(
            fallback,
            ex.prompt_text,
            ex.response_text,
            example_id=f"row_{idx}",
            group_id=ex.group_id,
            max_seq_len=512,
        )
        assert serial is not None
        assert ex.input_ids == serial.input_ids
        assert ex.labels == serial.labels
        assert ex.cache_key == serial.cache_key
