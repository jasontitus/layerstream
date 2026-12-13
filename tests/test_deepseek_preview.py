import pytest

from layerstream.backends.deepseek_stq import _gradient_groups
from layerstream.config import RunConfig
from layerstream.deepseek_preview import follow


def test_greedy_branches_never_force_a_choice():
    # The second branch wins. The first path's later predictions are irrelevant.
    assert follow([([2], [3, 70]), ([3], [3, 0])], 0) == ([3], True)
    # Once we leave a cached path, even a predicted EOS farther down it is stale.
    assert follow([([2, 4], [2, 6, 0]), ([2, 7], [2, 6, 0])], 0) == ([2, 6], False)
    assert follow([([2], [8, 0]), ([3], [8, 0])], 0) == ([8], False)
    assert follow([([2], [0, 1])], 0) == ([], True)


def test_conflicting_greedy_paths_fail_closed():
    with pytest.raises(ValueError, match="disagree"):
        follow([([2, 3], [2, 3, 0]), ([2, 4], [2, 4, 0])], 0)


def test_group_schedule_survives_unequal_rank_shares():
    rows = list("abcd")
    # Five global examples, two ranks. The second step wraps around.
    first = list(_gradient_groups(rows, range(3), 2, 5, 2))
    second = list(_gradient_groups(rows, range(3, 5), 2, 5, 2))
    assert first == [["b", "c"], ["d"]]
    assert second == [["a", "b"]]
    assert sum(first + second, []) == sum(_gradient_groups(rows, range(5), 2, 5, 1), [])


def test_group_size_validation_and_roundtrip(tmp_path):
    cfg = RunConfig("model", "data", "out")
    assert cfg.deepseek_group_size == 1
    for invalid in (0, -1, True, 1.2, 9):
        cfg.deepseek_group_size = invalid
        with pytest.raises(ValueError, match="group size"):
            cfg.validate()
    cfg.deepseek_group_size = 8
    cfg.validate()
    cfg.save(tmp_path / "cfg.json")
    assert RunConfig.load(tmp_path / "cfg.json").deepseek_group_size == 8


def test_expert_cache_is_scoped_on_failure(monkeypatch):
    import sys
    from types import SimpleNamespace

    from layerstream.backends import deepseek_stq

    cfg = RunConfig("model", "data", "out")
    for invalid in (-1, 0.5, False, 9):
        cfg.deepseek_expert_cache_gb = invalid
        with pytest.raises(ValueError, match="expert cache"):
            cfg.validate()
    cfg.deepseek_expert_cache_gb = 0
    cfg.validate()
    calls = []
    block = SimpleNamespace(FAST=dict(prefetch=1), set_fast=lambda **kw: calls.append(kw))
    monkeypatch.setitem(sys.modules, "exl3_mlx", SimpleNamespace(block=block))

    def fail(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(deepseek_stq, "_train", fail)
    with pytest.raises(MemoryError):
        deepseek_stq.train(SimpleNamespace(config=cfg), resume=False)
    assert calls == [dict(prefetch=4, lazy_decode=True), dict(prefetch=1)]


def test_final_block_keeps_first_prediction_and_preserves_slot_order():
    import numpy as np

    from layerstream.deepseek_tail import _filter_slots

    slots = [
        [(np.array([0, 2, 3, 4]), np.array([3, 0, 2, 1])), (np.array([1]), np.array([2]))]
        for _ in range(2)
    ]
    rows = [dict(loss_start=s, input_ids=range(6)) for s in (1, 4)]
    _filter_slots(slots, rows)
    assert slots[0][0][0].tolist() == [0, 2, 3, 4]
    assert slots[1][0][0].tolist() == [0, 2, 3, 4]
    assert slots[1][0][1].tolist() == [3, 0, 2, 1]
    assert slots[0][1][0].tolist() == [1]
    assert slots[1][1][0].tolist() == slots[1][1][1].tolist() == []
    with pytest.raises(ValueError, match="span"):
        _filter_slots(slots[:1], [dict(loss_start=0, input_ids=range(6))])
