import runpy
from pathlib import Path

import pytest

from layerstream.practice import _pairs
from layerstream.search import integer_call

study = runpy.run_path(str(Path(__file__).parents[1] / "scripts/press-study.py"))


def test_call_grading_requires_exact_name_arity_order_and_completion():
    ref = dict(prompt="test", expected="press(4,2)", output="press(4,2)", truncated=False)
    for output in ["press (4, 2)", " press( 4 ,2 )\n"]:
        assert _pairs([ref], [dict(ref, output=output)], normalize=integer_call)["after"] == 1
        assert _pairs([ref], [dict(ref, output=output)])["after"] == 0
    for output in [
        "press(4,2,1)",
        "press(2,4)",
        "Press(4,2)",
        "press(04,2)",
        "press(4,2); run()",
        "press(4,2.0)",
        "press(2+2,2)",
        "press(4,2) # yes",
        "press(4,2)\npress(4,2)",
        "press(4,True)",
        "a.press(4,2)",
        "press()",
        "press(4,٢)",
        "press(4,2,)",
    ]:
        assert _pairs([ref], [dict(ref, output=output)], normalize=integer_call)["after"] == 0
    assert _pairs([ref], [dict(ref, truncated=True)], normalize=integer_call)["after"] == 0
    bad = dict(ref, expected="press(?)")
    with pytest.raises(ValueError, match="reference"):
        _pairs([bad], [bad], normalize=integer_call)


def test_split_does_not_reuse_slot_profile_or_template():
    train, dev, test = study["examples"]().values()
    assert [len(train), len(dev), len(test)] == [96, 16, 32]
    assert "press(5,4)" in {x["reference"] for x in train}
    for key in ("reference", "prompt", "family"):
        t, d, h = ({x[key] for x in bank} for bank in (train, dev, test))
        assert t.isdisjoint(h | d) and d.isdisjoint(h)
    for group in (train, dev, test):
        for q in group:
            result = study["check"](q, q["reference"], False)
            assert result["valid"] and result["ok"] and result["recovered"]
    assert all(
        len({r["settings"] for r in test if r["family"] == name}) == 8
        for name in {r["family"] for r in test}
    )


def test_simulator_reports_recoverable_calls_without_counting_them():
    q = study["examples"]()["test"][0]
    for text, cap in [(q["reference"], True), ("Answer: " + q["reference"], False)]:
        res = study["check"](q, text, cap)
        assert not res["ok"] and res["recovered"]
    for call in [
        "press(-1,5)",
        "press(10,3)",
        "press(1,9)",
        "run(4,5)",
        "press(1)",
        "press(4,5)\npress(4,6)",
    ]:
        assert study["execute"](call) is None


def test_competing_record_experiment_holds_targets_constant():
    from collections import Counter

    banks = study["queues"]()
    assert [len(v) for v in banks.values()] == [96, 16, 32]
    alone, paired = (
        Counter(q["reference"] for q in banks["train"] if q["source"] == name)
        for name in ("single", "paired")
    )
    assert alone == paired and len(alone) == 48
    for split, group in banks.items():
        assert sum(q["first"] for q in group) == len(group) // 2
        assert len({q["prompt"] for q in group}) == len(group)
        for row in group:
            assert study["check"](row, row["reference"], False)["ok"]
            for other, questions in banks.items():
                if split != other:
                    assert all(
                        q["slot"] != row["slot"] and q["family"] != row["family"] for q in questions
                    )
