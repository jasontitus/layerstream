"""Keep the operations study independent and sensitive to wrong decisions."""
import json
import runpy
from pathlib import Path

import pytest

study = runpy.run_path(str(Path(__file__).parents[1] / "scripts/ops-study.py"))


def test_guards_and_splits(tmp_path):
    study["build"](tmp_path)

    def records(path):
        return [json.loads(s) for s in path.read_text().splitlines()]

    for family in ["q4", "mini"]:
        directory = tmp_path / family
        pools = []
        for mode in ["plain", "edge", "union"]:
            pools.append({r["prompt"] for r in records(directory / mode / "train.jsonl")})
        assert len(pools[0]) == len(pools[1]) == 48
        assert len(pools[0] & pools[1]) == 24
        assert pools[0] | pools[1] == pools[2]
        prompts = set(pools[2])
        for split, n in [("validation", 12), ("test", 20)]:
            bank = records(directory / "plain" / f"{split}.jsonl")
            assert bank == records(directory / "edge" / f"{split}.jsonl")
            questions = {r["prompt"] for r in bank}
            assert len(questions) == n and not (questions & prompts)
            prompts.update(questions)
        final = study["concrete_prompts"](directory / "edge" / "test.jsonl")
        assert len(final) == 20
        for row, old in zip(final, bank, strict=True):
            assert "for example" in row["prompt"]
            assert row["completion"] == old["completion"]


def test_scoring_checks_fields_and_stop():
    bank = [("SET A1 3", "test"), ("PAY P2", "test2")]
    rows = [dict(prompt=m, expected=a, output=a, truncated=False) for a, m in bank]
    edited = [dict(rows[0], output="SET A1 4"), dict(rows[1], truncated=True)]
    report = dict(rows=2, scores=dict(base=dict(comparisons=rows), final=dict(comparisons=edited)))
    result = study["pairs"](report, bank)
    assert result["regressions"] == 2 and result["capped_after"] == 1
    with pytest.raises(ValueError, match="reference"):
        study["pairs"](report, bank[::-1])
