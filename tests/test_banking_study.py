"""Exercise the routing decision on artificial data without a model or network."""

import json
import runpy
from pathlib import Path

import pytest

study = runpy.run_path(str(Path(__file__).parents[1] / "scripts/banking-study.py"))
design = dict(test=120, control=20, threshold=0.8, min_gain=0.05, max_control_loss=1)


def test_practical_gate_requires_accuracy_lift_and_retention():
    route = dict(n=120, stock=90, tuned=96)
    control = dict(n=20, stock=20, tuned=19)
    gate = study["useful"]
    assert gate(route, control, design)
    for change in [dict(n=119), dict(stock=91), dict(stock=83, tuned=95)]:
        assert not gate({**route, **change}, control, design)
    assert not gate(route, dict(control, tuned=18), design)
    assert study["compare"]([False] * 6, [True] * 6)["paired_p"] == pytest.approx(2 / 64)


def test_text_baseline_does_not_consult_query_labels():
    train = [dict(prompt="item banana", completion="a"), dict(prompt="item apple", completion="b")]
    queries = [dict(prompt="apple", reference="a"), dict(prompt="banana", reference="b")]
    assert study["predict"](train, queries) == ["b", "a"]


def test_grade_checks_full_question_bank_handles_cutoffs_and_separates_control(tmp_path):
    p = tmp_path / "q4"
    root = p / "search"
    root.mkdir(parents=True)
    suite = []
    before = []
    after = []
    baseline = {}
    for table, case, count in [
        (study["ROUTES"], "routing", 15),
        (study["CONTROL"], "retention", 5),
    ]:
        for intent, (tag, _) in table.items():
            for i in range(count):
                key = f"{intent}-{i}"
                suite.append(dict(id=key, intent=intent, prompt=key, reference=tag, use_case=case))
                base = dict(
                    prompt=study["prompt"](p.name, table, key),
                    expected=tag,
                    output=tag,
                    truncated=False,
                )
                if case == "routing":
                    baseline[key] = tag
                    before.append(dict(base, truncated=i == 0))
                    after.append(base)
                else:
                    before.append(base)
                    after.append(dict(base, output="wrong" if i == 0 else tag))
    meta = dict(
        state="Complete",
        winner="ok",
        test=dict(before=132, after=136),
        cache_s=1,
        verify_s=1,
        elapsed_s=10,
        trials=[dict(name="ok", omit=None, lr=0.0001, steps=4, stock=1, correct=2, unique_rows=4)],
    )
    meta["test-answers_s"] = 3
    (root / "search.json").write_text(json.dumps(meta))
    r = dict(
        dropped=0,
        overlap=False,
        rows=140,
        scores=dict(base=dict(comparisons=before), final=dict(comparisons=after)),
        generation=dict(seconds=dict(base=1, final=1)),
    )
    (root / "test-answers.json").write_text(json.dumps(r))
    out = study["grade"](p, suite, baseline, design)
    assert out["routing"]["fixed"] == 8 and out["routing"]["first"] == [120, 120]
    assert out["retention"]["broken"] == 4 and not out["pass_gate"]
    assert out["seconds"]["search"] == 6
    suite.reverse()
    with pytest.raises(ValueError, match="changed"):
        study["grade"](p, suite, baseline, design)


def test_parser_handles_closed_markdown_but_never_guesses():
    parse = study["parse_queue"]
    for text in ["Pending", " **Pending** ", "`pending`"]:
        assert parse(text, study["ROUTES"]) == "Pending"
    for text in [
        "Pending or Extra",
        "Pending payment",
        "**Pending",
        "Blocked",
        "**Unknown**\nPending",
        "Pending.",
    ]:
        assert parse(text, study["ROUTES"]) is None


def test_plain_prompt_check_uses_only_dev_and_keeps_selection(tmp_path, monkeypatch):
    import subprocess

    p = tmp_path / "q4"
    (p / "search").mkdir(parents=True)
    study["write"](p / "search/search.json", [dict(winner="confirm-all", state="Complete")])
    rows = [
        dict(
            prompt=study["prompt"]("q4", study["ROUTES"], f"input {i}"),
            completion="Unknown",
            preserve_prompt=True,
        )
        for i in range(32)
    ]
    study["write"](p / "dev.jsonl", rows)

    def evaluate(cmd):
        path = Path(cmd[cmd.index("--dataset") + 1])
        assert path.name == "plain-dev.jsonl"
        actual = study["records"](path)
        assert all("No Markdown" in r["prompt"] for r in actual)
        answers = [
            dict(prompt=r["prompt"], expected=r["completion"], output="Unknown", truncated=False)
            for r in actual
        ]
        return json.dumps(
            dict(
                dropped=0,
                overlap=False,
                rows=32,
                generation={},
                scores={tag: dict(comparisons=answers) for tag in ("base", "final")},
            )
        )

    monkeypatch.setattr(subprocess, "check_output", evaluate)
    study["plain_check"](tmp_path, "q4")
    assert study["records"](p / "plain-score.json")[0]["after"] == 32
    assert study["records"](p / "dev.jsonl") == rows
