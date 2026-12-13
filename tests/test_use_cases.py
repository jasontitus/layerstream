import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from layerstream.eval_guard import Contamination, Guard
from layerstream.use_cases import Scorecard, load_suite, measure, register_questions, rule_grade

QUESTION = "List the sorted planet names starting with the previous letter of the final word in the message"
ANSWER = "Calculate each ticket value before subtracting the stated credit from your balance"


def guard():
    return Guard(
        [
            dict(
                question_content=QUESTION,
                question_id="q_43",
                family="account-query",
                reference=ANSWER,
                starter_code="def planetsAtNight(x): pass",
            )
        ]
    )


@pytest.mark.parametrize(
    "record",
    [
        dict(
            text="embedded " + QUESTION.replace("planet", "PLAN\u200bet").replace("List", "Ｌist")
        ),
        dict(prompt="task", completion=QUESTION.replace("letter", "character")),
        dict(question="unrelated", answer="ok", system=QUESTION),
        dict(
            messages=[
                dict(role="user", content="yes"),
                dict(role="assistant", content="ok", reasoning_content=ANSWER),
            ]
        ),
        dict(instruction="try", input=QUESTION, output="test"),
        dict(text="x", source_id="lcb/q-43"),
        dict(text="x", group_id="Account_QUERY"),
        dict(text="class Solution: def planetsAtNight(self): pass"),
    ],
)
def test_overlap_never_echoed(record):
    with pytest.raises(Contamination, match="training row 3") as e:
        guard().check(record, "training row 3")
    assert "planet" not in str(e.value) and "ticket" not in str(e.value)


def test_generated_answer_and_validation(tmp_path):
    g = guard()
    g.protect("ACCESS", answer=True)
    g.check(dict(text="ACCESS"), "training")
    answer = "Some completely unrelated long solution written by the model itself"
    f = tmp_path / "data.jsonl"
    f.write_text(json.dumps(dict(text=answer)))
    cfg = NS(data=None, val_data=f)
    assert g.scan(cfg)["checked"] == {"validation": 1}
    g.protect(answer, answer=True)
    with pytest.raises(Contamination, match="validation row 1"):
        g.scan(cfg)


def test_custom_suite(tmp_path):
    sample = Path(__file__).parents[1] / "examples/use-cases.jsonl"
    dev, hold = load_suite(sample)
    assert len(dev) == 3 and len(hold) == 2
    a, b = (json.loads(x) for x in sample.read_text().splitlines()[:2])
    file = tmp_path / "suite"
    for change in (
        dict(family="PASSWORD_reset"),
        dict(id=a["id"]),
        dict(prompt=a["prompt"].upper()),
        dict(kind="judge"),
        dict(kind="number", reference="NaN"),
    ):
        file.write_text(json.dumps(a) + "\n" + json.dumps(b | dict(split="holdout") | change))
        with pytest.raises(ValueError):
            load_suite(file)
    for kind, target, value in [
        ("number", "2", "2.00"),
        ("contains", "help", "HELP me"),
        ("exact", "ACCESS", "ACCESS"),
        ("json", "id,zip", '{"id":1,"zip":2}'),
    ]:
        rule = dict(kind=kind, reference=target)
        assert rule_grade(dict(text=value, stop=True), rule) == "passed"
        assert rule_grade(dict(text=value, stop=False), rule) == "unfinished"
        assert rule_grade(dict(text="other", stop=True), rule) == "failed"


def test_reserve_across_sessions(tmp_path):
    ledger = tmp_path / "history"
    a, b, c = ([dict(question_content=q)] for q in ("dev prompt", "reserved question", "new dev"))
    register_questions(ledger, a, b)
    register_questions(ledger, a, b)
    with pytest.raises(ValueError):
        register_questions(ledger, c, [dict(question_content="DEV, PROMPT!")])
    register_questions(ledger, a, b, finish=True)
    with pytest.raises(ValueError):
        register_questions(ledger, c, b, finish=True)
    assert b"reserved question" not in ledger.read_bytes()
    register_questions(ledger, [dict(question_content="new", family="request-77")], [])
    with pytest.raises(ValueError):
        register_questions(ledger, c, [dict(question_content="rewritten", family="Request 77")])


def test_history_keeps_denominators_and_excludes_prompts(tmp_path):
    rows = [dict(question_id=i, use_case="<special>", question_content=QUESTION) for i in "abcd"]

    def results(grades):
        return {
            i: dict(grade=g, stop=g != "unfinished", ids=[len(g)], text=ANSWER)
            for i, g in zip("abcd", grades, strict=True)
        }

    before = results(["passed", "failed", "passed", "unfinished"])
    after = results(["failed", "passed", "unfinished", "passed"])
    with pytest.raises(ValueError):
        measure(rows, before, {})
    card = Scorecard(tmp_path, {"seed": 0})
    counts = card.add("dev", "trial", rows, before, after)
    assert counts == [
        dict(
            use_case="<special>",
            total=4,
            passed=2,
            failed=1,
            incomplete=1,
            wins=1,
            regressions=1,
            changed=2,
            cap_to_pass=1,
            pass_to_cap=1,
        )
    ]
    html = (tmp_path / "scorecard.html").read_text()
    assert "&lt;special&gt;" in html and QUESTION not in html and ANSWER not in html
    (tmp_path / "base.json").write_text(json.dumps(before))
    trial = tmp_path / "trial"
    trial.mkdir()
    (trial / "answers.json").write_text(json.dumps(after))
    (trial / "result.json").write_text("{}")
    with pytest.raises(ValueError, match="protocol"):
        Scorecard(tmp_path, {}).previous(tmp_path, rows, before, guard(), 1)
    with pytest.raises(ValueError, match="baseline"):
        card.previous(tmp_path, rows, after, guard(), 1)
    card.previous(tmp_path, rows, before, guard(), 1)
    assert card.history[-1]["trial"] == "Run 1 / trial"
