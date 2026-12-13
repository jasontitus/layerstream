import json
import runpy
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from layerstream.deepseek_answers import check_questions
from layerstream.deepseek_eval import row_key
from layerstream.sushi_session import Session

loop = runpy.run_path(str(Path(__file__).parents[1] / "scripts/tune-data.py"))


def test_keep_final_separate():
    bank = [dict(question_id=x) for x in "abc"]
    dev, hold = loop["split_bank"](bank, ["b", "a"], ["c"])
    assert dev == [bank[1], bank[0]] and hold == [bank[2]]
    with pytest.raises(ValueError):
        loop["split_bank"](bank, ["a"], ["a"])


def test_no_win_for_an_incomplete_program():
    def scores(grades):
        return {str(i): dict(ids=[i], grade=g) for i, g in enumerate(grades)}

    ok, bad, cut = "passed_public", "failed_public", "unfinished"
    before = scores([ok, bad, cut, ok])
    after = scores([bad, ok, ok, cut])
    after["1"]["ids"] = [9]
    delta = loop["compare"](before, after)
    assert delta == dict(wins=["1"], regressions=["0"], incomplete=["2", "3"], changed=["1"])
    with pytest.raises(ValueError):
        loop["compare"](before, {})


def test_uncached_and_role_change(tmp_path):
    a, b, v = [NS(cache_key=x, labels=[1]) for x in "abv"]
    ds = NS(train=[a, b], val=[v])
    pool = tmp_path / "seed"
    pool.mkdir()
    (pool / "deepseek_states.json").write_text(
        json.dumps(dict(train=[row_key(a)], validation=[row_key(v)], prefix="x"))
    )
    assert loop["missing_rows"](tmp_path, ds, "x") == ([1], False)
    with pytest.raises(ValueError, match="fingerprint"):
        loop["missing_rows"](tmp_path, ds, "bad")
    with pytest.raises(ValueError, match="opposite"):
        loop["missing_rows"](tmp_path, NS(train=[v], val=[a]), "x")


def test_prompt_binding_before_sending():
    s = Session([], None, None)
    s.records[1] = (1, 2)
    for slot in [0, 1, 8]:
        with pytest.raises(ValueError):
            s.ask("verify", [2, 1], 8, {}, slot)


def test_copied_problem_blocked_before_training(tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps(dict(prompt="Explain how to DO    THIS task", completion="...")))
    with pytest.raises(ValueError, match="LiveCodeBench"):
        check_questions(NS(data=data, val_data=None), [dict(question_content="do this")])


def test_grades_keyed_by_question_and_split(monkeypatch):
    evaluate = loop["evaluate"]
    grades = {}
    calls = []

    def grade(q, r, public_only):
        calls.append(public_only)
        return "passed_public" if public_only else "passed"

    monkeypatch.setitem(evaluate.__globals__, "grade_one", grade)
    slots = []

    def ask(mode, ids, limit, adapter, slot):
        slots.append(slot)
        return dict(text="pass", ids=[2, 1], stop=True, accepted=2, wall=0.1, fallback=False)

    enc = NS(encoder=NS(ids=lambda s: [0, 1]), chat=NS(prompt_text=lambda s, thinking: s))
    dev = [dict(question_id=k, starter_code="", question_content="test") for k in ("a", "b")]
    for mode in ("record", "verify", "fresh"):
        evaluate(NS(ask=ask), enc, dev, 10, mode, {}, grades, mode == "fresh")
    assert slots == [0, 0, 1, 1, 0, 1, 0, 0]
    assert calls == [True, True, False, False]


def test_agent_commands_and_feedback(tmp_path):
    read = loop["read_job"]
    sample = tmp_path / "sample.jsonl"
    sample.write_text("{}")
    valid = dict(name="control", why="control trial", data=[str(sample)])
    assert read(json.dumps(valid), tmp_path, {}, 2) == valid
    for edit in (dict(name="../x"), dict(data=[]), dict(why=""), dict(finish="x")):
        with pytest.raises(ValueError):
            read(json.dumps(valid | edit), tmp_path, {}, 2)
    with pytest.raises(ValueError):
        read(json.dumps(valid), tmp_path, {"first": 1}, 1)
    assert read('{"finish":"first"}', tmp_path, {"first": 1}, 1) == {"finish": "first"}
    assert loop["feedback"]({"q": {"grade": "passed_public"}})["all_passed"]
    assert loop["feedback"](
        {"q": {"grade": "failed_public"}, "r": {"grade": "unfinished"}}
    ) == dict(failed=["q"], incomplete=["r"], all_passed=False)


def test_only_new_training_rows_go_to_producer(tmp_path, monkeypatch):
    make = loop["make_trial"]
    scope = make.__globals__
    novel = NS(cache_key="x", labels=[2], seq_len=5)
    known = NS(cache_key="y", labels=[2], seq_len=5)
    ds = NS(train=[known, novel], val=[], dropped_overlong=0)
    data = tmp_path / "new.jsonl"
    data.write_text('{"text":"old"}\n{"text":"new"}\n')
    configs = []
    monkeypatch.setitem(scope, "prepare_dataset", lambda *a, **kw: ds)
    monkeypatch.setitem(scope, "check_questions", lambda *a: None)
    monkeypatch.setitem(scope, "check_bank", lambda *a: None)
    monkeypatch.setitem(scope, "missing_rows", lambda *a: ([1], False))
    monkeypatch.setitem(scope, "checked_adapter", lambda *a: dict(adapter_sha256="fake"))
    monkeypatch.setitem(scope, "train", lambda cfg, folder: configs.append(cfg))
    args = NS(model=tmp_path, steps=2, lr=0.0001, accum=2, seq=128, seed=42, cached_only=False)
    make(args, tmp_path, None, [], {}, "test", [data])
    producer, trial = configs
    assert producer.cache_only and not producer.require_cache
    assert json.loads(Path(producer.data).read_text()) == {"text": "new"}
    assert trial.require_cache and not trial.cache_only
    assert len(Path(trial.data).read_text().splitlines()) == 2


def test_blocked_trial_never_enters_cache_or_run(tmp_path):
    from layerstream.eval_guard import Contamination, Guard

    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps(dict(text="This contains a protected evaluation prompt.")))
    with pytest.raises(Contamination):
        loop["make_trial"](
            None,
            tmp_path,
            None,
            Guard([dict(question_content="protected evaluation prompt")]),
            {},
            "leak",
            [data],
        )
    assert not (tmp_path / "leak").exists()


def test_local_suite_limits_final_feedback(tmp_path, monkeypatch, capsys):
    import io
    import sys
    from collections import Counter
    from contextlib import nullcontext

    main = loop["main"]
    scope = main.__globals__
    monkeypatch.setitem(scope, "__file__", str(tmp_path / "scripts/loop.py"))
    enc = NS(encoder=NS(ids=lambda s: [1, 2]), chat=NS(prompt_text=lambda s, thinking: s))
    monkeypatch.setitem(scope, "Encoder", lambda p: enc)
    monkeypatch.setitem(scope, "prefix_identity", lambda p: {})
    monkeypatch.setitem(scope, "model_stamp", lambda p: "frozen")
    monkeypatch.setitem(scope, "command", lambda *a: [])
    calls = []

    def ask(mode, ids, limit, adapter, slot):
        calls.append(mode)
        return dict(ids=[1], text="ACCESS", stop=True, accepted=1, wall=0.2, fallback=False)

    monkeypatch.setitem(scope, "Session", lambda *a: nullcontext(NS(ask=ask)))
    adapter = tmp_path / "adapter.safetensors"
    adapter.write_text('{"text":"stub"}\n')

    def make(args, root, encoder, bank, identity, name, paths):
        (root / name).mkdir()
        return dict(adapter=str(tmp_path), sha256=scope["sha"](adapter)), Counter()

    monkeypatch.setitem(scope, "make_trial", make)
    suite = Path(__file__).parents[1] / "examples/use-cases.jsonl"
    root = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tune-data",
            "--model",
            str(tmp_path),
            "--binary",
            str(adapter),
            "--validation",
            str(adapter),
            "--suite",
            str(suite),
            "--out",
            str(root),
        ],
    )
    job = dict(name="first", data=[str(adapter)], why="test")
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps(job) + '\n{"finish":"first"}\n' + json.dumps(job))
    )
    main()
    assert calls == ["record", "verify"] * 3 + ["verify"] * 3 + ["fresh"] * 4
    terminal = capsys.readouterr().out
    result = (root / "holdout.json").read_text()
    assert "route-3" not in terminal + result and "ACCESS" not in result
    assert "finished" in terminal and "selected" in json.loads(result)


def test_timing_separates_replay_and_cache_build(tmp_path):
    from layerstream.use_cases import timing_table

    assert timing_table(tmp_path) == ""
    row = dict(wall=2.5, grade_s=1.0, grade_reused=False, ids=[1, 2], accepted=1, fallback=True)
    timing = loop["timings"](
        {"a": row, "b": row | dict(grade_reused=True, grade_s=0.0, accepted=2, fallback=False)}
    )
    assert timing == dict(
        generation_s=5.0,
        control_s=0,
        grading_s=1.0,
        grades_reused=1,
        tokens=4,
        accepted=3,
        fallbacks=1,
    )
    (tmp_path / "base-timing.json").write_text(json.dumps(dict(startup_s=4, elapsed_s=6, **timing)))
    trial = tmp_path / "swap"
    trial.mkdir()
    (trial / "cache-stats.json").write_text(json.dumps(dict(rows=3, missing=1, preparation_s=80)))
    (trial / "result.json").write_text(
        json.dumps(dict(training_s=103, evaluation_s=6.5, timing=timing))
    )
    table = timing_table(tmp_path)
    assert all(k in table for k in ("swap", "2 / 3", "23.0 s", "109.5 s"))
