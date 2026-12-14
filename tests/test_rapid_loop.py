import json
import runpy
from contextlib import contextmanager

import pytest


@pytest.fixture
def rapid(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    return runpy.run_path("scripts/rapid-loop.py")["evaluate"].__globals__


def test_separate_exercises_and_brute_force(rapid):
    first, second = rapid["NAMES"]
    row = rapid["training_row"]()
    assert first in row["completion"] and second not in json.dumps(row)
    for name in (first, second):
        cases = list(rapid["cases"](name))
        assert len(cases) == 16 and cases == list(rapid["cases"](name))
        for (a, m), expected in cases:
            count = 0
            for start in range(len(a)):
                total = parity = neg = zero = 0
                for v in a[start:]:
                    total += v
                    parity ^= v
                    neg += v < 0
                    zero += v == 0
                    if name == first:
                        count += total % m == 0 and neg == 1
                    else:
                        count += parity == m and zero == 2
            assert count == expected


def test_rapid_hot_replay_no_server_and_new_weights_fresh_generation(tmp_path, rapid, monkeypatch):
    calls = []
    started = []
    graded = []
    answers = {key: dict(prompt=[i]) for i, key in enumerate(rapid["NAMES"])}
    monkeypatch.setitem(rapid, "requests", lambda _: answers)
    log = tmp_path / "engine.log"
    log.write_text("active at depth 6 (6 trained, cd_omega=0.30)")

    @contextmanager
    def server(*args, **kwargs):
        started.append(True)
        yield 4, log

    def generate(port, body):
        calls.append(body)
        return dict(finish_reason="stop", text="print(42)", tokens=4, seconds=0.25)

    def grade(key, response, inputs):
        graded.append(key)
        return dict(grade="failed", passed=1)

    monkeypatch.setitem(rapid["quick"], "sushi", server)
    monkeypatch.setitem(rapid["quick"], "submit", generate)
    monkeypatch.setitem(rapid, "grade", grade)

    def run(weights):
        return rapid["evaluate"](tmp_path, tmp_path, {"omega": 0.3}, 6, weights)

    run("a")
    hit = run("a")
    assert all(r["cached"] and r["grade_cached"] and not r["generation_s"] for r in hit.values())
    assert len(started) == 1 and len(calls) == len(graded) == 2
    subset = rapid["evaluate"](tmp_path, tmp_path, {"omega": 0.3}, 6, "a", question="debtBands")
    assert subset == {"debtBands": hit["debtBands"]}
    with pytest.raises(ValueError, match="outside"):
        rapid["evaluate"](tmp_path, tmp_path, {"omega": 0.3}, 6, "a", question="shortDebts")
    run("b")
    assert len(started) == 2 and len(calls) == 4 and len(graded) == 2
    answers[rapid["NAMES"][0]] = dict(prompt=[4])
    run("b")
    assert len(calls) == 5
    first = next(iter(hit.values()))["answer"]
    path = tmp_path / "answers" / (first + ".json")
    path.write_text(json.dumps(dict(json.loads(path.read_text()), text="changed")))
    answers[rapid["NAMES"][0]] = dict(prompt=[0])
    with pytest.raises(ValueError, match="Invalid cache"):
        run("a")


def test_shortcuts_fail_closed(rapid, monkeypatch):
    monkeypatch.setattr(rapid["lcb"], "run_case", lambda *_: pytest.fail("ran incomplete program"))
    for cut in [
        dict(finish_reason="length"),
        dict(finish_reason="stop", finish_cause="repetition_loop"),
    ]:
        assert rapid["grade"]("debtBands", dict(cut, text="print(1)"))["grade"] == "unfinished"


def test_gate_reorders_and_stops_before_missing_answer(tmp_path, rapid, monkeypatch):
    body = {"prompt": [42]}
    p = {"panel": ["finishTime", "shortDebts"]}
    monkeypatch.setitem(
        rapid, "requests", lambda _: {"finishTime": {"prompt": [8]}, "shortDebts": body}
    )
    key = rapid["answer_key"]({"transfer_pair": True}, {}, 1, body)
    assert key == rapid["answer_key"](p, {}, 1, body, "shortDebts")
    rapid["cached"](
        tmp_path / "answers" / (key + ".json"),
        lambda: dict(text="print(0)", tokens=4, finish_reason="stop"),
    )
    monkeypatch.setitem(rapid["quick"], "sushi", lambda *a, **kw: pytest.fail("regenerated"))

    def checked(out, name, response, inputs):
        assert name == "shortDebts"
        if inputs is rapid["cases"]:
            return dict(grade="pass", passed=16), True
        return dict(grade="failed", passed=11), True

    monkeypatch.setitem(rapid, "checked_grade", checked)
    results = rapid["evaluate"](tmp_path, tmp_path, p, 1, {}, gate="shortDebts", replay_only=True)
    assert list(results) == ["shortDebts"] and results["shortDebts"]["grade"] == "failed"
    with pytest.raises(ValueError, match="previously generated"):
        rapid["evaluate"](tmp_path, tmp_path, p, 1, {}, replay_only=True)


def test_pipelines_only_after_passing_gate(tmp_path, rapid, monkeypatch):
    from threading import Event

    first, second, third = list(rapid["PROBES"])[:3]
    prompts = {name: dict(prompt=[i]) for i, name in enumerate([first, second, third])}
    monkeypatch.setitem(rapid, "requests", lambda _: prompts)
    gate_passed, requested, grading = Event(), Event(), Event()
    log = tmp_path / "stock"
    log.write_text("")

    @contextmanager
    def server(*a, **kw):
        yield 4, log

    def submit(port, body):
        if body == prompts[second]:
            assert gate_passed.is_set()
        elif body == prompts[third]:
            assert grading.wait(3)
            requested.set()
        return dict(text="print(1)", tokens=5, seconds=1.0, finish_reason="stop")

    def checked(out, name, response, inputs):
        if name == first and inputs is rapid["stress_cases"]:
            gate_passed.set()
        if name == second:
            grading.set()
            assert requested.wait(3)
        return dict(grade="pass", passed=16 if inputs is rapid["cases"] else 12), False

    monkeypatch.setitem(rapid["quick"], "sushi", server)
    monkeypatch.setitem(rapid["quick"], "submit", submit)
    monkeypatch.setitem(rapid, "checked_grade", checked)
    results = rapid["evaluate"](tmp_path, tmp_path, {"omega": 0}, 1, {}, gate=first)
    assert list(results) == [first, second, third] and results[third]["stress_passed"] == 12


def test_stress_gate_reuses_generation_and_demotes_small_only_passes(tmp_path, rapid, monkeypatch):
    body = dict(prompt=[3])
    monkeypatch.setitem(rapid, "requests", lambda _: {"shortDebts": body})
    monkeypatch.setitem(rapid["quick"], "sushi", lambda *a, **kw: pytest.fail("regenerated"))
    key = rapid["answer_key"]({}, {}, 1, body)
    rapid["cached"](
        tmp_path / "answers" / (key + ".json"),
        lambda: dict(text="print(0)", tokens=4, finish_reason="stop"),
    )

    def grade(name, response, inputs):
        if inputs == rapid["stress_cases"]:
            return dict(grade="failed", passed=11)
        return dict(grade="pass", passed=16)

    monkeypatch.setitem(rapid, "grade", grade)
    result = rapid["evaluate"](tmp_path, tmp_path, {}, 1, {}, check_passes=True)["shortDebts"]
    assert result["cached"] and result["passed"] == 16 and result["stress_passed"] == 11
    assert result["grade"] == "failed"


def test_transfer_and_dependency_oracles(rapid):
    from functools import cache

    for name in rapid["TRANSFER"] + rapid["DEPENDENCIES"]:
        cases = list(rapid["cases"](name))
        extra = list(rapid["stress_cases"](name))
        assert len(cases) == 16 and len(extra) == 12
        for (a, m), expected in cases + extra[:-2]:
            if name == "finishTime":

                @cache
                def end(j):
                    return a[j] + max((end(u) for u, v in m if v == j), default=0)

                assert max(map(end, range(len(a)))) == expected
            elif name == "spacedWays":

                @cache
                def ways(i, target):
                    if i >= len(a):
                        return int(target == 0)
                    return ways(i + 1, target) + ways(i + 2, target - a[i])

                assert ways(0, m) - (m == 0) == expected
            else:
                count = 0
                for i in range(len(a)):
                    balance = zeros = neg = total = 0
                    for j, v in enumerate(a[i:], 1):
                        total += v
                        balance += (v > 0) - (v < 0)
                        neg += v < 0
                        zeros += v == 0
                        count += (
                            neg == 2 and j <= m and total % 5 == 0
                            if name == "shortDebts"
                            else balance == 0 and zeros % 2 == 1 and total % m == 0
                        )
                assert count == expected


def test_diagnostic_curriculum_is_separate(rapid):
    from layerstream.eval_guard import Guard

    curriculum = runpy.run_path("scripts/rapid-curriculum.py")
    names = rapid["NAMES"] + rapid["TRANSFER"] + rapid["DEPENDENCIES"]
    guard = Guard([rapid["task"](name) for name in names])
    for key, _, row, tests in curriculum["pool"]():
        guard.check(row, key)
        assert not any(n in json.dumps(row) for n in names)
        assert len(tests) == 12


def test_curriculum_reuses_checks_and_skips_completed_mixes(tmp_path, rapid, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "generation-settings.json").write_text('{"bank":"test"}')
    mod = runpy.run_path("scripts/rapid-curriculum.py")["prepare"].__globals__
    monkeypatch.setitem(mod, "load", lambda *a, **kw: [])
    pool = list(mod["pool"]())
    calls = []
    answers = iter(json.dumps(value) for _, _, _, tests in pool for _, value in tests)

    def run(*args):
        calls.append(True)
        return next(answers)

    monkeypatch.setitem(mod, "run_case", run)
    out = tmp_path / "run"
    groups = mod["prepare"](parent, out)
    assert len(groups) == 28 and len(pool) == 11 and len(calls) == 132
    assert mod["prepare"](parent, out) == groups and len(calls) == 132
    hits = {1: {"partner", "state"}, 6: {"partner", "state"}}
    fits = {1: {"partner": "p1", "state": "s1"}, 6: {"partner": "p6", "state": "s6"}}
    result = mod["select"](
        {
            "debtBands": dict(grade="failed", passed=1),
            "finishTime": dict(grade="pass", passed=16, stress_passed=12),
            "shortDebts": dict(grade="failed", passed=9),
            "balancedParity": dict(grade="failed", passed=3),
        },
        groups,
        hits,
        fits,
    )
    assert result["retention"] == ["finishTime"]
    trials = result["trials"]
    assert trials[0]["mix"] == "partner-state" and trials[0]["estimated_new_gradients"] == 0
    assert trials[1]["gate"] == "shortDebts"
    assert all(t["gate"] in ("shortDebts", "balancedParity") for t in trials)
    assert not any(t["mix"] in ("partner", "state") for t in trials)
    (out / "curriculum" / "state.jsonl").write_text("wrong")
    with pytest.raises(ValueError, match="Different training set"):
        mod["prepare"](parent, out)


def test_mix_scales_are_independent_and_keep_inputs_immutable(tmp_path):
    import numpy as np
    from safetensors.numpy import load_file, save_file

    from layerstream.deepseek_eval import sha

    mod = runpy.run_path("scripts/loop-mix.py")
    for arm, value in [("parent", 1), ("trained", 3)]:
        root = tmp_path / arm / "fit-6" / "adapter"
        root.mkdir(parents=True)
        meta = dict(
            format="test",
            passes=6,
            core=[24, 36],
            coda=[36, 37],
            lora_rank=16,
            lora_scale=2,
            lora_round="trainer",
            entry_rank=1,
            delta_rms_match=False,
            zero_gates=dict(p1=False),
            adapters={},
        )
        tensors = {"x": np.full((2,), value, dtype=np.float32)}
        save_file(tensors, root / "entry.safetensors")
        meta["entry_sha256"] = sha(root / "entry.safetensors")
        for group in ("core", "coda"):
            sub = root / group
            sub.mkdir()
            save_file(tensors, sub / "adapter.safetensors")
            fields = dict(adapter_sha256=sha(sub / "adapter.safetensors"))
            meta["adapters"][group] = fields
            (sub / "adapter_config.json").write_text(
                json.dumps(
                    dict(
                        fields,
                        base_identity={},
                        engine_semantics=1,
                        targets=["x"],
                        adapter_layers=meta[group],
                        rank=16,
                        alpha=32,
                    )
                )
            )
        (root / "loop.json").write_text(json.dumps(meta))
    left, right, out = [tmp_path / name for name in ("parent", "trained", "out")]
    mod["mix"](left, right, out, dict(entry=0, core=0.5, coda=1))
    dst = out / "fit-6" / "adapter"
    for path, expected in [
        ("entry.safetensors", 1),
        ("core/adapter.safetensors", 2),
        ("coda/adapter.safetensors", 3),
    ]:
        assert np.all(load_file(dst / path)["x"] == expected)
        assert np.all(load_file(left / "fit-6" / "adapter" / path)["x"] == 1)
        assert np.all(load_file(right / "fit-6" / "adapter" / path)["x"] == 3)
    with pytest.raises(ValueError, match="finite"):
        mod["mix"](left, right, tmp_path / "bad", dict(entry=1, core=float("nan"), coda=0))


def test_stress_cases(rapid):
    from functools import reduce
    from operator import xor

    from rapid_examples import stress_cases

    for name in rapid["NAMES"]:
        checks = list(stress_cases(name))
        assert len(checks) == 12 and all(len(a) == 200000 for (a, _), _ in checks[-2:])
        assert checks[-2][1] > 2**31
        for (a, m), expected in checks[:-2]:
            subsets = [a[i:j] for i in range(len(a)) for j in range(i + 1, len(a) + 1)]
            assert (
                sum(
                    (sum(x < 0 for x in s) == 1 and sum(s) % m == 0)
                    if name == rapid["NAMES"][0]
                    else (s.count(0) == 2 and reduce(xor, s) == m)
                    for s in subsets
                )
                == expected
            )


def test_control_is_distinct_from_stock_and_from_recurrent(rapid):
    verify = rapid["verify_mode"]
    active = "[dsv41] loop: active at depth 1 (6 trained, 0 extra ring(s), cd_omega=0.00)"
    control = "LoRA rounding trainer, control export)\n" + active
    verify(control, 1, 0, True)
    verify("", 1, 0, False)
    for logs in ("", active, control.replace("0 extra", "12 extra")):
        with pytest.raises(ValueError, match="control"):
            verify(logs, 1, 0, True)
    with pytest.raises(ValueError, match="Unexpected"):
        verify(control, 1, 0, False)
    with pytest.raises(ValueError, match="Mismatched"):
        verify(control, 3, 0, False)
    key = rapid["answer_key"]
    assert (
        len(
            {
                key({"omega": omega}, weights, depth, {"prompt": [1, 2]})
                for depth, omega, weights in [
                    (1, 0, {}),
                    (1, 0, {"meta": "ctl"}),
                    (3, 0, {"meta": "loop"}),
                    (6, 0, {"meta": "loop"}),
                    (6, 0.3, {"meta": "loop"}),
                ]
            }
        )
        == 5
    )


def test_control_view_reuses_files_and_keeps_original_metadata(tmp_path, rapid, monkeypatch):
    folder = tmp_path / "original"
    folder.mkdir()
    (folder / "loop.json").write_text('{"control":false,"passes":6}')
    for group in ("core", "coda"):
        (folder / group).mkdir()
    (folder / "entry.safetensors").write_bytes(b"test")
    original = (folder / "loop.json").read_bytes()
    monkeypatch.setitem(rapid, "verify", lambda path, depth: {"hash": "abc"})
    view = rapid["single_pass_view"](folder, tmp_path, {"hash": "abc"})
    dest = view / "fit-6/adapter"
    assert (dest / "core").samefile(folder / "core")
    assert (dest / "coda").samefile(folder / "coda")
    assert (dest / "entry.safetensors").samefile(folder / "entry.safetensors")
    assert (folder / "loop.json").read_bytes() == original
    assert json.loads((dest / "loop.json").read_text()) == {"control": True, "passes": 6}
    with pytest.raises(ValueError, match="weights changed"):
        rapid["single_pass_view"](folder, tmp_path, {"hash": "xyz"})
