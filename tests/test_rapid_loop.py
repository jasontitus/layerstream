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
