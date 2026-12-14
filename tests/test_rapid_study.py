import json
import runpy
from contextlib import contextmanager
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    return runpy.run_path("scripts/rapid-benchmark.py")["run"].__globals__


def test_distinct_splits_and_inputs(study):
    from skill_probes import CONFIRMATION, DEVELOPMENT, FAMILIES, FINAL, PROBES, cases

    assert len(set(DEVELOPMENT + CONFIRMATION + FINAL)) == len(PROBES) == 24
    for family in FAMILIES:
        for split, expected in ((DEVELOPMENT, 2), (CONFIRMATION, 1), (FINAL, 1)):
            assert sum(PROBES[key] == family for key in split) == expected
    for name in PROBES:
        checks = list(cases(name))
        extra = list(cases(name, True))
        assert len(checks) == 16 and len(extra) == 12
        assert all(type(y) is int for _, y in checks + extra)
        assert not any(item in checks for item in extra)
        assert all(
            1 <= len(a) <= (14 if PROBES[name] == "exclusions" else 60) and 1 <= m <= 6
            for (a, m), _ in checks + extra
        )


def test_examples(study):
    from skill_probes import oracle

    for name, a, m, answer in [
        ("oddWidths", [-1, 0, -2], 3, 3),
        ("peakWindows", [2, 2, 1], 2, 1),
        ("boundedJumps", [4, -2, -4], 1, 6),
        ("edgeWindows", [1, 2, 1], 3, 4),
        ("zeroChoices", [0, -1, 1], 2, 2),
        ("splitSigns", [-1, 0, 1, 2], 2, 2),
        ("ringChoices", [0] * 4, 2, 6),
        ("ringChoices", [5], 1, 1),
        ("separatedPicks", [-1, 4, 1], 2, 1),
        ("signSwitches", [-1, 0, -1], 1, 2),
        ("twoColors", [0, 5, 0], 1, 2),
        ("maskPairs", [1, -1, 3], 1, 2),
        ("oddBuckets", [0, 0, 1], 1, 4),
        ("nearRank", [2, 1, 3], 1, 1),
        ("equalRanks", [-2, 2, 1], 2, 2),
        ("tieDistance", [1, -1, -1], 2, 1),
        ("secondGap", [2, 4, 4, 1], 2, 6),
        ("bounceCount", [1, 1, -1], 1, 1),
        ("delayedReset", [2, 3], 2, 3),
        ("cooldownHits", [1] * 4, 2, 2),
        ("resetBalance", [1, 2, 1], 1, -2),
        ("walkCoverage", [1, -1], 2, 2),
        ("escapeCount", [1, 1, 1], 2, 2),
        ("returnTrips", [1, -1, 1], 2, 2),
        ("sinkCount", [0, -1, -1], 2, 1),
    ]:
        assert oracle(name, a, m) == answer, name


def test_independent_training(study):
    from skill_material import EXERCISES, checks, make
    from skill_probes import PROBES, task

    from layerstream.eval_guard import Guard

    guard = Guard([task(name) for name in PROBES])
    for key in EXERCISES:
        _, record, _ = make(key)
        guard.check(record, key)
        assert len(list(checks(key))) == 16


def sample_bank(study):
    return [
        dict(question_id=f"{level}-{i}", difficulty=level, platform=platform)
        for level, platform, n in study["SPLITS"]
        for i in range(n + 1)
    ]


def test_benchmark_preselection(study):
    p = dict(dev=["easy-0"], excluded=["medium-0"], holdout=["hard-0"])
    bank = sample_bank(study)
    pick = study["fresh"](p, bank)
    assert pick == study["fresh"](p, bank[::-1]) and len(pick) == 10
    assert all(not r["question_id"].endswith("-0") for r in pick)
    with pytest.raises(ValueError):
        study["fresh"](p, bank[:2])


def test_exact_benchmark_replay_and_immutable_selection(study, monkeypatch, tmp_path):
    settings = dict(dev=[], excluded=[], holdout=[], model="local", bank="stub", seed=3)
    monkeypatch.setitem(study["api"], "source", lambda _: settings)
    monkeypatch.setitem(study, "adapter", lambda folder: dict(hash=folder.parents[1].name))
    monkeypatch.setattr(study["lcb"], "load", lambda *a, **kw: sample_bank(study))
    monkeypatch.setitem(
        study, "prompt_ids", lambda model, family, q: list(map(ord, q["question_id"]))
    )
    calls = []

    @contextmanager
    def sushi(*args, **kwargs):
        path = tmp_path / "log"
        path.write_text("")
        yield 1, path

    def submit(port, body):
        calls.append(body)
        return dict(finish_reason="stop", text="print(1)", tokens=4, seconds=0.25)

    grades = []

    def grade(q, response):
        grades.append(q["question_id"])
        return "passed"

    monkeypatch.setitem(study["quick"], "sushi", sushi)
    monkeypatch.setitem(study["quick"], "submit", submit)
    monkeypatch.setitem(study["rapid"], "verify_mode", lambda *a: None)
    monkeypatch.setattr(study["lcb"], "grade_one", grade)
    before, after, out = [tmp_path / k for k in ("before", "after", "out")]
    study["run"](tmp_path, before, after, out)
    assert len(calls) == 30 and len(grades) == 10 and calls[:10] == calls[10:20] == calls[20:]
    study["run"](tmp_path, before, after, out)
    report = json.loads((out / "results.json").read_text())
    assert all(row["cached"] and row["grade_cached"] for row in report["rows"])
    assert len(calls) == 30 and len(grades) == 10
    with pytest.raises(ValueError, match="Changed inputs"):
        study["run"](tmp_path, before, Path("other"), out)

    # Make only one stock program differ. Check that it is the only question
    # routed to one-pass attribution, and its result stays outside the panel score.
    special = calls[0]
    calls.clear()
    modes = []

    def check_wins_submit(port, body):
        result = submit(port, body)
        if len(calls) == 1:
            result["text"] = "print(0)"
        return result

    def control_view(folder, out, tensors):
        assert folder == after / "fit-6/adapter"
        target = out / "control/fit-6/adapter"
        target.mkdir(parents=True)
        (target / "loop.json").write_text("{}")
        return out / "control"

    monkeypatch.setitem(study["quick"], "submit", check_wins_submit)
    monkeypatch.setitem(study["rapid"], "verify", lambda *a: {"hash": "after"})
    monkeypatch.setitem(study["rapid"], "single_pass_view", control_view)
    monkeypatch.setitem(study["rapid"], "verify_mode", lambda *a: modes.append(a[-1]))
    monkeypatch.setattr(
        study["lcb"],
        "grade_one",
        lambda q, r: "passed" if r["text"] == "print(1)" else "failed_private",
    )
    other = tmp_path / "wins"
    study["run"](tmp_path, before, after, other, check_wins=True)
    assert len(calls) == 31 and calls[-1] == special and modes == [False] * 30 + [True]
    report = json.loads((other / "results.json").read_text())
    assert report["scores"] == {"stock": 9, "before": 10, "after": 10}
    assert report["rows"][-1]["arm"] == "one-pass"


def test_non_unique_optimal_witness(study):
    ok = runpy.run_path("scripts/rapid-audit.py")["valid"]
    problem = "3 1\n1 2 3\n"
    assert ok(problem, "1 2 0", "0 3 0")
    assert ok(problem, "3 0 0", "0 3 0")
    assert not ok(problem, "0 0 3", "0 3 0")
    assert not ok(problem, "0 3 1", "0 3 0")
    assert not ok(problem, "-1 2 2", "0 3 0")
    assert not ok(problem, "0 3", "0 3 0")
    assert not ok(problem, None, "-1")
    assert ok("1 1\n1 1 1", "-1\n", "-1")


def test_repair_oracles(study):
    import math

    from repair_probes import DISCOVERY, cases

    for key in DISCOVERY:
        data = list(cases(key, 112, 180))
        assert len(data) == 180 and data == list(cases(key, 112, 180))
        for args, ans in data:
            if key == "cycles":
                n, k = args
                truth = 0 if k > n // 2 else n * math.comb(n - k, k) // (n - k)
            elif key == "windows":
                a, b, w, s, n = args
                truth = sum(bool(set(range(a, b)) & set(range(i * s, i * s + w))) for i in range(n))
            elif key == "stream":
                x, p, w, n = args
                truth = ((x | x << n) >> p) & ((1 << w) - 1)
            elif key == "calendar":
                lo, hi, m, r = args
                truth = (hi - r) // m - (lo - r - 1) // m
            elif key == "pairs":
                a, b, t = args
                truth = max(0, min(a, t + 1) - max(0, t + 1 - b))
            elif key == "signed":
                x, p, w = args
                truth = sum(
                    (1 if i < w - 1 else -1) * ((x >> (p + i)) & 1) * (1 << i) for i in range(w)
                )
            elif key == "alignment":
                t, period, phase = args
                truth = phase + period * ((t - phase) // period + 1)
            elif key == "gaps":
                n, k, d = args
                slots = n - (k - 1) * (d - 1)
                truth = math.comb(slots, k) if slots >= k else 0
            elif key == "checker":
                x, y, w, h = args
                truth = (w * h + ((x + y) % 2)) // 2
            elif key == "reverse":
                i, start, end, n = args
                truth = ((start + end - 1 - i if start <= i < end else i) - 1) % n
            elif key == "runs":
                n, k, r = args
                truth = (
                    int(k == 0 and r == 0)
                    if not k or not r
                    else math.comb(k - 1, r - 1) * math.comb(n - k + 1, r)
                )
            elif key == "clip":
                start, end, step, lo, hi = args
                truth = len(set(range(start, end, step)).intersection(range(lo, hi + 1)))
            else:
                raise AssertionError(key)
            assert ans == truth, (key, args)


def test_interval_family_independent_integer_cells(study):
    from repair_probes import VARIANTS, cases

    for key in VARIANTS:
        for args, ans in cases(key, 917, 1000):
            a, b, w, s, n, *extra = args
            origin = extra[0] if key == "offset" else 0
            closed = int(key == "closed")
            query = set(range(a, b + closed))
            slots = [set(range(x, x + w + closed)) for x in range(origin, origin + s * n, s)]
            active = [i for i, slot in enumerate(slots) if query & slot]
            if key == "contained":
                truth = sum(slot <= query for slot in slots)
            elif key == "covers":
                truth = sum(query <= slot for slot in slots)
            elif key == "minimum":
                truth = sum(len(slot & query) >= extra[0] for slot in slots)
            elif key == "outside":
                truth = sum(not slot & query for slot in slots)
            elif key == "earliest":
                truth = active[0] if active else -1
            elif key == "latest":
                truth = active[-1] if active else -1
            else:
                truth = len(active)
            assert ans == truth, (key, args)


def test_screen_skips_stock_passes_and_requires_control_on_wins(study):
    eligible = runpy.run_path("scripts/depth-repairs.py")["eligible"]
    ok, bad = {"status": "pass"}, {"status": "wrong"}
    assert eligible({}, 0)
    for target in range(2, 7):
        assert not eligible({"0": ok}, target, target)
        assert not eligible({"0": ok}, 1, target)
        assert eligible({"0": bad}, target, target)
        assert not eligible({"0": bad, str(target): bad}, 1, target)
        assert eligible({"0": bad, str(target): ok}, 1, target)


def test_repair_cache_reuse_requires_exact_receipt(tmp_path, study):
    answer = runpy.run_path("scripts/depth-repairs.py")["answer"]
    original, hit = answer(tmp_path / "first", "hash", lambda: {"text": "x+1"}, ())
    assert not hit
    row, hit = answer(tmp_path / "second", "hash", lambda: pytest.fail("cache miss"), ["first"])
    assert hit and row == original
    _, hit = answer(tmp_path / "third", "other", lambda: {"text": "x"}, ["first"])
    assert not hit
    path = tmp_path / "first/answers/hash.json"
    path.write_text(json.dumps(dict(original, text="edited")))
    with pytest.raises(ValueError, match="receipt"):
        answer(tmp_path / "fourth", "hash", lambda: None, ["first"])


def test_repair_scoring_rejects_invalid_or_partial_code(study, monkeypatch):
    runner = runpy.run_path("scripts/depth-repairs.py")
    score = runner["score"]

    def evaluate(text="x", reason="stop"):
        return score(
            "trailing",
            {"finish_reason": reason, "text": text},
            0,
            2,
            inputs=[([1, 1], 1), ([0, 2], 0)],
        )

    assert evaluate("x", "length")["status"] == "unfinished"
    assert evaluate("(")["status"] == "invalid"
    assert evaluate("sum(i for i in [x])")["status"] == "format"
    for result, status in [
        (None, "runtime"),
        ("[1]", "runtime"),
        ("[true,0]", "wrong"),
        ("[1,0]", "pass"),
    ]:
        monkeypatch.setattr(runner["lcb"], "run_case", lambda *a: result)
        assert evaluate()["status"] == status


def test_repair_grade_cache_tracks_code_and_test_inputs(study, tmp_path, monkeypatch):
    runner = runpy.run_path("scripts/depth-repairs.py")["run"].__globals__
    calls = []

    def check(name, response, seed, count, full, tests):
        calls.append((response["text"], tests))
        return dict(status="pass", passed=count, total=count)

    monkeypatch.setitem(runner, "score", check)
    for text, seed in [("i", 1), ("i", 1), ("i", 2), ("i+1", 2)]:
        row = runner["grade"](
            tmp_path, "zeroParent", dict(finish_reason="stop", text=text), seed, 10, False
        )
        assert row == dict(status="pass", passed=10, total=10)
    assert len(calls) == 3


def test_screen_needs_two_wrong_answers_not_truncation(study):
    classify = runpy.run_path("scripts/depth-repairs.py")["classify"]
    ok, bad = {"status": "pass"}, {"status": "wrong"}
    assert classify({"0": ok, "1": bad, "6": ok}) == "stock_pass"
    assert classify({"0": bad, "1": ok, "6": ok}) == "one_pass_match"
    assert classify({"0": bad, "6": ok}) == "pending"
    assert classify({"0": bad, "1": {"status": "unfinished"}, "6": ok}) == "inspect_control_failure"
    assert classify({"0": bad, "1": bad, "3": ok}, 3) == "candidate"


def test_stock_key_excludes_unused_adapter(study):
    key = runpy.run_path("scripts/depth-repairs.py")["generation_key"]

    def make(depth, adapter, prompt=1):
        return key({"model": "test"}, adapter, "meta", depth, {"prompt": [prompt]})

    assert make(0, "a") == make(0, "b")
    assert make(0, "a") != make(0, "a", 2)
    assert make(1, "a") != make(1, "b")
    assert make(1, "a") != make(6, "a")
