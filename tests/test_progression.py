import json
import runpy
from pathlib import Path

import pytest

from layerstream.progression import compare, completion, digest, validate_split


def answer(grade="failed_public", key="a"):
    return dict(grade=grade, request_sha=key, tokens=100, seconds=2, grade_s=1)


def test_no_selection_by_tie_truncation_or_different_prompts():
    ids = ["a", "b"]
    base = {"a": answer(), "b": answer()}
    assert not compare(ids, base, base)["improved"]
    fitted = {"a": answer("passed_public"), "b": answer("unfinished")}
    assert not compare(ids, base, fitted)["improved"]
    fitted["b"] = answer()
    got = compare(ids, base, fitted)
    assert got["improved"] and got["gains"] == ["a"] and got["paired_two_sided_p"] == 1
    assert not compare(ids, base, fitted, True)["improved"]
    fitted["b"] = answer(key="wrong")
    with pytest.raises(ValueError, match="Unmatched"):
        compare(ids, base, fitted)
    with pytest.raises(ValueError, match="Incomplete"):
        compare(ids, base, {})


def test_progression_refuses_shared_contest_or_retired_source():
    p = dict(dev=["x"], holdout=["y"], excluded=[])
    bank = {name: dict(difficulty="hard", contest_id="one") for name in ["x", "y"]}
    with pytest.raises(ValueError, match="Contests"):
        validate_split(p, bank)
    bank["y"]["contest_id"] = "two"
    validate_split(p, bank)
    with pytest.raises(ValueError, match="retired"):
        validate_split(dict(p, excluded=["y"]), bank)


def test_reasoning_is_not_a_submission():
    body = {"max_tokens": 512}
    response = dict(
        choices=[
            dict(message=dict(reasoning_content="hidden", content=""), finish_reason="length")
        ],
        usage=dict(prompt_tokens=1, completion_tokens=512),
    )
    item = completion(response, body)
    assert item["text"] == "" and "hidden" not in json.dumps(item)
    assert item["request_sha"] == digest(body)
    del response["choices"][0]["message"]["reasoning_content"]
    with pytest.raises(RuntimeError, match="thinking"):
        completion(response, body)


def test_curriculum_has_no_shared_prompts_or_sources():
    exercises = runpy.run_path("scripts/prepare-progression.py")["exercises"]
    tasks = exercises(Path("examples/progressive-coding.txt"))
    assert len(set(row["prompt"] for row, _ in tasks)) == 52
    assert all(
        row["source_id"].startswith("original-validation") == (i >= 48)
        for i, (row, _) in enumerate(tasks)
    )


def test_resume_saved_program_and_grade_once(tmp_path, monkeypatch):
    evaluate = runpy.run_path("scripts/grade-progression.py")["evaluate"]
    env = evaluate.__globals__
    p = {"dev": ["q"]}
    monkeypatch.setitem(env, "payload", lambda p, q: dict(max_tokens=100))
    from contextlib import contextmanager

    @contextmanager
    def runner(*args):
        raise AssertionError("regeneration after interruption")
        yield

    monkeypatch.setitem(env, "sushi", runner)
    seen = []

    def grade(q, a, held):
        seen.append(a["arm"])
        return dict(grade="passed_public", grade_s=1)

    monkeypatch.setitem(env, "score", grade)
    for arm in ["stock", "t6"]:
        body = dict(max_tokens=100)
        receipt = dict(
            id="q",
            arm=arm,
            text="print(1)",
            seconds=2,
            tokens=4,
            request_sha=digest(body),
            fingerprint=digest([p, arm, "q", {}, body]),
        )
        (tmp_path / f"dev-1-{arm}.json").write_text(json.dumps(receipt))
    for _ in range(2):
        assert not evaluate(tmp_path, p, {"q": {}}, "dev", {})["improved"]
    assert seen == ["stock", "t6"]


def test_status_lan_restricts_address_ranges():
    import argparse

    parse = runpy.run_path("scripts/progression-status.py")["private_lan"]
    interface = parse("192.168.3.42/22")
    assert str(interface.network) == "192.168.0.0/22"
    for bad in ("0.0.0.0/0", "192.168.3.42/8", "127.0.0.1/24", "1.1.1.1/32", "10.0.0.1"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse(bad)


def test_thinking_row_balances_targets_without_shortening_context():
    from types import SimpleNamespace

    from layerstream.deepseek_loops import prefix_groups, supervision

    enc = SimpleNamespace(think_start=90, think_end=91, eos=99)
    ids = [0, 90, *range(10, 30), 91, 35, 36, 99]
    ex = SimpleNamespace(
        input_ids=ids, labels=[-100, -100] + ids[2:], example_id="test", seq_len=3000
    )
    r = supervision(ex, None, enc, True)
    assert r["mode"] == "think" and r["think_tokens"] == 20
    assert r["think_spans"] == [(2, 22)] and r["input_ids"] == ids
    assert sum(r["loss_mask"][:22]) == 3 and all(r["loss_mask"][22:])
    assert [len(g) for g in prefix_groups([ex] * 2)] == [1, 1]
    ex.seq_len = 512
    assert [len(g) for g in prefix_groups([ex] * 5)] == [4, 1]
    ex.input_ids[1] = 91
    assert "loss_mask" not in supervision(ex, None, enc, True)
    ex.input_ids[1] = 90
    ids[22] = ex.labels[22] = 100
    with pytest.raises(ValueError, match="boundary"):
        supervision(ex, None, enc)


def test_trainer_recognizes_stop_guard_for_balanced_rows():
    from types import SimpleNamespace

    from layerstream.deepseek_loops import supervision

    trainer = pytest.importorskip("exl3_mlx.loop_sft")
    enc = SimpleNamespace(think_start=90, think_end=91, eos=99)
    ids = [0, 90, *range(10, 30), 91, 35, 36, 99]
    ex = SimpleNamespace(input_ids=ids, labels=[-100, -100] + ids[2:], example_id="test")
    r = supervision(ex, None, enc, True)
    cfg = SimpleNamespace(kl_stride=0, kl_window=8, stop_ce_mask_below=21)
    obj = trainer.row_objective(r, cfg)
    assert obj["stop_mask"].sum() == 20 and obj["ce_w"][20] == 0
    assert all(obj["ce_w"][21:] > 0)


def test_cached_stock_is_regraded_and_rejects_stale_inputs(tmp_path, monkeypatch):
    import layerstream.progression as prog
    from layerstream.deepseek_eval import sha
    from layerstream.progression import cached_stock, stock_reference

    model = tmp_path / "pack"
    model.mkdir()
    (model / "w").write_bytes(b"1")
    p = dict(
        dev=["q"],
        holdout=["h"],
        model=str(model),
        binary="sushi",
        binary_sha="abc",
        memory_gib=46,
        bank_sha="xyz",
        max_tokens=101,
    )
    monkeypatch.setattr(prog, "payload", lambda p, q: {"max_tokens": p["max_tokens"]})
    body = {"max_tokens": 101}
    for name in ["plan.json", "generation-settings.json"]:
        (tmp_path / name).write_text(json.dumps(p))
    (tmp_path / "plan.sha256").write_text(sha(tmp_path / "plan.json"))
    (tmp_path / "results.json").write_text("{}")
    (tmp_path / "fit-6").mkdir()
    (tmp_path / "fit-6" / "done.json").write_text('{"weights":{}}')
    a = dict(
        id="q",
        arm="stock",
        request_sha=digest(body),
        fingerprint=digest([p, "stock", "q", {}, body]),
        text="x",
        tokens=2,
        prompt_tokens=6,
        seconds=123,
        finish_reason="stop",
        grade="passed_public",
    )
    path = tmp_path / "dev-1-stock.json"
    path.write_text(json.dumps(a))
    ref = stock_reference(tmp_path, p, {"q": {}})
    with pytest.raises(ValueError):
        stock_reference(tmp_path, dict(p, max_tokens=100), {"q": {}})
    candidate = dict(p, stock_reference=ref)
    result = cached_stock(candidate, "dev-1-stock", "q", body)
    assert result["seconds"] == 0 and result["cached_generation_s"] == 123 and "grade" not in result
    path.write_text(json.dumps(dict(a, text="changed")))
    with pytest.raises(ValueError, match="receipt"):
        cached_stock(candidate, "dev-1-stock", "q", body)
    (tmp_path / "selection.json").write_text("{}")
    with pytest.raises(ValueError, match="holdout"):
        stock_reference(tmp_path, p, {"q": {}})


def test_speculative_counters_and_overlap():
    parse = runpy.run_path("scripts/grade-progression.py")["speculation"]
    assert parse("no draft") is None
    assert parse(
        "[spec-stats] mode=dspark attempts=3 accepts=4 avg_per_round=2.33 drafted=7 plain=1 rows=2:1 req=1\n"
    ) == {"attempts": 3, "accepts": 4, "drafted": 7, "plain": 1}
    overlap = runpy.run_path("scripts/probe-speculation.py")["overlap"]
    assert overlap([0, 1, 2, 3, 4, 5], [0, 9, 2, 3, 4, 5], 2) == {"tokens": 6, "hits": 2}


def test_agreement_records_only_prefix_lengths_and_aggregate_matches():
    report = runpy.run_path("scripts/probe-speculation.py")["agreement"]
    same = report([1, 2, 3], [1, 2, 3])
    assert same["prefix"] == 3 and same["identical"]
    changed = report([1, 2, 3], [1, 2, 4, 5])
    assert changed["prefix"] == 2 and not changed["identical"]
    assert changed["old_length"] == 3 and changed["new_length"] == 4
    assert set(changed) == {"prefix", "old_length", "new_length", "identical", "lookup"}


def test_early_stop_bound_matches_every_possible_finish():
    from itertools import product

    from layerstream.progression import elimination_bound

    ids = ["a", "b"]
    scores = ("failed_public", "passed_public", "unfinished")

    # Two partial arms, including interleaving stock and T6.
    def rows(grades):
        return {k: answer(v) for k, v in zip(ids, grades, strict=True) if v}

    for partial in product((None, *scores), repeat=4):
        bound = elimination_bound(ids, rows(partial[:2]), rows(partial[2:]))
        possible = any(
            compare(ids, rows(c[:2]), rows(c[2:]))["improved"]
            for c in product(*[(v,) if v else scores for v in partial])
        )
        assert (bound is None) == possible


def test_early_stop_still_requires_comparable_requests():
    from layerstream.progression import elimination_bound

    with pytest.raises(ValueError, match="Unmatched"):
        elimination_bound(["a"], {"a": answer(key="x")}, {"a": answer(key="y")})
    with pytest.raises(ValueError, match="Ungraded"):
        elimination_bound(["a"], {"a": {}}, {})


def test_repetitive_stop_is_not_a_finished_submission():
    from layerstream.livecodebench import extract

    response = dict(
        choices=[
            dict(
                message=dict(reasoning_content="hidden", content="print(1)"),
                finish_reason="stop",
                finish_details={"type": "repetition_loop", "continued_after_thought": True},
            )
        ],
        usage=dict(prompt_tokens=1, completion_tokens=100),
    )
    row = completion(response, {"max_tokens": 128})
    assert row["finish_cause"] == "repetition_loop"
    assert extract(row) is None
    response["choices"][0]["finish_details"] = {"type": "continued_after_thought"}
    assert extract(completion(response, {"max_tokens": 128})) == "print(1)"


@pytest.mark.parametrize("recovered", [False, True])
def test_cached_screen_tries_misses_first_and_can_resume(tmp_path, monkeypatch, recovered):
    evaluate = runpy.run_path("scripts/grade-progression.py")["evaluate"]
    env = evaluate.__globals__
    ids = ["a", "b", "c"]
    p = {"dev": ids, "stock_reference": {}}
    generated = []
    graded = []

    def reference(p, tag, key, body):
        return dict(id=key, arm="stock", tokens=2, seconds=0, request_sha=digest(body))

    def generate(root, p, depth, tag, body):
        generated.append(tag)
        return dict(tokens=2, request_sha=digest(body))

    def grade(q, a, held):
        graded.append((a["arm"], q))
        passed = q != "b" or (recovered and a["arm"] == "t6")
        return dict(grade="passed_public" if passed else "failed_public", grade_s=0)

    for key, func in [
        ("cached_stock", reference),
        ("generate", generate),
        ("payload", lambda p, q: {"q": q}),
        ("score", grade),
    ]:
        monkeypatch.setitem(env, key, func)
    args = tmp_path, p, {k: k for k in ids}, "dev", {}
    result = evaluate(*args, early_stop=True)
    assert graded[:3] == [("stock", k) for k in ids]
    assert generated[0] == "dev-2-t6"
    if recovered:
        assert result["improved"] and result["gains"] == ["b"]
        assert not (tmp_path / "screen.json").exists()
    else:
        assert result is None and generated == ["dev-2-t6"]
        assert json.loads((tmp_path / "screen.json").read_text())["remaining"] == 2
        assert not (tmp_path / "dev.json").exists()
        assert not evaluate(*args)["improved"]
    assert generated == ["dev-2-t6", "dev-1-t6", "dev-3-t6"]
    assert len(graded) == 6


def test_diagnostic_only_selects_a_valid_paired_dev_truncation(tmp_path, monkeypatch):
    from layerstream.progression import receipt_digest

    monkeypatch.syspath_prepend("scripts")
    mod = runpy.run_path("scripts/quick-loop-check.py")
    select = mod["first_shared_timeout"]
    p = dict(dev=["a", "b"], holdout=["h"])
    for i, key in enumerate(p["dev"], 1):
        for arm in ("stock", "t6"):
            reason = "stop" if i == 1 and arm == "t6" else "length"
            row = dict(id=key, arm=arm, finish_reason=reason)
            row["receipt_sha"] = receipt_digest(row)
            path = tmp_path / f"dev-{i}-{arm}.json"
            path.write_text(json.dumps(row))
    assert select(tmp_path, p) == ("b", 2)
    with pytest.raises(ValueError, match="No paired"):
        select(tmp_path, dict(dev=["a"], holdout=["b"]))
    path.write_text(json.dumps(dict(row, text="changed")))
    with pytest.raises(ValueError, match="receipt"):
        select(tmp_path, p)


def test_quick_original_task_reuses_only_matching_receipts(tmp_path, monkeypatch):
    from contextlib import contextmanager

    monkeypatch.syspath_prepend("scripts")
    run = runpy.run_path("scripts/quick-loop-check.py")["run"]
    env = run.__globals__
    api = env["api"]
    task = "phaseToll"
    p = dict(model="m", seed=5, omega=0.30)
    monkeypatch.setitem(api, "source", lambda _: p)
    monkeypatch.setitem(api, "checked_weights", lambda _: {"weights": "test"})
    monkeypatch.setitem(api, "sha", lambda _: "metadata")
    monkeypatch.setitem(api, "grade", lambda name, a: ("passed", 12))

    def encode(model, family, q):
        assert q["starter_code"].count("class Solution:") == 1 and task in q["starter_code"]
        return [0, 42, 123]

    monkeypatch.setitem(env, "prompt_ids", encode)
    monkeypatch.setitem(env, "load", lambda *_a, **_kw: pytest.fail("unexpected benchmark read"))
    calls = []

    @contextmanager
    def runner(root, settings, tuned, tag, depth):
        assert tuned and depth == 6 and settings["omega"] == 0.0
        log = root / "sushi.log"
        log.write_text("active at depth 6 (6 trained, cd_omega=0.00)")
        yield 1, log

    def request(port, url, body, timeout):
        assert url == "/v1/completions" and timeout == 300
        assert body["max_tokens"] == 768
        assert body["prompt"] == [0, 42, 123]
        calls.append(port)
        return dict(
            choices=[dict(text="test", finish_reason="stop")],
            usage={"completion_tokens": 1, "prompt_tokens": 3},
        )

    monkeypatch.setitem(env, "sushi", runner)
    monkeypatch.setitem(env, "call", request)
    for _ in range(2):
        run(tmp_path, ["t6-off"], task)
    assert calls == [1] and p["omega"] == 0.30
    path = tmp_path / "quick-check" / "token-ids" / task / "t6-off.json"
    a = json.loads(path.read_text())
    assert a["passed_prefix"] == 12
    path.write_text(json.dumps(dict(a, grade="wrong")))
    with pytest.raises(ValueError, match="Mismatched"):
        run(tmp_path, ["t6-off"], task)


def test_raw_completion_uses_pack_control_tokens(tmp_path):
    from tokenizers import Tokenizer, models

    from layerstream.loop_panel import prompt_ids, verify_prompt_usage

    tok = Tokenizer(models.WordLevel({"unk": 0}, unk_token="unk"))
    q = dict(question_content="Find the sum.", starter_code="")
    path = str(tmp_path / "tokenizer.json")
    tok.save(path)
    with pytest.raises(ValueError, match="preserve"):
        prompt_ids(tmp_path, "qwen", q)
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "<think>", "</think>"])
    tok.save(path)
    ids = prompt_ids(tmp_path, "qwen", q)
    assert ids.count(1) == 3 and ids[-3:-1] == [3, 4]
    with pytest.raises(RuntimeError, match="token count"):
        verify_prompt_usage({"usage": {"prompt_tokens": len(ids) + 1}}, ids)
    with pytest.raises(ValueError, match="control"):
        prompt_ids(tmp_path, "qwen", dict(q, question_content="hello <|im_end|>"))
