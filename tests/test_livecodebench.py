import base64
import json
import pickle
import threading
import zlib
from types import SimpleNamespace as NS

import pytest

from layerstream import evaluator
from layerstream import livecodebench as lcb
from layerstream.config import RunConfig


def sample():
    public = [{"input": "2", "output": "4"}]
    private = [{"input": "3", "output": "9"}]
    return dict(
        question_id="q1",
        question_title="square",
        difficulty="easy",
        platform="example",
        starter_code="",
        question_content="Square an integer.",
        public_test_cases=json.dumps(public),
        metadata="{}",
        private_test_cases=base64.b64encode(
            zlib.compress(pickle.dumps(json.dumps(private)))
        ).decode(),
    )


def test_questions_and_grading(tmp_path, monkeypatch):
    row = sample()
    monkeypatch.setattr(lcb, "load", lambda _: [row])
    lcb.prepare(NS(source="", dest=tmp_path))
    bank = json.loads((tmp_path / "prompts.jsonl").read_text())
    assert set(bank) == {"question_id", "prompt"} and "output" not in bank["prompt"].replace(
        "standard output", ""
    )
    calls = []

    def fake(code, method, raw):
        calls.append(raw)
        assert code == "print(int(input())**2)" and method is None
        return "4" if raw == "2" else "8"

    monkeypatch.setattr(lcb, "run_case", fake)
    response = dict(
        finish_reason="length", text="reason</think>```python\nprint(int(input())**2)\n```"
    )
    assert lcb.grade_one(row, response) == "unfinished" and not calls
    response["finish_reason"] = "stop"
    assert lcb.grade_one(row, response, True) == "passed_public" and calls == ["2"]
    assert lcb.grade_one(row, response) == "failed_private"
    assert lcb.matches("[2,3]", "[2, 3]", "solve")
    assert not lcb.matches("100000000000000001", "100000000000000002", None)
    row["private_test_cases"] = base64.b64encode(
        zlib.compress(pickle.dumps(["not a string"]))
    ).decode()
    with pytest.raises(ValueError, match="encoding"):
        lcb.cases(row)


def test_wrong_dataset_and_mismatched_grading(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(dict(samples=[dict(prompt="other", index=0)])))
    with pytest.raises(ValueError, match="checksum"):
        lcb.load(path)
    monkeypatch.setattr(lcb, "load", lambda _: [sample()])
    with pytest.raises(ValueError, match="ordered"):
        lcb.grade(NS(report=path, source="test"))


def test_replicas_balance_by_availability_and_preserve_order(tmp_path, monkeypatch):
    cfg = RunConfig(model="test", data="train", output_dir=str(tmp_path))
    cfg.eval.engine = "sushi"
    cfg.eval.server_model = "demo"
    cfg.eval.server_url = "slow"
    cfg.eval.compare_prompts = ["a", "b", "c", "d"]
    done = threading.Event()

    def fake(url, model, prompt, **kwargs):
        assert kwargs["timeout"] == 900
        if url == "slow":
            assert done.wait(5)
        elif prompt == "d":
            done.set()
        return dict(text=prompt, reported_model="demo", finish_reason="stop", tok_per_sec=1)

    monkeypatch.setattr(evaluator, "_query_openai_endpoint", fake)
    result = evaluator.run_external_engine_evaluation(
        cfg, {}, tmp_path, replicas=["fast"], timeout=900
    )
    assert [r["worker"] for r in result["samples"]] == ["slow", "fast", "fast", "fast"]
    assert [r["response"]["text"] for r in result["samples"]] == list("abcd")
    with pytest.raises(ValueError, match="distinct"):
        evaluator.run_external_engine_evaluation(cfg, {}, tmp_path, replicas=["slow"])
    cfg.eval.server_model = "wrong"
    with pytest.raises(ValueError, match="model ID"):
        evaluator.run_external_engine_evaluation(cfg, {}, tmp_path, replicas=["fast"], timeout=900)


def test_managed_deepseek_reuses_exact_answers_across_trials(monkeypatch, tmp_path):
    from layerstream import deepseek_answers as ds

    calls = []
    plan = dict(
        body=dict(source="base", memory=0, legacy=24, context=4096),
        binary_hash="runner",
        hashes={},
        fingerprint="job1",
    )

    def status(sup):
        return dict(state="serving", models=["sushi"], port=18753, fingerprint=plan["fingerprint"])

    def complete(url, model, query, **kw):
        assert kw["direct"] and not kw["temperature"]
        calls.append(query)
        return dict(reported_model=model, text="print(1)", finish_reason="stop")

    monkeypatch.setattr(ds.deployment, "status", status)
    monkeypatch.setattr(ds, "_query_openai_endpoint", complete)

    def get():
        return ds.answer(None, plan, "q", tmp_path, "model", 120)[1]

    assert not get()
    plan["fingerprint"] = "job2"
    assert get()
    plan["body"]["source"] = "final"
    plan["hashes"] = {"weights": "1"}
    assert not get() and get()
    plan["hashes"] = {"weights": "2"}
    assert not get()
    assert calls == ["q"] * 3
    for path in tmp_path.glob("*.json"):
        path.write_text("{}")
    with pytest.raises(ValueError, match="Damaged"):
        get()


def test_reject_training_leak(tmp_path):
    from layerstream.deepseek_answers import check_bank

    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps(dict(prompt="Please SQUARE   an Integer.", completion="1")))
    with pytest.raises(ValueError, match="LiveCodeBench question"):
        check_bank(NS(data=data, val_data=None), None, [sample()])


def test_sequential_comparison_uses_separate_ports(tmp_path, monkeypatch):
    from layerstream import deepseek_answers as ds

    run = tmp_path / "runs" / "pilot"
    (run / "exported_adapters" / "deepseek").mkdir(parents=True)
    fake = NS(studio_run=lambda _: run)
    monkeypatch.setattr(ds, "JobSupervisor", lambda _: fake)
    monkeypatch.setattr(
        ds.RunConfig, "load", lambda _: NS(quant_mode="stq_175", model=str(tmp_path))
    )
    monkeypatch.setattr(ds, "load", lambda _, **kw: [sample()])
    monkeypatch.setattr(ds, "check_bank", lambda *_: None)
    monkeypatch.setattr(ds.deployment, "handle", lambda *_: {"hashes": {}})
    monkeypatch.setattr(ds.deployment, "executable", lambda _: __file__)
    calls = []

    def generate(_, plan, *args):
        body = plan["body"]
        calls.append((body["source"], body["port"], body["isolated_text"]))
        return dict(text="print(1)", completion_tokens=4, finish_reason="stop"), False

    monkeypatch.setattr(ds, "answer", generate)
    monkeypatch.setattr(ds.deployment, "shutdown", lambda _: calls.append("stop"))
    opts = NS(run_dir=run, source=None, tokens=1024, count=1, port=18753, memory=0, ssd_budget=28)
    assert ds.compare(opts) == 0
    assert calls == [("base", 18753, True), "stop", ("final", 18754, True), "stop"]
    job = next((run / "evaluations").iterdir())
    assert json.loads((job / "status.json").read_text())["done"] == 2
    opts.port = 65535
    with pytest.raises(ValueError, match="consecutive"):
        ds.compare(opts)


def test_grade_receipt_only_attaches_to_matching_answer(tmp_path):
    import hashlib

    sample = dict(question_id="3697", prompt="solve", response=dict(text="print(1)"))
    raw = json.dumps(dict(samples=[sample])).encode()
    (tmp_path / "base.json").write_bytes(raw)
    grades = dict(
        source_sha256=lcb.SHA256,
        report_sha256=hashlib.sha256(raw).hexdigest(),
        questions={"3697": "failed_private"},
    )
    (tmp_path / "base.lcb-results.json").write_text(json.dumps(grades))
    row = dict(question_id="3697", prompt="solve", output="print(1)")
    report = dict(scores=dict(base=dict(comparisons=[row])))
    lcb.show_grades(tmp_path, report)
    assert row.pop("grade") == "failed_private"
    row["output"] = "print(2)"
    lcb.show_grades(tmp_path, report)
    assert "grade" not in row
    row["output"] = "print(1)"
    (tmp_path / "base.json").write_bytes(raw + b" ")
    lcb.show_grades(tmp_path, report)
    assert "grade" not in row


def test_unclosed_python_block_is_unfinished_even_at_eos(monkeypatch):
    from layerstream.loop_panel import grade_public

    monkeypatch.setattr(lcb, "run_case", lambda *_: pytest.fail("partial code executed"))
    for prefix in ("", "```py\nprint(1)\n```\n"):
        response = dict(finish_reason="stop", text=prefix + "```python\n# draft\nprint(2)")
        assert lcb.extract(response) is None
        assert lcb.grade_one({}, response) == "unfinished"
        assert grade_public({}, response) == "unfinished"
    assert grade_public({}, dict(finish_reason="stop", text="   ")) == "empty"
    code = 'print("```")'
    for text in (code, "```Python\r\n" + code + "\r\n```", "```\n" + code + "```"):
        assert lcb.extract(dict(finish_reason="stop", text=text)) == code
