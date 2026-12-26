"""Lab contracts. Synthetic records only, no model, inference service or training."""

import hashlib
import json
from pathlib import Path

import pytest

from layerstream import lab
from layerstream.supervisor import JobSupervisor


@pytest.fixture
def studio(tmp_path):
    return JobSupervisor(tmp_path)


def write(path, obj):
    path.write_text(json.dumps(obj) + "\n")


def run_fixture(studio, name="one", *, bank="shared", loses=False, overlap=False):
    run = studio.runs_root / name
    adapter = run / "exported_adapters" / "mlx_adapter"
    adapter.mkdir(parents=True)
    write(adapter / "adapter_config.json", dict(rank=8))
    (adapter / "adapters.safetensors").write_bytes(name.encode())
    write(run / "run_config.json", dict(data="train.jsonl", model="model", backend="mlx"))
    write(run / "status.json", dict(state="completed", step=2, updated_at=20))
    rows = [
        dict(
            id="a", prompt="<|im_start|>user\nA question<|im_end|>\n", answer="a", overlap=overlap
        ),
        dict(id="b", prompt="Another", answer="b", overlap=False),
    ]
    write(run / "questions.json", dict(id=bank, train_count=5, rows=rows))
    with (run / "events.jsonl").open("w") as f:
        for step in (0, 2):
            questions = [
                dict(exact=not loses or not step, nll=0.5),
                dict(exact=bool(step), nll=1.5 if not step else 1.0),
            ]
            f.write(
                json.dumps(dict(ts=10 + step, event="validation", step=step, questions=questions))
                + "\n"
            )
    return str(run)


def matrix(studio, *runs, **rules):
    return lab.handle(studio, "matrix", dict(runs=list(runs), rules=rules))["runs"]


def promotion(studio, run, previous=None, **rules):
    first = matrix(studio, run, **rules)[0]
    fields = {k: first[k] for k in ("step", "bank", "updated", "heldout")}
    return dict(run=run, previous=previous, format="mlx", rules=rules, **fields)


def test_matrix_gates_and_bank_identity(studio):
    a = run_fixture(studio)
    b = run_fixture(studio, "two", loses=True)
    c = run_fixture(studio, "three", bank="different")
    first, second = matrix(studio, a, b, minimum=75, preserve=["a"])
    assert first["delta"] == -0.25 and not first["blocked"]
    assert second["exact"] == 1 and len(second["blocked"]) == 2
    with pytest.raises(ValueError, match="same model and question bank"):
        matrix(studio, a, c)
    with pytest.raises(ValueError, match="Preservation"):
        matrix(studio, a, preserve=["unknown"])
    with pytest.raises(ValueError, match="Lost protected"):
        lab.handle(studio, "promote", promotion(studio, b, preserve=["a"]))
    with pytest.raises(ValueError, match="overlaps training"):
        d = run_fixture(studio, "four", overlap=True)
        lab.handle(studio, "promote", promotion(studio, d))
    write(Path(a) / "status.json", dict(state="completed", step=3, updated_at=24))
    with pytest.raises(ValueError, match="Missing validation"):
        matrix(studio, a)


def test_heldout_requires_latest_evaluation_and_exact_artifact(studio):
    run = run_fixture(studio)
    job = Path(run) / "evaluations" / "001"
    job.mkdir(parents=True)
    assert matrix(studio, run, require_test=True)[0]["blocked"]
    request = dict(dataset="holdout.jsonl")
    write(job / "status.json", dict(request=request, state="completed", id="001"))
    final = dict(count=2, exact=1, sha256=hashlib.sha256(b"one").hexdigest())
    write(
        job / "report.json", dict(scores=dict(final=final), rows=2, digest="sample", overlap=False)
    )
    assert matrix(studio, run, require_test=True, minimum=51)[0]["blocked"]
    body = promotion(studio, run, require_test=True)
    assert body["heldout"]["passed"]
    with pytest.raises(ValueError, match="native adapter format"):
        lab.handle(studio, "promote", dict(body, format="sushi"))
    release = lab.handle(studio, "promote", body)
    assert release["sha256"]["adapters.safetensors"] == final["sha256"]
    (Path(run) / "exported_adapters/mlx_adapter/adapters.safetensors").write_bytes(b"other")
    assert matrix(studio, run, require_test=True)[0]["heldout"] is None
    (Path(run) / "exported_adapters/mlx_adapter/adapters.safetensors").write_bytes(b"one")
    newer = job.parent / "002"
    newer.mkdir()
    write(newer / "status.json", dict(request=request, state="failed", id="002"))
    assert matrix(studio, run, require_test=True)[0]["blocked"]


def test_active_alias_stale_promotions_and_rollback_checksums(studio):
    a, b = run_fixture(studio), run_fixture(studio, "two")
    body = promotion(studio, a)
    with pytest.raises(ValueError, match="Run changed"):
        lab.handle(studio, "promote", dict(body, updated=12))
    first = lab.handle(studio, "promote", body)
    with pytest.raises(ValueError, match="active version changed"):
        lab.handle(studio, "promote", body)
    second = lab.handle(studio, "promote", promotion(studio, b, first["id"]))
    with pytest.raises(ValueError, match="Active release changed"):
        lab.handle(studio, "rollback", dict(active=first["id"]))
    restored = lab.handle(studio, "rollback", dict(active=second["id"]))
    assert restored["id"] == first["id"]
    assert lab.handle(studio, "catalog", {})["active"]["model"] == first["id"]
    (Path(second["path"]) / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        lab.handle(studio, "rollback", dict(active=first["id"]))


def test_feedback_excludes_heldout_and_rechecks_before_export(studio):
    directory = Path(run_fixture(studio))
    example = dict(kind="sft", prompt="A   Question", answer="yes")
    with pytest.raises(ValueError, match="held out"):
        lab.handle(studio, "feedback", example)
    with pytest.raises(ValueError, match="held out"):
        lab.handle(studio, "feedback", dict(example, prompt="<|im_start|>user\nAnother<|im_end|>"))
    lab.handle(studio, "feedback", dict(example, kind="annotation"))
    item = lab.handle(studio, "feedback", dict(example, prompt="New"))
    path = lab.handle(studio, "export", dict(kind="sft"))["path"]
    row = json.loads(Path(path).read_text())
    assert row["split"] == "train" and row["feedback_id"] == item["id"]
    assert row["messages"][1] == dict(role="assistant", content="yes")
    with pytest.raises(ValueError, match="Already reviewed"):
        lab.handle(studio, "feedback", dict(example, prompt="new", kind="regression"))
    write(directory / "test.jsonl", dict(messages=[dict(role="user", content=" NEW ")]))
    with pytest.raises(ValueError, match="held-out"):
        lab.handle(studio, "export", dict(kind="sft"))
    write(directory / "test.jsonl", dict(prompt="Final test question", completion="a"))
    with pytest.raises(ValueError, match="held out"):
        lab.handle(
            studio, "feedback", dict(example, prompt="Final test question", kind="regression")
        )


def test_feedback_dpo_and_regression(studio):
    pair = dict(kind="dpo", prompt="Choose", answer="A", rejected="B")
    with pytest.raises(ValueError, match="differ"):
        lab.handle(studio, "feedback", dict(pair, rejected="A"))
    lab.handle(studio, "feedback", pair)
    export = lab.handle(studio, "export", dict(kind="dpo"))
    row = json.loads(Path(export["path"]).read_text())
    assert row["chosen"] == "A" and row["rejected"] == "B" and row["split"] == "train"
    lab.handle(studio, "feedback", dict(kind="regression", prompt="Check", answer="Blue"))
    export = lab.handle(studio, "export", dict(kind="regression"))
    assert json.loads(Path(export["path"]).read_text())["split"] == "val"


@pytest.mark.parametrize(
    ("kind", "reference", "output", "passed"),
    [
        ("exact", "Test", "test", False),
        ("contains", "Test", "A test", True),
        ("number", "2", "2.05", True),
        ("number", "2", "NaN", False),
        ("json", "v", '{"v": NaN}', False),
        ("json", "v,k", '{"v": 1}', False),
        ("json", "v", '{"v": 1}', True),
    ],
)
def test_deterministic_grading(kind, reference, output, passed):
    rule = dict(kind=kind, reference=reference, tolerance=0.1)
    assert lab.grade(output, rule)["passed"] is passed


def test_local_chat_and_judge_contract(studio, monkeypatch):
    assert lab._local("http://127.0.0.1:8000/v1") == 8000
    for host in (
        "localhost:9000",
        "127.0.0.1:8000@remote.invalid",
        "127.0.0.1:9000/admin",
        "127.0.0.1:90?q=1",
    ):
        with pytest.raises(ValueError):
            lab._local("http://" + host)

    calls = []

    def fake(target, messages, limit):
        calls.append((target, messages, limit))
        return ["test", '{"passed": true, "reason": "ok"}', '{"passed": "false"}'][len(calls) - 1]

    monkeypatch.setattr(lab, "_chat", fake)
    target = dict(model="teacher")
    reply = lab.handle(studio, "chat", dict(target=target, prompt="Say test"))
    rule = dict(kind="judge", rubric="Follow instructions", prompt="Say test", judge=target)
    assert lab.grade(reply["output"], rule) == dict(passed=True, reason="ok")
    assert json.loads(calls[-1][1][1]["content"])["candidate"] == "test"
    with pytest.raises(ValueError, match="boolean"):
        lab.grade(reply["output"], rule)


def test_grade_empty_overlong_and_rich_structured_rules():
    assert lab.grade("", {"kind": "exact", "reference": "YES"}) == {"passed": False, "reason": "empty"}
    assert lab.grade("   ", {"kind": "json", "reference": "a"}) == {"passed": False, "reason": "empty"}
    assert lab.grade("a" * 33000, {"kind": "exact", "reference": "a"}) == {
        "passed": False,
        "reason": "overlong",
    }
    # Full JSON object reference checks key-order-invariant values and strict bool vs int
    ref_json = '{"queue":"BILLING","priority":1,"urgent":true}'
    assert lab.grade('{"urgent": true, "priority": 1, "queue": "BILLING"}', {"kind": "json", "reference": ref_json})["passed"]
    assert not lab.grade('{"urgent": 1, "priority": 1, "queue": "BILLING"}', {"kind": "json", "reference": ref_json})["passed"]
    assert not lab.grade('{"queue": null, "priority": 1, "urgent": true}', {"kind": "json", "reference": ref_json})["passed"]
    assert lab.grade('{"queue":"BILLING","extra":42}', {"kind": "json_subset", "reference": '{"queue":"BILLING"}'})["passed"]
    assert lab.grade("ERR-409", {"kind": "regex", "reference": r"^ERR-\d{3}$"})["passed"]
    assert lab.grade("route(42, queue='PAY')", {"kind": "tool_call", "reference": 'route(42, queue="PAY")'})["passed"]


def test_protected_covers_autotune_experiments_and_all_chat_wrappers(studio):
    from types import SimpleNamespace

    from layerstream.studio_eval import _identities

    # 1. Auto-tune instruction-wrapped holdout question must be protected in Lab!
    at_dir = studio.workspace_dir / "runs" / "autotune" / ("a" * 16)
    at_dir.mkdir(parents=True)
    write(at_dir / "plan.json", {"instruction": "Route this ticket.\nReply with just the label."})
    write(
        at_dir / "test.jsonl",
        {
            "prompt": "<|im_start|>user\nRoute this ticket.\nReply with just the label.\nWho has my parcel?<|im_end|>\n",
            "completion": "BOX",
        },
    )
    with pytest.raises(ValueError, match="held out"):
        lab.handle(studio, "feedback", dict(kind="sft", prompt="Who has my parcel", answer="BOX"))

    # 2. Inkling-2-Mini and DeepSeek-V4.1 wrapped questions in run questions.json
    run = Path(run_fixture(studio, "mini_ds"))
    write(
        run / "questions.json",
        dict(
            id="bank2",
            train_count=2,
            rows=[
                dict(
                    id="m1",
                    prompt="<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Unlock my badge!<|end_message|><|message_model|><|content_text|>",
                    answer="KEY",
                    overlap=False,
                ),
                dict(
                    id="d1",
                    prompt="<｜User｜>Refund duplicate charge<｜Assistant｜>",
                    answer="PAY",
                    overlap=False,
                ),
            ],
        ),
    )
    for leaked in ("unlock my badge", "Refund duplicate charge?"):
        with pytest.raises(ValueError, match="held out"):
            lab.handle(studio, "feedback", dict(kind="sft", prompt=leaked, answer="KEY"))

    # 3. studio_eval._identities catches template-wrapped vs plain prompt overlap
    tr_ex = SimpleNamespace(prompt_text="<|user|>\nWhat is X?\n<|assistant|>\n", cache_key="k1")
    te_ex = SimpleNamespace(prompt_text="what is x\n", cache_key="k2")
    assert _identities([tr_ex]) & _identities([te_ex])

    # 4. Alpaca ### Input: in questions.json blocks leaking the input body into Lab feedback!
    alpaca_run = Path(run_fixture(studio, "alpaca_run"))
    write(
        alpaca_run / "questions.json",
        dict(
            id="alpaca_bank",
            train_count=2,
            rows=[
                dict(
                    id="alp1",
                    prompt="### Instruction:\nClassify ticket\n\n### Input:\nMy card was charged twice for order 8812\n\n### Response:\n",
                    answer="PAY",
                    overlap=False,
                )
            ],
        ),
    )
    with pytest.raises(ValueError, match="held out"):
        lab.handle(
            studio,
            "feedback",
            dict(kind="sft", prompt="My card was charged twice for order 8812", answer="PAY"),
        )

    # 5. Mid-prompt Auto-tune format directives unwrap cleanly even without instructions=
    wrapped_at = "<|im_start|>user\nClassify ticket.\nReply with just the label.\nHardware security key fails<|im_end|>\n"
    assert lab.strip_chat_wrappers(wrapped_at) == "Hardware security key fails"
    multiturn_tool = "<|user|>\nFirst turn\n<|assistant|>\ncall()\n<|tool|>\nok\n<|assistant|>\n"
    assert lab.extract_user_turns(multiturn_tool) == ["First turn"]
