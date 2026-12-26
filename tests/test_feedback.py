"""Write-only collection and trusted Studio review, without a network listener."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from layerstream import feedback, lab


@pytest.fixture
def studio(tmp_path):
    workspace = tmp_path.resolve()
    runs = workspace / "runs"
    runs.mkdir()
    return SimpleNamespace(workspace_dir=workspace, runs_root=runs, list_runs=lambda: [])


def event(**values):
    return {
        "deployment": "alpha",
        "event_id": "evt-01",
        "latency_ms": 90,
        "passed": False,
        **values,
    }


def failure(**values):
    return event(
        **{
            "prompt": "Which month follows April?",
            "response": "December",
            "share_for_training": True,
            **values,
        }
    )


def test_private_by_default(studio):
    root = studio.workspace_dir
    with pytest.raises(ValueError):
        feedback._ingest(root, failure())
    for invalid in [
        failure(share_for_training=1),
        failure(passed=True),
        event(passed=0),
        event(latency_ms=float("nan")),
        event(extra="unexpected"),
        event(deployment="../my.app"),
    ]:
        with pytest.raises(ValueError):
            feedback._ingest(root, invalid, True)
    assert feedback._ingest(root, event()) == "metric"
    assert feedback._ingest(root, failure(), True) == "duplicate"
    assert (
        feedback._ingest(root, failure(event_id="e2", response="Name at alice@example.org"), True)
        == "redacted"
    )
    overview = feedback.handle(studio, "list", {})
    assert not overview["pending"] and overview["sites"][0]["redacted"] == 1
    with feedback._database(root) as db:
        assert all(
            r["prompt"] is None and r["response"] is None
            for r in db.execute("SELECT * FROM events")
        )


def test_window_deltas_per_deployment_and_retention(studio, monkeypatch):
    root = studio.workspace_dir
    for i in range(4):
        feedback._ingest(root, event(event_id=f"row-{i}", passed=i < 2, latency_ms=50 + i * 10))
    feedback._ingest(root, event(deployment="beta"))
    beta, alpha = feedback.handle(studio, "list", {})["sites"]
    assert beta["deployment"] == "beta" and beta["prior"] is None
    assert alpha["recent"] == dict(n=2, pass_pct=0, p95_ms=80)
    assert alpha["prior"] == dict(n=2, pass_pct=100, p95_ms=60)
    monkeypatch.setattr(feedback, "LIMIT", 2)
    feedback._ingest(root, event(deployment="gamma"))
    assert [r["deployment"] for r in feedback.handle(studio, "list", {})["sites"]] == [
        "gamma",
        "beta",
    ]


@pytest.mark.parametrize("kind", ["sft", "dpo", "regression", "dismiss"])
def test_review_and_export(studio, kind):
    assert feedback._ingest(studio.workspace_dir, failure(), True) == "pending"
    summary = feedback.handle(studio, "list", {})
    assert "December" not in json.dumps(summary)
    id_ = summary["pending"][0]["id"]
    assert feedback.handle(studio, "open", dict(id=id_))["response"] == "December"
    body = dict(id=id_, kind=kind, reviewer="Jay", answer="May", prompt="Tampered")
    feedback.handle(studio, "review", body)
    with pytest.raises(ValueError, match="Already reviewed"):
        feedback.handle(studio, "review", body)
    assert not feedback.handle(studio, "list", {})["pending"]
    if kind == "dismiss":
        assert not list(studio.runs_root.glob(".lab/feedback/*.json"))
        return
    path = Path(lab.handle(studio, "export", dict(kind=kind))["path"])
    row = json.loads(path.read_text())
    assert row["split"] == ("val" if kind == "regression" else "train")
    if kind == "dpo":
        assert row["prompt"] == failure()["prompt"]
        assert row["chosen"] == "May" and row["rejected"] == "December"
    else:
        assert row["messages"][0]["content"] == failure()["prompt"]
        assert row["messages"][-1]["content"] == "May"


def test_original_prompt_protected_and_stays_pending(studio):
    run = studio.runs_root / "fake"
    run.mkdir()
    (run / "test.jsonl").write_text(json.dumps({"question": failure()["prompt"].upper()}) + "\n")
    studio.list_runs = lambda: [{"run_dir": str(run)}]
    feedback._ingest(studio.workspace_dir, failure(), True)
    row = feedback.handle(studio, "list", {})["pending"][0]
    for kind in ("sft", "dpo", "regression"):
        with pytest.raises(ValueError, match="held out"):
            feedback.handle(
                studio,
                "review",
                dict(id=row["id"], kind=kind, prompt="Bypass", reviewer="Jo", answer="May"),
            )
    assert feedback.handle(studio, "list", {})["pending"] == [row]


def test_unauthorized_post_does_not_read_body():
    handler = object.__new__(feedback.Intake)
    handler.server = SimpleNamespace(auth=b"Bearer dedicated-private-token")
    handler.headers = {"Authorization": "Bearer wrong"}
    handler.reply = lambda status: status
    assert handler.do_POST() == 401


def test_feedback_cli_list_open_review_and_export(studio, capsys):
    from layerstream.cli import main

    ws = str(studio.workspace_dir)
    assert feedback._ingest(studio.workspace_dir, failure(event_id="cli-1"), True) == "pending"
    assert main(["feedback", "--workspace", ws, "list"]) == 0
    listed = json.loads(capsys.readouterr().out)
    fid = listed["pending"][0]["id"]

    assert main(["feedback", "--workspace", ws, "open", str(fid)]) == 0
    opened = json.loads(capsys.readouterr().out)
    assert opened["response"] == "December"

    assert (
        main(
            [
                "feedback",
                "--workspace",
                ws,
                "review",
                str(fid),
                "--kind",
                "sft",
                "--reviewer",
                "Alex",
                "--answer",
                "May",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert main(["feedback", "--workspace", ws, "export", "--kind", "sft"]) == 0
    exported = json.loads(capsys.readouterr().out)
    assert exported["count"] == 1 and Path(exported["path"]).is_file()
