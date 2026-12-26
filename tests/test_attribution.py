"""Offline journal fixtures for example attribution. No model files or workers."""

import json

import pytest

from layerstream.attribution import handle
from layerstream.supervisor import JobSupervisor

A, B, C = (x * 64 for x in "abc")


def fixture(sup, name, keys, *, seed=1, losses=(2, 1, 3), mixed=False, zero=False):
    path = sup.runs_root / name
    path.mkdir()

    def write(file, value):
        (path / file).write_text(json.dumps(value))

    write("run_config.json", dict(data=name + ".jsonl", objective="sft", seed=seed, model="model"))
    questions = [
        dict(id="q", prompt="Question", answer="Reference", overlap=False),
        dict(id="q2", prompt="Other", answer="Second", overlap=False),
    ]
    write("questions.json", dict(id="bank", rows=questions, train_count=len(keys)))
    write(
        "attribution.json",
        dict(
            bank="bank",
            rows=[
                dict(key=k, id=f"row_{i}", prompt=k[:1], answer="label") for i, k in enumerate(keys)
            ],
        ),
    )
    write("status.json", dict(state="completed", step=len(keys)))
    with (path / "events.jsonl").open("w") as f:

        def emit(**e):
            f.write(json.dumps(e) + "\n")

        for i, loss in enumerate(losses):
            if i:
                emit(event="train_step", step=i, row_ids=[keys[i - 1]], lr=0 if zero else 0.01)
            if not mixed or i != 1:
                emit(
                    event="validation",
                    step=i,
                    questions=[dict(nll=loss, exact=loss == 1), dict(nll=5 - loss, exact=False)],
                )
    return str(path)


def test_specific_questions_exact_and_group_evidence(tmp_path):
    sup = JobSupervisor(tmp_path)
    run = fixture(sup, "a", [A, B])
    result = handle(sup, "analyze", dict(run=run))
    q1, q2 = result["items"]
    assert q1["improved"][0]["gains"] == 1
    assert q1["regressed"][0]["losses"] == 1
    assert q1["regressed"][0]["delta"] == 2
    assert q2["improved"][0]["examples"] == [(B, 1)]
    assert result["previews"][B]["ids"] == ["row_1"]
    mixed = fixture(sup, "mixed", [A, B], mixed=True)
    item = handle(sup, "analyze", dict(run=mixed))["items"][0]
    assert not item["improved"]
    assert item["regressed"][0]["examples"] == [(A, 1), (B, 1)]
    repeated = fixture(sup, "repeated", [A, A])
    g = handle(sup, "analyze", dict(run=repeated))["items"][0]["regressed"][0]
    assert g["delta"] == 0.5 and g["better"] == g["worse"] == 1


def test_single_substitution_requires_matched_draws(tmp_path):
    sup = JobSupervisor(tmp_path)
    run = fixture(sup, "a", [A, B])
    peer = fixture(sup, "b", [A, C], losses=(2, 1, 1))
    swap = handle(sup, "analyze", dict(run=run, peer=peer))["swap"]
    assert swap["old"] == B and swap["new"] == C and swap["count"] == 1
    assert swap["scores"][0]["nll"] == 1 and swap["example"]["prompt"] == "c"
    with pytest.raises(ValueError, match="settings"):
        handle(sup, "analyze", dict(run=run, peer=fixture(sup, "seed", [A, C], seed=2)))
    with pytest.raises(ValueError, match="substitution"):
        handle(sup, "analyze", dict(run=run, peer=fixture(sup, "two", [B, C])))


def test_exclude_frozen_missing_or_leaking(tmp_path):
    sup = JobSupervisor(tmp_path)
    with pytest.raises(ValueError, match="positive learning rate"):
        handle(sup, "analyze", dict(run=fixture(sup, "frozen", [A, B], zero=True)))
    run = fixture(sup, "a", [A, B])
    events = sup.runs_root / "a" / "events.jsonl"
    events.write_text(events.read_text().replace("row_ids", "missing"))
    with pytest.raises(ValueError, match="Missing training row IDs"):
        handle(sup, "analyze", dict(run=run))
    bank = events.with_name("questions.json")
    bank.write_text(bank.read_text().replace("false", "true"))
    with pytest.raises(ValueError, match="overlaps"):
        handle(sup, "analyze", dict(run=run))


def test_most_exposed_example_never_dropped_by_hex_order_and_cli(tmp_path, capsys):
    from layerstream.cli import main

    sup = JobSupervisor(tmp_path)
    # 14 once-seen keys with low hex prefixes '0'..'d' plus one 50x-exposed poison key 'f'*64!
    once_keys = [f"{i:02x}" * 32 for i in range(14)]
    heavy_key = "f" * 64
    path = sup.runs_root / "heavy"
    path.mkdir()
    all_rows = once_keys + [heavy_key]
    (path / "run_config.json").write_text(json.dumps(dict(data="heavy.jsonl", objective="sft", seed=1, model="m")))
    (path / "questions.json").write_text(
        json.dumps(dict(id="b", train_count=len(all_rows), rows=[dict(id="q", prompt="Q", answer="A", overlap=False)]))
    )
    (path / "attribution.json").write_text(
        json.dumps(
            dict(
                bank="b",
                rows=[dict(key=k, id=f"row_{i}", prompt=f"p_{i}", answer="a") for i, k in enumerate(all_rows)],
            )
        )
    )
    draws = once_keys + [heavy_key] * 50
    (path / "status.json").write_text(json.dumps(dict(state="completed", step=len(draws))))
    with (path / "events.jsonl").open("w") as f:
        f.write(json.dumps(dict(event="validation", step=0, questions=[dict(nll=1.0, exact=True)])) + "\n")
        for step_idx, k in enumerate(draws, 1):
            f.write(json.dumps(dict(event="train_step", step=step_idx, row_ids=[k], lr=0.01)) + "\n")
        f.write(json.dumps(dict(event="validation", step=len(draws), questions=[dict(nll=3.5, exact=False)])) + "\n")

    assert main(["attribution", str(path), "--workspace", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    top_group = report["items"][0]["regressed"][0]
    assert top_group["examples"][0] == [heavy_key, 50]
    assert report["example_ranking"]["harmful"][0]["key"] == heavy_key
    assert report["recommendations"][0]["key"] == heavy_key
