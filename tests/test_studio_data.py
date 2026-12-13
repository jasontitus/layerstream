"""Guard split isolation, loss masking and the question bank used for comparisons."""

import json
from pathlib import Path

import pytest

from layerstream.data import SimpleTokenizerAdapter, prepare_dataset
from layerstream.datasets import library, load_source, open_version, question_bank, review


def example(i):
    return dict(prompt=f"Question {i}", completion=f"Answer {i}")


def test_pinned_holdout_across_edits(tmp_path):
    rows = [example(i) for i in range(10)]
    body = dict(name="math", rows=rows)
    first = review(tmp_path, body, True)
    assert first["counts"] == dict(train=8, val=1, test=1)
    assert review(tmp_path, body, True) == first
    rows.extend(example(i) for i in range(10, 40))
    body["seed"] = 12
    new = review(tmp_path, body, True)
    assert len(library(tmp_path)) == 2
    assert new["counts"] == dict(train=38, val=1, test=1)
    for split in ["test", "val"]:
        assert new["sha256"][split] == first["sha256"][split]
    assert len(open_version(tmp_path, first["version"])["rows"]) == 10
    Path(new["paths"]["test"]).write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        open_version(tmp_path, new["version"])


def test_group_conflicts_duplicates_and_too_long(tmp_path):
    rows = [example(i) for i in range(8)]
    body = dict(name="books", rows=rows)
    rows[0].update(source_id="A", split="test")
    rows[1].update(source_id="A", group_id="B")
    rows[2].update(document_id="B")
    assert review(tmp_path, body)["test"] == [1, 2, 3]
    rows[2].update(split="train")
    with pytest.raises(ValueError, match="split"):
        review(tmp_path, body, True)
    rows.extend(
        [
            example(4),
            dict(example(4), completion="different"),
            dict(prompt="q", completion=""),
            dict(text="x" * 5000),
        ]
    )
    report = review(tmp_path, body)
    assert report["duplicates"] == [8] and report["overlong"] == 1 and report["issue_count"] == 4
    with pytest.raises(ValueError):
        review(tmp_path, body, True)
    with pytest.raises(ValueError):
        review(tmp_path, dict(body, name="../other"), True)


def test_preferences_and_document_grouping(tmp_path):
    rows = [dict(prompt=str(i), chosen="good", rejected="bad") for i in range(4)]
    body = dict(name="pairs", objective="dpo", rows=rows)
    assert review(tmp_path, body, True)["counts"]["train"] == 2
    rows[0]["rejected"] = "good"
    assert review(tmp_path, body)["issue_count"] == 1
    rows[0]["chosen"] = [dict(role="user", content="what"), dict(role="assistant", content="ok")]
    rows[0]["rejected"] = [dict(role="user", content="why"), dict(role="assistant", content="bad")]
    assert "different prompts" in review(tmp_path, body)["issues"][0]["message"]
    doc = tmp_path / "file.md"
    doc.write_text("abc\n\ndef\n\nghi")
    rows = load_source(tmp_path, "file.md")["rows"]
    assert review(tmp_path, dict(name="markdown", rows=rows))["groups"] == 1


def test_question_identity_includes_mask_and_target(tmp_path):
    path = tmp_path / "sample.jsonl"
    path.write_text("\n".join(json.dumps(example(i)) for i in range(6)))
    tok = SimpleTokenizerAdapter.load(tmp_path)
    ds = prepare_dataset(path, tok)
    assert ds.summary()["previews"][-1]["split"] == "val"
    a = question_bank(ds.train, ds.val)
    assert not a["rows"][0]["overlap"]
    assert question_bank(ds.val, ds.val)["rows"][0]["overlap"]
    ds.val[0].labels[1] = 123
    assert question_bank(ds.train, ds.val)["id"] != a["id"]
