import json
from types import SimpleNamespace

import pytest

from layerstream import autotune, tune_data
from layerstream.cli import main


def test_parse_uploads():
    csv = tune_data.parse("week.csv", '\ufeffRequest,Category\r\n"Hello, friend",greeting')
    tsv = tune_data.parse("books.tsv", "question\tanswer\nBest book?\tDune")
    text = tune_data.parse("qa.txt", "Q: Buy?\nA: Yes\n\nQ: Sell?\nA: No")
    chat = tune_data.parse(
        "msg.ndjson",
        '{"messages":[{"role":"user","content":"Test"},{"role":"assistant","content":"OK"}]}',
    )
    task = tune_data.parse(
        "tasks.json", '[{"instruction":"Name","input":"book","output":"Jane Eyre"}]'
    )
    rows, origins, duplicates = tune_data.clean([csv, tsv, text, chat, task])
    assert not duplicates and len(rows) == 6 and origins[0] == "week.csv, row 1"
    assert rows[0]["prompt"] == "Hello, friend"
    assert rows[1]["completion"] == "Dune"
    assert rows[4]["completion"] == "OK"
    assert rows[5]["prompt"] == "Name\nbook"


def test_reformat_without_modifying_inputs():
    data = tune_data.parse("a.json", '[{"prompt":"hello","completion":"{ \\"a\\": 3 }"}]')
    original = json.dumps(data)
    rows, _, count = tune_data.clean([data, data], style="json")
    assert count == 1 and rows[0]["completion"] == '{"a":3}'
    assert json.dumps(data) == original
    with pytest.raises(ValueError, match="another source"):
        tune_data.clean([data, dict(data, name="b.json")])
    with pytest.raises(ValueError, match="Conflicting"):
        tune_data.clean([data, tune_data.parse("a.csv", "prompt,answer\nHELLO ,other")])


@pytest.mark.parametrize(
    "text, error",
    [
        ("prompt,answer\nhello,", "Missing"),
        ("prompt,answer\n<|im_start|>,x", "chat markers"),
        ("prompt,answer,split\nhello,a,train\nHello,a,test", "overlaps"),
        ('prompt,answer\nhello,"A\nB"', "label"),
        ("prompt,answer,split\nhello,a,none", "assignment"),
        ("prompt,prompt\nhello,a", "distinct"),
    ],
)
def test_invalid_data(text, error):
    with pytest.raises(ValueError, match=error):
        tune_data.clean([tune_data.parse("input.csv", text)], style="label")


@pytest.fixture
def draft(tmp_path, monkeypatch):
    monkeypatch.setattr(tune_data, "family", lambda _: "qwen4")
    tokenizer = tune_data.SimpleTokenizerAdapter(SimpleNamespace(encode=lambda s: list(s.encode())))
    monkeypatch.setattr(tune_data.SimpleTokenizerAdapter, "load", lambda *_: tokenizer)
    text = "request,reply,source,split,group_id\ncat,a,A,train,\ndog,b,A,train,\nmusic,c,B,train,\nboard,d,B,train,\npen,e,A,val,\npencil,f,B,test,desk"
    return dict(
        files=[tune_data.parse("set.csv", text)],
        model=str(tmp_path),
        name="My examples",
        format="label",
        instruction="Classify",
    )


def test_version_roundtrip_and_roles(tmp_path, draft):
    info = tune_data.snapshot(tmp_path, draft)
    rows = tune_data.load_rows(tmp_path, info)
    assert [len(rows[k]) for k in ("train", "val", "test")] == [4, 1, 1]
    assert "Classify\nReply with just the label.\npencil" in rows["test"][0]["prompt"]
    assert sorted({x["source"] for x in info["preview"]}) == ["A", "B"]
    saved = tune_data.saved(tmp_path, info["version"])
    changed = tune_data.snapshot(tmp_path, dict(draft, files=[saved], exclude=["A"]))
    assert all(x["source"] == "B" for x in changed["preview"])
    assert tune_data.load_rows(tmp_path, changed) == rows
    tune_data.split_history(tmp_path, rows["test"], reserve=True)
    for key in ("request", "group_id"):
        other = dict(draft, name="Different")
        last = other["files"][0]["rows"][-1]
        last.update(
            request="PENCIL" if key == "request" else "new",
            group_id="" if key == "request" else "desk",
            split="train",
        )
        with pytest.raises(ValueError, match="previously assigned to test"):
            tune_data.snapshot(tmp_path, other)


def test_review_and_validation(tmp_path, monkeypatch, draft):
    monkeypatch.setattr(autotune, "_args", lambda *a: SimpleNamespace(cache_dir=tmp_path))

    def describe(args, describe):
        assert describe
        return dict(
            groups={},
            max_trials=2,
            steps=48,
            rates=[],
            adapters=[],
            plan=dict(cache_disk_gb=0, training_peak_gb=2, precache_peak_gb=1),
        )

    monkeypatch.setattr(autotune.search, "search", describe)
    with pytest.raises(ValueError, match="required gain"):
        autotune.action(tmp_path, "plan", dict(draft, goal=2))
    plan = autotune.action(tmp_path, "plan", dict(draft, exclude=["B"]))
    folder = autotune.directory(tmp_path, plan["id"])
    assert plan["counts"] == dict(train=2, val=1, test=1)
    assert autotune.status(tmp_path, plan["id"])["state"] == "Ready"
    assert autotune.history(tmp_path)[0]["id"] == plan["id"]
    with pytest.raises(ValueError, match="development winner"):
        autotune.launch(tmp_path, plan["id"], finishing=True)
    with pytest.raises(ValueError, match="finished trial"):
        autotune.action(tmp_path, "answers", dict(id=plan["id"], trial="../test"))
    (folder / "train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="examples changed"):
        autotune.launch(tmp_path, plan["id"])


def test_final_questions_only_once(tmp_path, draft):
    rows = tune_data.load_rows(tmp_path, tune_data.snapshot(tmp_path, draft))
    autotune._exposure(tmp_path, dict(final=False), rows, False)
    autotune._exposure(tmp_path, dict(final=True), rows, True)
    rows["test"][0]["prompt"] = "reformatted"
    with pytest.raises(ValueError, match="already been used"):
        autotune._exposure(tmp_path, dict(final=True), rows, False)


def test_agent_json(tmp_path, capsys, monkeypatch):
    csv = tmp_path / "notes.csv"
    csv.write_text("task,result\nsecret,ok")
    prefix = ["tune", "--workspace", str(tmp_path)]
    assert main(prefix + ["inspect", str(csv), "--question", "task", "--answer", "result"]) == 0
    result = capsys.readouterr().out
    assert "secret" not in result and json.loads(result)[0]["question"] == "task"
    assert main(prefix + ["status", "../../"]) == 1
    assert "error" in json.loads(capsys.readouterr().out)
    monkeypatch.setattr(
        autotune, "action", lambda *a: dict(plan=dict(preview=["secret"], instruction="private"))
    )
    assert main(prefix + ["status", "id"]) == 0
    assert json.loads(capsys.readouterr().out) == {"plan": {}}
    assert main(prefix + ["status", "id", "--preview"]) == 0
    assert "secret" in capsys.readouterr().out


def test_answer_limits(tmp_path, draft):
    assert tune_data.snapshot(tmp_path, draft)["tokens"] == 16
    for budget in (0, 1, 129):
        with pytest.raises(ValueError, match="answer limit"):
            tune_data.snapshot(tmp_path, dict(draft, tokens=budget))
    assert tune_data.snapshot(tmp_path, dict(draft, tokens=8))["tokens"] == 8


def test_agent_changed_answers_are_paged(monkeypatch, capsys):
    rows = [
        dict(before_match=a, after_match=b) for a, b in [(True, True), (True, False), (False, True)]
    ]
    monkeypatch.setattr(autotune, "action", lambda *a: rows)
    assert main(["tune", "answers", "id", "--changes-only", "--offset", "1", "--limit", "1"]) == 0
    assert json.loads(capsys.readouterr().out) == dict(total=2, offset=1, answers=rows[2:])
