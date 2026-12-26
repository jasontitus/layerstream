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


def test_instruction_input_answer_does_not_leak_target_into_prompt():
    parsed = tune_data.parse("cols.csv", "instruction,input,output\nClassify,SECRET_TARGET,unused")
    parsed["question"] = "instruction"
    parsed["answer"] = "input"
    rows, _, _ = tune_data.clean([parsed])
    assert rows[0]["prompt"] == "Classify"
    assert "SECRET_TARGET" not in rows[0]["prompt"]
    assert rows[0]["completion"] == "SECRET_TARGET"


def test_reformat_without_modifying_inputs():
    data = tune_data.parse("a.json", '[{"prompt":"hello","completion":"{ \\"b\\": 1, \\"a\\": 3 }"}]')
    original = json.dumps(data)
    rows, _, count = tune_data.clean([data, data], style="json")
    assert count == 1 and rows[0]["completion"] == '{"a":3,"b":1}'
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
        ("prompt,answer\nhi </think>,x", "chat markers"),
        ("prompt,answer\n<|user|>,x", "chat markers"),
        ("prompt,answer\n<｜User｜>,x", "chat markers"),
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
    tune_data.split_history(
        tmp_path, rows["test"], reserve=True, instructions=(info["instruction"],)
    )
    for key in ("request", "punctuation", "group_id"):
        other = dict(draft, name="Different")
        last = other["files"][0]["rows"][-1]
        last.update(
            request="PENCIL" if key == "request" else "pencil?" if key == "punctuation" else "new",
            group_id="desk" if key == "group_id" else "",
            split="train",
        )
        with pytest.raises(ValueError, match="previously assigned to test"):
            tune_data.snapshot(tmp_path, other)


def test_excluded_source_long_answers_ignored_and_never_exposed(tmp_path, draft):
    csv_txt = (
        "request,reply,source,split\n"
        "alpha,ok,clean,train\n"
        "beta,ok,clean,train\n"
        + f"noisy,{'x' * 200},noisy_src,train\n"
        + "gamma,ok,clean,val\n"
        + "delta,ok,clean,test\n"
    )
    body = dict(
        draft,
        name="ExcludeCheck",
        files=[tune_data.parse("mix.csv", csv_txt)],
        exclude=["noisy_src"],
    )
    info = tune_data.snapshot(tmp_path, body)
    active = autotune._active_rows(tmp_path, dict(info, exclude=["noisy_src"]))
    assert [len(active["train"]), len(active["val"]), len(active["test"])] == [2, 1, 1]
    tune_data.split_history(
        tmp_path,
        (r for part in active.values() for r in part),
        reserve=True,
        instructions=(info["instruction"],),
    )
    # Excluded row "noisy" was NOT locked as 'train', so it can still be assigned to 'test' later!
    reuse_excluded = dict(
        draft,
        name="LaterEval",
        files=[
            tune_data.parse(
                "later.csv",
                "request,reply,split\nu1,a,train\nu2,b,train\nu3,c,val\nnoisy,d,test\n",
            )
        ],
    )
    later_info = tune_data.snapshot(tmp_path, reuse_excluded)
    assert later_info["counts"] == {"train": 2, "val": 1, "test": 1}


def test_dev_only_explicit_train_val_snapshot(tmp_path, draft):
    dev_csv = "request,reply,split\none,A,train\ntwo,B,train\nthree,A,val\n"
    body = dict(draft, name="DevOnly", files=[tune_data.parse("dev.csv", dev_csv)])
    info = tune_data.snapshot(tmp_path, body)
    assert info["counts"] == {"train": 2, "val": 1, "test": 0}
    loaded = tune_data.load_rows(tmp_path, info)
    assert len(loaded["train"]) == 2 and len(loaded["val"]) == 1 and loaded["test"] == []


def test_step_scaling_and_format_scorer_wiring(tmp_path):
    s48, c48 = autotune._step_budgets(48, "balanced")
    assert s48 < c48 and s48 == 24 and c48 == 96
    s250, c250 = autotune._step_budgets(250, "balanced")
    assert s250 == 48 and c250 == 250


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


def test_final_questions_only_once_even_with_punctuation_change(tmp_path, draft):
    snap = tune_data.snapshot(tmp_path, draft)
    rows = tune_data.load_rows(tmp_path, snap)
    autotune._exposure(tmp_path, dict(snap, final=False), rows, False)
    autotune._exposure(tmp_path, dict(snap, final=True), rows, True)
    rows["test"][0]["prompt"] = "reformatted"
    with pytest.raises(ValueError, match="already been used"):
        autotune._exposure(tmp_path, dict(snap, final=True), rows, False)
    # Even a new source_id with added punctuation ("pencil?") is blocked after test consumption!
    punct_draft = dict(draft, name="PunctBypass")
    punct_draft["files"] = [
        tune_data.parse(
            "p.csv",
            "request,reply,split\nk1,a,train\nk2,b,train\nk3,c,val\npencil?,f,test\n",
        )
    ]
    snap2 = tune_data.snapshot(tmp_path, punct_draft)
    rows2 = tune_data.load_rows(tmp_path, snap2)
    with pytest.raises(ValueError, match="already been used"):
        autotune._exposure(tmp_path, dict(snap2, final=True), rows2, False)


def test_agent_json_and_column_validation(tmp_path, capsys, monkeypatch):
    csv = tmp_path / "notes.csv"
    csv.write_text("task,result\nsecret,ok")
    prefix = ["tune", "--workspace", str(tmp_path)]
    assert main(prefix + ["inspect", str(csv), "--question", "task", "--answer", "result"]) == 0
    result = capsys.readouterr().out
    assert "secret" not in result and json.loads(result)[0]["question"] == "task"
    # Invalid column name must fail closed with exit code 1!
    assert main(prefix + ["inspect", str(csv), "--question", "typo_col"]) == 1
    assert "typo_col" in json.loads(capsys.readouterr().out)["error"]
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


def test_agent_changed_answers_are_paged_and_diagnose_cli(tmp_path, monkeypatch, capsys):
    rows = [
        dict(before_match=a, after_match=b) for a, b in [(True, True), (True, False), (False, True)]
    ]
    monkeypatch.setattr(autotune, "action", lambda *a: rows)
    assert main(["tune", "answers", "id", "--changes-only", "--offset", "1", "--limit", "1"]) == 0
    assert json.loads(capsys.readouterr().out) == dict(total=2, offset=1, answers=rows[2:])

    diag_payload = dict(
        trial="confirm-all",
        questions=4,
        fixes=2,
        regressions=1,
        failure_counts={"truncated": 1},
        next_actions=[{"action": "increase_tokens", "parameter": "--tokens", "reason": "1 hit cap"}],
    )
    monkeypatch.setattr(autotune, "action", lambda ws, op, body: diag_payload if op == "diagnose" else {})
    assert main(["tune", "--workspace", str(tmp_path), "diagnose", "a" * 16]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["trial"] == "confirm-all" and out["next_actions"][0]["action"] == "increase_tokens"


def test_long_instruction_single_val_row_and_orphan_cleanup(tmp_path, monkeypatch, draft):
    from layerstream import search as s

    long_inst = (
        "You are an enterprise support router. Read the incoming customer request "
        "carefully and classify it into the exact internal queue."
    )
    csv_6 = (
        "request,reply,split\n"
        "My corporate VPN token expired yesterday,IT,train\n"
        "Need March VAT invoice corrected urgently,BILLING,train\n"
        "Laptop screen flickers on dock connection,IT,train\n"
        "Duplicate wire charge on account 4102,BILLING,train\n"
        "Hardware security key fails SSH login,IT,val\n"
        "Refund wire transfer fee from April,BILLING,test\n"
    )
    body = dict(
        draft,
        name="LongInst",
        instruction=long_inst,
        files=[tune_data.parse("six.csv", csv_6)],
        final=False,
    )
    snap = tune_data.snapshot(tmp_path, body)
    rows = tune_data.load_rows(tmp_path, snap)
    # 1-row val with final=False (test=[]) and 20-word shared instruction must NOT false-positive!
    s._check_cross_split_contamination(rows["train"], rows["val"], [])

    # Failed plan after mkdir must clean up its runs/autotune/<id> directory without leaving orphans!
    monkeypatch.setattr(autotune, "_args", lambda *a: SimpleNamespace(cache_dir=tmp_path))

    def boom(args, describe):
        raise ValueError("simulated preflight failure")

    monkeypatch.setattr(autotune.search, "search", boom)
    with pytest.raises(ValueError, match="simulated preflight failure"):
        autotune.action(tmp_path, "plan", body)
    leftover = [
        p for p in (tmp_path / "runs" / "autotune").iterdir() if p.is_dir()
    ]
    assert leftover == []

    # Plain-text prompts in _exposure must also be registered by word digest!
    plain_rows = {
        "train": [{"source_id": "raw-1", "prompt": "alpha request"}],
        "val": [{"source_id": "raw-2", "prompt": "beta request"}],
        "test": [{"source_id": "raw-999", "prompt": "BETA, REQUEST!"}],
    }
    with pytest.raises(ValueError, match="already been used"):
        autotune._exposure(tmp_path, {"final": True}, plain_rows, False)
