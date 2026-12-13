"""Data preparation, generation boundaries and review integrity. No model required."""

import hashlib
import io
import json
import zipfile
from types import SimpleNamespace

import pytest

from layerstream import recipes


def test_stable_source_groups(tmp_path):
    text = "Hello world.\n" * 80
    path = tmp_path / "notes.md"
    path.write_text(text)
    rows = recipes.document(tmp_path, dict(path="notes.md", size=256))["rows"]
    assert len(rows) > 1 and "".join(r["text"] for r in rows) == text
    assert len({r["source_id"] for r in rows}) == 1
    assert rows[0]["recipe"]["sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert rows[-1]["recipe"]["passage"] == len(rows)
    assert str(tmp_path) not in json.dumps(rows)
    renamed = tmp_path / "notes.py"
    renamed.write_text(text)
    other = recipes.document(tmp_path, dict(path=str(renamed)))["rows"][0]
    assert other["source_id"] == rows[0]["source_id"]
    path.write_text("new revision")
    revised = recipes.document(tmp_path, dict(path="notes.md"))["rows"][0]
    assert revised["document_id"] == rows[0]["document_id"]
    assert revised["source_id"] != rows[0]["source_id"]


def test_html_docx_and_source_checks(tmp_path):
    (tmp_path / "a.html").write_text(
        "<head><title>Hidden</title></head><script>Skip me</script><p>A &amp; B</p>"
    )
    r = recipes.document(tmp_path, dict(path="a.html"))["rows"][0]
    assert r["text"].strip() == "A & B"
    assert not recipes.inspect([r])["flagged"]
    assert (
        "Passage edited after extraction"
        in recipes.inspect([dict(r, text="C")])["rows"][0]["flags"]
    )

    def write(xml):
        with zipfile.ZipFile(tmp_path / "b.docx", "w") as archive:
            archive.writestr("word/document.xml", xml)
        return recipes.document(tmp_path, dict(path="b.docx"))["rows"][0]["text"]

    assert write('<w:doc xmlns:w="urn:x"><w:p><w:t>Hello</w:t></w:p></w:doc>') == "Hello"
    with pytest.raises(ValueError, match="Unsupported"):
        write("<!DOCTYPE a><a/>")


def test_teacher_quote_and_variants(tmp_path, monkeypatch):
    passage = recipes.document(tmp_path, dict(name="Manual", text="Size is 17 units."))["rows"][0]
    pair = dict(question="How large?", answer="17 units", quote="17 units", rejected="12")
    output = [pair, dict(pair, quote="missing"), dict(pair, question="Size?", answer="18 units")]
    monkeypatch.setattr(recipes, "_teacher", lambda *args: dict(examples=output))
    body = dict(port=8000, model="teacher", passage=passage)
    result = recipes.generate(body)
    assert result["skipped"] == 1
    assert result["rows"][0]["source_id"] == passage["source_id"]
    assert (
        "Answer contains numbers missing from quote"
        in recipes.inspect(result["rows"])["rows"][1]["flags"]
    )
    pref = recipes.generate(dict(body, style="preference"))["rows"][0]
    assert pref["chosen"] == "17 units" and pref["rejected"] == "12"
    assert pref["recipe"]["quote"] == "17 units"
    assert recipes.generate(dict(body, style="variant"))["skipped"] == 2
    with pytest.raises(ValueError, match="Passage changed"):
        recipes.generate(dict(body, passage=dict(passage, text="different")))


def test_teacher_only_posts_to_loopback(monkeypatch):
    class FakeConnection:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1" and port == 8000 and timeout > 0

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/v1/chat/completions")
            assert json.loads(body)["model"] == "tiny"

        def getresponse(self):
            stream = io.BytesIO(b'{"choices":[{"message":{"content":"{}"}}]}')
            stream.status = 200
            return stream

        def close(self):
            pass

    monkeypatch.setattr(recipes.http.client, "HTTPConnection", FakeConnection)
    assert recipes._teacher(8000, "tiny", "instruction", {}) == {}


@pytest.mark.parametrize(
    "text", ["Email me at test@example.org", "api_key=secret123", "555-123-4567"]
)
def test_teacher_blocks_sensitive_passages(tmp_path, monkeypatch, text):
    monkeypatch.setattr(recipes, "_teacher", lambda *args: pytest.fail("unexpected request"))
    data = recipes.document(tmp_path, dict(name="draft", text=text))
    assert data["privacy"]
    with pytest.raises(ValueError, match="sensitive"):
        recipes.generate(dict(model="teacher", passage=data["rows"][0], port=8000))


def test_inspect_duplicates_conflicts_quality_and_privacy():
    item = dict(
        question="How do I move a large empty cardboard box across a room",
        answer="Carry it",
        topic="Moving",
    )
    result = recipes.inspect(
        [
            item,
            item,
            dict(item, answer="Do nothing"),
            dict(item, question=item["question"] + " safely?"),
            dict(text="TODO"),
            dict(text="contact me at info@example.org"),
            {},
        ]
    )
    assert result["topics"][0] == ("Moving", 4)
    assert result["flagged"] == 6
    assert [x["flags"][0] for x in result["rows"][1:]] == [
        "Duplicate · row 1",
        "Conflicting answers · row 1",
        "Similar wording · row 1",
        "Possible placeholder",
        "Email address",
        "Invalid or incomplete record",
    ]


def test_collaborative_review(tmp_path):
    supervisor = SimpleNamespace(workspace_dir=tmp_path.resolve())

    def run(action, **body):
        return recipes.handle(supervisor, action, body)

    row = dict(prompt="Capital of Italy?", completion="Milan", split="val", source_id="book")
    q = run("create", title="Cities", rows=[row])
    assert run("list")[0]["counts"] == {"pending": 1}
    change = dict(
        id=q["id"], index=0, revision=0, reviewer="Sam", status="revise", note="Check this"
    )
    run("mark", **change)
    with pytest.raises(ValueError, match="Another reviewer"):
        run("mark", **change)
    change.update(status="approved", revision=1, reviewer="Alex", note="Corrected")
    with pytest.raises(ValueError, match="split"):
        run("mark", row=dict(row, split="train"), **change)
    with pytest.raises(ValueError, match="source_id"):
        run("mark", row=dict(row, source_id="other"), **change)
    with pytest.raises(ValueError):
        run("mark", row=dict(row, completion=""), **change)
    corrected = dict(row, completion="Rome")
    run("mark", row=corrected, **change)
    item = run("open", id=q["id"])["items"][0]
    assert item["original"] == row
    assert item["row"] == corrected and item["status"] == "approved"
    assert [h["reviewer"] for h in item["history"]] == ["Sam", "Alex"]
    assert item["history"][0]["note"] == "Check this"
    copied = dict(corrected, review={"sha256": item["history"][-1]["sha256"]})
    assert not recipes.inspect([copied])["flagged"]
    copied["completion"] = "Venice"
    assert "Edited after review" in recipes.inspect([copied])["rows"][0]["flags"]
    with pytest.raises(ValueError, match="Unknown review"):
        run("open", id="../other")


def test_review_directory_cannot_be_redirected(tmp_path):
    folder = tmp_path / "datasets"
    folder.mkdir()
    (folder / ".review").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="review directory"):
        recipes.handle(SimpleNamespace(workspace_dir=tmp_path.resolve()), "list", {})
