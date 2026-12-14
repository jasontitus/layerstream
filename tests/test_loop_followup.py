import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from layerstream.deepseek_loops import optimizer_settings


@pytest.fixture
def followup(monkeypatch):
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return runpy.run_path(str(scripts / "loop-followup.py"))


def test_entry_only_optimizer_is_explicit():
    args = SimpleNamespace(lr=1e-4)
    assert optimizer_settings(args) == dict(lora_lr=3e-5)
    args.entry_only = True
    config = optimizer_settings(args)
    assert config["lora_lr"] == 0
    assert config["tie_stream_gates"]
    assert config["partial_anchor_dropout"]
    assert "freeze_lora_steps" not in config


def test_coda_ablation_is_a_separate_view(tmp_path, followup):
    src = tmp_path / "fit-6" / "adapter"
    (src / "core").mkdir(parents=True)
    (src / "coda").mkdir()
    (src / "entry.safetensors").write_bytes(b"fixture")
    meta = {"coda": [36, 37], "adapters": {"core": {}, "coda": {}}}
    (src / "loop.json").write_text(json.dumps(meta))
    out = tmp_path / "trial"
    for _ in range(2):
        followup["no_coda"](tmp_path, out)
    assert json.loads((src / "loop.json").read_text()) == meta
    dest = out / "fit-6" / "adapter"
    assert (dest / "core").resolve() == src / "core"
    assert (dest / "entry.safetensors").resolve() == src / "entry.safetensors"
    assert not (dest / "coda").exists()
    assert list(json.loads((dest / "loop.json").read_text())["adapters"]) == ["core"]


def test_only_finished_passing_answers_count(followup, monkeypatch):
    grade = followup["grade"]
    name = followup["NAMES"][0]
    answer = {"finish_reason": "length", "text": "pass"}
    assert grade(name, answer) == ("unfinished", 0)
    answer["finish_reason"] = "stop"
    ctx = grade.__globals__
    for bad, why in [(None, "runtime"), ("invalid", "format"), ("true", "wrong")]:
        monkeypatch.setitem(ctx, "run_case", lambda *args: bad)
        assert grade(name, answer) == (why, 0)
    replies = iter(json.dumps(x[1]) for x in followup["cases"](name))
    monkeypatch.setitem(ctx, "run_case", lambda *args: next(replies))
    assert grade(name, answer) == ("passed", 12)


def test_answer_cache_pin_rejects_change(tmp_path, followup):
    path = tmp_path / "p.json"
    followup["pin"](path, {"data": "a"})
    with pytest.raises(ValueError, match="Changed inputs"):
        followup["pin"](path, {"data": "b"})
    assert json.loads(path.read_text()) == {"data": "a"}


def test_screen_requires_gains_and_preserves_existing_passes(followup):
    arms, names = followup["ARMS"], followup["NAMES"]
    rows = {
        f"{n}-{a}": dict(grade="passed" if i == 0 else "wrong", tokens=30)
        for i, n in enumerate(names)
        for a in arms
    }
    choose = followup["compare"]
    assert choose(rows)["advance"] is None
    rows[f"{names[1]}-entry"]["grade"] = "passed"
    assert choose(rows)["advance"] == "entry"
    rows[f"{names[2]}-entry"]["grade"] = "unfinished"
    assert choose(rows)["advance"] is None
    rows[f"{names[2]}-entry"]["grade"] = "passed"
    rows[f"{names[0]}-entry"]["grade"] = "wrong"
    assert choose(rows)["advance"] is None
    rows[f"{names[3]}-concise"]["grade"] = "passed"
    assert choose(rows)["advance"] == "concise"
