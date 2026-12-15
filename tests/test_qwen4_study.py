"""Study-level guardrails independent of Metal or model weights."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def study():
    return SimpleNamespace(
        **runpy.run_path(str(Path(__file__).parents[1] / "scripts/qwen4-width-study.py"))
    )


def mock_study(study, root, scores):
    args = SimpleNamespace(output=root, data=root, study={"seed": 42})
    (root / "test.jsonl").write_bytes(b"opaque")
    for width, values in zip((8, 16), scores, strict=True):
        for recipe, score in zip(("stock", "attention", "router"), values, strict=True):
            name = f"{width}-{recipe}"
            row = dict(prefix=width, recipe=name, score=score, study=args.study)
            if recipe != "stock":
                path = root / (name + ".safetensors")
                path.write_bytes(name.encode())
                row["sha256"] = study.digest(path)
            (root / (name + ".json")).write_text(json.dumps(row))
    return args


def test_common_recipe_lock_and_checksums(study, tmp_path):
    a = mock_study(study, tmp_path, [(12, 14, 13), (12, 13, 14)])
    assert study.lock_selection(a) == "attention"
    assert study.lock_selection(a) == "attention"
    (tmp_path / "test.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        study.lock_selection(a)
    (tmp_path / "8-attention.safetensors").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        study.lock_selection(a)


def test_no_improvement_keeps_test_sealed(study, tmp_path):
    a = mock_study(study, tmp_path, [(12, 12, 11), (14, 13, 14)])
    with pytest.raises(ValueError, match="sealed"):
        study.lock_selection(a)
    assert not (tmp_path / "locked.json").exists()


def test_unmatched_diagnostics_cannot_win(study, tmp_path):
    a = mock_study(study, tmp_path, [(12, 13, 12), (9, 10, 12)])
    (tmp_path / "16-scale.json").write_text('{"score":100}')
    assert study.lock_selection(a) == "router"


def test_suffix_input_independent_of_reference(study):
    from layerstream.data import TokenizedExample

    keys = []
    for answer in (43, 44):
        row = TokenizedExample(
            "demo", "key", "demo", [1, 2, answer, 0], [-100, -100, answer, 0], "prompt", "response"
        )
        prompt = study.prompt_row(row, None)
        assert prompt.input_ids == [1, 2] and prompt.supervised_tokens == 0
        keys.append(prompt.cache_key)
    assert keys[0] == keys[1]
