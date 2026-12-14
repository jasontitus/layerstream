import json
from types import SimpleNamespace

import pytest

from layerstream.cli import _build_run_config_from_args, build_parser
from layerstream.config import lora_targets
from layerstream.practice import _dataset, _pairs


@pytest.mark.parametrize("skill", ["routing", "extract", "json", "tools", "style", "code"])
def test_exercises_are_separate(skill):
    args = SimpleNamespace(skill=skill, data_dir=None, test=False)
    assert set(_dataset(args)) == {"train", "validation"}
    args.test = True
    splits = _dataset(args)
    assert list(map(len, splits.values())) == [24, 6, 9]
    assert len({row["prompt"] for rows in splits.values() for row in rows}) == 39


def test_custom_holdout_is_read_only_on_request(tmp_path):
    args = SimpleNamespace(data_dir=tmp_path, test=False)
    for split, prompt in (
        ("train", "Ticket A"),
        ("validation", "Ticket B"),
        ("test", "ticket  a "),
    ):
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(dict(prompt=prompt, completion="X")))
    assert "test" not in _dataset(args)
    args.test = True
    with pytest.raises(ValueError, match="Repeated"):
        _dataset(args)
    (tmp_path / "test.jsonl").write_text('{"prompt":"C","completion":"X","text":"wrong"}')
    with pytest.raises(ValueError, match="Ambiguous"):
        _dataset(args)


def test_compare_tracks_losses_and_caps():
    first = dict(prompt="first", expected="YES", output="YES", truncated=False)
    second = dict(first, prompt="second", truncated=True)
    before = [first, second]
    after = [dict(first, output="wrong"), dict(second, truncated=False)]
    result = _pairs(before, after)
    assert result["wins"] == result["regressions"] == 1
    assert result["capped_before"] == 1 and result["capped_after"] == 0
    with pytest.raises(ValueError, match="differ"):
        _pairs(before, after[::-1])


def test_named_targets():
    args = build_parser().parse_args(
        "train --model qwen4 --data examples --output run --lora-sites attention".split()
    )
    cfg = _build_run_config_from_args(args)
    assert cfg.target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert "down_proj" in lora_targets("llama", "mlp")
    with pytest.raises(ValueError, match="attention"):
        lora_targets("inkling2_loop_text", "mlp")
    with pytest.raises(ValueError, match="fixed"):
        lora_targets("deepseek_v41", "attention")
