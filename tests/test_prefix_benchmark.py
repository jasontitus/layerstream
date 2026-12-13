import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

bench = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/bench-deepseek-prefix.py")
)
compare = bench["compare"]
compare_reports = bench["compare_reports"]
enc = SimpleNamespace(encoder=SimpleNamespace(ids=list))


def sample(text, *, end="stop", command="sushi --no-mtp"):
    body = dict(runner="sushi", context=3072, legacy=28, memory=0, isolated_text=True)
    row = dict(
        prompt="p",
        question_id="Q",
        response=dict(text=text, completion_tokens=len(text), finish_reason=end, elapsed_sec=1),
    )
    return dict(
        samples=[row], launch=dict(body=body, binary_hash="x", command=command), model_stamp="y"
    )


def test_prefix_does_not_count_matches_after_a_changed_token():
    assert compare([1, 2, 3, 4], [1, 5, 3, 4])["prefix"] == 1
    assert compare([1, 2, 3], [1, 2])["prefix"] == 2
    assert not compare([1, 2, 3], [1, 2])["identical"]
    assert compare([1], [1])["identical"]
    assert compare([1], [2])["prefix"] == 0


def test_limit_does_not_prove_whole_answer():
    same = list(compare_reports(sample("abcd"), sample("abc", end="length"), enc))[0]
    assert same["identical"] is None and same["prefix_lower_bound"]
    changed = list(compare_reports(sample("abcd"), sample("axc", end="length"), enc))[0]
    assert changed["identical"] is False and not changed["prefix_lower_bound"]
    assert changed["prefix"] == 1


def test_prefix_rejects_unmatched_pair():
    with pytest.raises(ValueError, match="Decoding"):
        list(compare_reports(sample("abc"), sample("abc", command="sushi"), enc))
    other = sample("abc")
    other["samples"][0]["prompt"] = "unrelated"
    with pytest.raises(ValueError, match="Unmatched"):
        list(compare_reports(sample("abc"), other, enc))


def test_prefix_rejects_incompatible_runner_or_tokenizer():
    other = sample("abc")
    other["model_stamp"] = "changed"
    with pytest.raises(ValueError, match="Model stamp"):
        list(compare_reports(sample("abc"), other, enc))
    other = sample("abc")
    other["launch"]["body"]["legacy"] = 16
    with pytest.raises(ValueError, match="Runner setting"):
        list(compare_reports(sample("abc"), other, enc))
    other = sample("abc")
    other["samples"][0]["response"]["completion_tokens"] = 7
    with pytest.raises(ValueError, match="tokenizer"):
        list(compare_reports(sample("abc"), other, enc))


def test_equal_length_without_stop_is_only_a_lower_bound():
    (item,) = compare_reports(sample("abc"), sample("abc", end="length"), enc)
    assert item["prefix"] == 3 and item["prefix_lower_bound"] and item["identical"] is None
