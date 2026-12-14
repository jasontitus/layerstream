"""Exact template boundaries and paired task scoring."""

import runpy
from pathlib import Path

import pytest

from layerstream.data import _extract_sft_pair

study = runpy.run_path(str(Path(__file__).parents[1] / "scripts/emotion-study.py"))


@pytest.mark.parametrize("family", ["mini", "q4"])
def test_preserve_preformatted_prompt(family):
    prefix = study["prompt"](family, "This is a test.")
    pair = dict(prompt=prefix, completion="A")
    assert _extract_sft_pair(pair)[0] == prefix + "\n"
    assert _extract_sft_pair(dict(pair, preserve_prompt=True))[0] == prefix
    assert _extract_sft_pair(dict(pair, preserve_prompt="false"))[0] == prefix + "\n"


def test_decision_and_completion_are_distinct():
    rows = [
        dict(
            expected="A",
            base_output="A because",
            adapter_output="A",
            base_truncated=True,
            adapter_truncated=False,
        ),
        dict(
            expected="B",
            base_output="B",
            adapter_output="C",
            base_truncated=False,
            adapter_truncated=False,
        ),
        dict(
            expected="C",
            base_output="Could",
            adapter_output="C",
            base_truncated=True,
            adapter_truncated=False,
        ),
    ]
    score = study["summarize"](rows)
    assert score["decision"] == dict(stock=2, tuned=2, wins=1, losses=1, paired_p=1)
    assert score["exact"]["stock"] == 1 and score["exact"]["tuned"] == 2
    assert score["caps"] == [2, 0]


def test_paired_significance_uses_discordant_predictions():
    win = dict(
        expected="A",
        base_output="D",
        adapter_output="A",
        base_truncated=False,
        adapter_truncated=False,
    )
    rows = [win] * 6 + [dict(win, base_output="A")] * 10
    assert study["summarize"](rows)["decision"]["paired_p"] == pytest.approx(2 / 64)


def test_phase_timers_accumulate_and_clear_after_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from layerstream import trainer

    monitor = trainer.LayerStreamTrainer.__new__(trainer.LayerStreamTrainer)
    monitor.status_path = tmp_path / "status.json"
    monitor.sampler = SimpleNamespace()
    monitor._run_start = monitor._phase_start = 0
    monitor._timed_phase = "initializing"
    monitor._durations = {}
    ticks = iter([1, 4, 6, 8, 9, 12, 13])
    monkeypatch.setattr(
        trainer, "time", SimpleNamespace(perf_counter=lambda: next(ticks), time=lambda: 100)
    )
    update = monitor._update_status
    update(phase="training")
    update(phase="validating")
    update(phase="training")
    update(phase="evaluating")
    update(phase="Frozen layers 1/38", generation={})
    timing = update(state="completed", phase="idle")["timings"]
    assert timing["wall_sec"] == sum(timing["phases_sec"].values()) == 12
    assert timing["phases_sec"]["training"] == 5
    split = study["breakdown"](tmp_path, 12.5)
    assert split["generation_s"] == 4 and split["other_s"] == 1.5
    assert "timings" not in update(state="initializing", phase="loading")


def test_layer_report_reconciles_generated_answers_and_bank():
    driver = runpy.run_path(str(Path(__file__).parents[1] / "scripts/emotion-layer-scan.py"))
    reserved = [dict(prompt="first", completion="A"), dict(prompt="second", completion="B")]
    base = [
        dict(prompt=x["prompt"], expected=x["completion"], output="A", truncated=False)
        for x in reserved
    ]
    tuned = [dict(base[0], truncated=True), dict(base[1], output="B")]
    raw = dict(
        overlap=False,
        dropped=0,
        scores=dict(base=dict(comparisons=base), final=dict(comparisons=tuned)),
    )
    report, pairs = driver["summarize_test"](reserved, raw)
    assert len(pairs) == 2
    assert report["exact"]["wins"] == report["exact"]["losses"] == 1
    assert report["decision"]["tuned"] == 2
    assert report["exact_classes"]["sadness"] == [1, 0]
    assert report["exact_classes"]["joy"] == [0, 1]
    assert report["predictions"]["sadness"] == [2, 0]
    with pytest.raises(ValueError, match="Mismatched reserved"):
        driver["summarize_test"](reserved[::-1], raw)
