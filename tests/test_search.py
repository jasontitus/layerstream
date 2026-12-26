import argparse
import json
from types import SimpleNamespace

import pytest

from layerstream import warm
from layerstream.config import RunConfig, parse_lora_layers
from layerstream.search import (
    add_search,
    contrasts,
    draft,
    final_decision,
    groups,
    rank,
    records,
    scan_grid,
)
from layerstream.trainer import _structural_signature


def grid(options, mini=False):
    parser = argparse.ArgumentParser()
    add_search(parser.add_subparsers())
    args = parser.parse_args(
        ("search --model m --data train --val-data val --output out " + options).split()
    )
    spec = SimpleNamespace(
        model_type="inkling2_loop" if mini else "qwen4",
        num_layers=24 if mini else 40,
        min_safe_boundary=18 if mini else 12,
    )
    return scan_grid(args, spec)


def test_scan_grid():
    k, choices = grid("--scan-layers --sites default mlp --ranks 4 8 --rates 0.0001 0.0003")
    assert k == 38 and len(choices) == 12
    assert choices[-1] == dict(layers=[39], sites="mlp", rank=8)
    assert [x["layers"] for x in grid("--scan-layers", True)[1]] == [
        list(range(18, 24)),
        [18, 19, 20],
        [21, 22, 23],
    ]
    assert grid("--boundary-layer 34 --layer-sets 34,36-38 39")[1][0]["layers"] == [34, 36, 37, 38]


@pytest.mark.parametrize(
    "options, mini",
    [
        ("--boundary-layer 17", True),
        ("--layer-sets 24", True),
        ("--sites mlp", True),
        ("--sites default attention", True),
        ("--layer-sets 37", False),
        ("--layer-sets all 38-39", False),
        ("--layer-sets 38,38", False),
        ("--layer-sets 39-38", False),
        ("--ranks 0", False),
        ("--ranks 8 8", False),
        ("--scan-layers --sites default attention mlp", False),
        ("--boundary-layer 39 --scan-layers", False),
    ],
)
def test_invalid_grid(options, mini):
    with pytest.raises(ValueError):
        grid(options, mini)


def test_explicit_layers_bind_worker_and_checkpoint(tmp_path):
    cfg = RunConfig(
        model=str(tmp_path), data="train", output_dir="out", boundary_layer=18, backend="mlx"
    )
    original = _structural_signature(cfg, 18)
    assert "lora_layers" not in original
    key = warm.signature(cfg)
    cfg.lora_layers = parse_lora_layers("18,21-22")
    cfg.validate()
    assert warm.signature(cfg) != key and _structural_signature(cfg, 18) != original
    cfg.freeze_readout_layers = 1
    with pytest.raises(ValueError, match="readout"):
        cfg.validate()
    cfg.freeze_readout_layers = 0
    cfg.lora_layers = [17]
    with pytest.raises(ValueError, match="boundary"):
        cfg.validate()


def test_development_choice_is_distinct_from_final_decision():
    report = dict(state="Preparing", winner=None)
    assert final_decision(report) == "pending"
    report.update(state="Complete")
    assert final_decision(report) == "keep_stock"
    report.update(winner="confirm-all")
    assert final_decision(report) == "development_only"
    report.update(test=dict(before=22, after=22))
    assert final_decision(report) == "keep_stock"
    report["test"]["after"] = 23
    assert final_decision(report) == "meets_target"
    report.update(min_test_correct=26, min_test_gain=4)
    for before, after in [(21, 25), (23, 26), (27, 25)]:
        report.update(test=dict(before=before, after=after))
        assert final_decision(report) == "keep_stock"
    report.update(test=dict(before=22, after=26))
    assert final_decision(report) == "meets_target"


def test_screen_removes_group_at_matched_budget():
    rows = [{"prompt": str(i), "completion": str(i % 2)} for i in range(80)]
    labels = ["abc"[i % 3] for i in range(80)]
    raw = draft(rows, labels, 20, 7)
    for name in set(labels):
        ids = draft(rows, labels, 20, 7, name)
        assert ids == draft(rows, labels, 20, 7, name) and len(set(ids)) == 20
        assert all(labels[i] != name for i in ids)
        for a, b in zip(raw, ids, strict=True):
            if labels[a] != name:
                assert a == b
            assert rows[a]["completion"] == rows[b]["completion"]


def test_search_no_overlap_and_field_validation(tmp_path):
    examples = [
        dict(prompt="sample 1", completion="C", source="records"),
        dict(prompt="sample 2", completion="D", source="tickets"),
    ]
    p = tmp_path / "rows.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in examples))
    seen = set()
    rows = records(p, seen)
    assert groups(rows, None) == ["records", "tickets"]
    with pytest.raises(ValueError, match="Duplicate"):
        records(p, seen)
    with pytest.raises(ValueError, match="nonempty"):
        groups(rows, "missing")
    assert groups([{"prompt": "a" * n} for n in range(6)], None) == [
        "short",
        "short",
        "medium",
        "medium",
        "medium",
        "long",
    ]


def test_rank_penalizes_regressions_and_caps():
    trial = dict(correct=6, lost=1, capped=0, steps=10)
    assert rank(dict(trial, lost=0)) > rank(trial) > rank(dict(trial, capped=2))


def test_group_effect_pairs_matching_controls_and_reports_churn():
    rows = [
        dict(steps=8, lr=lr, name=name, omit=omit)
        for lr, name, omit in [
            (0.0001, "screen-rate-1", None),
            (0.0003, "screen-rate-2", None),
            (0.0003, "screen-group-1", "A"),
            (0.0003, "confirm-all", None),
            (0.0003, "confirm-subset", "A"),
        ]
    ]
    answers = {
        r["name"]: [dict(prompt=str(i), expected="A", after_match=c) for i, c in enumerate(scores)]
        for r, scores in zip(rows, [(0, 0), (1, 1), (1, 0), (0, 1), (1, 0)], strict=True)
    }
    screen, confirm = contrasts(rows, answers)
    assert screen["net"] == 1 and screen["gained"] == [1]
    assert confirm["net"] == 0 and confirm["lost"] == [0] and confirm["gained"] == [1]
    answers["confirm-subset"].reverse()
    with pytest.raises(ValueError, match="Mismatched"):
        list(contrasts(rows, answers))


def test_every_source_participates_even_if_rare():
    rows = [{"completion": "positive"}] * 1000
    labels = ["common"] * 998 + ["rare", "new"]
    ids = draft(rows, labels, 6, 32)
    assert len(set(ids)) == 6
    assert set(labels[i] for i in ids) == set(labels)
    for label in set(labels):
        ablated = draft(rows, labels, 6, 32, label)
        assert all(labels[i] != label for i in ablated)
        assert all(b == a for a, b in zip(ids, ablated) if labels[a] != label)
    with pytest.raises(ValueError, match="screen-steps"):
        draft(rows, labels, 2, 32)
    with pytest.raises(ValueError, match="source"):
        groups([dict(prompt="a", source="one"), dict(prompt="b")], None)


@pytest.mark.parametrize(
    "gain",
    [
        False,
        True,
        "perfect_stock",
        "matched",
        "stale",
        "stale_dev",
        "tie",
        "dev_only",
        "grid",
        "too_easy",
        "small_gain",
    ],
)
def test_search_promotion_resets_budget_and_keeps_test_sealed(tmp_path, monkeypatch, gain):
    from pathlib import Path

    import layerstream.search as s

    spec = SimpleNamespace(
        model_type="qwen4",
        native_quant="stq_4",
        vocab_size=1024,
        num_layers=40,
        min_safe_boundary=0,
    )
    monkeypatch.setattr(s, "resolve_model_spec", lambda *_: spec)
    monkeypatch.setattr("layerstream.qwen_pack.check_bf16", lambda *_: {})
    monkeypatch.setattr(
        s,
        "preflight",
        lambda *args, **kw: dict(
            compatibility=dict(issues=[]), fits_in_memory=True, boundary_layer=38
        ),
    )
    monkeypatch.setattr(
        s.SimpleTokenizerAdapter,
        "load",
        lambda *_: SimpleNamespace(
            encode=lambda x: list(x.encode()), bos_token_id=1, eos_token_id=2
        ),
    )
    seen = []
    sessions = []

    class Trainer:
        def __init__(self, cfg):
            self.cfg = cfg

        def run(self):
            run = Path(self.cfg.output_dir)
            if self.cfg.cache_only:
                return dict(state="completed", precache={"reused": 0})
            seen.append(run.name)
            sessions.append(self.resident)
            assert self.cfg.require_cache
            assert self.cfg.steps == (4 if run.name.startswith("screen") else 8)
            assert "test secret" not in Path(self.cfg.data).read_text()
            (run / "status.json").write_text("{}")
            correct = gain or run.name.startswith("screen")
            if gain == "grid":
                correct = self.cfg.lora_layers == [39] and self.cfg.learning_rate == 0.0003
            score = dict(
                prompt="wrong" if gain == "stale_dev" else "dev <script>\n",
                expected="yes",
                base_output="yes" if gain == "perfect_stock" else "no",
                adapter_output="yes" if correct else "no",
                base_truncated=False,
                adapter_truncated=False,
            )
            scores = [score]
            if gain in ("too_easy", "small_gain"):
                scores.append(
                    dict(
                        score,
                        prompt="second dev\n",
                        base_output="yes" if gain == "too_easy" else "no",
                        adapter_output="yes" if gain == "too_easy" else "no",
                    )
                )
            return dict(
                state="completed",
                step=self.cfg.steps,
                timings={},
                eval_report=dict(builtin=dict(comparisons=scores, generation={})),
            )

    monkeypatch.setattr(s, "LayerStreamTrainer", Trainer)
    stages = []

    def external(cmd, text):
        stages.append(cmd[3])
        state = json.loads((args.output / "search.json").read_text())["state"]
        if cmd[3] == "verify":
            assert state == "Verifying adapter"
            return "{}"
        assert cmd[3] == "eval" and state == "Evaluating final questions"

        def result(a):
            return dict(
                comparisons=[
                    dict(
                        prompt="other" if gain == "stale" else "test secret\n",
                        expected="ok",
                        output=a,
                        truncated=False,
                    )
                ]
            )

        return json.dumps(
            dict(
                rows=1,
                dropped=0,
                overlap=False,
                scores=dict(base=result("no"), final=result("no" if gain == "tie" else "ok")),
            )
        )

    monkeypatch.setattr(s.subprocess, "check_output", external)
    s.dump_rows(
        tmp_path / "train",
        [dict(prompt=f"x {i}", completion="yes", source=str(i % 2)) for i in range(8)],
    )
    dev = [dict(prompt="dev <script>", completion="yes")]
    if gain in ("too_easy", "small_gain"):
        dev.append(dict(prompt="second dev", completion="yes"))
    s.dump_rows(tmp_path / "dev", dev)
    s.dump_rows(tmp_path / "test", [dict(prompt="test secret", completion="ok")])
    parser = argparse.ArgumentParser()
    s.add_search(parser.add_subparsers())
    args = parser.parse_args(
        [
            "search",
            "--data",
            str(tmp_path / "train"),
            "--val-data",
            str(tmp_path / "dev"),
            "--test-data",
            str(tmp_path / "test"),
            "--output",
            str(tmp_path / "out"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--model",
            str(tmp_path),
            "--screen-steps",
            "4",
            "--steps",
            "8",
            "--confirm-rates",
            "2",
        ]
    )
    if gain in ("too_easy", "small_gain"):
        args.min_dev_gain = 2
        assert s.search(args) == 0
        result = json.loads((args.output / "search.json").read_text())
        assert result["decision"] == "keep_stock" and not stages and result["winner"] is None
        if gain == "too_easy":
            assert result["stop_reason"] == "insufficient_headroom" and len(seen) == 1
        else:
            assert len(seen) == 7 and result["trials"][-1]["gained"] == 1
        return
    if gain == "grid":
        args.scan_layers = True
        args.confirm_without = "0"
        args.cache_dir.mkdir()
        binding = args.cache_dir / "binding.json"
        binding.write_text(json.dumps(dict(binding=dict(boundary_layer=36))))
        with pytest.raises(ValueError, match="Cache uses boundary 36"):
            s.search(args)
        assert not args.output.exists()
        args.cache_dir = tmp_path / "other-cache"
        assert s.search(args) == 0
        results = json.loads((args.output / "search.json").read_text())
        assert results["decision"] == "meets_target" and results["winner"] == "confirm-all"
        assert sessions[0] is sessions[1] and sessions[3] is not sessions[0]
        assert results["trials"][-1]["adapter"]["layers"] == [39]
        assert results["screen_leader"] == "screen-rate-8"
        assert results["development_recipe"]["layers"] == [39]
        assert results["development_recipe"]["rate"] == 0.0003
        assert results["development_recipe"]["sources"] == ["0", "1"]
        assert [d["included"] for d in results["contrasts"]] == [
            "screen-rate-8",
            "screen-rate-8",
            "confirm-all",
        ]
        assert len(results["trials"]) == results["max_trials"] == 14
        return
    if gain == "matched":
        args.min_test_gain = 2
        with pytest.raises(ValueError, match="Final thresholds"):
            s.search(args)
        args.min_test_gain = 1
        args.confirm_without = "missing"
        with pytest.raises(ValueError, match="existing group"):
            s.search(args)
        assert not args.output.exists()
        args.confirm_without = "0"
    if gain == "dev_only":
        args.test_data = None
    if gain == "stale_dev":
        with pytest.raises(ValueError, match="requested validation bank"):
            s.search(args)
        status = json.loads((args.output / "search.json").read_text())
        assert status["state"].startswith("Failed during screen-rate-1") and not stages
        return
    if gain == "stale":
        with pytest.raises(ValueError, match="requested test bank"):
            s.search(args)
        status = json.loads((args.output / "search.json").read_text())
        assert status["state"] == "Final check failed" and status["decision"] == "pending"
        assert "test" not in status
        return
    assert s.search(args) == 0
    report = json.loads((args.output / "search.json").read_text())
    assert "<script>" not in (args.output / "search.html").read_text()
    if gain == "dev_only":
        assert stages == ["verify"] and report["decision"] == "development_only"
        assert "Development only" in (args.output / "search.html").read_text()
        # A delayed final check must verify the same adapter without another training trial.
        training_calls = len(seen)
        args.test_data = tmp_path / "test"
        assert s.search(args, finish_only=True) == 0
        final = json.loads((args.output / "search.json").read_text())
        assert final["decision"] == "meets_target" and final["winner"] == report["winner"]
        assert stages == ["verify", "verify", "eval"] and len(seen) == training_calls
        with pytest.raises(ValueError, match="development winner"):
            s.search(args, finish_only=True)
        return
    if gain == "tie":
        assert report["winner"] and report["decision"] == "keep_stock"
        assert "Keep stock · final target missed" in (args.output / "search.html").read_text()
        return
    assert report["decision"] == ("meets_target" if gain in (True, "matched") else "keep_stock")
    if gain == "perfect_stock":
        assert seen == ["screen-rate-1"] and stages == []
        assert report["state"] == "Complete" and report["winner"] is None
        assert report["stop_reason"] == "perfect_stock" and "test" not in report
        assert not (args.output / "test.jsonl").exists()
        return
    if gain == "matched":
        assert len(seen) == 8 and seen[-1] == "confirm-subset"
        assert report["trials"][-1]["omit"] == "0"
        assert report["contrasts"][-1]["included"] == "confirm-all"
        assert report["winner"] == "confirm-all"
    else:
        assert len(seen) == 7 and seen[-1] == "confirm-all-2"
    if gain:
        assert stages == ["verify", "eval"] and report["test"]["after"] == 1
        args.output = tmp_path / "again"
        with pytest.raises(ValueError, match="untouched"):
            s.search(args)
        # Even switching to a brand-new cache directory in the same workspace parent cannot re-burn holdout!
        args.cache_dir = tmp_path / "fresh-cache"
        args.output = tmp_path / "again-2"
        with pytest.raises(ValueError, match="untouched"):
            s.search(args)
    else:
        assert not stages and report["winner"] is None and "test" not in report


def test_structured_scorers_slices_and_diagnosis():
    from layerstream.search import diagnose_trial, score_pairs, validate_references

    base = [
        dict(prompt="p1", expected='{"a":1,"b":true}', output='{"a":1,"b":1}', truncated=False),
        dict(prompt="p2", expected='{"a":2,"b":false}', output='{"b":false,"a":2}', truncated=False),
    ]
    adapted = [
        dict(prompt="p1", expected='{"a":1,"b":true}', output='{ "b": true, "a": 1 }', truncated=False),
        dict(prompt="p2", expected='{"a":2,"b":false}', output='```json\n{"a":2,"b":false}\n```', truncated=False),
    ]
    meta = [dict(use_case="billing"), dict(use_case="routing")]
    res = score_pairs(base, adapted, score_mode="json", meta_rows=meta)
    assert res["before"] == 1 and res["after"] == 1 and res["wins"] == 1 and res["regressions"] == 1
    assert res["slices"]["billing"] == dict(total=1, before=0, after=1, wins=1, regressions=0)
    assert res["slices"]["routing"] == dict(total=1, before=1, after=0, wins=0, regressions=1)

    diag = diagnose_trial(
        dict(name="confirm-all", slices=res["slices"], paired_two_sided_p=res["paired_two_sided_p"]),
        res["answers"],
        score_mode="json",
        effects={"bad_src": -2, "good_src": 1},
    )
    assert diag["failure_counts"]["format_wrapper_noise"] == 1
    assert diag["regressed_slices"] == ["routing"]
    actions = {x["action"] for x in diag["next_actions"]}
    assert {"tighten_format_contract", "reduce_churn", "inspect_or_exclude_source"} <= actions

    # Tool-call, label, number, and regex modes
    from layerstream.search import normalize_number

    assert normalize_number("1e-12") != normalize_number("0")
    assert normalize_number("2") == normalize_number("2.00") == 2.0
    tc_base = [dict(prompt="q", expected='dispatch(101, queue="PAY", urgent=True)', output="none", truncated=False)]
    tc_good = [dict(prompt="q", expected='dispatch(101, queue="PAY", urgent=True)', output="dispatch(101, urgent=True, queue='PAY')", truncated=False)]
    tc_bad_bool = [dict(prompt="q", expected='dispatch(101, queue="PAY", urgent=True)', output="dispatch(101, urgent=1, queue='PAY')", truncated=False)]
    assert score_pairs(tc_base, tc_good, score_mode="tool-call")["after"] == 1
    assert score_pairs(tc_base, tc_bad_bool, score_mode="tool-call")["after"] == 0
    validate_references("regex", [{"completion": "A"}], [{"completion": r"^A|B$"}])
    with pytest.raises(ValueError, match="regex"):
        validate_references("regex", [], [{"completion": "[bad"}])


def test_stratified_draft_and_byte_fallback_rejection(tmp_path, monkeypatch):
    import layerstream.search as s
    from layerstream.data import SimpleTokenizerAdapter, _ByteFallbackTokenizer

    pool = (
        [dict(prompt=f"maj_{i}", completion="COMMON", source="A") for i in range(40)]
        + [dict(prompt=f"min1_{i}", completion="RARE_1", source="A") for i in range(3)]
        + [dict(prompt=f"min2_{i}", completion="RARE_2", source="B") for i in range(3)]
    )
    labels = [r["source"] for r in pool]
    picked = draft(pool, labels, 12, 42)
    picked_classes = {pool[i]["completion"] for i in picked}
    assert picked_classes == {"COMMON", "RARE_1", "RARE_2"}

    # Byte-fallback tokenizer must be rejected unconditionally in search.py!
    spec = SimpleNamespace(
        model_type="qwen4", native_quant="stq_4", vocab_size=512, num_layers=40, min_safe_boundary=0
    )
    monkeypatch.setattr(s, "resolve_model_spec", lambda *_: spec)
    monkeypatch.setattr("layerstream.qwen_pack.check_bf16", lambda *_: {})
    monkeypatch.setattr(
        SimpleTokenizerAdapter,
        "load",
        lambda *_: SimpleTokenizerAdapter(_ByteFallbackTokenizer(512)),
    )
    s.dump_rows(tmp_path / "tr", [dict(prompt="p1", completion="a"), dict(prompt="p2", completion="b")])
    s.dump_rows(tmp_path / "va", [dict(prompt="v1", completion="a")])
    parser = argparse.ArgumentParser()
    s.add_search(parser.add_subparsers())
    a = parser.parse_args(
        [
            "search",
            "--model",
            str(tmp_path),
            "--data",
            str(tmp_path / "tr"),
            "--val-data",
            str(tmp_path / "va"),
            "--output",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(ValueError, match="local tokenizer"):
        s.search(a)
