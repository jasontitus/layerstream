"""Exercise experiment planning, dispatch and reports without starting a trainer."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from layerstream import datasets
from layerstream import experiments as xp
from layerstream.config import CacheConfig, RunConfig
from layerstream.data import SimpleTokenizerAdapter
from layerstream.supervisor import JobSupervisor


def _version(root, name, prompt="Edited", answer="before"):
    rows = [
        dict(prompt=prompt, completion=answer, split="train"),
        dict(prompt="Shared", completion="keep", split="train"),
        dict(prompt="Held out", completion="check", split="val"),
        dict(prompt="Unseen", completion="blind", split="test"),
    ]
    return datasets.review(root, dict(name=name, rows=rows), True)["version"]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    sup = JobSupervisor(tmp_path)
    run = sup.runs_root / "original"
    run.mkdir()
    cfg = RunConfig(
        model=str(tmp_path),
        data="example.jsonl",
        output_dir=str(run),
        backend="mlx",
        quant_mode="stq_4",
        phone_gradient=True,
        tracker="wandb",
        boundary_layer=2,
        cache=CacheConfig(cache_dir=str(tmp_path / "cache"), cache_dtype="bf16"),
    )
    cfg.eval.engine = "custom_cmd"
    cfg.eval.custom_command = "must never run"
    cfg.save(run / "run_config.json")
    (run / "status.json").write_text('{"state":"completed"}')
    a, b = _version(tmp_path, "a"), _version(tmp_path, "b", answer="after")
    tok = SimpleTokenizerAdapter.load(tmp_path)
    monkeypatch.setattr(xp, "_ByteFallbackTokenizer", type("NoFallback", (), {}))
    monkeypatch.setattr(xp, "resolve_model_spec", lambda _: SimpleNamespace(vocab_size=1024))
    monkeypatch.setattr(SimpleTokenizerAdapter, "load", staticmethod(lambda *args: tok))
    entries = {
        key: dict(length=40, quant_meta=dict(mode="bf16"))
        for v in [a, b]
        for part in xp._collection(tmp_path, v, tok, 128, {}).values()
        for key, *_ in part
    }
    monkeypatch.setattr(xp, "_inventory", lambda cfg: entries)
    monkeypatch.setattr(xp, "_activate", lambda *_: None)
    monkeypatch.setattr(sup, "start", lambda *a, **k: pytest.fail("unexpected dispatch"))
    body = dict(
        template="runs/original",
        weights={a: 1, b: 1},
        bank=a,
        comparison="versions",
        mode="changed",
        steps=1,
    )
    return sup, body, entries


def test_selection_and_budget(setup):
    sup, body, _ = setup
    assert xp._allocate({"a": 1, "b": 3}, 8) == {"a": 2, "b": 6}
    with pytest.raises(ValueError, match="Increase steps"):
        xp._allocate({"a": 1, "b": 3}, 1)
    assert xp._sample(["x", "y"], 3, 123, {"x"}) == ["y", "x", "y"]
    p, files = xp._plan(sup, dict(body, rates=[1e-4, 2e-4], ranks=[4, 8], seeds=[1, 2]))
    assert p["updates"] == 16 and p["needed"] == p["cached"] == 3
    assert all(d["changed"] == 1 for d in p["draws"])
    assert "before" in files["draw-0.jsonl"] and "after" in files["draw-1.jsonl"]
    assert "Unseen" not in files["val.jsonl"] + files["union.jsonl"]
    assert "Held out" not in files["union.jsonl"]
    assert p["config"]["phone_gradient"] is False and p["config"]["tracker"] == "jsonl"
    assert p["config"]["eval"]["custom_command"] is None
    with pytest.raises(ValueError, match="budget"):
        xp.handle(sup, "launch", dict(body, budget=1))
    with pytest.raises(ValueError, match="Preview again"):
        xp.handle(sup, "launch", dict(body, signature="old"))


def test_ablation_and_overlap(setup):
    sup, body, _ = setup
    controls = dict(body, comparison="ablation", mode="full")
    with pytest.raises(ValueError, match="Different answers"):
        xp._plan(sup, controls)
    other = _version(sup.workspace_dir, "other", prompt="Different")
    controls["weights"] = {body["bank"]: 3, other: 1}
    p, _ = xp._plan(sup, controls)
    assert p["steps"] == 8 and p["updates"] == 24
    assert [d["unique"] for d in p["draws"]] == [3, 2, 2]
    with pytest.raises(ValueError, match="early stopping"):
        xp._plan(sup, dict(controls, patience=1))
    rows = [
        dict(prompt="Held out", completion="oops", split="train"),
        dict(prompt="Other", completion="other", split="val"),
        dict(prompt="Another", completion="another", split="test"),
    ]
    leaked = datasets.review(sup.workspace_dir, dict(name="leak", rows=rows), True)["version"]
    with pytest.raises(ValueError, match="crosses"):
        xp._plan(sup, dict(controls, weights={body["bank"]: 1, leaked: 1}))


def _workers(monkeypatch):
    pool = [dict(name="local", hardware=dict(accelerator_free_gb=12))]
    monkeypatch.setattr(xp, "_workers", lambda _: pool)
    monkeypatch.setattr(xp.nodes, "check_capacity", lambda *_: None)


def test_missing_cache_requires_explicit_production(setup, monkeypatch):
    sup, body, inventory = setup
    inventory.clear()
    body["signature"] = xp.handle(sup, "preview", body)["signature"]
    with pytest.raises(ValueError, match="missing"):
        xp.handle(sup, "launch", body)
    _workers(monkeypatch)
    monkeypatch.setattr(sup, "start", lambda cfg: cfg)
    cfg = xp.handle(sup, "prepare", body)
    assert cfg.cache_only and not cfg.require_cache and not cfg.phone_gradient
    assert len(Path(cfg.data).read_text().splitlines()) == 2
    assert xp.handle(sup, "list", {}) == []


def test_queue_and_coverage(setup, monkeypatch):
    sup, body, _ = setup
    _workers(monkeypatch)
    body["signature"] = xp.handle(sup, "preview", body)["signature"]
    req = xp.handle(sup, "launch", body)
    folder = xp._directory(sup, req["id"])
    xp.handle(sup, "pause", req)
    assert not xp._tick(sup, folder)
    xp.handle(sup, "resume", req)
    started = []

    def simulate(cfg, node):
        assert node == "local" and cfg.require_cache and not cfg.cache_only
        assert xp.warm.compatible(cfg)
        run = Path(cfg.output_dir)
        run.mkdir()
        cfg.save(run / "run_config.json")
        (run / "status.json").write_text('{"state":"completed","step":1}')
        (run / "questions.json").write_text('{"id":"same"}')
        keys = json.loads(Path(cfg.data + ".keys").read_text())
        nll = 1.0 if started else 1.2
        (run / "events.jsonl").write_text(
            datasets.encode(
                [
                    dict(event="train_step", row_ids=keys),
                    dict(
                        event="validation", step=1, nll=nll, questions=[dict(nll=nll, exact=False)]
                    ),
                ]
            )
        )
        started.append(run)

    monkeypatch.setattr(sup, "start", simulate)
    assert xp._tick(sup, folder)
    assert xp._tick(sup, folder)
    assert not xp._tick(sup, folder)
    assert len(started) == 2
    report = xp.handle(sup, "report", req)
    assert report["comparisons"][0]["delta"] == [-0.2]
    assert report["trials"][0]["used"] == 1
    rows = xp.handle(sup, "coverage", dict(req, index=0))["rows"]
    assert rows[0]["used"] == rows[0]["planned"] == 1
    for override in [
        dict(state="stopped"),
        dict(early_stopped=True),
        dict(evaluated=0),
        dict(seed=2),
        dict(bank_id="other"),
    ]:
        candidate = dict(report["trials"][1], **override)
        assert not xp._comparisons(dict(report, trials=[report["trials"][0], candidate]))


def test_tampering_and_retry(setup, monkeypatch):
    sup, body, _ = setup
    _workers(monkeypatch)
    req = xp.handle(
        sup, "launch", dict(body, signature=xp.handle(sup, "preview", body)["signature"])
    )
    folder = xp._directory(sup, req["id"])

    def fail(cfg, node):
        raise ValueError("no capacity")

    monkeypatch.setattr(sup, "start", fail)
    xp._tick(sup, folder)
    assert xp._read(folder)["trials"][0]["state"] == "failed"
    xp.handle(sup, "retry", dict(req, index=0))
    (folder / "draw-0.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Draw file changed"):
        xp._tick(sup, folder)
    xp.handle(sup, "cancel", req)
    assert all(t["state"] == "cancelled" for t in xp._read(folder)["trials"])


def _observed_plan(setup, identifier, deltas):
    sup, body, _ = setup
    plan, _ = xp._plan(sup, dict(body, seeds=list(deltas), rates=[0.001, 0.002]))
    plan.update(id=identifier, created=123, paused=True, waiting="")
    for t in plan["trials"]:
        # Average both variants. The first improves while the second regresses.
        variant = -0.4 if t["label"] == plan["trials"][0]["label"] else 0.4
        nll = 2 + (deltas[t["seed"]] + variant if t["rate"] == 0.002 else 0)
        t.update(
            state="completed",
            step=1,
            evaluated=1,
            exposures=1,
            used=t["coverage"],
            nll=nll,
            bank_id="validation",
            questions=[dict(nll=nll, exact=False)],
        )
    return plan


def test_adaptive_recommendation_uses_paired_history_and_preview(setup):
    sup, _, _ = setup
    selected = _observed_plan(setup, "a" * 16, {43: -0.10})
    earlier = _observed_plan(setup, "b" * 16, {41: -0.11, 42: -0.09, 43: 2.0})
    for plan in [selected, earlier]:
        folder = xp._directory(sup, plan["id"])
        folder.mkdir(parents=True)
        xp._save(folder, plan)
    before = xp.handle(sup, "list", {})
    rec = xp.handle(sup, "recommend", dict(id=selected["id"], budget=4))
    assert rec["comparisons"][0]["paired"] == 3
    assert rec["comparisons"][0]["difference"] == pytest.approx(-0.1)
    assert rec["comparisons"][0]["stderr"] == pytest.approx(0.01 / 3**0.5)
    assert rec["leader"]["rate"] == 0.002 and rec["challenger"]["rate"] == 0.004
    assert rec["settings"]["seeds"] == [44]
    preview = xp.handle(sup, "preview", rec["settings"])
    assert preview["updates"] == rec["updates"] == 4
    assert before == xp.handle(sup, "list", {})
    with pytest.raises(ValueError, match="source setup"):
        xp.handle(sup, "preview", dict(rec["settings"], mode="representative"))
    with pytest.raises(ValueError, match="Preview again"):
        xp.handle(sup, "launch", rec["settings"])


def test_adaptive_uncertainty_and_budget(setup):
    plan = _observed_plan(setup, "c" * 16, {1: -0.5})
    rec = xp._recommend(plan, [], 100)
    assert rec["leader"] == rec["reference"]
    assert rec["comparisons"][0]["stderr"] is None
    assert rec["settings"]["seeds"] == [2, 3]
    assert rec["settings"]["rates"] == [0.001, 0.002]
    with pytest.raises(ValueError, match="at least 4"):
        xp._recommend(plan, [], 3)
    noisy = _observed_plan(setup, "d" * 16, {2: -0.1, 3: 0.5})
    repeat = xp._recommend(plan, [noisy], 8)
    assert repeat["comparisons"][0]["decision"] == "repeat"
    assert repeat["settings"]["seeds"] == [4, 5]
    assert xp._probe((8, 0.001), {(8, 0.0005), (8, 0.001), (8, 0.002)}) == (4, 0.001)


def test_adaptive_excludes_contaminated_and_incomplete_pairs(setup):
    plan = _observed_plan(setup, "e" * 16, {8: 0.1})
    different = _observed_plan(setup, "f" * 16, {4: -0.5, 5: -0.5})
    different["files"]["val.jsonl"] = "different"
    for invalid in [
        dict(early_stopped=True),
        dict(nll=None),
        dict(used=0),
        dict(bank_id="other"),
        dict(exposures=2),
        dict(state="failed"),
        dict(evaluated=0),
    ]:
        plan["trials"][-1].update(invalid)
        rec = xp._recommend(plan, [different], 4)
        assert rec["comparisons"] == [] and rec["sources"] == [plan["id"]]
        plan = _observed_plan(setup, "e" * 16, {8: 0.1})
    plan["trials"][0]["state"] = "assigned"
    with pytest.raises(ValueError, match="Finish"):
        xp._recommend(plan, [], 4)


def test_variant_ranking_and_nll_generation_disagreement(setup):
    sup, _, _ = setup
    plan = _observed_plan(setup, "9" * 16, {10: -0.1, 11: -0.1})
    # Attach generated answers where variant 1 improves NLL (-0.8 vs control? wait: check delta)
    # In _observed_plan, at rate=0.002 trial[0] (control) has nll = 2 + (-0.1 - 0.4) = 1.5,
    # while second variant has nll = 2 + (-0.1 + 0.4) = 2.3 (+0.8 worse NLL than control!).
    for t in plan["trials"]:
        is_ctl = t["label"] == plan["trials"][0]["label"]
        t["exact"] = 1 if is_ctl else 0
        t["answers"] = [
            dict(
                expected="yes",
                adapter_output="no" if is_ctl else "yes",
                adapter_truncated=False,
            )
        ]
    folder = xp._directory(sup, plan["id"])
    folder.mkdir(parents=True)
    xp._save(folder, plan)
    rep = xp.handle(sup, "report", dict(id=plan["id"]))
    vr = rep["variant_ranking"]
    assert len(vr) == 2 and vr[0]["is_control"] and vr[1]["mean_nll_delta"] > 0
    # Variant 2 had worse NLL (+0.8) than control yet higher generated exact match (+1) -> disagreement flagged!
    assert any(c.get("nll_generation_disagreement") for c in rep["comparisons"])
    rec = xp.handle(sup, "recommend", dict(id=plan["id"], budget=4))
    assert rec["variant_ranking"] == vr
