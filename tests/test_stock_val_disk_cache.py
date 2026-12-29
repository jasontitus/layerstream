"""Exercise the stock validation journal with isolated and real backend round trips."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from layerstream import trainer, verify
from layerstream.attribution import _trace
from layerstream.config import CacheConfig, ModelSpec, RunConfig
from layerstream.data import PreparedDataset, TokenizedExample

VALIDATION_KEY = "ab" * 32
STOCK = {
    "nll": 2.0,
    "perplexity": 7.3891,
    "adapter_enabled": False,
    "loop_depth": 1,
    "questions": [{"nll": 2.0, "exact": False}],
}
TUNED = {"nll": 1.0, "perplexity": 2.7183, "questions": [{"nll": 1.0, "exact": True}]}


@pytest.fixture
def stock_run(tmp_path, monkeypatch):
    def row(prompt, token):
        return TokenizedExample(
            prompt, str(token) * 64, prompt, [0, token], [-100, token], prompt, "answer"
        )

    dataset = PreparedDataset([row("training", 1)], [row("validation", 2)], 0, "sft")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    model = str(tmp_path / "unused-model")
    spec = ModelSpec(model, num_layers=2, hidden_size=4, vocab_size=4)
    hardware = SimpleNamespace(host_ram_total_gb=16, unified_memory=False, to_dict=dict)
    plan = SimpleNamespace(freeze_readout_layers=0, notes=[], to_dict=dict)
    evaluate_nll = Mock(return_value=STOCK)
    backend = SimpleNamespace(
        name="stub",
        spec=spec,
        streamer=SimpleNamespace(model_dir=tmp_path, weight_map={}, identity_sha256=lambda _: "model-sha"),
        checkpoint_geometry=dict,
        scoring_fingerprint=lambda cfg: {"compute_dtype": "bf16"},
        precache_prefix=lambda *args, **kwargs: {},
        setup_suffix=lambda *_: {},
        evaluate_nll=evaluate_nll,
        train_step=lambda *args, **kwargs: dict(
            supervised_tokens=1, loss=1.0, grad_norm=1.0, lr=0.1
        ),
        save_checkpoint=lambda *_: None,
        export_adapters=lambda *_: {},
    )
    monkeypatch.setattr(trainer, "create_backend", lambda *args, **kwargs: backend)
    monkeypatch.setattr(trainer, "detect_hardware", lambda _: hardware)
    monkeypatch.setattr(trainer, "resolve_model_spec", lambda _: spec)
    monkeypatch.setattr(trainer.SimpleTokenizerAdapter, "load",
                        lambda *args, **kwargs: SimpleNamespace(impl=None, eos_ids=(2,), bos_token_id=1))
    monkeypatch.setattr(trainer, "prepare_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(trainer.LayerStreamTrainer, "compute_plan", lambda *_: plan)
    monkeypatch.setattr(trainer, "_collect_provenance", lambda *_: {"rows_digest_sha256": "rows"})
    monkeypatch.setattr(trainer, "Sampler", lambda _: nullcontext(SimpleNamespace()))
    monkeypatch.setattr(trainer, "_validation_key", lambda *_: VALIDATION_KEY)
    monkeypatch.setattr(trainer, "run_builtin_evaluation", lambda *args, **kwargs: {})
    monkeypatch.setattr(verify, "seal_export", lambda *args, **kwargs: None)

    def run(name, *, train_step=False):
        config = RunConfig(
            model=model,
            data=str(tmp_path / "unused-data.jsonl"),
            output_dir=str(tmp_path / name),
            boundary_layer=1,
            pin_suffix_layers=1,
            quant_mode="bf16",
            steps=1,
            grad_accum_steps=1,
            cache=CacheConfig(cache_dir=str(cache_dir), stem_ram_cache_gb=0),
        )
        job = trainer.LayerStreamTrainer(config)
        assert job.resident is None
        if not train_step:
            # Isolate the baseline: final-step adapter validation also calls evaluate_nll.
            job.config.steps = 0
        job.run()
        return job.out_dir

    return run, evaluate_nll, cache_dir / f"stock_val_{VALIDATION_KEY[:24]}_sft_q1.json"


def _events(run_dir, kind):
    return [
        event
        for line in (run_dir / "events.jsonl").read_text().splitlines()
        if (event := json.loads(line))["event"] == kind
    ]


def test_production_stock_key_and_read_only_generation_replay(tmp_path):
    pytest.importorskip("mlx.core")
    from dataclasses import replace
    from test_eigen_swa_and_teleport import _write_tiny_qwen2_checkpoint
    from layerstream.config import EvalConfig
    from layerstream.datasets import METRICS

    model, shared = tmp_path / "model", tmp_path / "cache"
    _write_tiny_qwen2_checkpoint(model)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text(json.dumps(dict(prompt="training", completion="yes")))
    val.write_text(json.dumps(dict(prompt="question", completion="answer")))
    cfg = RunConfig(str(model), str(train), str(tmp_path / "cold"), backend="mlx",
                    val_data=str(val), boundary_layer=2, pin_suffix_layers=2, quant_mode="bf16",
                    eval=EvalConfig(max_new_tokens=2), max_seq_len=64, steps=1, grad_accum_steps=1,
                    lora_rank=4, cache=CacheConfig(cache_dir=str(shared), stem_ram_cache_gb=0))
    trainer.LayerStreamTrainer(cfg).run()
    cold, warm = tmp_path / "cold", tmp_path / "warm"
    state = json.loads((cold / "checkpoints/step-000001/state.json").read_text())
    assert state["structural_signature"]["scoring"]["precision_sha256"]
    key = state["validation_key"]
    receipt = json.loads((shared / f"stock_val_{key[:24]}_sft_q1.json").read_text())
    assert receipt["validation_key"] == key and receipt["data"]["validation_version"] == 3
    row, = receipt["data"]["questions"]
    assert row.keys() >= set(METRICS) and "example_id" not in row
    assert row["row_key"] == json.loads((cold / "questions.json").read_text())["rows"][0]["id"]

    def snapshot():
        return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                for p in shared.rglob("*")}

    before = snapshot()
    val.write_text(json.dumps(dict(prompt="x" * 80, completion="skip")) + "\n" + val.read_text())
    replay = replace(cfg, output_dir=str(warm), require_cache=True,
                     eval=replace(cfg.eval, generate_bank=True, compare_generations=True))
    result = trainer.LayerStreamTrainer(replay).run()
    reused, = _events(warm, "stock_validation_reused")
    assert (reused["key"], reused["source"]) == (key, "disk")
    baseline = _events(warm, "validation")[0]["questions"][0]
    assert baseline["example_id"] == "val_1"
    assert all(baseline[k] == row[k] for k in METRICS)
    report = result["eval_report"]["builtin"]
    assert report["generation"]["bytes_written"] > 0 and report["comparisons"][0]["base_tokens"] > 0
    assert list((warm / "generation-v1").glob("*.bin"))
    assert snapshot() == before and not (shared / "generation-v1").exists()


def test_stock_baseline_is_persisted_and_reused_without_evaluating(stock_run):
    run, evaluate_nll, cache_file = stock_run
    run("cold")
    evaluate_nll.assert_called_once()
    assert evaluate_nll.call_args.kwargs["adapter_enabled"] is False
    assert evaluate_nll.call_args.kwargs["loop_depth"] == 1
    assert json.loads(cache_file.read_text()) == {"validation_key": VALIDATION_KEY, "data": STOCK}

    evaluate_nll.reset_mock()
    evaluate_nll.side_effect = AssertionError("disk hit must not evaluate the baseline")
    warm = run("warm")
    evaluate_nll.assert_not_called()
    (reused,) = _events(warm, "stock_validation_reused")
    assert (reused["key"], reused["source"]) == (VALIDATION_KEY, "disk")


def test_disk_baseline_emits_step_zero_for_attribution(stock_run):
    run, evaluate_nll, cache_file = stock_run
    cache_file.write_text(json.dumps({"validation_key": VALIDATION_KEY, "data": STOCK}))
    evaluate_nll.return_value = TUNED

    warm = run("warm", train_step=True)
    evaluate_nll.assert_called_once()
    assert evaluate_nll.call_args.kwargs["adapter_enabled"] is True
    baseline, updated = _events(warm, "validation")
    assert baseline["step"] == 0 and baseline["stock_t1"] is True
    assert updated["step"] == 1
    assert _trace(warm)["scores"] == {0: STOCK["questions"], 1: TUNED["questions"]}


@pytest.mark.parametrize("invalid", ["mismatched-key", "missing-questions"])
def test_invalid_disk_baseline_is_recomputed(stock_run, invalid):
    run, evaluate_nll, cache_file = stock_run
    key, data = VALIDATION_KEY, {**STOCK, "nll": 9.0}
    if invalid == "mismatched-key":
        # The filename prefix still matches; the full key in the payload must be checked.
        key = key[:-1] + "0"
    else:
        del data["questions"]
    cache_file.write_text(json.dumps({"validation_key": key, "data": data}))

    rerun = run("rerun")
    evaluate_nll.assert_called_once()
    assert evaluate_nll.call_args.kwargs["track_questions"] is True
    assert not _events(rerun, "stock_validation_reused")
    assert json.loads(cache_file.read_text()) == {"validation_key": VALIDATION_KEY, "data": STOCK}


def test_validation_key_tracks_fast_kernel_env_flags(monkeypatch):
    def row(prompt, token):
        return TokenizedExample(
            prompt, str(token) * 64, prompt, [0, token], [-100, token], prompt, "answer"
        )

    cfg = RunConfig(model="m", data="d.jsonl", output_dir="out", quant_mode="bf16")
    rows = [row("v", 2)]
    binding = {"id": "b"}

    monkeypatch.setenv("LAYERSTREAM_STQ_FUSED", "0")
    monkeypatch.setenv("LAYERSTREAM_FAST_GDP", "0")
    k0 = trainer._validation_key(cfg, rows, binding, "mlx")

    monkeypatch.setenv("LAYERSTREAM_STQ_FUSED", "1")
    k1 = trainer._validation_key(cfg, rows, binding, "mlx")
    assert k1 != k0

    monkeypatch.setenv("LAYERSTREAM_FAST_GDP", "1")
    k2 = trainer._validation_key(cfg, rows, binding, "mlx")
    assert k2 != k1 and k2 != k0


def test_disk_baseline_hits_when_val_rows_exceed_32(tmp_path, monkeypatch):
    def row(prompt, token):
        return TokenizedExample(
            prompt, f"{token:02d}" * 32, prompt, [0, token], [-100, token], prompt, "answer"
        )

    val_rows = [row(f"val-{i}", i + 1) for i in range(35)]
    stock_32 = {
        "nll": 2.0,
        "perplexity": 7.3891,
        "adapter_enabled": False,
        "loop_depth": 1,
        "questions": [{"nll": 2.0, "exact": False} for _ in range(32)],
    }
    dataset = PreparedDataset([row("train", 99)], val_rows, 0, "sft")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cache_file = cache_dir / f"stock_val_{VALIDATION_KEY[:24]}_sft_q1.json"
    cache_file.write_text(json.dumps({"validation_key": VALIDATION_KEY, "data": stock_32}))

    model = str(tmp_path / "unused-model")
    spec = ModelSpec(model, num_layers=2, hidden_size=4, vocab_size=4)
    hardware = SimpleNamespace(host_ram_total_gb=16, unified_memory=False, to_dict=dict)
    plan = SimpleNamespace(freeze_readout_layers=0, notes=[], to_dict=dict)
    evaluate_nll = Mock(side_effect=AssertionError("disk hit must work for >32 val rows"))
    backend = SimpleNamespace(
        name="stub",
        spec=spec,
        streamer=SimpleNamespace(model_dir=tmp_path, weight_map={}, identity_sha256=lambda _: "model-sha"),
        checkpoint_geometry=dict,
        scoring_fingerprint=lambda cfg: {"compute_dtype": "bf16"},
        precache_prefix=lambda *args, **kwargs: {},
        setup_suffix=lambda *_: {},
        evaluate_nll=evaluate_nll,
        train_step=lambda *args, **kwargs: dict(supervised_tokens=1, loss=1.0, grad_norm=1.0, lr=0.1),
        save_checkpoint=lambda *_: None,
        export_adapters=lambda *_: {},
    )
    monkeypatch.setattr(trainer, "create_backend", lambda *args, **kwargs: backend)
    monkeypatch.setattr(trainer, "detect_hardware", lambda _: hardware)
    monkeypatch.setattr(trainer, "resolve_model_spec", lambda _: spec)
    monkeypatch.setattr(trainer.SimpleTokenizerAdapter, "load",
                        lambda *args, **kwargs: SimpleNamespace(impl=None, eos_ids=(2,), bos_token_id=1))
    monkeypatch.setattr(trainer, "prepare_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(trainer.LayerStreamTrainer, "compute_plan", lambda *_: plan)
    monkeypatch.setattr(trainer, "_collect_provenance", lambda *_: {"rows_digest_sha256": "rows"})
    monkeypatch.setattr(trainer, "Sampler", lambda _: nullcontext(SimpleNamespace()))
    monkeypatch.setattr(trainer, "_validation_key", lambda *_: VALIDATION_KEY)
    monkeypatch.setattr(trainer, "run_builtin_evaluation", lambda *args, **kwargs: {})
    monkeypatch.setattr(verify, "seal_export", lambda *args, **kwargs: None)

    config = RunConfig(
        model=model,
        data=str(tmp_path / "unused-data.jsonl"),
        output_dir=str(tmp_path / "warm35"),
        boundary_layer=1,
        pin_suffix_layers=1,
        quant_mode="bf16",
        steps=1,
        grad_accum_steps=1,
        cache=CacheConfig(cache_dir=str(cache_dir), stem_ram_cache_gb=0),
    )
    job = trainer.LayerStreamTrainer(config)
    job.config.steps = 0
    job.run()
    evaluate_nll.assert_not_called()
    (reused,) = _events(job.out_dir, "stock_validation_reused")
    assert reused["source"] == "disk"


def test_warmstart_shape_mismatch_raises(tmp_path, monkeypatch):
    def row(prompt, token):
        return TokenizedExample(
            prompt, str(token) * 64, prompt, [0, token], [-100, token], prompt, "answer"
        )

    dataset = PreparedDataset([row("training", 1)], [row("validation", 2)], 0, "sft")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    model = str(tmp_path / "unused-model")
    spec = ModelSpec(model, num_layers=2, hidden_size=4, vocab_size=4)
    hardware = SimpleNamespace(host_ram_total_gb=16, unified_memory=False, to_dict=dict)
    plan = SimpleNamespace(freeze_readout_layers=0, notes=[], to_dict=dict)
    backend = SimpleNamespace(
        name="stub",
        spec=spec,
        streamer=SimpleNamespace(model_dir=tmp_path, weight_map={}, identity_sha256=lambda _: "model-sha"),
        checkpoint_geometry=dict,
        scoring_fingerprint=lambda cfg: {"compute_dtype": "bf16"},
        precache_prefix=lambda *args, **kwargs: {},
        setup_suffix=lambda *_: {},
        warmstart_weights=lambda *_: {
            "copied": 2,
            "skipped_missing": 0,
            "skipped_shape_mismatch": ["layer.0: (4,2) vs (8,2)"],
        },
        evaluate_nll=Mock(return_value=STOCK),
        train_step=lambda *args, **kwargs: dict(supervised_tokens=1, loss=1.0, grad_norm=1.0, lr=0.1),
        save_checkpoint=lambda *_: None,
        export_adapters=lambda *_: {},
    )
    monkeypatch.setattr(trainer, "create_backend", lambda *args, **kwargs: backend)
    monkeypatch.setattr(trainer, "detect_hardware", lambda _: hardware)
    monkeypatch.setattr(trainer, "resolve_model_spec", lambda _: spec)
    monkeypatch.setattr(trainer.SimpleTokenizerAdapter, "load",
                        lambda *args, **kwargs: SimpleNamespace(impl=None, eos_ids=(2,), bos_token_id=1))
    monkeypatch.setattr(trainer, "prepare_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(trainer.LayerStreamTrainer, "compute_plan", lambda *_: plan)
    monkeypatch.setattr(trainer, "_collect_provenance", lambda *_: {"rows_digest_sha256": "rows"})
    monkeypatch.setattr(trainer, "Sampler", lambda _: nullcontext(SimpleNamespace()))
    monkeypatch.setattr(trainer, "_validation_key", lambda *_: VALIDATION_KEY)

    config = RunConfig(
        model=model,
        data=str(tmp_path / "unused-data.jsonl"),
        output_dir=str(tmp_path / "ws_bad"),
        boundary_layer=1,
        pin_suffix_layers=1,
        quant_mode="bf16",
        steps=1,
        grad_accum_steps=1,
        warmstart_from=str(tmp_path / "donor"),
        cache=CacheConfig(cache_dir=str(cache_dir), stem_ram_cache_gb=0),
    )
    monkeypatch.setattr(trainer, "reference_adapter_digest", lambda *args, **kwargs: "donor")
    with pytest.raises(ValueError, match="shape mismatches"):
        trainer.LayerStreamTrainer(config).run()
