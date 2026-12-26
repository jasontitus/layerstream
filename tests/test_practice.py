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


def test_runconfig_unknown_keys_and_cli_config_override_precedence(tmp_path):
    from layerstream.config import RunConfig, resolve_model_spec

    # 1. Typos in RunConfig JSON/YAML must fail closed instead of silently using defaults!
    with pytest.raises(ValueError, match="Unknown RunConfig field"):
        RunConfig.from_dict({"model": "m", "data": "d", "output_dir": "o", "lr": 999, "rank": 64})
    with pytest.raises(ValueError, match="cache.bad_opt"):
        RunConfig.from_dict({"model": "m", "data": "d", "output_dir": "o", "cache": {"bad_opt": 1}})
    with pytest.raises(ValueError, match="eval.bad_eval"):
        RunConfig.from_dict({"model": "m", "data": "d", "output_dir": "o", "eval": {"bad_eval": 1}})

    # 2. Explicit CLI flags must override --config values while omitted flags preserve --config!
    base = RunConfig(
        model="base-model",
        data="orig.jsonl",
        output_dir="runs/orig",
        val_data="val.jsonl",
        backend="torch",
        steps=250,
        learning_rate=3e-4,
        lora_rank=32,
        lora_alpha=64.0,
        batch_size=2,
        grad_accum_steps=8,
        max_seq_len=2048,
        save_every_steps=50,
    )
    cfg_file = base.save(tmp_path / "base.json")
    parser = build_parser()
    overridden = _build_run_config_from_args(
        parser.parse_args(
            [
                "train",
                "--config",
                str(cfg_file),
                "--output",
                "runs/trial2",
                "--lr",
                "5e-4",
                "--steps",
                "20",
                "--lora-rank",
                "4",
                "--data",
                "new_train.jsonl",
            ]
        )
    )
    assert overridden.output_dir == "runs/trial2"
    assert overridden.learning_rate == pytest.approx(5e-4)
    assert overridden.steps == 20
    assert overridden.lora_rank == 4
    assert overridden.data == "new_train.jsonl"
    # Omitted flags preserved from base.json!
    assert overridden.backend == "torch"
    assert overridden.lora_alpha == 64.0
    assert overridden.batch_size == 2
    assert overridden.grad_accum_steps == 8
    assert overridden.max_seq_len == 2048
    assert overridden.save_every_steps == 50
    assert overridden.val_data == "val.jsonl"

    # 3. Unknown HF repo ID estimates realistic size/family and sets resolved=False
    spec72 = resolve_model_spec("Qwen/Qwen2.5-72B-Instruct")
    assert not spec72.resolved and spec72.model_type == "qwen2" and spec72.total_params_b == 72.0


def test_plan_exit_code_and_eval_guards(tmp_path, monkeypatch, capsys):
    from layerstream import cli, evaluator
    from layerstream.config import RunConfig

    # 1. Blocked local directory plan exits 2 even WITHOUT --strict!
    empty_model = tmp_path / "empty_model"
    empty_model.mkdir()
    assert cli.main(["plan", "--model", str(empty_model), "--json"]) == 2
    capsys.readouterr()

    # 2. Builtin eval without eval_report.json or export_manifest.json or exported_adapters fails closed!
    run_dir = tmp_path / "incomplete_run"
    run_dir.mkdir()
    RunConfig(model="m", data="d.jsonl", output_dir=str(run_dir)).save(run_dir / "run_config.json")
    with pytest.raises(ValueError, match="Missing eval_report.json"):
        cli.main(["eval", str(run_dir), "--engine", "builtin"])
    (run_dir / "eval_report.json").write_text(json.dumps({"builtin": {"nll": 1.0}}))
    with pytest.raises(ValueError, match="Missing export_manifest.json"):
        cli.main(["eval", str(run_dir), "--engine", "builtin"])
    (run_dir / "export_manifest.json").write_text(json.dumps({"sha256": {"digest": "abc"}}))
    with pytest.raises(ValueError, match="Exported adapter directory is missing"):
        cli.main(["eval", str(run_dir), "--engine", "builtin"])

    # 3. Stale eval_report.json (missing rep_sealed or mismatched export sha256) fails closed!
    (run_dir / "exported_adapters").mkdir()
    with pytest.raises(ValueError, match="does not match export_manifest.json"):
        cli.main(["eval", str(run_dir), "--engine", "builtin"])
    (run_dir / "export_manifest.json").write_text(json.dumps({"sha256": {"files": {"a": "1"}}}))
    (run_dir / "eval_report.json").write_text(json.dumps({"exports": {"sha256": {"files": {"a": "2"}}}}))
    with pytest.raises(ValueError, match="does not match export_manifest.json"):
        cli.main(["eval", str(run_dir), "--engine", "builtin"])

    # 3b. IPv4-mapped IPv6 loopback/LAN allowed; IPv4-mapped public IP rejected!
    evaluator._validate_endpoint_url("http://[::ffff:127.0.0.1]:8000/v1")
    evaluator._validate_endpoint_url("http://[::ffff:192.168.1.20]:8000/v1")
    with pytest.raises(ValueError, match="Zero-Spend Local-First"):
        evaluator._validate_endpoint_url("http://[::ffff:8.8.8.8]:8000/v1")

    # 4. External paid cloud URL fails closed unless --allow-paid-cloud is explicitly set!
    prompts_file = tmp_path / "bank50.jsonl"
    prompts_file.write_text(
        "".join(json.dumps({"prompt": f"q{i}", "answer": '{"ok":true}'}) + "\n" for i in range(50))
    )
    with pytest.raises(ValueError, match="Zero-Spend Local-First"):
        cli.main(
            [
                "eval",
                str(run_dir),
                "--engine",
                "openai_http",
                "--server-url",
                "https://api.deepinfra.com/v1/openai",
                "--server-model",
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "--prompts",
                str(prompts_file),
            ]
        )

    # 5. Local HTTP eval runs all 50 (>32) prompts by default and supports --limit and --score json!
    monkeypatch.setattr(
        evaluator,
        "_query_openai_endpoint",
        lambda url, model, prompt, **kw: {
            "text": '{ "ok": true }',
            "reported_model": model,
            "completion_tokens": 5,
            "elapsed_sec": 0.01,
            "tok_per_sec": 500.0,
            "finish_reason": "stop",
        },
    )
    assert (
        cli.main(
            [
                "eval",
                str(run_dir),
                "--engine",
                "vllm",
                "--server-url",
                "http://127.0.0.1:8000/v1",
                "--server-model",
                "tuned",
                "--prompts",
                str(prompts_file),
                "--score",
                "json",
            ]
        )
        == 0
    )
    res50 = json.loads(capsys.readouterr().out)
    assert res50["num_evaluated"] == 50 and res50["exact"] == 50 and res50["score_mode"] == "json"

    assert (
        cli.main(
            [
                "eval",
                str(run_dir),
                "--engine",
                "vllm",
                "--server-url",
                "http://127.0.0.1:8000/v1",
                "--server-model",
                "tuned",
                "--prompts",
                str(prompts_file),
                "--limit",
                "40",
                "--score",
                "json",
            ]
        )
        == 0
    )
    res40 = json.loads(capsys.readouterr().out)
    assert res40["num_evaluated"] == 40 and res40["exact"] == 40
