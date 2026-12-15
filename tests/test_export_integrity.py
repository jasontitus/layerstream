"""CPU checks of the standard LoRA export contract, with no external models."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from layerstream import deployment, peft_check, verify
from layerstream.config import RunConfig


def write(path, value):
    path.write_text(json.dumps(value))


def make_run(tmp_path, *, sealed=True, zero=False, projection="self_attn.q_proj"):
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    if not (model / "config.json").exists():
        write(model / "config.json", {"model_type": "llama", "num_hidden_layers": 2})
    run = tmp_path / "run"
    run.mkdir()
    cfg = RunConfig(
        model=str(model),
        data="train",
        output_dir=str(run),
        backend="mlx",
        boundary_layer=1,
        lora_rank=2,
        lora_alpha=4,
        quant_mode="bf16",
    )
    cfg.save(run / "run_config.json")
    write(run / "status.json", dict(state="completed"))
    export = run / "exported_adapters"
    mlx, peft, sushi = [export / d for d in ("mlx_adapter", "peft", "sushi_adapter")]
    for f in (mlx, peft, sushi):
        f.mkdir(parents=True)
    write(
        mlx / "adapter_config.json",
        dict(
            fine_tune_type="lora",
            num_layers=1,
            lora_parameters=dict(rank=2, alpha=4, scale=2, keys=[projection]),
        ),
    )
    write(
        peft / "adapter_config.json",
        dict(
            peft_type="LORA",
            task_type="CAUSAL_LM",
            base_model_name_or_path=str(model),
            r=2,
            lora_alpha=4,
            target_modules=[projection],
            layers_to_transform=[1],
            bias="none",
        ),
    )
    write(
        sushi / "adapter_config.json",
        dict(
            format="layerstream-sushi-wide1",
            base_model=str(model),
            boundary_layer=1,
            rank=2,
            scale=2,
        ),
    )
    rng = np.random.default_rng(71)
    factors = {
        "a": rng.standard_normal((8, 2), dtype=np.float32),
        "b": rng.standard_normal((2, 8), dtype=np.float32) * int(not zero),
    }
    save_file(
        {f"model.layers.1.{projection}.lora_{k}": v for k, v in factors.items()},
        mlx / "adapters.safetensors",
    )
    save_file(
        {
            f"base_model.model.model.layers.1.{projection}.lora_{k.upper()}.weight": v.T.copy()
            for k, v in factors.items()
        },
        peft / "adapter_model.safetensors",
    )
    save_file(
        {f"blocks.1.{projection}.lora_{k}": v for k, v in factors.items()},
        sushi / "adapter.safetensors",
    )
    manifest = dict(num_lora_tensors=2)
    if sealed:
        verify.seal_export(export, cfg, manifest, backend="mlx")
    write(run / "export_manifest.json", manifest)
    return run


def test_standard_export(tmp_path):
    run = make_run(tmp_path, projection="linear_attn.in_proj_qkv")
    report = verify.inspect_export(run)
    assert report["factors_match"] and not report["external_runtime_verified"]
    assert report["layers"] == [1] and report["targets"] == ["linear_attn.in_proj_qkv"]
    assert report["unmapped_targets"] == {}
    assert report["integrity"] == "matched_export_sha256"
    assert len(report["sha256"]) == 6


@pytest.mark.parametrize("part", ["config", "model", "adapter"])
def test_export_seal_covers_weights_scale_and_base_metadata(tmp_path, part):
    run = make_run(tmp_path)
    folder = run / "exported_adapters/mlx_adapter"
    file = {
        "config": folder / "adapter_config.json",
        "adapter": folder / "adapters.safetensors",
        "model": tmp_path / "model/config.json",
    }[part]
    file.write_bytes(file.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum"):
        verify.inspect_export(run)


@pytest.mark.parametrize("corruption", ["transpose", "rank", "nan", "missing"])
def test_unsealed_runs_require_all_matrices(tmp_path, corruption):
    run = make_run(tmp_path, sealed=False)
    assert verify.inspect_export(run)["integrity"] == "legacy_unsealed"
    export = run / "exported_adapters"
    file = export / (
        "peft/adapter_model.safetensors"
        if corruption == "transpose"
        else "mlx_adapter/adapters.safetensors"
    )
    weights = load_file(file)
    key = next(iter(weights))
    if corruption == "missing":
        weights.pop(key)
    if corruption == "transpose":
        weights[key] = weights[key].T.copy()
    if corruption == "rank":
        weights[key] = weights[key][:1, :1]
    if corruption == "nan":
        weights[key] = np.full_like(weights[key], np.nan)
    save_file(weights, file)
    with pytest.raises(ValueError, match="mismatch|shape|Missing"):
        verify.inspect_export(run)


def test_legacy_projection_gap_and_noop_are_reported(tmp_path):
    run = make_run(tmp_path, sealed=False, zero=True, projection="linear_attn.in_proj_qkv")
    file = run / "exported_adapters/peft/adapter_config.json"
    write(file, dict(json.loads(file.read_text()), target_modules=["q_proj"]))
    result = verify.inspect_export(run)
    assert result["unmapped_targets"] == {"peft": ["linear_attn.in_proj_qkv"]}
    assert any("zero" in msg for msg in result["warnings"])
    with pytest.raises(ValueError, match="dense"):
        peft_check.verify_peft_cpu(run)


def test_deployment_rechecks_integrity_before_running(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    sup = SimpleNamespace(studio_run=lambda _: run, workspace_dir=tmp_path)
    monkeypatch.setattr(deployment, "executable", lambda name: __file__)
    monkeypatch.setattr(
        deployment, "flags", lambda path: {"--model", "--host", "--port", "--adapter-path"}
    )
    body = {"runner": "mlx_lm", "run_dir": str(run)}
    plan = deployment.handle(sup, "preview", body)
    assert plan["adapter_integrity"] == "matched_export_sha256"
    (run / "exported_adapters/mlx_adapter/adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        deployment.handle(sup, "start", dict(body, fingerprint=plan["fingerprint"]))


def test_small_cpu_peft_roundtrip(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("accelerate")
    from transformers import LlamaConfig, LlamaForCausalLM

    model = tmp_path / "model"
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=16,
        num_hidden_layers=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        LlamaForCausalLM(cfg).save_pretrained(model)
    write(model / "tokenizer.json", {})
    run = make_run(tmp_path)
    expected = dict(supervised_tokens=2, nll=1)
    write(
        run / "eval_report.json",
        dict(
            exports=json.loads((run / "export_manifest.json").read_text()),
            builtin=dict(num_evaluated=1, base=expected, adapter=expected),
        ),
    )
    row = SimpleNamespace(input_ids=[1, 4, 6], labels=[-100, 4, 6], seq_len=3)
    monkeypatch.setattr(peft_check.SimpleTokenizerAdapter, "load", lambda *args: None)
    monkeypatch.setattr(
        peft_check, "prepare_dataset", lambda *args, **kw: SimpleNamespace(val=[row])
    )
    result = peft_check.verify_peft_cpu(run)
    assert result["loaded_tensors"] == 2 and result["disabled_logits_match"]
    assert result["adapter_changed_logits"] and result["rows"] == 1


def test_torch_export_resolves_all_to_layer_relative_paths(tmp_path):
    torch = pytest.importorskip("torch")
    from layerstream.backends.torch_backend import TorchStreamingBackend

    run = make_run(tmp_path, sealed=False)
    cfg = RunConfig.load(run / "run_config.json")
    cfg.backend = "torch"
    cfg.target_modules = ["all"]
    cfg.save(run / "run_config.json")
    layer = SimpleNamespace(lora_A=torch.ones(2, 8), lora_B=torch.ones(8, 2))
    backend = SimpleNamespace(
        lora_modules={"model.layers.1.self_attn.q_proj": layer},
        _layers_list=lambda: [None, None],
        boundary_layer=1,
        workspace_entry=None,
    )
    root = run / "exported_adapters"
    manifest = TorchStreamingBackend.export_adapters(backend, root, cfg)
    verify.seal_export(root, cfg, manifest, backend="torch")
    write(run / "export_manifest.json", manifest)
    assert verify.inspect_export(run)["unmapped_targets"] == {}
    assert json.loads((root / "peft/adapter_config.json").read_text())["target_modules"] == [
        "self_attn.q_proj"
    ]
    assert json.loads((root / "mlx_adapter/adapter_config.json").read_text())["lora_parameters"][
        "keys"
    ] == ["self_attn.q_proj"]


def test_deepseek_layout_checks_actual_names_not_shared_dimensions(tmp_path):
    raw = dict(
        model_type="deepseek_v41",
        text_config=dict(
            num_hidden_layers=40,
            hidden_size=5120,
            q_lora_rank=1280,
            o_lora_rank=1024,
            o_groups=8,
            engram_layer_ids=[1, 14],
        ),
        quantization_config=dict(quant_method="fp8", expert_dtype="fp4"),
    )
    config = tmp_path / "config.json"
    index = tmp_path / "model.safetensors.index.json"
    names = ["layers.39.attn.wo_b", "layers.39.attn.wq_a"]
    write(config, raw)
    write(
        index,
        dict(
            weight_map={
                f"{name}.{part}": "model-00042-of-00048.safetensors"
                for name in names + ["layers.39.ffn.experts.0.w1"]
                for part in ("weight", "scale")
            }
        ),
    )
    assert verify._deepseek_layout(tmp_path) == "publisher_fp8_fp4"
    write(config, dict(raw, omlx_deepseek_v41={}))
    with pytest.raises(ValueError, match="oQ4e"):
        verify._deepseek_layout(tmp_path)
    write(config, dict(raw, expert_quant=dict(format="stq")))
    with pytest.raises(ValueError, match="projection layout"):
        verify._deepseek_layout(tmp_path)
    write(
        index,
        dict(
            weight_map={
                f"{name}.{part}": "model-trunk-39.safetensors"
                for name in names
                for part in ("suh", "svh", "trellis")
            }
        ),
    )
    assert verify._deepseek_layout(tmp_path) == "sushi_stq"


@pytest.mark.parametrize("kind", ["qwen4", "mini"])
def test_adapter_bundle(tmp_path, monkeypatch, kind):
    from layerstream import local_model

    run = make_run(tmp_path)
    monkeypatch.setattr(local_model, "family", lambda model: kind)
    monkeypatch.setattr(local_model, "identity", lambda model: dict(config="test"))
    out = tmp_path / "local"
    d = local_model.bundle(run, out)
    assert d["recipe"]["lora_layers"] == [1]
    assert d["alias"] in (out / "omp/models.yml").read_text()
    assert (out / "Run.command").stat().st_mode & 0o100
    if kind == "mini":
        weights = load_file(out / "adapter_model.safetensors")
        assert "base_model.model.layers.1.self_attn.q_proj.lora_A.weight" in weights
    with pytest.raises(FileExistsError):
        local_model.bundle(run, out)
    (out / next(iter(d["hashes"]))).write_bytes(b"changed")
    with pytest.raises(ValueError, match="adapter files changed"):
        local_model.serve(out)
