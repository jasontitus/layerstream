"""No downloads, accelerators or full-size weights needed to check the planner."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models

from layerstream import cli
from layerstream.config import resolve_model_spec
from layerstream.hardware import HardwareProfile
from layerstream.preflight import preflight


@pytest.fixture
def hw(monkeypatch):
    monkeypatch.setattr("layerstream.preflight.find_spec", lambda _: True)
    return HardwareProfile("darwin", "arm64", "metal", "test", True, 64, 32, 64, 32, None, 10)


def model(root: Path, raw, names=("model.layers.0.q_proj.weight",)):
    (root / "config.json").write_text(json.dumps(raw))
    Tokenizer(models.WordLevel({"UNK": 0, "test": 1}, unk_token="UNK")).save(
        str(root / "tokenizer.json")
    )
    save_file({k: np.ones(1, np.float32) for k in names}, root / "model.safetensors")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in names}})
    )
    return str(root)


def test_memory_estimate_is_not_compatibility(hw, tmp_path):
    unknown = preflight("unknown/name", hardware=hw)
    assert unknown["compatibility"]["status"] == "estimate_only"
    assert preflight(str(tmp_path), hardware=hw)["compatibility"]["status"] == "blocked"
    p = preflight("qwen4-35b-a3b", hardware=hw, max_seq_len=128, target_memory_gb=24)
    assert p["est_dataset_tokens"] == 128000
    assert p["boundary_layer"] == 38
    assert [r["trainable_layers"] for r in p["layer_options"]] == [1, 2, 4, 8]
    assert preflight("inkling-2-small", hardware=hw)["boundary_layer"] == 47
    assert preflight("inkling-2-mini", hardware=hw)["boundary_layer"] == 18


def test_invalid_fit_inputs(hw):
    p = preflight("llama-3.3-70b", hardware=hw, target_memory_gb=8, boundary_layer=2)
    assert not p["fits_in_memory"] and not p["streamed_suffix_layers"]
    assert p["training_peak_gb"] > p["usable_compute_gb"]
    p = preflight("llama-3.3-70b", hardware=hw, target_memory_gb=4, reserve_memory_gb=4)
    assert p["usable_compute_gb"] == 0 and not p["fits_in_memory"]
    for payload in ({"target_memory_gb": float("nan")}, {"max_seq_len": 0}, {"batch_size": -1}):
        with pytest.raises(ValueError):
            preflight("qwen4-35b-a3b", hardware=hw, **payload)


def test_headers_and_cli(tmp_path, hw, monkeypatch, capsys):
    path = model(
        tmp_path, dict(model_type="llama", num_hidden_layers=8, hidden_size=64, vocab_size=128)
    )
    monkeypatch.setattr(cli, "detect_hardware", lambda *_: hw)
    args = ["plan", "--strict", "--model", path, "--check-files", "--boundary-layer", "7", "--json"]
    assert cli.main(args) == 0
    info = json.loads(capsys.readouterr().out)["plan"]
    assert info["compatibility"]["status"] == "experimental"
    assert "greedy" in info["compatibility"]["generation"]
    assert cli.main([*args, "--boundary-layer", "9"]) == 2
    assert "boundary" in capsys.readouterr().out
    file = tmp_path / "model.safetensors"
    file.write_bytes(file.read_bytes()[:-1])
    assert cli.main(args) == 2
    assert "Invalid shard" in capsys.readouterr().out
    (tmp_path / "tokenizer.json").write_text("broken")
    assert cli.main(args) == 2
    assert "parse or use tokenizer" in capsys.readouterr().out


def test_qwen4_packed_route(tmp_path, hw, monkeypatch):
    path = model(
        tmp_path,
        dict(
            model_type="qwen4_moe",
            num_hidden_layers=40,
            hidden_size=2048,
            expert_quant={"format": "stq", "k": 4},
        ),
    )
    args = dict(hardware=hw, boundary_layer=38)
    assert preflight(path, **args)["compatibility"]["status"] == "tested"
    blocked = preflight(path, backend="torch", **args)["compatibility"]
    assert blocked["status"] == "blocked" and "MLX" in str(blocked["issues"])
    monkeypatch.setattr("layerstream.preflight.find_spec", lambda _: None)
    assert "Missing Python" in str(preflight(path, **args)["compatibility"]["issues"])
    assert preflight(path, remote=True, **args)["compatibility"]["status"] != "blocked"
    assert (
        preflight(path, hardware=replace(hw, accelerator="cuda"), remote=True)["compatibility"][
            "status"
        ]
        == "experimental"
    )


def test_deepseek_publisher_layout_and_oq4e_are_distinct(tmp_path, hw):
    raw = dict(
        model_type="deepseek_v41",
        text_config=dict(
            model_type="deepseek_v41_text",
            num_hidden_layers=40,
            hidden_size=5120,
            engram_layer_ids=[1, 14],
            hc_mult=4,
        ),
        quantization_config={"expert_dtype": "fp4", "quant_method": "fp8"},
    )
    keys = ("layers.39.attn.wq_a.weight", "layers.39.ffn.experts.0.w1.scale")
    path = model(tmp_path, raw, keys)
    spec = resolve_model_spec(path)
    assert spec.native_quant == "mxfp4" and spec.min_safe_boundary == 39
    assert preflight(path, hardware=hw)["compatibility"]["status"] == "blocked"
    (tmp_path / "tokenizer_config.json").write_text("{}")
    p = preflight(path, hardware=hw, check_files=True)
    assert p["quant_mode"] == "mxfp4" and p["boundary_layer"] == 39
    assert p["cache_dtype"] == "bf16" and p["compatibility"]["status"] == "blocked"
    assert "FP8/FP4" in str(p["compatibility"]["issues"])
    raw["omlx_deepseek_v41"] = {"version": 1}
    model(tmp_path, raw, keys)
    assert "oQ4e" in str(preflight(path, hardware=hw)["compatibility"]["issues"])


def test_inkling_small_oq4e_is_not_native(tmp_path, hw):
    path = model(
        tmp_path,
        dict(
            model_type="inkling2",
            text_config=dict(num_hidden_layers=48, hidden_size=4608),
            quantization=dict(mode="affine", bits=4),
        ),
    )
    p = preflight(path, hardware=hw)
    assert p["boundary_layer"] == 47 and len(p["layer_options"]) == 1
    assert p["compatibility"]["status"] == "blocked"
    assert "oQ4e" in str(p["compatibility"]["issues"])


def test_cache_only_relaxes_missing_prefix(hw, tmp_path):
    path = model(tmp_path, dict(model_type="llama", num_hidden_layers=4, hidden_size=64))
    index = tmp_path / "model.safetensors.index.json"
    options = dict(hardware=hw, boundary_layer=3, require_cache=True)
    for layer in (0, 3):
        mapping = {
            "lm_head.weight": "model.safetensors",
            f"model.layers.{layer}.q_proj.weight": "absent.safetensors",
        }
        index.write_text(json.dumps({"weight_map": mapping}))
        status = preflight(path, **options)["compatibility"]["status"]
        assert status == ("blocked" if layer == 3 else "experimental")


def test_deepseek_1214_stq_remains_experimental(hw, tmp_path):
    root = tmp_path / "DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw"
    root.mkdir()
    path = model(
        root,
        dict(
            model_type="deepseek_v41",
            num_hidden_layers=40,
            hidden_size=5120,
            engram_layer_ids=[1, 14],
            expert_quant={"format": "stq"},
        ),
    )
    (root / "tokenizer_config.json").write_text("{}")
    for part in ("globals", "trunk-39", "layer-39"):
        (root / f"model-{part}.safetensors").touch()
    info = preflight(path, hardware=hw, require_cache=True)["compatibility"]
    assert info["status"] == "experimental" and "1214" in str(info["cautions"])
    assert preflight(path, hardware=hw)["compatibility"]["status"] == "blocked"


def test_deepseek_1214_stq_270_preflight(hw, tmp_path):
    root = tmp_path / "DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw"
    root.mkdir()
    path = model(
        root,
        dict(
            model_type="deepseek_v41",
            num_hidden_layers=40,
            hidden_size=5120,
            engram_layer_ids=[1, 14],
            expert_quant={"format": "stq", "k": 3.5},
        ),
    )
    (root / "tokenizer_config.json").write_text("{}")
    for part in ("globals", "trunk-39", "layer-39"):
        (root / f"model-{part}.safetensors").touch()
    plan = preflight(path, hardware=hw, require_cache=True)
    assert plan["quant_mode"] == "stq_270"
    assert plan["compatibility"]["status"] == "experimental"
    assert "1214" in str(plan["compatibility"]["cautions"])
