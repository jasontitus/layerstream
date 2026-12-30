from types import SimpleNamespace

import numpy as np
import pytest

from layerstream import evaluator
from layerstream.backends.deepseek_stq import _view
from layerstream.config import RunConfig
from layerstream.deepseek_eval import receipt
from layerstream.deployment import command, evaluation_source, handle
from layerstream.gguf_export import convert_tensors, write_gguf


def tensors():
    values = {}
    for name, inputs, outputs in (("wq_a", 5120, 1280), ("wo_b", 8192, 5120)):
        for part, shape in (("a", (inputs, 2)), ("b", (2, outputs))):
            values[f"blocks.39.attn.linears.{name}.lora_{part}"] = np.arange(
                np.prod(shape), dtype=np.float32
            ).reshape(shape)
    return values


def test_gguf_projection_layout():
    original = tensors()
    converted = convert_tensors(original, 2)
    for native, gg in (("wq_a", "attn_q_a"), ("wo_b", "attn_output_b")):
        for part in ("a", "b"):
            np.testing.assert_array_equal(
                converted[f"blk.39.{gg}.weight.lora_{part}"],
                original[f"blocks.39.attn.linears.{native}.lora_{part}"].T,
            )
    with pytest.raises(ValueError, match="additional"):
        convert_tensors({**original, "other": np.zeros(1)}, 2)
    with pytest.raises(ValueError, match="shape"):
        convert_tensors(original, 3)
    next(iter(original.values()))[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        convert_tensors(original, 2)


def test_gguf_round_trip(tmp_path):
    gguf = pytest.importorskip("gguf")
    path = tmp_path / "out.gguf"
    converted = convert_tensors(tensors(), 2)
    write_gguf(path, converted, 4.0)
    reader = gguf.GGUFReader(path)
    assert reader.get_field("general.architecture").contents() == "deepseek41"
    assert reader.get_field("adapter.lora.alpha").contents() == 4.0
    with pytest.raises(FileExistsError):
        write_gguf(path, converted, 4.0)


def test_flag_checks():
    common = {"--model", "--ctx-size", "--port", "--host"}
    args = ("model", "adapter", 8000, 2048, 0)
    flags = common | {"--serve", "--no-vision", "--prefix-cache-disk", "--lora"}
    dedicated = command("sushi", "bin", flags, *args, isolated_text=True)
    assert dedicated[1] == "--serve" and "--no-vision" in dedicated
    assert dedicated[dedicated.index("--prefix-cache-disk") + 1] == "off"
    shared = command("sushi", "bin", flags, *args, isolated_text=False)
    assert shared[shared.index("--prefix-cache-disk") + 1] == "off"
    assert "--no-vision" not in shared
    cfg_sushi = RunConfig(model="m", data="d", output_dir="/tmp/out")
    sushi_cmds = evaluator.build_engine_launch_commands(
        cfg_sushi,
        {"native_text_adapter": True, "sushi_compatible": True, "sushi_adapter_dir": "/tmp/ad"},
        port=8123,
    )
    assert "--prefix-cache-disk off" in sushi_cmds["sushi"]
    with pytest.raises(ValueError, match="--lora"):
        command("sushi", "bin", common | {"--loop"}, *args)
    with pytest.raises(ValueError, match="--lazy-mode"):
        command("llamacpp", "bin", common | {"--lora", "--load-mode"}, *args, lazy=True)
    available = common | {"--lora", "--load-mode", "--lazy-mode", "--cpu-moe", "--moe-cache-mib"}
    argv = command("llamacpp", "bin", available, *args, lazy=True, moe_mib=1024)
    assert argv.count("--load-mode") == 1 and "--cpu-moe" in argv
    assert argv[argv.index("--moe-cache-mib") + 1] == "1024"
    with pytest.raises(ValueError, match="one Sushi"):
        command("sushi", "bin", common, *args[:-1], 24, legacy=20)
    with pytest.raises(ValueError, match="total-memory"):
        command("sushi", "bin", common | {"--ssd-budget-gb"}, *args[:-1], 24)


def test_generation_grades_without_reference_leakage(tmp_path, monkeypatch):
    cfg = RunConfig(model="base", data="train", output_dir=str(tmp_path))
    cfg.eval.engine = "llamacpp"
    cfg.eval.server_model = "selected"
    bank = tmp_path / "bank.jsonl"
    bank.write_text('{"prompt":"question","answer":"secret"}\n' * 2)
    cfg.eval.prompt_file = str(bank)
    calls = []

    def fake(url, model, prompt, **kwargs):
        assert model == "selected" and prompt == "question" and "secret" not in str(kwargs)
        calls.append(prompt)
        return dict(
            text="secret",
            reported_model="base",
            tok_per_sec=1,
            finish_reason="stop" if len(calls) == 1 else "length",
        )

    monkeypatch.setattr(evaluator, "_query_openai_endpoint", fake)
    result = evaluator.run_external_engine_evaluation(cfg, {}, tmp_path)
    assert result["graded"] == 2 and result["exact"] == 1
    assert not result["binding_verified"]
    assert result["samples"][0]["response"]["reported_model"] == "base"


def test_suffix_view_and_receipt(tmp_path):
    root = tmp_path / "pack"
    root.mkdir()
    names = (
        "config.json",
        "model-globals.safetensors",
        "model-trunk-39.safetensors",
        "model-layer-39.safetensors",
    )
    for name in names:
        (root / name).touch()
    view = tmp_path / "view"
    view.mkdir()
    _view(root, view, last_only=True)
    assert {p.name for p in view.iterdir()} == set(names)
    state = tmp_path / "states" / "row" / "state.safetensors"
    state.parent.mkdir(parents=True)
    state.write_bytes(b"first")
    row = SimpleNamespace(cache_key="row", labels=[-100, 1])
    ds = SimpleNamespace(train=[], val=[row])
    before = receipt(tmp_path, ds)
    state.write_bytes(b"other")
    assert before["states"] != receipt(tmp_path, ds)["states"]
    row.labels[-1] = 2
    assert before["validation"] != receipt(tmp_path, ds)["validation"]


def test_managed_launch_labels_and_switch_guard():
    info = dict(
        port=8070,
        id="instance",
        runner="llamacpp",
        run="ds39",
        source="final",
        version=None,
        hashes={"ds39.gguf": "digest"},
        fingerprint="fingerprint",
        command="llama-server",
    )
    sup = SimpleNamespace(
        _deployment=(SimpleNamespace(poll=lambda: None), info, None), _serving_jobs={"job"}
    )
    assert evaluation_source(sup, dict(server_url="http://127.0.0.1:8060/v1")) is None
    label = evaluation_source(sup, dict(server_url="http://127.0.0.1:8070/v1/"))
    assert label["source"] == "final" and label["hashes"] == info["hashes"]
    for action in ("stop", "start"):
        with pytest.raises(ValueError, match="evaluation"):
            handle(sup, action, dict(id="instance"))
