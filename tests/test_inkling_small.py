"""Reduced-width Inkling 2 Small. All 48 layer visits, including eight global layers."""

import json
from types import SimpleNamespace

import pytest

from layerstream.config import CacheConfig, RunConfig, resolve_model_spec
from layerstream.hardware import plan_training_fit


def test_small_is_not_mini(tmp_path):
    raw = dict(
        model_type="inkling2",
        text_config=dict(
            num_hidden_layers=48,
            hidden_size=4608,
            n_routed_experts=384,
            num_experts_per_tok=8,
            intermediate_size=2304,
            vocab_size=201024,
        ),
        quantization_config=dict(quant_method="modelopt", quant_algo="NVFP4"),
    )
    (tmp_path / "config.json").write_text(json.dumps(raw))
    spec = resolve_model_spec(str(tmp_path))
    assert spec.native_quant == "nvfp4"
    assert spec.boundary_width == 9 * 4608
    plan = plan_training_fit(spec, target_memory_gb=24, max_seq_len=128)
    assert plan.boundary_layer == 47 and plan.trainable_layers == 1
    assert plan.suffix_weights_gb > 11.5
    assert not plan_training_fit(spec, target_memory_gb=64, boundary_layer=18).fits_in_memory


@pytest.mark.parametrize("mini", [False, True], ids=["small", "mini"])
def test_inkling_train_and_reload(tmp_path, mini):
    from layerstream.backends import _mlx_runtime_usable

    if not _mlx_runtime_usable():
        pytest.skip("Requires MLX")
    language = pytest.importorskip("mlx_vlm.models.inkling2.language")
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from tokenizers import Tokenizer, models, pre_tokenizers

    from layerstream.backends.mlx_backend import MLXStreamingBackend
    from layerstream.quant_cache import PackedBoundaryCache
    from layerstream.trainer import LayerStreamTrainer
    from layerstream.verify import verify_adapter

    mx.random.seed(42)
    tc = dict(
        num_hidden_layers=48,
        hidden_size=128,
        vocab_size=512,
        unpadded_vocab_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=128,
        local_layer_ids=[i for i in range(48) if i % 6 != 5],
    )
    if mini:
        tc.update(
            model_type="inkling2_loop_text",
            num_hidden_layers=24,
            local_layer_ids=[i for i in range(24) if i % 6 != 5],
            loop_config=dict(core_start=6, core_end=18, num_passes=3, gate_rank=64),
        )
    boundary, streams = (18, 4) if mini else (47, 9)
    model = tmp_path / ("mini" if mini else "small")
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            dict(model_type="inkling2_loop" if mini else "inkling2", text_config=tc, eos_token_id=2)
        )
    )
    tok = Tokenizer(
        models.WordLevel(
            {"UNK": 0, "end": 2, "ok": 3, "0": 4, "1": 5, "2": 6, "3": 7}, unk_token="UNK"
        )
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(model / "tokenizer.json"))
    native = language.LanguageModel(language.TextConfig.from_dict(tc))
    weights = [(k, v.astype(mx.bfloat16)) for k, v in tree_flatten(native.parameters())]
    native.load_weights(weights, strict=True)
    mx.save_safetensors(
        str(model / "model.safetensors"), {"language_model." + k: v for k, v in weights}
    )
    data = tmp_path / "data.jsonl"
    data.write_text(
        "".join(json.dumps(dict(prompt=str(i), completion="ok")) + "\n" for i in range(4))
    )
    out = tmp_path / "out"
    cfg = RunConfig(
        model=str(model),
        data=str(data),
        output_dir=str(out),
        backend="mlx",
        max_seq_len=64,
        steps=1,
        grad_accum_steps=1,
        lora_rank=4,
        cache=CacheConfig(cache_dtype="bf16"),
        target_memory_gb=24,
    )
    backend = MLXStreamingBackend(str(model), target_memory_gb=24)
    example = SimpleNamespace(cache_key="test", input_ids=[4, 5, 6, 7, 2])
    cache = PackedBoundaryCache(tmp_path / "parity", {}, cache_dtype="bf16")
    other = SimpleNamespace(cache_key="second", input_ids=[7, 4, 2])
    events = []
    backend.precache_prefix([example, other], cache, boundary, on_progress=events.append)
    assert len(events) == (42 if mini else 47)
    backend.setup_suffix(boundary, cfg)
    backend._set_adapters_enabled(False)
    if mini:
        retained = {}
        for row in (example, other):
            [(index, actual)] = backend.inkling.prefill(
                [row.input_ids], backend, recurrent_layers=retained
            )
            assert index == 0 and set(retained) == set(range(6, 18))
            assert mx.array_equal(actual, backend._get_cached_mx(cache, row.cache_key)).item()
        old_limit = backend.usable_limit_gb
        backend.usable_limit_gb = 8
        low = {}
        list(backend.inkling.prefill([other.input_ids], backend, recurrent_layers=low))
        assert low == {}
        backend.usable_limit_gb = old_limit
    for row in (example, other):
        hidden = backend._get_cached_mx(cache, row.cache_key)
        assert hidden.shape == (1, len(row.input_ids), streams * 128)
        got = backend.lm_head_mod(backend._forward_container(hidden))
        ref = native(mx.array([row.input_ids])).logits
        assert mx.allclose(got, ref, atol=0.02, rtol=0.01).item(), mx.max(mx.abs(got - ref)).item()
    assert LayerStreamTrainer(cfg).run()["state"] == "completed"
    assert verify_adapter(out)["loaded_tensors"] == (48 if mini else 8)
    if mini:
        # Non-adjacent adapters must survive training, serialization and a fresh reload.
        sparse = tmp_path / "sparse"
        cfg.output_dir = str(sparse)
        cfg.lora_layers = [18, 21]
        cfg.boundary_layer = 18
        assert LayerStreamTrainer(cfg).run()["state"] == "completed"
        assert verify_adapter(sparse)["loaded_tensors"] == 16
        saved = json.loads((sparse / "exported_adapters/peft/adapter_config.json").read_text())
        assert saved["layers_to_transform"] == [18, 21]


def test_expert_conversion_uses_file_backed_views(tmp_path):
    import numpy as np
    from safetensors.numpy import save_file

    from layerstream.models.inkling_pack import projections
    from layerstream.shards import SafetensorsShardStreamer

    weights = {}
    key = "model.llm.layers.47.mlp.experts."
    for m, count in (("w13", 2), ("w2", 1)):
        k = key + m + "_weight"
        weights[k] = np.arange(2 * 4 * count * 16, dtype=np.uint8).reshape(2, 4 * count, 16)
        weights[k + "_scale"] = np.arange(2 * 4 * count * 2, dtype=np.uint8).reshape(
            2, 4 * count, 2
        )
        weights[k + "_amax"] = np.array([4, 8], dtype=np.float32)
        weights[k + "_outer_scale_denominator"] = np.array([2], dtype=np.float32)
    save_file(weights, tmp_path / "model.safetensors")
    mapped = dict(projections(SafetensorsShardStreamer(tmp_path), 47))
    for op, j in (("gate", 0), ("up", 1), ("down", 2)):
        for field, suffix in (("weight", ""), ("scales", "_scale")):
            actual = mapped[f"mlp.switch_mlp.{op}_proj.{field}"]
            assert isinstance(actual, np.memmap)
            source = weights[key + ("w13" if j < 2 else "w2") + "_weight" + suffix]
            if field == "weight":
                source = source.view(np.uint32)
            np.testing.assert_array_equal(actual, source[:, j::2] if j < 2 else source)
        np.testing.assert_array_equal(mapped[f"mlp.switch_mlp.{op}_proj.weight_scale_2"], [2, 4])


def test_inkling_ordered_gather_matches_forward_and_sums_each_route():
    from layerstream.backends import _mlx_runtime_usable

    if not _mlx_runtime_usable():
        pytest.skip("Requires MLX")
    mx = pytest.importorskip("mlx.core")
    original = pytest.importorskip("mlx_vlm.models.switch_layers")._gather_sort
    from layerstream.models.inkling import _ordered_gather

    indices = mx.array([[[2, 4, 3], [2, 0, 1], [4, 2, 0]]])
    x = mx.arange(15).reshape(1, 3, 1, 1, 5).astype(mx.bfloat16)
    got = _ordered_gather(x, indices)
    for actual, expected in zip(got, original(x, indices), strict=True):
        assert mx.array_equal(actual, expected).item()
    grad = mx.grad(lambda v: _ordered_gather(v, indices)[0].sum())(x)
    assert mx.all(grad == 3).item()
