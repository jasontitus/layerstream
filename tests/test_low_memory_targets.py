"""Small deterministic fixtures, no network or user checkpoint required."""

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from layerstream.backends import _mlx_runtime_usable
from layerstream.backends.deepseek_stq import _state
from layerstream.config import CacheConfig, RunConfig, resolve_model_spec
from layerstream.data import _qwen4_pair
from layerstream.hardware import plan_training_fit
from layerstream.models.ngram_shards import ShardedNgrams
from layerstream.shards import SafetensorsShardStreamer, bf16_u16_to_f32


def _tensor_file(path, tensors):
    header, payload = {}, bytearray()
    for name, (dtype, a) in tensors.items():
        start = len(payload)
        payload.extend(a.tobytes())
        header[name] = {"dtype": dtype, "shape": a.shape, "data_offsets": [start, len(payload)]}
    blob = json.dumps(header).encode()
    path.write_bytes(len(blob).to_bytes(8, "little") + blob + payload)


@pytest.mark.parametrize("fp8", [False, True])
def test_ngram_partitions(tmp_path, fp8):
    tensors = {}
    for i in range(2):
        if fp8:
            array = np.full((3, 2), [56, 64][i], np.uint8)
            tensors["ngram.weight_scale"] = ("BF16", np.array([0x3F00], np.uint16))
        else:
            array = np.full((3, 2), [0x3F00, 0x3F80][i], np.uint16)
        tensors[f"ngram.shard_{i}.weight"] = ("F8_E4M3" if fp8 else "BF16", array)
    _tensor_file(tmp_path / "part", tensors)
    mapping = dict.fromkeys(tensors, "part")
    table = ShardedNgrams(tmp_path, mapping, "ngram.shard_", 2, 6)
    rows = bf16_u16_to_f32(table.gather([[5, 2, 3, 0, 2]]))
    np.testing.assert_array_equal(rows[0, :, 0], [1, 0.5, 1, 0.5, 0.5])
    for index in [-1, 6]:
        with pytest.raises(IndexError):
            table.gather([index])
    del mapping["ngram.shard_0.weight"]
    with pytest.raises(ValueError, match="Missing"):
        ShardedNgrams(tmp_path, mapping, "ngram.shard_", 2, 6)


def test_sushi_fit_and_auxiliary_exclusion(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "expert_quant": {"format": "stq", "k": 4},
                "quantization": {"bits": 8},
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "num_experts": 256,
                "moe_intermediate_size": 512,
                "vocab_size": 248320,
                "hc_count": 4,
            }
        )
    )
    names = [
        "language_model.model.hyper_connection_mixer.hc_norm.weight",
        "language_model.mtp.hyper_connection_mixer.hc_norm.weight",
        "vision_tower.merger.norm.weight",
        "language_model.mtp.layers.0.q.weight",
        "language_model.model.layers.0.q.weight",
    ]
    save_file({name: np.ones(2, np.float32) for name in names}, tmp_path / "model.safetensors")
    stream = SafetensorsShardStreamer(str(tmp_path))
    assert stream.keys_for_non_layer("norm") == names[:1]
    assert stream.keys_for_layer(0) == names[-1:]
    assert resolve_model_spec(str(tmp_path)).native_quant == "stq_4"
    plan = plan_training_fit(str(tmp_path), target_memory_gb=24, max_seq_len=512)
    assert plan.boundary_layer == 38 and plan.fits_in_memory
    assert plan.training_peak_gb >= 12.2
    assert plan_training_fit("inkling-2-mini", target_memory_gb=24).boundary_layer == 18
    assert plan_training_fit("qwen3.8-flash-next", target_memory_gb=24).boundary_layer == 47
    assert plan_training_fit("deepseek-v4.1-stq-1.75bpw", target_memory_gb=24).boundary_layer == 39
    with pytest.raises(ValueError, match="protected"):
        RunConfig(
            model=str(tmp_path),
            data="x",
            output_dir="y",
            cache=CacheConfig(purge_prefix_shards=True),
        ).validate()


def test_qwen4_chat_and_deepseek_handoff():
    prompt, completion = _qwen4_pair(
        [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B", "reasoning_content": "C"},
        ]
    )
    assert prompt.endswith("<|im_start|>assistant\n<think>")
    assert completion == "C</think>B"
    tensors = {
        k: np.full((1, 4, 3), i) for i, k in enumerate(["h", "pre", "kv0", "kv1", "kv2", "kv3"])
    }

    class Fake:
        @staticmethod
        def load(_):
            return tensors

    _, _, state = _state(Fake, Path("."), 4)
    assert np.all(state["selected"][0] == 4)
    with pytest.raises(ValueError):
        _state(Fake, Path("."), 5)


@pytest.mark.skipif(not _mlx_runtime_usable(), reason="MLX GPU required")
def test_packed_stq_forward_and_backward():
    import mlx.core as mx

    from layerstream.models.stq import STQLinear
    from layerstream.models.stq.decode import decode_ops, hadamard128

    block = dict(
        format="stq",
        codebook="pair1",
        codebook_table="pair1-w16-v1",
        codebook_digest="c089b4eb",
        window=16,
    )
    tr = mx.array(np.random.default_rng(0).integers(65536, size=(4, 8, 8, 64), dtype=np.uint16))
    x = mx.cos(mx.arange(2 * 128, dtype=mx.float32)).reshape(2, 1, 1, 128)
    scales = mx.ones((4, 128)) * 0.25
    projection = STQLinear(tr, scales, scales, {"expert_quant": block})
    ids = mx.array([[3, 0], [0, 3]])
    weights = mx.stack([decode_ops(t, projection.decoder) for t in tr]).astype(mx.float32)

    def reference(x):
        return hadamard128(hadamard128(x * 0.25) @ weights[ids]) * 0.25

    np.testing.assert_allclose(np.asarray(projection(x, ids)), np.asarray(reference(x)), atol=1e-5)
    gradient = mx.grad(lambda z: mx.sum(projection(z, ids) ** 2))(x)
    expected = mx.grad(lambda z: mx.sum(reference(z) ** 2))(x)
    np.testing.assert_allclose(np.asarray(gradient), np.asarray(expected), atol=1e-4, rtol=1e-4)
    for layer, args in [
        (projection, (x, ids)),
        (STQLinear(tr[0], scales[0], scales[0], {"trunk_quant": block}), (x,)),
    ]:
        before = np.asarray(layer(*args))
        grad_fn = mx.grad(lambda z: mx.sum(layer(z, *args[1:]) ** 2))
        grad_before = np.asarray(grad_fn(x))
        keys = set(layer.parameters())
        layer.cache_frozen_matrix()
        assert layer.decoded_bytes == (4 if layer.routed else 1) * 128**2 * 4
        assert set(layer.parameters()) == keys and not layer.trainable_parameters()
        np.testing.assert_array_equal(np.asarray(layer(*args)), before)
        np.testing.assert_array_equal(np.asarray(grad_fn(x)), grad_before)
        layer.trellis = mx.zeros_like(layer.trellis)
        assert not np.array_equal(np.asarray(layer(*args)), before)
    with pytest.raises(ValueError, match="digest"):
        STQLinear(tr, scales, scales, {"expert_quant": dict(block, codebook_digest="wrong")})


@pytest.mark.skipif(not _mlx_runtime_usable(), reason="MLX GPU required")
def test_qwen_next_publisher_layout(tmp_path):
    """Split experts with publisher prefixes, zero-centered norms and sharded lookup."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from layerstream.models.qwen4_moe_mlx import ZERO_CENTERED_NORM_SUFFIXES, Model, ModelArgs
    from layerstream.trainer import LayerStreamTrainer
    from layerstream.verify import verify_adapter

    model = tmp_path / "tiny-next"
    model.mkdir()
    tc = dict(
        model_type="qwen4_exp_text",
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[1],
        ple_embed_dim=128,
        ngram_vocab_size_base=256,
        eos_token_id=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        layer_types=["linear_attention", "full_attention"],
    )
    cfg = {
        "model_type": "qwen4_exp",
        "text_config": tc,
        "quantization_config": {"quant_method": "fp8"},
    }
    (model / "config.json").write_text(json.dumps(cfg))
    mx.random.seed(45)
    native = Model(ModelArgs.from_dict(cfg))
    tensors = {}
    for k, v in tree_flatten(native.parameters()):
        key = k.replace("language_model.model.", "model.language_model.").replace(
            "language_model.lm_head.", "lm_head."
        )
        if ".switch_mlp." in key:
            for i, matrix in enumerate(v):
                name = key.replace(".switch_mlp.", f".experts.{i}.")
                tensors[name] = ("F8_E4M3", np.full(matrix.shape, 56, np.uint8))
                tensors[name + "_scale_inv"] = ("BF16", np.array([[0x3B80]], np.uint16))
        else:
            if key.endswith(ZERO_CENTERED_NORM_SUFFIXES):
                v = v - 1
            key = key.replace("ple.conv_weight", "ple.conv1d.weight")
            tensors[key] = (
                ("I64", np.asarray(v))
                if v.dtype == mx.int64
                else ("BF16", np.asarray(v.astype(mx.bfloat16).view(mx.uint16)))
            )
    table = native.model.layers[0].ple.ple_embedding.ngram_embedding
    prefix = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding."
    tensors[prefix + "shard_0.weight"] = (
        "F8_E4M3",
        np.full((table.rows, table.head_dim), 56, np.uint8),
    )
    tensors[prefix + "weight_scale"] = ("BF16", np.array([0x3B80], np.uint16))
    _tensor_file(model / "model.safetensors", tensors)
    data = tmp_path / "dataset.jsonl"
    data.write_text(
        "".join(json.dumps(dict(prompt=str(i), completion="hello")) + "\n" for i in range(4))
    )
    out = tmp_path / "run"
    cfg = RunConfig(
        model=str(model),
        data=str(data),
        output_dir=str(out),
        backend="mlx",
        boundary_layer=1,
        max_seq_len=64,
        steps=1,
        grad_accum_steps=1,
        lora_rank=4,
        cache=CacheConfig(cache_dtype="bf16"),
        target_memory_gb=24,
    )
    cfg.eval.compare_generations = cfg.eval.generate_bank = True
    cfg.eval.max_new_tokens = 3
    result = LayerStreamTrainer(cfg).run()
    assert result["state"] == "completed"
    assert verify_adapter(out)["loaded_tensors"] > 0
    from types import SimpleNamespace

    from layerstream.studio_eval import evaluate

    report = evaluate(out, out, dict(answers_only=True, generate=-1, tokens=3),
                      lambda **kw: None, SimpleNamespace())
    assert report["generation"]["answer_hits"] == 2 * report["rows"]
    assert report["generation"]["prefix_passes"] == 0
    answers = result["eval_report"]["builtin"]["comparisons"]
    assert [x["adapter_output"] for x in answers] == [
        x["output"] for x in report["scores"]["final"]["comparisons"]
    ]


def test_cache_access_and_stale_source(tmp_path):
    from types import SimpleNamespace

    from layerstream.quant_cache import PackedBoundaryCache
    from layerstream.trainer import _cache_access, _check_local_weights

    directory = tmp_path / "cache"
    with pytest.raises(FileNotFoundError), _cache_access(directory, True):
        pass
    with _cache_access(directory, False):
        with (
            pytest.raises(RuntimeError, match="Another cache producer"),
            _cache_access(directory, False),
        ):
            pass
        cache = PackedBoundaryCache(directory, {}, cache_dtype="bf16", stem_ram_cache_gb=0.01)
        cache.put("row", np.ones((3, 4), dtype=np.float32), flush=True)
        source = SimpleNamespace(model_dir=tmp_path, weight_map={"name": "shard"})
        (tmp_path / "shard").write_bytes(b"original")
        _check_local_weights(cache, source)
        (tmp_path / "shard").write_bytes(b"modified weights")
        with pytest.raises(ValueError, match="weights changed"):
            _check_local_weights(cache, source)
    with _cache_access(directory, True):
        cache.get_bf16_u16("row")
        with next(directory.glob("pack*")).open("r+b") as pack:
            pack.write(b"xx")
        with pytest.raises(RuntimeError, match="sha256"):
            cache.get_bf16_u16("row", verify_checksum=True)


@pytest.mark.skipif(not _mlx_runtime_usable(), reason="MLX GPU required")
def test_inkling_loop_train_and_reload(tmp_path):
    language = pytest.importorskip("mlx_vlm.models.inkling2.language")
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from layerstream.trainer import LayerStreamTrainer
    from layerstream.verify import verify_adapter

    mx.random.seed(42)
    tc = dict(
        model_type="inkling2_loop_text",
        num_hidden_layers=24,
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
        local_layer_ids=[i for i in range(24) if i % 6 != 5],
        loop_config=dict(core_start=6, core_end=18, num_passes=3, gate_rank=64),
    )
    model = tmp_path / "mini"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(dict(model_type="inkling2_loop", text_config=tc)))
    native = language.LanguageModel(language.TextConfig.from_dict(tc))
    mx.save_safetensors(
        str(model / "model.safetensors"),
        {
            "language_model." + k: v.astype(mx.bfloat16)
            for k, v in tree_flatten(native.parameters())
        },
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
    assert LayerStreamTrainer(cfg).run()["state"] == "completed"
    assert verify_adapter(out)["loaded_tensors"] == 48


def test_cached_final_sft_score_avoids_duplicate_forward():
    from layerstream.evaluator import run_builtin_evaluation

    cfg = RunConfig(model="stub", data="unused", output_dir="unused")
    base = dict(nll=3.5)
    tuned = dict(nll=2.75, questions=[dict(exact=True, nll=2.75)])
    result = run_builtin_evaluation(
        object(), None, [object()], None, cfg,
        include_generations=False, cached_stock_t1=base, cached_final_sft=tuned,
    )
    assert result["adapter"] == tuned and result["nll_delta"] == -0.75


def test_mlx_evaluation_restores_mode_after_exception():
    from types import SimpleNamespace

    from layerstream.backends.mlx_backend import _inference_mode

    class Container:
        training = True

        def train(self, flag):
            self.training = flag

        def eval(self):
            self.train(False)

    @_inference_mode
    def score(self):
        assert not self.container.training
        raise ValueError("fixture")

    model = SimpleNamespace(container=Container())
    for flag in (True, False):
        model.container.train(flag)
        with pytest.raises(ValueError, match="fixture"):
            score(model)
        assert model.container.training == flag


@pytest.mark.skipif(not _mlx_runtime_usable(), reason="MLX unavailable")
def test_mlx_sorted_experts_match_unsorted_forward_and_vjp():
    import mlx.core as mx

    from layerstream.models.qwen4_moe_mlx import SafeSwitchGLU

    layer = SafeSwitchGLU(16, 32, 5)
    rng = np.random.default_rng(154)
    x = mx.array(rng.standard_normal((2, 16, 16)).astype("float32"))
    picks = mx.array(rng.integers(0, 5, size=(2, 16, 4), dtype=np.int32))

    def reference(z):
        # Four 32-route calls, below the sorting threshold.
        return mx.concatenate([layer(z[:, i:i+4], picks[:, i:i+4]) for i in range(0, 16, 4)], axis=1)

    def sorted_call(z):
        return layer(z, picks)

    for fn in (lambda f: f(x), lambda f: mx.grad(lambda z: mx.sum(f(z)**2))(x)):
        np.testing.assert_allclose(np.asarray(fn(sorted_call)), np.asarray(fn(reference)), atol=2e-5, rtol=1e-4)


def test_resumed_validation_requires_the_same_supervised_bank():
    from types import SimpleNamespace

    from layerstream.trainer import _validation_key

    cfg = RunConfig(model="stub", data="train", output_dir="out")
    a = SimpleNamespace(cache_key="a", labels=[-100, 1, 2])
    b = SimpleNamespace(cache_key="b", labels=[-100, 3])
    changed = SimpleNamespace(cache_key="a", labels=[-100, -100, 2])

    def key(rows):
        return _validation_key(cfg, rows, {"boundary_layer": 5}, "mlx")

    assert len({key(rows) for rows in ([a, b], [b, a], [a], [changed, b])}) == 4
    prior = key([a, b])
    cfg.cache.cache_dtype = "int4"
    assert key([a, b]) != prior
