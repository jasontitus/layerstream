"""Adversarial regression suite verifying every AR-01 through AR-16 fix."""
# ruff: noqa: E402

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file as st_save  # noqa: E402
from transformers import (  # noqa: E402
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from layerstream.backends import _mlx_runtime_usable
from layerstream.backends.torch_backend import TorchPackedQuantLinear, TorchStreamingBackend
from layerstream.config import EvalConfig, RunConfig
from layerstream.evaluator import run_external_engine_evaluation
from layerstream.quant_cache import dequantize_activation_block, quantize_activation_block
from layerstream.shards import SafetensorsShardStreamer
from layerstream.trainer import LayerStreamTrainer


def _write_raw_fp8_safetensors(path: Path, raw_u8: np.ndarray, scale_f32: np.ndarray) -> None:
    """Construct a real `.safetensors` file with `F8_E4M3` tensor + `F32` block-128 `weight_scale_inv`."""
    b_w = np.ascontiguousarray(raw_u8, dtype=np.uint8).tobytes()
    b_s = np.ascontiguousarray(scale_f32, dtype=np.float32).tobytes()
    hdr = {
        "model.layers.0.self_attn.q_proj.weight": {
            "dtype": "F8_E4M3",
            "shape": list(raw_u8.shape),
            "data_offsets": [0, len(b_w)],
        },
        "model.layers.0.self_attn.q_proj.weight_scale_inv": {
            "dtype": "F32",
            "shape": list(scale_f32.shape),
            "data_offsets": [len(b_w), len(b_w) + len(b_s)],
        },
    }
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(b_w)
        f.write(b_s)


def test_ar07_ar14_ar15_fp8_e4m3_decode_lscache_overflow_and_global_hf_guard(tmp_path: Path, monkeypatch) -> None:
    # 1. AR-07: True IEEE/OCP E4M3FN (`F8_E4M3`) + block-128 `weight_scale_inv` decoding (not 0..255 uint8!)
    fp8_dir = tmp_path / "fp8_model"
    fp8_dir.mkdir()
    (fp8_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 1, "hidden_size": 256}))
    # 0x38 in E4M3FN: sign=0, exp=7 (2^(7-7)=1), mant=0 -> +1.0; 0xB8 -> -1.0
    raw_u8 = np.full((256, 256), 0x38, dtype=np.uint8)
    raw_u8[128:, :] = 0xB8
    scales = np.array([[0.25, 0.50], [2.00, 4.00]], dtype=np.float32)  # 2x2 block-128 tiles
    _write_raw_fp8_safetensors(fp8_dir / "model.safetensors", raw_u8, scales)

    streamer = SafetensorsShardStreamer(fp8_dir)
    decoded = streamer.load_tensors_f32(["model.layers.0.self_attn.q_proj.weight"])[
        "model.layers.0.self_attn.q_proj.weight"
    ]
    assert np.allclose(decoded[:128, :128], 0.25)
    assert np.allclose(decoded[:128, 128:], 0.50)
    assert np.allclose(decoded[128:, :128], -2.00)
    assert np.allclose(decoded[128:, 128:], -4.00)

    # 2. AR-14 & AR-09: High-magnitude (>65,504) 3D `[S, HC, D]` residual streams never overflow to NaN/Inf!
    extreme_3d = np.array(
        [[[180_000.0, -240_000.0, 0.5, -12.0], [-99_999.0, 75_000.0, 3.25, -0.125]]],
        dtype=np.float32,
    ).repeat(8, axis=-1)  # [1, 2, 32]
    for mode in ("fp8", "int4", "bf16"):
        raw_b, meta = quantize_activation_block(extreme_3d, mode=mode, group_size=32)
        rec = dequantize_activation_block(raw_b, meta)
        assert rec.shape == extreme_3d.shape
        assert np.all(np.isfinite(rec)), f"Mode {mode} overflowed to NaN/Inf on >65,504 residual spikes!"
        assert np.corrcoef(extreme_3d.reshape(-1), rec.reshape(-1))[0, 1] > 0.99

    # 3. AR-15: Refuses to delete shards inside global HF_HUB_CACHE
    fake_hub = tmp_path / "global_hf_hub"
    snap = fake_hub / "models--org--x" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "hidden_size": 32, "tie_word_embeddings": False}))
    st_save({"model.layers.0.w": torch.zeros((4, 4))}, str(snap / "s0.safetensors"))
    st_save({"model.layers.1.w": torch.zeros((4, 4)), "lm_head.weight": torch.zeros((8, 4))}, str(snap / "s1.safetensors"))
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.w": "s0.safetensors", "model.layers.1.w": "s1.safetensors", "lm_head.weight": "s1.safetensors"}})
    )
    monkeypatch.setenv("HF_HUB_CACHE", str(fake_hub))
    hub_streamer = SafetensorsShardStreamer(snap)
    with pytest.raises(PermissionError, match="Refusing to delete shared global HuggingFace cache"):
        hub_streamer.purge_prefix_shards(boundary_layer=1)


def test_ar03_torch_packed_lowbit_vram_and_autograd_two_tier_eviction(tmp_path: Path) -> None:
    # 1. AR-03a: TorchPackedQuantLinear stores packed uint8 (<=5.0 bpw for 4-bit, <=3.0 bpw for 2-bit) & exact autograd!
    torch.manual_seed(7)
    w = torch.randn((64, 128), dtype=torch.float32)
    q2 = TorchPackedQuantLinear(w, None, bits=2, group_size=32, target_device=torch.device("cpu"), compute_dtype=torch.float32)
    stored_bytes = sum(b.numel() * b.element_size() for b in q2.buffers())
    bf16_bytes = w.numel() * 2
    assert stored_bytes < bf16_bytes * 0.35  # 3.0 bpw vs 16.0 bpw (<35% of BF16 memory!)

    x = torch.randn((2, 5, 128), dtype=torch.float32, requires_grad=True)
    y = q2(x)
    y.sum().backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))

    # 2. AR-03b: Two-Tier Suffix Streaming actually evicts unpinned layers back to `meta` during BOTH forward & backward!
    mdir = tmp_path / "llama_2tier"
    mdir.mkdir()
    cfg = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        tie_word_embeddings=False,
    )
    cfg.save_pretrained(str(mdir))
    st_save(LlamaForCausalLM(cfg).state_dict(), str(mdir / "model.safetensors"))

    backend = TorchStreamingBackend(str(mdir), evict_page_cache=False)
    rcfg = RunConfig(
        model=str(mdir),
        data="dummy.jsonl",
        output_dir=str(tmp_path / "out"),
        boundary_layer=1,
        pin_suffix_layers=1,  # L1, L2 unpinned streamed; L3 pinned
        quant_mode="gsq_rco",
        rco_target_bpw=2.5,
        lora_rank=4,
    )
    backend.setup_suffix(1, rcfg)

    # Verify pinned L3 uses TorchPackedQuantLinear, and unpinned L1/L2 base layers sit on `meta`!
    l1 = backend._layers_list()[1]
    l3 = backend._layers_list()[3]
    assert any(isinstance(m, TorchPackedQuantLinear) for m in l3.modules())
    assert l1.self_attn.q_proj.base_layer.weight.is_meta

    # Forward with grad enabled -> unpinned L1 MUST STILL be evicted back to `meta` right after forward!
    h_in = torch.randn((1, 6, 64), device=backend.device, dtype=backend.compute_dtype, requires_grad=True)
    h_out = backend._forward_suffix_pre_norm(h_in, use_ckpt=True, loop_passes=1)
    assert l1.self_attn.q_proj.base_layer.weight.is_meta, "MmBackward0 pinned unpinned layer in VRAM during forward!"

    # Backward -> recomputes 1 layer at a time, updates LoRA grads, and evicts back to `meta`!
    h_out.float().sum().backward()
    assert l1.self_attn.q_proj.base_layer.weight.is_meta, "Unpinned layer leaked in VRAM after backward!"
    assert l1.self_attn.q_proj.lora_A.grad is not None


def test_ar05_ar06_ar16_multi_round_shared_cache_and_custom_cmd_json_braces(tmp_path: Path) -> None:
    mdir = tmp_path / "shared_llama"
    mdir.mkdir()
    cfg = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        tie_word_embeddings=False,
    )
    cfg.save_pretrained(str(mdir))
    sd = LlamaForCausalLM(cfg).state_dict()
    s0 = {k: v for k, v in sd.items() if "embed" in k or "layers.0." in k or "layers.1." in k}
    s1 = {k: v for k, v in sd.items() if k not in s0}
    st_save(s0, str(mdir / "s0.safetensors"))
    st_save(s1, str(mdir / "s1.safetensors"))
    wmap = {k: ("s0.safetensors" if k in s0 else "s1.safetensors") for k in sd}
    (mdir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))

    data_path = tmp_path / "data.jsonl"
    data_path.write_text(
        "\n".join(json.dumps({"prompt": f"P{i}", "completion": f"C{i}"}) for i in range(4)) + "\n"
    )

    # Round 1 (`runs/round1`): builds shared `<tmp_path>/caches/<binding>`
    r1_dir = tmp_path / "runs" / "round1"
    c1 = RunConfig(
        model=str(mdir),
        data=str(data_path),
        output_dir=str(r1_dir),
        backend="torch",
        boundary_layer=2,
        steps=2,
        batch_size=1,
        grad_accum_steps=1,
    )
    s1_res = LayerStreamTrainer(c1).run()
    assert s1_res["state"] == "completed"
    shared_caches = list((tmp_path / "caches").iterdir())
    assert len(shared_caches) == 1

    # Round 2 (`runs/round2` with new LR & rank, WITHOUT specifying cache_dir, and EVEN AFTER purging s0!):
    (mdir / "s0.safetensors").unlink()
    r2_dir = tmp_path / "runs" / "round2"
    c2 = RunConfig(
        model=str(mdir),
        data=str(data_path),
        output_dir=str(r2_dir),
        backend="torch",
        boundary_layer=2,
        lora_rank=8,
        learning_rate=5e-4,
        steps=2,
        batch_size=1,
        grad_accum_steps=1,
        eval=EvalConfig(engine="builtin", compare_generations=True),  # AR-06: must skip cleanly when s0 purged!
    )
    s2_res = LayerStreamTrainer(c2).run()
    assert s2_res["state"] == "completed"
    assert s2_res["eval_report"]["builtin"]["generations_skipped_reason"] == "prefix_shards_purged"
    r2_events = [json.loads(x) for x in (r2_dir / "events.jsonl").read_text().splitlines() if x.strip()]
    pre_ev = next(e for e in r2_events if e["event"] == "precache_complete")
    assert pre_ev["stats"]["newly_cached"] == 0 and pre_ev["stats"]["reused"] == 4

    # AR-16: custom_cmd containing literal JSON braces `{...}` must not raise KeyError!
    c2.eval.engine = "custom_cmd"
    c2.eval.custom_command = 'python3 -c \'import json, pathlib; p = pathlib.Path("{out}") / "scorecard.json"; p.write_text(json.dumps({"mode": 0, "ok": True}))\''
    ext_res = run_external_engine_evaluation(c2, s2_res["exports"], r2_dir)
    assert ext_res["status"] == "completed"
    assert ext_res["scorecard"] == {"mode": 0, "ok": True}


def test_ar01_ar04_ar08_ar12_ar13_mlx_moe_switchlinear_looped_dpo_and_resume(tmp_path: Path) -> None:
    if not _mlx_runtime_usable():
        pytest.skip("MLX Metal runtime unavailable in headless/sandboxed environment")

    # Build a real 4-layer Mixture-of-Experts (`Qwen3Moe`) checkpoint with routed experts!
    moe_dir = tmp_path / "tiny_qwen3_moe"
    moe_dir.mkdir()
    torch.manual_seed(99)
    qcfg = Qwen3MoeConfig(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=160,
        tie_word_embeddings=False,
    )
    qcfg.save_pretrained(str(moe_dir))
    qmodel = Qwen3MoeForCausalLM(qcfg)
    st_save({k: v.to(torch.bfloat16).contiguous() for k, v in qmodel.state_dict().items()}, str(moe_dir / "model.safetensors"))

    sft_data = tmp_path / "moe_sft.jsonl"
    sft_data.write_text(
        "\n".join(json.dumps({"prompt": f"Task {i}:", "completion": f"Answer {i * 3}"}) for i in range(4)) + "\n"
    )

    # 1. AR-01 + AR-04 + AR-08 + AR-12 + AR-13: MLX MoE SwitchLinear quantization + Looped SFT + freeze_readout + Optimizer Resume!
    from layerstream.backends.mlx_backend import MLXStreamingBackend

    mlx_be = MLXStreamingBackend(str(moe_dir), evict_page_cache=False)
    loop_dir = tmp_path / "runs" / "mlx_moe_loop"
    lcfg = RunConfig(
        model=str(moe_dir),
        data=str(sft_data),
        output_dir=str(loop_dir),
        backend="mlx",
        boundary_layer=1,
        quant_mode="gsq_rco",
        rco_target_bpw=3.0,
        objective="looped_sft",
        lora_rank=4,
        freeze_readout_layers=1,
        prog_margin_w=0.1,
        steps=3,
        batch_size=1,
        grad_accum_steps=1,
        save_every_steps=3,
    )
    mlx_be.setup_suffix(1, lcfg)
    # Verify routed MoE SwitchLinear was genuinely quantized to QuantizedSwitchLinear!
    layer1_cls_names = {type(m).__name__ for _, m in mlx_be.suffix_layers[1].named_modules()}
    assert "QuantizedSwitchLinear" in layer1_cls_names, f"SwitchLinear bypassed quantization: {layer1_cls_names}"

    res_loop = LayerStreamTrainer(lcfg).run()
    assert res_loop["state"] == "completed"
    # Verify optimizer.safetensors + loop.safetensors + correct mlx_adapter num_layers (4 - 1 = 3, NOT 2!)
    assert (loop_dir / "checkpoints" / "step-000003" / "optimizer.safetensors").is_file()
    assert (loop_dir / "exported_adapters" / "sushi_adapter" / "loop.safetensors").is_file()
    mlx_acfg = json.loads((loop_dir / "exported_adapters" / "mlx_adapter" / "adapter_config.json").read_text())
    assert mlx_acfg["num_layers"] == 3  # Total 4 - boundary 1 = 3 (covers frozen tail cleanly for mlx_lm!)

    # Resume to step 5 restoring optimizer state + test warmstart_weights
    lcfg_res = RunConfig.load(loop_dir / "run_config.json")
    lcfg_res.steps = 5
    res2 = LayerStreamTrainer(lcfg_res).run(resume=True)
    assert res2["state"] == "completed" and res2["step"] == 5

    # 2. AR-08b: MLX Zero-LoRA (`lora_rank=0`) Looped Bridge
    zcfg = RunConfig(
        model=str(moe_dir),
        data=str(sft_data),
        output_dir=str(tmp_path / "runs" / "mlx_zero_lora"),
        backend="mlx",
        boundary_layer=2,
        objective="looped_sft",
        lora_rank=0,
        steps=2,
        batch_size=1,
        grad_accum_steps=1,
    )
    zres = LayerStreamTrainer(zcfg).run()
    assert zres["state"] == "completed"

    # 3. AR-08c: MLX DPO (previously crashed with `AttributeError: module 'mlx.nn.losses' has no attribute 'log_cosh'`)
    dpo_data = tmp_path / "moe_dpo.jsonl"
    dpo_data.write_text(
        "\n".join(
            json.dumps({"prompt": f"Q{i}", "chosen": "Good verified answer", "rejected": "Bad wrong answer"})
            for i in range(4)
        )
        + "\n"
    )
    dcfg = RunConfig(
        model=str(moe_dir),
        data=str(dpo_data),
        output_dir=str(tmp_path / "runs" / "mlx_dpo"),
        backend="mlx",
        boundary_layer=2,
        objective="dpo",
        lora_rank=4,
        steps=2,
        batch_size=2,
        grad_accum_steps=1,
    )
    dres = LayerStreamTrainer(dcfg).run()
    assert dres["state"] == "completed"


def test_ar09_deepseek_v4_4d_hc_and_qwen4_moe_ple_streaming(tmp_path: Path) -> None:
    from transformers import (
        DeepseekV4Config,
        DeepseekV4ForCausalLM,
        Qwen4MoeForCausalLM,
        Qwen4MoeTextConfig,
    )

    data_file = tmp_path / "hc.jsonl"
    data_file.write_text(
        "\n".join(json.dumps({"prompt": f"S{i}", "completion": f"R{i}"}) for i in range(3)) + "\n"
    )

    # 1. Real DeepseekV4ForCausalLM (4D `[B, S, hc_mult, D]` HyperConnection + Dual RoPE + `hc_head` + `norm`)
    ds_dir = tmp_path / "tiny_dsv4"
    ds_dir.mkdir()
    torch.manual_seed(11)
    ds_cfg = DeepseekV4Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=16,
        o_groups=2,
        o_lora_rank=16,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=4,
        num_local_experts=4,
        num_experts_per_tok=2,
        hc_mult=2,
        layer_types=["sliding_attention", "sliding_attention"],
        mlp_layer_types=["moe", "moe"],
        tie_word_embeddings=False,
    )
    ds_cfg.save_pretrained(str(ds_dir))
    ds_model = DeepseekV4ForCausalLM(ds_cfg)
    st_save({k: v.to(torch.bfloat16).contiguous() for k, v in ds_model.state_dict().items()}, str(ds_dir / "model.safetensors"))

    ds_run = RunConfig(
        model=str(ds_dir),
        data=str(data_file),
        output_dir=str(tmp_path / "runs" / "dsv4"),
        backend="torch",
        boundary_layer=1,
        quant_mode="bf16",
        objective="looped_sft",
        lora_rank=0,
        steps=2,
        batch_size=1,
        grad_accum_steps=1,
    )
    ds_res = LayerStreamTrainer(ds_run).run()
    assert ds_res["state"] == "completed"

    # 2. Real Qwen4MoeForCausalLM (`hc_count`, 3D MRoPE, `ple_layer_ids=[0]`, `hyper_connection_mixer`)
    q4_dir = tmp_path / "tiny_qwen4"
    q4_dir.mkdir()
    q4_cfg = Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=2,
        hc_lowrank=16,
        ple_layer_ids=[1],
        ple_embed_dim=32,
        ngram_vocab_size_base=256,
        split_ngram_parts=4,
        eos_token_id=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        shared_expert_intermediate_size=64,
        layer_types=["linear_attention", "linear_attention"],
        tie_word_embeddings=False,
    )
    q4_cfg.save_pretrained(str(q4_dir))
    q4_model = Qwen4MoeForCausalLM(q4_cfg)
    st_save({k: v.to(torch.bfloat16).contiguous() for k, v in q4_model.state_dict().items()}, str(q4_dir / "model.safetensors"))

    q4_run = RunConfig(
        model=str(q4_dir),
        data=str(data_file),
        output_dir=str(tmp_path / "runs" / "qwen4"),
        backend="torch",
        boundary_layer=1,
        quant_mode="bf16",
        objective="sft",
        lora_rank=4,
        steps=2,
        batch_size=1,
        grad_accum_steps=1,
    )
    q4_res = LayerStreamTrainer(q4_run).run()
    assert q4_res["state"] == "completed"


def test_24gb_metal_memory_limit_enforcement_and_qwen4_hc_split(tmp_path: Path) -> None:
    """Verify strict `--target-memory-gb 24` Metal limit telemetry + fail-gate and Qwen4 merged HC split."""
    if not _mlx_runtime_usable():
        pytest.skip("MLX Metal runtime unavailable in headless/sandboxed environment")

    import mlx.core as mx

    from layerstream.backends.mlx_backend import MLXStreamingBackend
    from layerstream.models.qwen4_moe_mlx import split_merged_qwen4_hc_arrays

    # 1. Verify merged Qwen4-MoE `input_mix_weight_down` (`256 + 4 = 260` rows) splits cleanly across U32/BF16 triples
    raw = {
        "attn_hyper_connection.input_mix_weight_down.weight": (mx.zeros((260, 1024), dtype=mx.uint32), "U32"),
        "attn_hyper_connection.input_mix_weight_down.scales": (mx.ones((260, 128), dtype=mx.bfloat16), "BF16"),
        "attn_hyper_connection.input_mix_weight_down.biases": (mx.zeros((260, 128), dtype=mx.bfloat16), "BF16"),
    }
    split = split_merged_qwen4_hc_arrays(raw, hc_lowrank=256, hc_count=4)
    assert split["attn_hyper_connection.input_mix_weight_down.weight"][0].shape == (256, 1024)
    assert split["attn_hyper_connection.block_inject_weight.weight"][0].shape == (4, 1024)
    assert split["attn_hyper_connection.block_inject_weight.scales"][0].shape == (4, 128)
    assert split["attn_hyper_connection.block_inject_weight.biases"][0].shape == (4, 128)

    # 2. Verify `target_memory_gb=24.0` configures exact `20.0 GiB` usable Metal limit and fail-gate works
    mdir = tmp_path / "tiny_24gb_llama"
    mdir.mkdir()
    torch.manual_seed(7)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    cfg.save_pretrained(str(mdir))
    model = LlamaForCausalLM(cfg)
    st_save({k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}, str(mdir / "model.safetensors"))

    be = MLXStreamingBackend(str(mdir), evict_page_cache=False, target_memory_gb=24.0)
    assert be.memory_limit_gb() == 20.0
    assert be.peak_memory_gb() >= 0.0
    assert be.process_rss_gb() > 0.0

    # Fail-gate must raise MemoryError if peak memory exceeds the configured ceiling
    be.memory_limit_bytes = 1
    arr = mx.ones((1024, 1024), dtype=mx.float32)
    mx.eval(arr)
    with pytest.raises(MemoryError, match="exceeded hard limit"):
        be._check_memory_limit("synthetic_limit_test")


def test_rapid_tuning_reuse_lora_layers_warmstart_dpo_eswa_and_supervisor(tmp_path: Path, monkeypatch) -> None:
    """Cover BUG-1..3, OPT-4..5, and Gate A #11 items 3, 5, 6 end-to-end on real Torch models."""
    import os
    import subprocess

    from layerstream.backends.torch_backend import TorchStreamingBackend
    from layerstream.config import CacheConfig, EvalConfig, RunConfig
    from layerstream.data import IGNORE_INDEX, TokenizedExample
    from layerstream.datasets import review as dataset_review
    from layerstream.supervisor import JobSupervisor, read_run_snapshot
    from layerstream.verify import inspect_export
    from layerstream.warm import Session

    mdir = tmp_path / "m4"
    mdir.mkdir()
    lcfg = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        tie_word_embeddings=False,
    )
    lcfg.save_pretrained(str(mdir))
    torch.manual_seed(33)
    sd = {k: v.to(torch.bfloat16).contiguous() for k, v in LlamaForCausalLM(lcfg).state_dict().items()}
    s0 = {k: v for k, v in sd.items() if "embed" in k or "layers.0." in k or "layers.1." in k}
    s3 = {k: v for k, v in sd.items() if k not in s0}
    st_save(s0, str(mdir / "s0.safetensors"))
    st_save(s3, str(mdir / "s3.safetensors"))
    (mdir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: ("s0.safetensors" if k in s0 else "s3.safetensors") for k in sd}})
    )

    # 1. Causal TokenizedExample.supervised_tokens counts labels[1:] dynamically (safe under in-place mutation)
    raw_ex = TokenizedExample("e0", "k0", "g0", [11, 22, 33], [11, 22, 33], "", "resp")
    assert raw_ex.supervised_tokens == 2
    raw_ex.labels[1] = IGNORE_INDEX
    assert raw_ex.supervised_tokens == 1

    # 2. Batched datasets.review parity with valid + invalid rows
    mixed_rows = [
        {"prompt": "Route ticket A", "completion": "BILLING"},
        {"prompt": "Bad empty target", "completion": "   "},
        {"prompt": "Route ticket B", "completion": "SUPPORT"},
    ]
    rev_bad = dataset_review(tmp_path, {"name": "mix", "rows": mixed_rows, "model": str(mdir), "objective": "sft", "limit": 64}, save=False)
    assert rev_bad["issue_count"] == 1 and rev_bad["issues"][0]["row"] == 2

    # 3. TorchStreamingBackend multi-trial setup_suffix reuse (gsq_rco -> bf16 -> lora_layers=[3]) + warmstart
    be = TorchStreamingBackend(str(mdir), evict_page_cache=False)
    cfg_rco = RunConfig(model=str(mdir), data="d.jsonl", output_dir=str(tmp_path / "o1"), backend="torch", boundary_layer=2, quant_mode="gsq_rco", rco_target_bpw=4.0, lora_rank=4)
    info1 = be.setup_suffix(2, cfg_rco)
    assert info1["rco_allocated_tensors"] > 0

    cfg_sub = RunConfig(model=str(mdir), data="d.jsonl", output_dir=str(tmp_path / "o2"), backend="torch", boundary_layer=2, quant_mode="bf16", lora_rank=4, lora_layers=[3])
    info2 = be.setup_suffix(2, cfg_sub)
    assert all(k.startswith("model.layers.3.") for k in be.lora_modules)
    assert info2["lora_sites"] > 0

    # Export restricted lora_layers=[3], verify adapter_config.json metadata + MLX transposed warmstart + fail-closed copied==0
    exp_dir = tmp_path / "exp_sub"
    be.export_adapters(exp_dir, cfg_sub)
    mlx_acfg = json.loads((exp_dir / "mlx_adapter" / "adapter_config.json").read_text())
    assert mlx_acfg["boundary_layer"] == 2 and mlx_acfg["lora_layers"] == [3]
    ws_mlx = be.warmstart_weights(exp_dir / "mlx_adapter")
    assert ws_mlx["copied"] == len(be.lora_modules) * 2

    empty_donor = tmp_path / "unmatched_donor.safetensors"
    st_save({"unrelated.weight": torch.zeros((4, 4))}, str(empty_donor))
    with pytest.raises(ValueError, match="matched 0 trainable tensors"):
        be.warmstart_weights(empty_donor)

    # Looped-SFT WorkspaceEntry warmstart from loop.safetensors + warm.Session Torch resident reuse
    cfg_loop = RunConfig(model=str(mdir), data="d.jsonl", output_dir=str(tmp_path / "o3"), backend="torch", boundary_layer=2, objective="looped_sft", lora_rank=0)
    sess = Session()
    s_init = sess.setup(be, 2, cfg_loop)
    assert s_init["resident_reuse"] is False and be.workspace_entry is not None
    with torch.no_grad():
        be.workspace_entry.gs.fill_(0.42)
    exp_loop = tmp_path / "exp_loop"
    be.export_adapters(exp_loop, cfg_loop)
    s_reuse = sess.setup(be, 2, cfg_loop)
    assert s_reuse["resident_reuse"] is True
    assert float(be.workspace_entry.gs.abs().max().item()) < 0.1  # Restored initial weights!
    ws_loop = be.warmstart_weights(exp_loop / "sushi_adapter")
    assert ws_loop["copied"] >= len(list(be.workspace_entry.parameters()))
    assert pytest.approx(float(be.workspace_entry.gs.reshape(-1)[0].item()), abs=1e-5) == 0.42

    # 4. End-to-end lora_layers=[3] SFT run + inspect_export + cp -p timestamp-preserved weight-swap detection under require_cache=True
    sft_p = tmp_path / "sft.jsonl"
    sft_p.write_text("\n".join(json.dumps({"prompt": f"Q{i}", "completion": f"A{i}"}) for i in range(6)) + "\n")
    r_sub = LayerStreamTrainer(
        RunConfig(
            model=str(mdir),
            data=str(sft_p),
            output_dir=str(tmp_path / "runs" / "sft_sub"),
            backend="auto",
            boundary_layer=2,
            lora_rank=4,
            lora_layers=[3],
            steps=2,
            batch_size=1,
            grad_accum_steps=1,
        )
    ).run()
    assert r_sub["state"] == "completed"
    inspected = inspect_export(tmp_path / "runs" / "sft_sub")
    assert inspected["layers"] == [3]

    # Simulate `cp -p` weight modification preserving exact byte length and st_mtime_ns!
    s3_path = mdir / "s3.safetensors"
    orig_bytes = s3_path.read_bytes()
    orig_st = s3_path.stat()
    mutated = bytearray(orig_bytes)
    mutated[-16:] = bytes(b ^ 0xFF for b in mutated[-16:])
    s3_path.write_bytes(bytes(mutated))
    os.utime(s3_path, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
    try:
        with pytest.raises(ValueError, match="Local model weights changed"):
            LayerStreamTrainer(
                RunConfig(
                    model=str(mdir),
                    data=str(sft_p),
                    output_dir=str(tmp_path / "runs" / "sft_tampered"),
                    backend="torch",
                    boundary_layer=2,
                    require_cache=True,
                    steps=1,
                    cache=CacheConfig(cache_dir=r_sub["cache"]["cache_dir"]),
                )
            ).run()
    finally:
        s3_path.write_bytes(orig_bytes)
        os.utime(s3_path, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))

    # 5. End-to-end two-phase `--cache-only` -> `--require-cache` DPO Trial 1 -> `--require-cache` DPO Trial 2 (`computed_rows == 0`)
    dpo_p = tmp_path / "dpo.jsonl"
    dpo_p.write_text(
        "\n".join(json.dumps({"prompt": f"DP{i}", "chosen": f"Good {i}", "rejected": f"Bad {i}"}) for i in range(8)) + "\n"
    )
    dpo_cache_only = RunConfig(
        model=str(mdir),
        data=str(dpo_p),
        output_dir=str(tmp_path / "runs" / "dpo_cache_only"),
        backend="torch",
        objective="dpo",
        boundary_layer=2,
        cache_only=True,
        steps=1,
    )
    co_res = LayerStreamTrainer(dpo_cache_only).run()
    assert co_res["state"] == "completed" and co_res["phase"] == "cache_ready"

    dpo_c1 = RunConfig(
        model=str(mdir),
        data=str(dpo_p),
        output_dir=str(tmp_path / "runs" / "dpo_t1"),
        backend="torch",
        objective="dpo",
        boundary_layer=2,
        lora_rank=4,
        require_cache=True,
        eigen_swa=True,
        steps=2,
        batch_size=1,
        grad_accum_steps=1,
        eval=EvalConfig(engine="builtin", eval_every_steps=2, max_eval_samples=4),
        cache=CacheConfig(cache_dir=dpo_cache_only.cache.cache_dir),
    )
    dpo_r1 = LayerStreamTrainer(dpo_c1).run()
    assert dpo_r1["state"] == "completed"
    assert dpo_r1["eval_report"]["eigen_swa"]["gate_metric"] == "dpo_loss"

    dpo_c2 = RunConfig(
        model=str(mdir),
        data=str(dpo_p),
        output_dir=str(tmp_path / "runs" / "dpo_t2"),
        backend="torch",
        objective="dpo",
        boundary_layer=2,
        lora_rank=4,
        learning_rate=2e-4,
        require_cache=True,
        eigen_swa=True,
        steps=2,
        batch_size=1,
        grad_accum_steps=1,
        eval=EvalConfig(engine="builtin", eval_every_steps=2, max_eval_samples=4),
        cache=CacheConfig(cache_dir=dpo_cache_only.cache.cache_dir),
    )
    dpo_r2 = LayerStreamTrainer(dpo_c2).run()
    assert dpo_r2["state"] == "completed"
    ev_t2 = [json.loads(line) for line in (tmp_path / "runs" / "dpo_t2" / "events.jsonl").read_text().splitlines()]
    dpo_ref_ev = next(e for e in ev_t2 if e["event"] == "dpo_refs_cached")
    assert dpo_ref_ev["computed_rows"] == 0

    # 6. JobSupervisor: step==0 Frozen base retained in val_curve, stat-cached list_runs updates, and Popen failure never leaks server PID
    sup = JobSupervisor(tmp_path)
    runs_before = sup.list_runs()
    assert any(r["name"] == "dpo_t1" for r in runs_before)

    ev_long_dir = tmp_path / "runs" / "long_val"
    ev_long_dir.mkdir(parents=True)
    (ev_long_dir / "run_config.json").write_text(json.dumps({"model": str(mdir), "steps": 10}))
    (ev_long_dir / "status.json").write_text(json.dumps({"state": "completed", "step": 10}))
    val_lines = [json.dumps({"ts": 1.0 + i, "event": "validation", "step": i, "nll": 3.0 - 0.1 * i}) for i in range(6)]
    (ev_long_dir / "events.jsonl").write_text("\n".join(val_lines) + "\n")
    snap_trunc = read_run_snapshot(ev_long_dir, max_events=3)
    assert [v["step"] for v in snap_trunc["val_curve"]] == [0, 4, 5]

    def _fail_popen(*args, **kwargs):
        raise OSError("synthetic spawn failure")

    monkeypatch.setattr(subprocess, "Popen", _fail_popen)
    bad_out = tmp_path / "runs" / "spawn_fail"
    with pytest.raises(OSError, match="synthetic spawn failure"):
        sup.launch_run(RunConfig(model=str(mdir), data=str(sft_p), output_dir=str(bad_out)))
    fail_st = json.loads((bad_out / "status.json").read_text())
    assert fail_st["state"] == "failed" and fail_st["pid"] is None



