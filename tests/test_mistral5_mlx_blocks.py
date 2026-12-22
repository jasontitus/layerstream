"""Unit, Zig-oracle, and MLX autograd/checkpoint tests for `layerstream.models.mistral5_mlx`."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

_WORKTREE_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _WORKTREE_SRC not in sys.path:
    sys.path.insert(0, _WORKTREE_SRC)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from mlx.nn.utils import checkpoint as nn_checkpoint  # noqa: E402
from mlx.utils import tree_flatten, tree_map  # noqa: E402

from layerstream.models.mistral5_mlx import (  # noqa: E402
    DenseBF16MoEExperts,
    DictMistral5Loader,
    Mistral5DenseFFN,
    Mistral5GDP,
    Mistral5Linear,
    Mistral5LoRALinear,
    Mistral5MoE,
    Mistral5Params,
    WideResidualConnect,
    WideResidualConnection,
    build_mistral5_layer,
    collect_lora_tensors,
    init_wide_streams,
    mistral5_layer_norm_bf16,
    mistral5_squared_relu,
    readout_wide_streams,
    restore_lora_tensors,
    valid_dsa_cut_layers,
    wide_stream_read,
    wide_stream_write,
)

FIXTURES_DIR = Path(
    os.environ.get("LAYERSTREAM_MISTRAL5_FIXTURES", "/nonexistent/mistral5_fixtures")
)

FLASH_422B_RAW: dict[str, Any] = {
    "dim": 5632,
    "n_layers": 92,
    "head_dim": 256,
    "hidden_dim": 22528,
    "n_heads": 32,
    "n_kv_heads": 1,
    "norm_eps": 1e-5,
    "vocab_size": 262144,
    "max_position_embeddings": 1048576,
    "nope": "nope",
    "dsa": {
        "topk": 2048,
        "n_heads": 8,
        "head_dim": 128,
        "rope_head_dim": 0,
        "match_nope": True,
        "ssmax_scaling": False,
        "norm_eps": 1e-6,
        "sharing": (
            "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,"
            "full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,"
            "off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,"
            "off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,"
            "off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off"
        ),
        "fp8_indexer": True,
        "fp8_kv_cache": True,
    },
    "moe": {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "routed_scale": 3.16,
        "expert_hidden_dim": 7168,
        "num_shared_experts": 1,
        "expert_latent_dim": 1536,
        "expert_latent_rms_norm": True,
        "shortcut_moe_pos1": True,
        "experts_fake_quant": "mxfp4",
        "renorm_strategy": "NORMALIZED_SIGMOID",
        "use_load_balancing_bias": True,
        "router_bias_space": "logit",
    },
    "hybrid_layer_pattern": (
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
    ),
    "layer_naming_convention": "megatron",
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": True,
    "gdp": {
        "n_qk_heads": 40,
        "n_v_heads": 40,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "decay": {"activation": "softplus", "lower_bound": -20.0},
        "num_householder": 3,
    },
    "residual": {
        "wide_residual": {
            "num_residuals": 3,
            "wide_embedding": False,
            "write_init_scale": 0.01,
            "retention": {"init": 0.999, "max_forget": 0.1},
        }
    },
}


# ---------------------------------------------------------------------------
# Helpers for Synthetic Loaders & Two-Step LoRA Autograd Checks
# ---------------------------------------------------------------------------


def _rand_bf16(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.08) -> mx.array:
    arr = (rng.standard_normal(shape) * scale).astype(np.float32)
    return mx.array(arr).astype(mx.bfloat16)


def _rand_f32(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.2) -> mx.array:
    return mx.array((rng.standard_normal(shape) * scale).astype(np.float32))


def _populate_synthetic_layer_tensors(
    tensors: dict[str, mx.array],
    moe_banks: dict[int, DenseBF16MoEExperts],
    params: Mistral5Params,
    layer_idx: int,
    rng: np.random.Generator,
    *,
    omit_shared_dsa_kv: bool = False,
) -> None:
    spec = params.sublayer_spec(layer_idx)
    if spec.is_noop:
        return

    p = f"layers.{layer_idx}"
    d = params.dim
    r = params.num_residuals

    def _add_wide(branch: str) -> None:
        tensors[f"{p}.{branch}_connection.reader.read_logit"] = _rand_f32(rng, (r,), 0.3)
        tensors[f"{p}.{branch}_connection.writer.write_logit"] = _rand_f32(rng, (r,), 0.3)
        tensors[f"{p}.{branch}_connection.writer.discount.retention_logit"] = _rand_f32(
            rng, (r,), 0.3
        )
        tensors[f"{p}.{branch}_norm.weight"] = mx.array(
            (1.0 + 0.1 * rng.standard_normal((d,))).astype(np.float32)
        ).astype(mx.bfloat16)

    if spec.attention_type == "gdp":
        _add_wide("attention")
        g = params.gdp
        tensors[f"{p}.attention.wq.weight"] = _rand_bf16(rng, (g.qk_dim, d))
        tensors[f"{p}.attention.wk.weight"] = _rand_bf16(rng, (g.k_proj_dim, d))
        tensors[f"{p}.attention.wv.weight"] = _rand_bf16(rng, (g.v_proj_dim, d))
        tensors[f"{p}.attention.wo.weight"] = _rand_bf16(rng, (d, g.v_dim))
        tensors[f"{p}.attention.wo_gate.weight"] = _rand_bf16(rng, (g.v_dim, d))
        tensors[f"{p}.attention.w_beta.weight"] = _rand_bf16(rng, (g.beta_dim, d))
        tensors[f"{p}.attention.w_decay.weight"] = _rand_bf16(rng, (g.n_v_heads, d))
        tensors[f"{p}.attention.q_conv1d.weight"] = _rand_bf16(
            rng, (g.qk_dim, g.conv_kernel_size), 0.25
        )
        tensors[f"{p}.attention.k_conv1d.weight"] = _rand_bf16(
            rng, (g.k_proj_dim, g.conv_kernel_size), 0.25
        )
        tensors[f"{p}.attention.v_conv1d.weight"] = _rand_bf16(
            rng, (g.v_proj_dim, g.conv_kernel_size), 0.25
        )
        tensors[f"{p}.attention.o_norm.weight"] = mx.array(
            (1.0 + 0.1 * rng.standard_normal((g.v_dim,))).astype(np.float32)
        ).astype(mx.bfloat16)
        tensors[f"{p}.attention.decay.A_log"] = _rand_f32(rng, (g.n_v_heads,), 0.2) - 1.0
        tensors[f"{p}.attention.decay.dt_bias"] = _rand_f32(rng, (g.n_v_heads,), 0.2)

    elif spec.attention_type == "dsa":
        _add_wide("attention")
        q_dim = params.n_heads * params.head_dim
        kv_dim = params.n_kv_heads * params.head_dim
        tensors[f"{p}.attention.wq.weight"] = _rand_bf16(rng, (q_dim, d))
        if not (omit_shared_dsa_kv and spec.dsa_sharing_mode == "shared"):
            tensors[f"{p}.attention.wk.weight"] = _rand_bf16(rng, (kv_dim, d))
            tensors[f"{p}.attention.wv.weight"] = _rand_bf16(rng, (kv_dim, d))
        tensors[f"{p}.attention.wo.weight"] = _rand_bf16(rng, (d, q_dim))
        if spec.has_indexer:
            idx = params.dsa
            tensors[f"{p}.attention.indexer.wq_b.weight"] = _rand_bf16(
                rng, (idx.n_heads * idx.head_dim, d)
            )
            tensors[f"{p}.attention.indexer.wk.weight"] = _rand_bf16(rng, (idx.head_dim, d))
            tensors[f"{p}.attention.indexer.weights_proj.weight"] = _rand_bf16(
                rng, (idx.n_heads, d), 0.4
            )
            tensors[f"{p}.attention.indexer.q_input_norm.weight"] = mx.ones(
                (d,), dtype=mx.bfloat16
            )
            tensors[f"{p}.attention.indexer.q_input_norm.bias"] = _rand_bf16(rng, (d,), 0.05)
            tensors[f"{p}.attention.indexer.k_norm.weight"] = mx.ones(
                (idx.head_dim,), dtype=mx.bfloat16
            )
            tensors[f"{p}.attention.indexer.k_norm.bias"] = _rand_bf16(
                rng, (idx.head_dim,), 0.05
            )

    if spec.ffn_type == "dense":
        _add_wide("ffn")
        tensors[f"{p}.ffn.ffn.w1.weight"] = _rand_bf16(rng, (params.hidden_dim, d), 0.2)
        tensors[f"{p}.ffn.ffn.w2.weight"] = _rand_bf16(rng, (d, params.hidden_dim), 0.2)
    elif spec.ffn_type == "moe":
        _add_wide("ffn")
        m = params.moe
        if m.shortcut_moe_pos1:
            tensors[f"{p}.shortcut_moe_reader.read_logit"] = _rand_f32(rng, (r,), 0.3)
            tensors[f"{p}.shortcut_moe_pre_norm.weight"] = mx.array(
                (1.0 + 0.1 * rng.standard_normal((d,))).astype(np.float32)
            ).astype(mx.bfloat16)
        tensors[f"{p}.gate.weight"] = _rand_bf16(rng, (m.num_experts, d), 0.2)
        tensors[f"{p}.router_biases"] = _rand_f32(rng, (m.num_experts,), 0.05)
        tensors[f"{p}.routed_expert_down_proj.weight"] = _rand_bf16(rng, (m.latent_dim, d), 0.15)
        tensors[f"{p}.routed_expert_norm.weight"] = mx.array(
            (1.0 + 0.1 * rng.standard_normal((m.latent_dim,))).astype(np.float32)
        ).astype(mx.bfloat16)
        tensors[f"{p}.routed_expert_up_proj.weight"] = _rand_bf16(rng, (d, m.latent_dim), 0.15)
        tensors[f"{p}.shared_experts.w1.weight"] = _rand_bf16(rng, (m.shared_hidden_dim, d), 0.2)
        tensors[f"{p}.shared_experts.w2.weight"] = _rand_bf16(rng, (d, m.shared_hidden_dim), 0.2)
        w1_bank = _rand_bf16(rng, (m.num_experts, m.expert_hidden_dim, m.latent_dim), 0.2)
        w2_bank = _rand_bf16(rng, (m.num_experts, m.latent_dim, m.expert_hidden_dim), 0.2)
        moe_banks[layer_idx] = DenseBF16MoEExperts(w1_bank, w2_bank)


def _verify_lora_checkpoint_and_two_step_grads(
    module: nn.Module,
    run_forward: Any,
    target: mx.array,
    *,
    lr: float = 0.25,
) -> dict[str, tuple[float, float]]:
    """Verify:
    1. Trainable parameters consist exclusively of `lora_a` and `lora_b`.
    2. Step 0 (`lora_b == 0`): `nn.value_and_grad` matches `nn.checkpoint`, all grads are finite,
       and `lora_b` receives non-zero gradients on every LoRA projection.
    3. After 1 SGD step (`lora_b <- lora_b - lr * grad_b`): BOTH `lora_a` AND `lora_b` receive
       strictly non-zero finite gradients under `nn.checkpoint` + `nn.value_and_grad`.
    """
    flat_trainable = tree_flatten(module.trainable_parameters())
    assert len(flat_trainable) > 0, "Expected trainable LoRA parameters"
    for name, arr in flat_trainable:
        assert name.endswith((".lora_a", ".lora_b")) or name in ("lora_a", "lora_b"), (
            f"Non-LoRA tensor leaked into trainable_parameters: {name}"
        )
        assert arr.dtype == mx.float32

    def loss_plain() -> mx.array:
        out = run_forward(False)
        diff = out.astype(mx.float32) - target.astype(mx.float32)
        return mx.mean(diff * diff)

    def loss_ckpt() -> mx.array:
        out = run_forward(True)
        diff = out.astype(mx.float32) - target.astype(mx.float32)
        return mx.mean(diff * diff)

    vg_plain = nn.value_and_grad(module, loss_plain)
    vg_ckpt = nn.value_and_grad(module, loss_ckpt)

    l0_plain, g0_plain = vg_plain()
    mx.eval(l0_plain, g0_plain)
    l0_ckpt, g0_ckpt = vg_ckpt()
    mx.eval(l0_ckpt, g0_ckpt)

    assert math.isfinite(float(l0_plain.item()))
    assert abs(float(l0_plain.item()) - float(l0_ckpt.item())) < 1e-6

    flat_g0_plain = dict(tree_flatten(g0_plain))
    flat_g0_ckpt = dict(tree_flatten(g0_ckpt))
    assert set(flat_g0_plain.keys()) == set(flat_g0_ckpt.keys())
    for k, gp in flat_g0_plain.items():
        gc = flat_g0_ckpt[k]
        assert bool(mx.all(mx.isfinite(gp)).item()), f"Non-finite plain grad at step 0 for {k}"
        assert bool(mx.all(mx.isfinite(gc)).item()), f"Non-finite ckpt grad at step 0 for {k}"
        max_diff = float(mx.max(mx.abs(gp - gc)).item())
        # Sparse DSA `.at[fidx].add(...)` uses parallel GPU FP32 atomics before rounding `dk`/`dv`
        # back to BF16, which can straddle a 1-ULP BF16 midpoint (~1.3e-3) across two independent runs.
        tol = 2e-3 if ("attention.wk." in k or "attention.wv." in k) else 1e-4
        assert max_diff < tol, f"Checkpoint vs plain grad mismatch on {k}: {max_diff}"
        if k.endswith("lora_b"):
            assert float(mx.max(mx.abs(gc)).item()) > 0.0, f"Zero step-0 grad on {k}"

    # Take 1 gradient step so `lora_b` becomes non-zero, then verify `lora_a` & `lora_b` grads!
    updated = tree_map(lambda p, g: p - lr * g, module.trainable_parameters(), g0_ckpt)
    module.update(updated)
    mx.eval(module.trainable_parameters())

    l1_ckpt, g1_ckpt = vg_ckpt()
    mx.eval(l1_ckpt, g1_ckpt)
    assert math.isfinite(float(l1_ckpt.item()))

    norms: dict[str, tuple[float, float]] = {}
    flat_g1 = dict(tree_flatten(g1_ckpt))
    lora_prefixes = sorted(
        {k[: -len(".lora_a")] if k.endswith(".lora_a") else "root" for k in flat_g1 if k.endswith("lora_a")}
    )
    for pref in lora_prefixes:
        ka = "lora_a" if pref == "root" else f"{pref}.lora_a"
        kb = "lora_b" if pref == "root" else f"{pref}.lora_b"
        ga = flat_g1[ka]
        gb = flat_g1[kb]
        assert bool(mx.all(mx.isfinite(ga)).item()), f"Non-finite step-1 grad on {ka}"
        assert bool(mx.all(mx.isfinite(gb)).item()), f"Non-finite step-1 grad on {kb}"
        na = float(mx.max(mx.abs(ga)).item())
        nb = float(mx.max(mx.abs(gb)).item())
        assert na > 0.0, f"Zero step-1 lora_a grad on {ka}"
        assert nb > 0.0, f"Zero step-1 lora_b grad on {kb}"
        norms[pref] = (na, nb)
    return norms


# ---------------------------------------------------------------------------
# 1. Real Fixture Config & Consolidated Index Verification
# ---------------------------------------------------------------------------


def test_parse_real_nemochonk_nano_params_and_index() -> None:
    if not (FIXTURES_DIR / "params.json").is_file():
        pytest.skip(f"Staged fixtures not present at {FIXTURES_DIR}")

    params = Mistral5Params.from_dir(FIXTURES_DIR)
    assert params.dim == 3072
    assert params.n_layers == 72
    assert params.n_blocks == 40
    assert params.num_gdp_layers == 32
    assert params.num_dsa_layers == 8
    assert params.num_moe_layers == 28
    assert params.num_dense_ffn_layers == 4
    assert params.head_dim == 256
    assert params.hidden_dim == 12288
    assert params.n_heads == 16
    assert params.n_kv_heads == 1
    assert params.norm_eps == pytest.approx(1e-5)
    assert params.squared_relu_tanh_clamp_scale == pytest.approx(16.0)
    assert params.wide_residual.num_residuals == 3
    assert params.wide_residual.max_forget == pytest.approx(0.1)
    assert params.gdp.num_householder == 3
    assert params.gdp.conv_kernel_size == 4
    assert params.gdp.lower_bound is None
    assert params.moe.num_experts == 512
    assert params.moe.top_k == 10
    assert params.moe.routed_scale == pytest.approx(3.16)
    assert params.moe.latent_dim == 768
    assert params.moe.expert_latent_rms_norm is True
    assert params.moe.shortcut_moe_pos1 is True
    assert params.moe.bias_on_score is True

    assert params.dsa_sublayers == (5, 12, 21, 30, 39, 48, 57, 64)
    assert params.dense_ffn_sublayers == (1, 3, 69, 71)
    assert len(params.absorbed_moe_sublayers) == 28
    assert len(params.active_sublayers) == 44

    # All 8 DSA sublayers in Nano are `full` providers with zero `shared` consumers
    assert valid_dsa_cut_layers(params) == list(range(72))
    assert valid_dsa_cut_layers(params, exclude_absorbed_moe_slots=True) == list(
        params.active_sublayers
    )

    # Verify exact sublayer tensor ownership against staged consolidated.safetensors.index.json
    index_path = FIXTURES_DIR / "consolidated.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        keys_by_sublayer: dict[int, set[str]] = {i: set() for i in range(params.n_layers)}
        for key in weight_map:
            if key.startswith("layers."):
                parts = key.split(".", 2)
                keys_by_sublayer[int(parts[1])].add(parts[2])

        for i, spec in enumerate(params.sublayers):
            sub_keys = keys_by_sublayer[i]
            if spec.is_absorbed_moe:
                assert len(sub_keys) == 0, f"Absorbed 'E' sublayer {i} should have 0 tensors"
            elif spec.attention_type == "gdp" and spec.ffn_type is None:
                assert "attention.wq.weight" in sub_keys
                assert "attention.decay.A_log" in sub_keys
                assert not any(k.startswith(("ffn", "gate.")) for k in sub_keys)
            elif spec.attention_type is None and spec.ffn_type == "dense":
                assert "ffn.ffn.w1.weight" in sub_keys
                assert "ffn.ffn.w2.weight" in sub_keys
                assert not any(k.startswith("attention") for k in sub_keys)
            elif spec.attention_type in ("gdp", "dsa") and spec.ffn_type == "moe":
                assert "attention.wq.weight" in sub_keys
                assert "gate.weight" in sub_keys
                assert "router_biases" in sub_keys
                assert "shortcut_moe_pre_norm.weight" in sub_keys
                assert "shortcut_moe_reader.read_logit" in sub_keys
                assert "routed_expert_down_proj.weight" in sub_keys
                assert "routed_expert_norm.weight" in sub_keys
                assert "shared_experts.w1.weight" in sub_keys


def test_parse_flash_422b_and_dsa_sharing_boundaries() -> None:
    flash = Mistral5Params.from_dict(FLASH_422B_RAW)
    assert flash.n_layers == 92
    assert flash.n_blocks == 52
    assert flash.num_gdp_layers == 40
    assert flash.num_dsa_layers == 12
    assert flash.num_moe_layers == 36
    assert flash.num_dense_ffn_layers == 4
    assert flash.gdp.lower_bound == pytest.approx(-20.0)
    assert flash.moe.router_bias_space == "logit"
    assert flash.moe.bias_on_score is False
    assert valid_dsa_cut_layers(flash) == list(range(92))

    # Test producer -> consumer DSA sharing (`mistral5_config.zig:618-630`: "M-**E*")
    shared_raw = dict(FLASH_422B_RAW)
    shared_raw["n_layers"] = 6
    shared_raw["hybrid_layer_pattern"] = "M-**E*"
    shared_raw["dsa"] = dict(FLASH_422B_RAW["dsa"])
    shared_raw["dsa"]["sharing"] = "off,off,full,shared,off,off"
    shared_params = Mistral5Params.from_dict(shared_raw)

    assert shared_params.sublayers[2].has_indexer is True
    assert shared_params.sublayers[2].use_sparse is True
    assert shared_params.sublayers[3].has_indexer is False
    assert shared_params.sublayers[3].use_sparse is True
    assert shared_params.sublayers[3].dsa_producer_sublayer == 2
    assert shared_params.sublayers[5].has_indexer is False
    assert shared_params.sublayers[5].use_sparse is False
    # Cut K=3 splits producer=2 from consumer=3, so K=3 must be excluded!
    assert valid_dsa_cut_layers(shared_params) == [0, 1, 2, 4, 5]
    assert valid_dsa_cut_layers(shared_params, exclude_absorbed_moe_slots=True) == [0, 1, 2, 5]

    # Consumer before any producer must fail validation just like Zig `error.InvalidDsaSharing`
    bad_raw = dict(shared_raw)
    bad_raw["dsa"] = dict(shared_raw["dsa"])
    bad_raw["dsa"]["sharing"] = "off,off,shared,full,off,off"
    with pytest.raises(ValueError, match="without an earlier 'full' provider"):
        Mistral5Params.from_dict(bad_raw)


# ---------------------------------------------------------------------------
# 2. Exact `sushi v1.11.0` Zig Reference Mathematical Oracles
# ---------------------------------------------------------------------------


def test_wide_residual_matches_zig_oracles() -> None:
    assert WideResidualConnection is WideResidualConnect

    # Oracle 1: `mistral5_wide_res.zig:260-272`
    # x stream-major [3, 2]: [[2, 0], [0, 2], [-2, 0]]
    streams = mx.array([[[[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0]]]], dtype=mx.float32)
    update = mx.array([[[1.0, 2.0]]], dtype=mx.bfloat16)
    extra = mx.array([[[1.0, -2.0]]], dtype=mx.bfloat16)
    zeros3 = mx.zeros((3,), dtype=mx.float32)

    written = wide_stream_write(streams, update, zeros3, zeros3, max_forget=0.1, extra=extra)
    mx.eval(written)
    np.testing.assert_allclose(
        np.array(written[0, 0]),
        np.array([[3.9, 0.0], [2.0, 1.9], [0.100000024, 0.0]], dtype=np.float32),
        atol=1e-6,
    )

    out = wide_stream_read(
        written,
        mx.array([1.0, 0.0, 0.0], dtype=mx.float32),
        mx.array([2.0, 1.0], dtype=mx.bfloat16),
        eps=0.01,
    )
    mx.eval(out)
    # Exact BF16 values from `mistral5_wide_res.zig:267-271`
    s1 = 1.0 / (1.0 + math.exp(-1.0))
    m0 = float(mx.array(3.9 * s1 + 2.0 * 0.5 + 0.100000024 * 0.5, dtype=mx.float32).astype(mx.bfloat16).item())
    m1 = float(mx.array(1.9 * 0.5, dtype=mx.float32).astype(mx.bfloat16).item())
    r = 1.0 / math.sqrt((m0 * m0 + m1 * m1) / 2.0 + 0.01)
    want0 = float(mx.array(m0 * r * 2.0, dtype=mx.float32).astype(mx.bfloat16).item())
    want1 = float(mx.array(m1 * r * 1.0, dtype=mx.float32).astype(mx.bfloat16).item())
    assert float(out[0, 0, 0].item()) == want0
    assert float(out[0, 0, 1].item()) == want1

    # Oracle 2: `mistral5_wide_res.zig:274-279` (retention sign + 2 * sigmoid(write_logit))
    s_in = mx.full((1, 1, 3, 1), 10.0, dtype=mx.float32)
    log3 = math.log(3.0)
    s_out = wide_stream_write(
        s_in,
        mx.array([[[2.0]]], dtype=mx.bfloat16),
        mx.array([log3, -log3, 0.0], dtype=mx.float32),
        mx.array([-log3, log3, 0.0], dtype=mx.float32),
        max_forget=0.1,
    )
    mx.eval(s_out)
    np.testing.assert_allclose(
        np.array(s_out[0, 0, :, 0]),
        np.array([12.25, 10.75, 11.5], dtype=np.float32),
        atol=1e-6,
    )


def test_squared_relu_and_moe_router_match_zig_oracles() -> None:
    # `mistral5_mlp.zig:212-220` & `mistral5_moe.zig:459`
    x = mx.array([1.0, -4.0, 200.0], dtype=mx.bfloat16)
    y_dense = mistral5_squared_relu(x, clamp_scale=16.0, routed=False)
    y_routed = mistral5_squared_relu(mx.array([1.0], dtype=mx.bfloat16), clamp_scale=16.0, routed=True)
    mx.eval(y_dense, y_routed)
    assert float(y_dense[0].item()) == 0.99609375
    assert float(y_dense[1].item()) == 0.0
    assert float(y_dense[2].item()) == 256.0
    assert float(y_routed[0].item()) == 1.0

    # `mistral5_mlp.zig:218-219`: denseRef(&.{1}, &.{1, -1}, &.{2, 3}) == 1.9921875
    ffn = Mistral5DenseFFN(
        Mistral5Linear(mx.array([[1.0], [-1.0]], dtype=mx.bfloat16)),
        Mistral5Linear(mx.array([[2.0, 3.0]], dtype=mx.bfloat16)),
        clamp_scale=16.0,
    )
    ffn_out = ffn(mx.array([[[1.0]]], dtype=mx.bfloat16))
    mx.eval(ffn_out)
    assert float(ffn_out[0, 0, 0].item()) == 1.9921875

    # `mistral5_index.zig:399-401`: normRef(&.{1, 3}, &.{2, 3}, &.{1, 2}) == {-1, 5}
    ln_out = mistral5_layer_norm_bf16(
        mx.array([[1.0, 3.0]], dtype=mx.bfloat16),
        mx.array([2.0, 3.0], dtype=mx.bfloat16),
        mx.array([1.0, 2.0], dtype=mx.bfloat16),
        eps=1e-6,
    )
    mx.eval(ln_out)
    assert np.allclose(np.array(ln_out.astype(mx.float32)), np.array([[-1.0, 5.0]]), atol=1e-4)

    # `mistral5_moe.zig:437-457` & `482-487`: 512-expert score-bias, logit-bias, and -inf bias ties
    dummy_experts = DenseBF16MoEExperts(
        mx.zeros((512, 4, 4), dtype=mx.bfloat16),
        mx.zeros((512, 4, 4), dtype=mx.bfloat16),
    )
    biases = np.zeros((512,), dtype=np.float32)
    biases[511] = 0.3
    logits = np.zeros((1, 1, 512), dtype=np.float32)
    logits[0, 0, 511] = -math.log(3.0)

    def _make_router_moe(bias_arr: np.ndarray, *, bias_on_score: bool) -> Mistral5MoE:
        z = Mistral5Linear(mx.zeros((4, 4), dtype=mx.bfloat16))
        return Mistral5MoE(
            gate=Mistral5Linear(mx.zeros((512, 4), dtype=mx.bfloat16), out_dtype=mx.float32),
            router_biases=mx.array(bias_arr),
            routed_expert_down_proj=z,
            routed_expert_norm=mx.ones((4,), dtype=mx.bfloat16),
            routed_expert_up_proj=z,
            shared_w1=z,
            shared_w2=z,
            experts=dummy_experts,
            top_k=10,
            routed_scale=3.16,
            bias_on_score=bias_on_score,
        )

    moe_score = _make_router_moe(biases, bias_on_score=True)
    ids_s, w_s = moe_score.route(mx.array(logits))
    mx.eval(ids_s, w_s)
    assert int(ids_s[0, 0, 0].item()) == 511
    assert int(ids_s[0, 0, 9].item()) == 8
    assert float(w_s[0, 0, 0].item()) == pytest.approx(3.16 / 19.0, abs=1e-6)

    moe_logit_miss = _make_router_moe(biases, bias_on_score=False)
    ids_lm, _ = moe_logit_miss.route(mx.array(logits))
    mx.eval(ids_lm)
    assert int(ids_lm[0, 0, 0].item()) == 0
    assert int(ids_lm[0, 0, 9].item()) == 9

    biases_hit = biases.copy()
    biases_hit[511] = 1.5
    moe_logit_hit = _make_router_moe(biases_hit, bias_on_score=False)
    ids_lh, w_lh = moe_logit_hit.route(mx.array(logits))
    mx.eval(ids_lh, w_lh)
    assert int(ids_lh[0, 0, 0].item()) == 511
    assert int(ids_lh[0, 0, 9].item()) == 8
    assert float(w_lh[0, 0, 0].item()) == pytest.approx(3.16 / 19.0, abs=1e-6)

    moe_neginf = _make_router_moe(np.full((512,), -np.inf, dtype=np.float32), bias_on_score=True)
    ids_inf, _ = moe_neginf.route(mx.zeros((1, 1, 512), dtype=mx.float32))
    mx.eval(ids_inf)
    assert list(np.array(ids_inf[0, 0])) == list(range(10))


# ---------------------------------------------------------------------------
# 3. Forward + `value_and_grad` + `mlx.nn.checkpoint` Across All Sub-blocks
# ---------------------------------------------------------------------------


def test_wide_residual_connect_autograd_and_checkpoint() -> None:
    rng = np.random.default_rng(101)
    dim = 32
    params = Mistral5Params.from_dict(
        {
            "dim": dim,
            "n_layers": 2,
            "head_dim": 16,
            "hidden_dim": 64,
            "n_heads": 2,
            "n_kv_heads": 1,
            "norm_eps": 1e-5,
            "vocab_size": 128,
            "max_position_embeddings": 256,
            "hybrid_layer_pattern": "M-",
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 2,
                "qk_head_dim": 16,
                "v_head_dim": 8,
                "conv_kernel_size": 4,
                "num_householder": 3,
            },
            "dsa": {"topk": 4, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6},
            "moe": {
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "routed_scale": 3.16,
                "expert_hidden_dim": 32,
                "num_shared_experts": 1,
                "expert_latent_dim": 32,
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
        }
    )

    tok_emb = _rand_bf16(rng, (2, 6, dim), 0.5)
    streams = init_wide_streams(tok_emb, params)
    assert streams.shape == (2, 6, 3, dim)
    assert streams.dtype == mx.float32

    conn = WideResidualConnect(dim=dim, num_residuals=3, eps=1e-5, max_forget=0.1)
    proj_w = _rand_bf16(rng, (dim, dim), 0.25)
    final_norm = mx.ones((dim,), dtype=mx.bfloat16)
    final_logit = mx.array([0.2, -0.1, 0.4], dtype=mx.float32)
    target = _rand_f32(rng, (2, 6, dim), 0.3)

    def step_fn(s: mx.array) -> mx.array:
        x = conn.read(s)
        y = x @ proj_w.T
        return conn.write(s, y)

    ckpt_step = nn_checkpoint(conn, step_fn)

    def loss_wrt_streams(s: mx.array) -> mx.array:
        s_next = ckpt_step(s)
        out = readout_wide_streams(s_next, final_norm, params, read_logit=final_logit)
        return mx.mean((out.astype(mx.float32) - target) ** 2)

    loss_val, grad_streams = mx.value_and_grad(loss_wrt_streams)(streams)
    _, grad_params = nn.value_and_grad(conn, lambda: loss_wrt_streams(streams))()
    mx.eval(loss_val, grad_streams, grad_params)

    assert math.isfinite(float(loss_val.item()))
    assert bool(mx.all(mx.isfinite(grad_streams)).item())
    assert float(mx.max(mx.abs(grad_streams)).item()) > 0.0
    for pname, g in tree_flatten(grad_params):
        assert bool(mx.all(mx.isfinite(g)).item()), f"Non-finite wide grad on {pname}"
        assert float(mx.max(mx.abs(g)).item()) > 0.0, f"Zero wide grad on {pname}"


def test_mistral5_gdp_3householder_chunked_matches_sequential_and_backprops() -> None:
    rng = np.random.default_rng(202)
    dim = 64
    params = Mistral5Params.from_dict(
        {
            "dim": dim,
            "n_layers": 1,
            "head_dim": 32,
            "hidden_dim": 128,
            "n_heads": 2,
            "n_kv_heads": 1,
            "norm_eps": 1e-5,
            "vocab_size": 128,
            "hybrid_layer_pattern": "M",
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 2,
                "qk_head_dim": 16,
                "v_head_dim": 8,
                "conv_kernel_size": 4,
                "num_householder": 3,
                "decay": {"activation": "softplus", "lower_bound": -20.0},
            },
            "dsa": {"topk": 4, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6},
            "moe": {
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "routed_scale": 3.16,
                "expert_hidden_dim": 32,
                "num_shared_experts": 1,
                "expert_latent_dim": 32,
            },
            "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        }
    )
    tensors: dict[str, mx.array] = {}
    banks: dict[int, DenseBF16MoEExperts] = {}
    _populate_synthetic_layer_tensors(tensors, banks, params, 0, rng)
    loader = DictMistral5Loader(tensors, banks)

    layer = build_mistral5_layer(0, params, loader, lora_rank=4, lora_alpha=16.0, seed=7)
    gdp: Mistral5GDP = layer.attention  # type: ignore[assignment]
    # Force multiple WY chunks (max_chunk_micro_steps=16 -> 5 tokens/chunk across S=13 tokens = 3 chunks)
    gdp.max_chunk_micro_steps = 16

    x = _rand_bf16(rng, (2, 13, dim), 0.4)
    y_chunked = gdp(x, sequential_ref=False)
    y_seq = gdp(x, sequential_ref=True)
    mx.eval(y_chunked, y_seq)
    np.testing.assert_allclose(
        np.array(y_chunked.astype(mx.float32)),
        np.array(y_seq.astype(mx.float32)),
        atol=1.6e-2,
        rtol=1.6e-2,
    )

    # At initialization (`lora_b == 0`), toggling `adapter_enabled=False` must be bit-identical
    for mod in collect_lora_tensors(gdp):
        assert mod.startswith("layers.0.attention.")
    for sub in (gdp.wq, gdp.wk, gdp.wv, gdp.wo, gdp.wo_gate, gdp.w_beta, gdp.w_decay):
        sub.adapter_enabled = False
    y_disabled = gdp(x)
    for sub in (gdp.wq, gdp.wk, gdp.wv, gdp.wo, gdp.wo_gate, gdp.w_beta, gdp.w_decay):
        sub.adapter_enabled = True
    mx.eval(y_disabled)
    assert bool(mx.array_equal(y_chunked, y_disabled).item())

    target = _rand_f32(rng, (2, 13, dim), 0.3)
    ckpt_gdp = nn_checkpoint(gdp)
    norms = _verify_lora_checkpoint_and_two_step_grads(
        gdp,
        lambda use_ckpt: ckpt_gdp(x) if use_ckpt else gdp(x),
        target,
    )
    assert set(norms.keys()) == {"wq", "wk", "wv", "wo", "wo_gate", "w_beta", "w_decay"}


def test_mistral5_dsa_sparse_and_shared_kv_producer_consumer_autograd() -> None:
    rng = np.random.default_rng(303)
    dim = 64
    # Pattern "**" with sharing "full,shared": layer 0 produces `(picks, k, v)`, layer 1 consumes it!
    # Also omit layer 1's own `wk, wv` so layer 1 consumes BOTH shared sparse `picks` AND shared `(k, v)`!
    # Set `topk=4` with sequence length `S=10 > topk` so sparse causal top-k indexing is actively exercised!
    params = Mistral5Params.from_dict(
        {
            "dim": dim,
            "n_layers": 2,
            "head_dim": 16,
            "hidden_dim": 128,
            "n_heads": 4,
            "n_kv_heads": 1,
            "norm_eps": 1e-5,
            "vocab_size": 128,
            "hybrid_layer_pattern": "**",
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 2,
                "qk_head_dim": 16,
                "v_head_dim": 8,
                "conv_kernel_size": 4,
                "num_householder": 3,
            },
            "dsa": {
                "topk": 4,
                "n_heads": 2,
                "head_dim": 16,
                "norm_eps": 1e-6,
                "sharing": "full,shared",
            },
            "moe": {
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "routed_scale": 3.16,
                "expert_hidden_dim": 32,
                "num_shared_experts": 1,
                "expert_latent_dim": 32,
            },
            "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        }
    )
    assert valid_dsa_cut_layers(params) == [0]

    tensors: dict[str, mx.array] = {}
    banks: dict[int, DenseBF16MoEExperts] = {}
    _populate_synthetic_layer_tensors(tensors, banks, params, 0, rng)
    _populate_synthetic_layer_tensors(
        tensors, banks, params, 1, rng, omit_shared_dsa_kv=True
    )
    loader = DictMistral5Loader(tensors, banks)

    class _ProducerConsumerPair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.producer = build_mistral5_layer(
                0, params, loader, lora_rank=4, lora_alpha=16.0, seed=11
            )
            self.consumer = build_mistral5_layer(
                1, params, loader, lora_rank=4, lora_alpha=16.0, seed=12
            )

        def __call__(self, streams: mx.array, *, use_ckpt: bool = False) -> mx.array:
            if not use_ckpt:
                s1, shared = self.producer(streams, return_shared_dsa=True)
                assert shared is not None
                assert shared[0].shape == (streams.shape[0], streams.shape[1], 4)
                return self.consumer(s1, shared_dsa=shared)

            picks_box: list[mx.array] = []

            def _prod_fn(st: mx.array) -> tuple[mx.array, mx.array, mx.array]:
                s_mid, sh = self.producer(st, return_shared_dsa=True)
                assert sh is not None
                picks_box.clear()
                picks_box.append(sh[0])
                return s_mid, sh[1], sh[2]

            def _cons_fn(s_mid: mx.array, k_sh: mx.array, v_sh: mx.array) -> mx.array:
                return self.consumer(s_mid, shared_dsa=(picks_box[0], k_sh, v_sh))

            s_mid, k_sh, v_sh = nn_checkpoint(self.producer, _prod_fn)(streams)
            return nn_checkpoint(self.consumer, _cons_fn)(s_mid, k_sh, v_sh)

    pair = _ProducerConsumerPair()
    assert pair.producer.attention.has_indexer is True
    assert pair.consumer.attention.has_indexer is False
    assert pair.consumer.attention.owns_kv is False

    # Verify indexer projections were NOT wrapped in LoRA by default (discrete stop_gradient path)
    exported = collect_lora_tensors(pair)
    assert not any("indexer" in k for k in exported)
    assert "layers.0.attention.wq.lora_a" in exported
    assert "layers.0.attention.wk.lora_a" in exported
    assert "layers.1.attention.wq.lora_a" in exported
    assert "layers.1.attention.wo.lora_a" in exported

    streams_in = init_wide_streams(_rand_bf16(rng, (2, 10, dim), 0.4), params)
    target = _rand_f32(rng, (2, 10, 3, dim), 0.3)
    norms = _verify_lora_checkpoint_and_two_step_grads(
        pair,
        lambda use_ckpt: pair(streams_in, use_ckpt=use_ckpt),
        target,
    )
    assert "producer.attention.wq" in norms
    assert "producer.attention.wk" in norms
    assert "producer.attention.wv" in norms
    assert "producer.attention.wo" in norms
    assert "consumer.attention.wq" in norms
    assert "consumer.attention.wo" in norms


def test_mistral5_dense_ffn_autograd_and_checkpoint() -> None:
    rng = np.random.default_rng(404)
    dim = 64
    hidden = 192
    w1 = Mistral5LoRALinear(
        _rand_bf16(rng, (hidden, dim), 0.25),
        canonical_prefix="layers.1.ffn.ffn.w1",
        rank=4,
        alpha=16.0,
        seed=21,
    )
    w2 = Mistral5LoRALinear(
        _rand_bf16(rng, (dim, hidden), 0.25),
        canonical_prefix="layers.1.ffn.ffn.w2",
        rank=4,
        alpha=16.0,
        seed=22,
    )
    ffn = Mistral5DenseFFN(w1, w2, clamp_scale=16.0)
    x = _rand_bf16(rng, (2, 9, dim), 0.8)
    target = _rand_f32(rng, (2, 9, dim), 0.4)
    ckpt_ffn = nn_checkpoint(ffn)

    norms = _verify_lora_checkpoint_and_two_step_grads(
        ffn,
        lambda use_ckpt: ckpt_ffn(x) if use_ckpt else ffn(x),
        target,
    )
    assert set(norms.keys()) == {"w1", "w2"}


def test_mistral5_moe_latent768_shortcut_pos1_autograd_and_checkpoint() -> None:
    rng = np.random.default_rng(505)
    # Use the REAL 768-d latent bottleneck (`expert_latent_dim=768`), `shortcut_moe_pos1=True`,
    # `expert_latent_rms_norm=True`, `routed_scale=3.16`, `top_k=4` across 16 experts on an `ME` block!
    dim = 128
    params = Mistral5Params.from_dict(
        {
            "dim": dim,
            "n_layers": 2,
            "head_dim": 32,
            "hidden_dim": 256,
            "n_heads": 4,
            "n_kv_heads": 1,
            "norm_eps": 1e-5,
            "vocab_size": 128,
            "hybrid_layer_pattern": "ME",
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 2,
                "qk_head_dim": 32,
                "v_head_dim": 32,
                "conv_kernel_size": 4,
                "num_householder": 3,
            },
            "dsa": {"topk": 8, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6},
            "moe": {
                "num_experts": 16,
                "num_experts_per_tok": 4,
                "routed_scale": 3.16,
                "expert_hidden_dim": 96,
                "num_shared_experts": 1,
                "expert_latent_dim": 768,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
            },
            "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        }
    )

    tensors: dict[str, mx.array] = {}
    banks: dict[int, DenseBF16MoEExperts] = {}
    _populate_synthetic_layer_tensors(tensors, banks, params, 0, rng)
    loader = DictMistral5Loader(tensors, banks)

    layer0 = build_mistral5_layer(0, params, loader, lora_rank=4, lora_alpha=16.0, seed=50)
    layer1 = build_mistral5_layer(1, params, loader, lora_rank=4, lora_alpha=16.0, seed=51)
    assert not layer0.is_noop
    assert layer1.is_noop  # Absorbed 'E' sublayer is an exact identity pass-through
    assert isinstance(layer0.ffn, Mistral5MoE)
    assert layer0.ffn.latent_dim == 768

    streams_in = init_wide_streams(_rand_bf16(rng, (2, 7, dim), 0.5), params)
    # Absorbed layer 1 returns streams unchanged
    assert bool(mx.array_equal(layer1(streams_in), streams_in).item())

    # Verify `shortcut_moe_pos1`: routed branch sees PRE-mixer streams while shared expert sees POST-mixer streams!
    sc_pre = layer0.shortcut_reader(streams_in)
    x_attn = layer0.attention_connection.read(streams_in)
    s_post_attn = layer0.attention_connection.write(streams_in, layer0.attention(x_attn))
    sc_wrong_post = layer0.shortcut_reader(s_post_attn)
    x_ffn_post = layer0.ffn_connection.read(s_post_attn)
    routed_pre, shared_post = layer0.ffn.forward_branches(x_ffn_post, shortcut_input=sc_pre)
    routed_post, _ = layer0.ffn.forward_branches(x_ffn_post, shortcut_input=sc_wrong_post)
    expected_streams = layer0.ffn_connection.write(s_post_attn, routed_pre, extra=shared_post)
    actual_streams = layer0(streams_in)
    mx.eval(actual_streams, expected_streams, routed_pre, routed_post)
    assert bool(mx.array_equal(actual_streams, expected_streams).item())
    assert float(mx.max(mx.abs(routed_pre.astype(mx.float32) - routed_post.astype(mx.float32))).item()) > 0.0

    # Full `value_and_grad` + `nn.checkpoint` + 1-step LoRA update across fused GDP + MoE layer
    ckpt_layer0 = nn_checkpoint(layer0)
    target = _rand_f32(rng, (2, 7, 3, dim), 0.3)
    norms = _verify_lora_checkpoint_and_two_step_grads(
        layer0,
        lambda use_ckpt: ckpt_layer0(streams_in) if use_ckpt else layer0(streams_in),
        target,
    )
    assert "ffn.routed_expert_down_proj" in norms
    assert "ffn.routed_expert_up_proj" in norms
    assert "ffn.shared_w1" in norms
    assert "ffn.shared_w2" in norms
    assert "attention.wq" in norms
    assert "attention.wo" in norms

    # Verify `collect_lora_tensors` & `restore_lora_tensors` round-trip cleanly
    saved = collect_lora_tensors({0: layer0, 1: layer1})
    assert "layers.0.routed_expert_down_proj.lora_a" in saved
    assert "layers.0.routed_expert_up_proj.lora_b" in saved
    assert "layers.0.shared_experts.w1.lora_a" in saved
    assert "layers.0.attention.wq.lora_b" in saved

    fresh_layer0 = build_mistral5_layer(0, params, loader, lora_rank=4, lora_alpha=16.0, seed=999)
    restored_count = restore_lora_tensors([fresh_layer0], saved, strict=True)
    assert restored_count == len(saved) // 2
    out_orig = layer0(streams_in)
    out_restored = fresh_layer0(streams_in)
    mx.eval(out_orig, out_restored)
    assert bool(mx.array_equal(out_orig, out_restored).item())


def test_query_tiled_dsa_and_compact_mxfp4_moe_checkpoint_vjp() -> None:
    """Adversarial regression gate: query-tiled DSA (S > topk) + CompactMXFP4MoEWeights under use_ckpt=True."""
    from layerstream.models.mistral5_codecs import CompactMXFP4MoEWeights

    rng = np.random.default_rng(777)
    dim = 64
    params = Mistral5Params.from_dict(
        {
            "dim": dim,
            "n_layers": 2,
            "head_dim": 16,
            "hidden_dim": 128,
            "n_heads": 4,
            "n_kv_heads": 1,
            "norm_eps": 1e-5,
            "vocab_size": 128,
            "hybrid_layer_pattern": "*E",
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 2,
                "qk_head_dim": 16,
                "v_head_dim": 16,
                "conv_kernel_size": 4,
                "num_householder": 3,
            },
            "dsa": {"topk": 16, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6},
            "moe": {
                "num_experts": 6,
                "num_experts_per_tok": 2,
                "routed_scale": 3.16,
                "expert_hidden_dim": 64,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
            },
            "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        }
    )

    tensors: dict[str, mx.array] = {}
    dummy_banks: dict[int, DenseBF16MoEExperts] = {}
    _populate_synthetic_layer_tensors(tensors, dummy_banks, params, 0, rng)

    # Replace DenseBF16MoEExperts with REAL packed `CompactMXFP4MoEWeights`!
    packed_experts = []
    for _ in range(6):
        w1_u8 = rng.integers(0, 256, size=(64, 32), dtype=np.uint8)
        s1 = {"mode": np.array([0], dtype=np.uint8), "raw": np.full((64, 2), 124, dtype=np.uint8)}
        w2_u8 = rng.integers(0, 256, size=(64, 32), dtype=np.uint8)
        s2 = {"mode": np.array([0], dtype=np.uint8), "raw": np.full((64, 2), 124, dtype=np.uint8)}
        packed_experts.append((w1_u8, s1, w2_u8, s2))
    compact_bank = CompactMXFP4MoEWeights(packed_experts, latent_dim=64, clamp_scale=16.0)
    loader = DictMistral5Loader(tensors, {0: compact_bank})
    layer = build_mistral5_layer(0, params, loader, lora_rank=4, lora_alpha=16.0, seed=77)

    # Sequence S=96 > topk=16 exercises both tiled indexer and per-tile checkpointed sparse SDPA!
    streams_in = init_wide_streams(_rand_bf16(rng, (1, 96, dim), 0.4), params)
    picks_untiled = layer.attention.indexer(streams_in[:, :, 0, :].astype(mx.bfloat16), q_tile=512)
    picks_tiled = layer.attention.indexer(streams_in[:, :, 0, :].astype(mx.bfloat16), q_tile=32)
    mx.eval(picks_untiled, picks_tiled)
    assert picks_tiled.shape == (1, 96, 16)

    # Verify exact parity between q_tile=16 (checkpointed tiles) and q_tile=256 (single tile)
    q_test = _rand_bf16(rng, (1, 96, 4, 16), 0.3)
    k_test = _rand_bf16(rng, (1, 96, 1, 16), 0.3)
    v_test = _rand_bf16(rng, (1, 96, 1, 16), 0.3)
    out_single = layer.attention._sparse_causal_attention(q_test, k_test, v_test, picks_tiled, q_tile=256)
    out_tiled = layer.attention._sparse_causal_attention(q_test, k_test, v_test, picks_tiled, q_tile=16)
    mx.eval(out_single, out_tiled)
    assert bool(mx.array_equal(out_single, out_tiled).item())

    # Full `nn.value_and_grad` across `DSA + CompactMXFP4MoEWeights` with `use_ckpt=True` and `use_ckpt=False`
    target = _rand_f32(rng, (1, 96, 3, dim), 0.3)
    norms = _verify_lora_checkpoint_and_two_step_grads(
        layer,
        lambda use_ckpt: layer(streams_in, use_ckpt=use_ckpt),
        target,
    )
    assert "attention.wq" in norms and norms["attention.wq"][1] > 0.0
    assert "ffn.routed_expert_down_proj" in norms and norms["ffn.routed_expert_down_proj"][1] > 0.0
    assert "ffn.shared_w1" in norms and norms["ffn.shared_w1"][1] > 0.0

    # Verify `eager_backward_from_input` matches `nn.value_and_grad` bit-for-bit (< 1e-4)!
    out_ref = layer(streams_in)
    cot_ref = (2.0 / float(out_ref.size)) * (out_ref.astype(mx.float32) - target.astype(mx.float32))
    d_st_eager, g_eager = layer.eager_backward_from_input(streams_in, cot_ref)
    _, g_vg = nn.value_and_grad(
        layer,
        lambda: mx.mean((layer(streams_in).astype(mx.float32) - target.astype(mx.float32)) ** 2),
    )()
    mx.eval(d_st_eager, g_eager, g_vg)
    flat_e = dict(tree_flatten(g_eager))
    flat_v = dict(tree_flatten(g_vg))
    assert set(flat_e.keys()) == set(flat_v.keys())
    for k_name, ge_arr in flat_e.items():
        diff_g = float(mx.max(mx.abs(ge_arr - flat_v[k_name])).item())
        assert diff_g < 1e-4, f"eager_backward_from_input mismatch on {k_name}: {diff_g}"

    # Verify windowed `vjp_win_tokens=16` matches unwindowed `vjp_win_tokens=4096` on DSA+MoE (`S=96`)
    d_st_win, g_win = layer.eager_backward_from_input(streams_in, cot_ref, vjp_win_tokens=16)
    mx.eval(d_st_win, g_win)
    assert float(mx.max(mx.abs(d_st_win.astype(mx.float32) - d_st_eager.astype(mx.float32))).item()) < 1e-5
    for k_name, gw_arr in dict(tree_flatten(g_win)).items():
        ref_arr = flat_e[k_name]
        tol = 2e-3 if k_name.startswith(("attention.wk.", "attention.wv.")) else (
            1e-5 + 1e-5 * float(mx.max(mx.abs(ref_arr)).item())
        )
        assert float(mx.max(mx.abs(gw_arr - ref_arr)).item()) < tol


def test_windowed_gdp_moe_dense_backward_and_long_causal_conv_parity():
    from layerstream.models.mistral5_codecs import CompactMXFP4MoEWeights

    rng = np.random.default_rng(20261219)
    dim = 64
    params = Mistral5Params.from_dict(
        {
            "dim": dim,
            "n_layers": 4,
            "head_dim": 16,
            "hidden_dim": 128,
            "n_heads": 4,
            "n_kv_heads": 1,
            "norm_eps": 1e-5,
            "vocab_size": 128,
            "hybrid_layer_pattern": "MEM-",
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 4,
                "qk_head_dim": 16,
                "v_head_dim": 16,
                "conv_kernel_size": 4,
                "num_householder": 3,
            },
            "dsa": {"topk": 16, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6},
            "moe": {
                "num_experts": 6,
                "num_experts_per_tok": 2,
                "routed_scale": 3.16,
                "expert_hidden_dim": 64,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
            },
            "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        }
    )
    tensors: dict[str, mx.array] = {}
    dummy_banks: dict[int, DenseBF16MoEExperts] = {}
    for idx in range(params.n_layers):
        _populate_synthetic_layer_tensors(tensors, dummy_banks, params, idx, rng)

    packed_experts = []
    for _ in range(6):
        w1_u8 = rng.integers(0, 256, size=(64, 32), dtype=np.uint8)
        s1 = {"mode": np.array([0], dtype=np.uint8), "raw": np.full((64, 2), 124, dtype=np.uint8)}
        w2_u8 = rng.integers(0, 256, size=(64, 32), dtype=np.uint8)
        s2 = {"mode": np.array([0], dtype=np.uint8), "raw": np.full((64, 2), 124, dtype=np.uint8)}
        packed_experts.append((w1_u8, s1, w2_u8, s2))
    compact_bank = CompactMXFP4MoEWeights(packed_experts, latent_dim=64, clamp_scale=16.0)
    loader = DictMistral5Loader(tensors, {0: compact_bank})

    gdp_moe_layer = build_mistral5_layer(0, params, loader, lora_rank=4, lora_alpha=16.0, seed=101)
    dense_layer = build_mistral5_layer(3, params, loader, lora_rank=4, lora_alpha=16.0, seed=202)
    # Give lora_b non-zero weights so both lora_a and lora_b receive non-trivial halo gradients
    for lyr in (gdp_moe_layer, dense_layer):
        for _, arr_p in tree_flatten(lyr.trainable_parameters()):
            if arr_p.shape[0] == 4:
                arr_p[:] = _rand_f32(rng, arr_p.shape, 0.08)

    # 1. Long `_causal_conv_silu` (`S=4113 > 4096 + 4`) bit-exact vs unwindowed reference
    x_long = _rand_bf16(rng, (1, 4113, 32), 0.5)
    w_conv = _rand_bf16(rng, (32, 4), 0.3)
    y_win = gdp_moe_layer.attention._causal_conv_silu(x_long, w_conv)
    xf = x_long.astype(mx.float32)
    wf = w_conv.astype(mx.float32)
    x_pad = mx.concatenate([mx.zeros((1, 3, 32), dtype=mx.float32), xf], axis=1)
    acc = x_pad[:, :4113, :] * wf[None, None, :, 0]
    for tap in range(1, 4):
        acc = acc + x_pad[:, tap : tap + 4113, :] * wf[None, None, :, tap]
    y_ref = acc * mx.sigmoid(acc)
    mx.eval(y_win, y_ref)
    assert float(mx.max(mx.abs(y_win - y_ref)).item()) == 0.0

    # 2. Multi-window (`vjp_win_tokens=16`, 4 windows + K=4 causal halo on odd `S=53`) vs unwindowed (`4096`)
    streams_53 = init_wide_streams(_rand_bf16(rng, (1, 53, dim), 0.4), params)
    cot_53 = _rand_f32(rng, (1, 53, 3, dim), 0.25)
    halo_idx = {13, 14, 15, 29, 30, 31, 45, 46, 47}
    non_halo_idx = [i for i in range(53) if i not in halo_idx]
    for name, lyr in (("gdp_moe", gdp_moe_layer), ("dense", dense_layer)):
        d_full, g_full = lyr.eager_backward_from_input(streams_53, cot_53, vjp_win_tokens=4096)
        d_win, g_win = lyr.eager_backward_from_input(streams_53, cot_53, vjp_win_tokens=16)
        mx.eval(d_full, g_full, d_win, g_win)
        df_f32 = d_full.astype(mx.float32)
        dw_f32 = d_win.astype(mx.float32)
        if name == "dense":
            d_diff = float(mx.max(mx.abs(df_f32 - dw_f32)).item())
            assert d_diff < 1e-5, f"{name} windowed stream grad diff {d_diff}"
        else:
            # Non-halo tokens agree to < 5e-4 relative (~0.06 BF16 ULP on M5 NAX BF16 TensorOps, < 1e-6 on M1–M4);
            # 3 BF16-cast conv1d halo tokens agree within ~2 BF16 ULPs (< 1.5e-2 relative).
            df_scale = max(1e-6, float(mx.max(mx.abs(df_f32)).item()))
            nh_diff = float(mx.max(mx.abs(df_f32[:, non_halo_idx] - dw_f32[:, non_halo_idx])).item())
            assert (nh_diff / df_scale) < 5e-4, f"{name} non-halo relative stream grad diff {nh_diff / df_scale} (abs {nh_diff})"
            rel_all = float(mx.max(mx.abs(df_f32 - dw_f32)).item()) / df_scale
            assert rel_all < 1.5e-2, f"{name} halo relative stream grad diff {rel_all}"
        flat_f = dict(tree_flatten(g_full))
        flat_w = dict(tree_flatten(g_win))
        assert set(flat_f.keys()) == set(flat_w.keys())
        for k_name, gf in flat_f.items():
            g_diff = float(mx.max(mx.abs(gf - flat_w[k_name])).item())
            g_scale = max(1.0, float(mx.max(mx.abs(gf)).item()))
            tol = (2e-3 * g_scale) if (name == "gdp_moe" and k_name.startswith(("attention.wq.", "attention.wk.", "attention.wv."))) else (1e-5 * g_scale)
            assert g_diff <= tol, f"{name} {k_name} windowed LoRA grad diff {g_diff} > {tol}"
