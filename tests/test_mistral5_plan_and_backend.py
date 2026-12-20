"""Unit and lifecycle tests for Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview-Sushi`) planning,
Tekken v15 SFT dataset preparation, Fixed-Share Span Loss (`0.45 / 0.05 / 0.50`), and
`Mistral5StreamingBackend` (`precache_prefix` -> `setup_suffix` -> `train_step` -> `evaluate_nll`
-> `save_checkpoint` / `load_checkpoint` -> `export_adapters` + `LayerStreamTrainer` resume/status).
"""

from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path
from typing import Any

# Ensure this worktree's `src/` takes precedence over the shared `.venv` editable `.pth`
_WORKTREE_SRC = str(Path(__file__).resolve().parents[1] / "src")
if sys.path[:1] != [_WORKTREE_SRC]:
    if _WORKTREE_SRC in sys.path:
        sys.path.remove(_WORKTREE_SRC)
    sys.path.insert(0, _WORKTREE_SRC)
for _mod_name in [k for k in list(sys.modules) if k == "layerstream" or k.startswith("layerstream.")]:
    del sys.modules[_mod_name]

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import layerstream  # noqa: E402
from layerstream import cli  # noqa: E402
from layerstream.backends import create_backend  # noqa: E402
from layerstream.backends.mistral5_backend import (  # noqa: E402
    DEFAULT_TEKKEN_THINK_END_ID,
    DEFAULT_TEKKEN_THINK_START_ID,
    Mistral5StreamingBackend,
    compute_fixed_share_token_weights,
    find_cross_boundary_dsa_provider,
)
from layerstream.config import (  # noqa: E402
    CacheConfig,
    EvalConfig,
    RunConfig,
    compute_mistral5_min_safe_boundary,
    lora_targets,
    parse_span_shares,
    resolve_model_spec,
)
from layerstream.data import IGNORE_INDEX, SimpleTokenizerAdapter, TokenizedExample, prepare_dataset  # noqa: E402
from layerstream.quant_cache import PackedBoundaryCache, token_row_key  # noqa: E402
from layerstream.supervisor import read_run_snapshot  # noqa: E402
from layerstream.trainer import LayerStreamTrainer  # noqa: E402

FIXTURES_DIR = Path("/Users/jasontitus/experiments/nemochonk-xray-eval/fixtures")


def test_worktree_src_precedence():
    assert Path(layerstream.__file__).resolve().is_relative_to(Path(_WORKTREE_SRC).resolve())


# ---------------------------------------------------------------------------
# 1. Config, DSA Boundary Analysis, and `layerstream plan` (64 GB & 128 GB)
# ---------------------------------------------------------------------------


def test_resolve_model_spec_nemochonk_nano_and_dsa_boundaries(tmp_path: Path):
    # Preset resolution
    for alias in ("nemochonk-nano", "mistral5-nano", "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi"):
        spec = resolve_model_spec(alias)
        assert spec.model_type == "mistral5"
        assert spec.num_layers == 72
        assert spec.hidden_size == 3072
        assert spec.intermediate_size == 12288
        assert spec.vocab_size == 262144
        assert spec.num_attention_heads == 16
        assert spec.num_key_value_heads == 1
        assert spec.hc_streams == 3
        assert spec.boundary_width == 9216
        assert spec.num_experts == 512
        assert spec.num_experts_per_tok == 10
        assert spec.expert_intermediate_size == 4096
        assert spec.min_safe_boundary == 0
        assert spec.recommended_freeze_tail == 2
        assert spec.native_quant == "mxfp4"

    # Real `params.json` resolution (staged copy of NemoChonk-Nano-95B-A7B-Preview-Sushi/params.json)
    params_src = FIXTURES_DIR / "params.json"
    assert params_src.is_file(), f"Expected staged params.json at {params_src}"
    staged_model_dir = tmp_path / "NemoChonk-Nano-95B-A7B-Preview-Sushi"
    staged_model_dir.mkdir()
    shutil.copy2(params_src, staged_model_dir / "params.json")

    local_spec = resolve_model_spec(str(staged_model_dir))
    assert local_spec.model_type == "mistral5"
    assert local_spec.num_layers == 72
    assert local_spec.hidden_size == 3072
    assert local_spec.intermediate_size == 12288
    assert local_spec.vocab_size == 262144
    assert local_spec.num_attention_heads == 16
    assert local_spec.num_key_value_heads == 1
    assert local_spec.hc_streams == 3
    assert local_spec.boundary_width == 9216
    assert local_spec.num_experts == 512
    assert local_spec.num_experts_per_tok == 10
    assert local_spec.expert_intermediate_size == 4096
    assert local_spec.min_safe_boundary == 0
    assert local_spec.recommended_freeze_tail == 2
    assert local_spec.native_quant == "mxfp4"
    assert local_spec.total_params_b == pytest.approx(95.2, abs=0.2)
    assert local_spec.active_params_b == pytest.approx(6.0, abs=0.9)

    # Verify DSA sharing analysis across all 72 sublayers of real params.json
    raw_params = json.loads(params_src.read_text())
    sharing_str = raw_params["dsa"]["sharing"]
    modes = sharing_str.split(",")
    assert len(modes) == 72
    full_indices = [i for i, m in enumerate(modes) if m == "full"]
    shared_indices = [i for i, m in enumerate(modes) if m == "shared"]
    assert full_indices == [5, 12, 21, 30, 39, 48, 57, 64]
    assert shared_indices == []
    for k in range(72):
        assert find_cross_boundary_dsa_provider(sharing_str, k, 72) is None

    # Synthetic DSA sharing with `full` -> `shared` crossing
    syn_sharing = "off,off,full,shared,off,off"
    assert compute_mistral5_min_safe_boundary(syn_sharing, 6) == 4
    assert find_cross_boundary_dsa_provider(syn_sharing, 2, 6) is None
    assert find_cross_boundary_dsa_provider(syn_sharing, 3, 6) == 2
    assert find_cross_boundary_dsa_provider(syn_sharing, 4, 6) is None


def test_mistral5_lora_targets_and_runconfig_fields(tmp_path: Path):
    attn = lora_targets("mistral5", "attention")
    mlp = lora_targets("mistral5", "mlp")
    both = lora_targets("mistral5", "all")
    assert {"wq", "wk", "wv", "wo", "wo_gate", "w_beta", "w_decay"}.issubset(attn)
    assert {"w1", "w2", "shared_experts.w1", "shared_experts.w2", "routed_expert_down_proj", "routed_expert_up_proj"}.issubset(mlp)
    assert both == attn + mlp

    assert parse_span_shares("0.45,0.05,0.50") == pytest.approx((0.45, 0.05, 0.50))
    with pytest.raises(ValueError, match="span_shares"):
        parse_span_shares("0.5,0.5")

    cfg = RunConfig(
        model="nemochonk-nano",
        data="train.jsonl",
        output_dir=str(tmp_path / "run"),
        span_shares="0.45,0.05,0.50",
        export_sushi_fold=True,
    )
    cfg.validate()
    saved = cfg.save(tmp_path / "cfg.json")
    reloaded = RunConfig.load(saved)
    assert reloaded.span_shares == "0.45,0.05,0.50"
    assert reloaded.export_sushi_fold is True


def test_layerstream_plan_nemochonk_nano_64gb_and_128gb(capsys):
    for budget_gb in (64, 128):
        rc = cli.main(
            [
                "plan",
                "--model",
                "nemochonk-nano",
                "--backend",
                "mlx",
                "--target-memory-gb",
                str(budget_gb),
                "--json",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        plan = payload["plan"]
        assert plan["model_type"] == "mistral5"
        assert plan["num_layers"] == 72
        assert plan["quant_mode"] == "mxfp4"
        assert plan["fits_in_memory"] is True
        assert plan["precache_peak_gb"] < 6.0
        assert plan["training_peak_gb"] <= plan["usable_compute_gb"]
        assert 0 <= plan["boundary_layer"] < 72


# ---------------------------------------------------------------------------
# 2. Tekken v15 Tokenizer Wiring in `data.py`
# ---------------------------------------------------------------------------


def test_data_prepare_dataset_uses_tekken_v15_encode_chat_for_sft(tmp_path: Path, monkeypatch):
    model_dir = tmp_path / "m5_tok_dir"
    model_dir.mkdir()
    (model_dir / "tekken.json").write_text(
        json.dumps(
            {
                "config": {"default_vocab_size": 1024, "default_num_special_tokens": 64, "version": "v15"},
                "vocab": [],
                "special_tokens": [
                    {"rank": 1, "token_str": "<s>", "is_control": True},
                    {"rank": 2, "token_str": "</s>", "is_control": True},
                    {"rank": 3, "token_str": "[INST]", "is_control": True},
                    {"rank": 4, "token_str": "[/INST]", "is_control": True},
                    {"rank": 34, "token_str": "[THINK]", "is_control": False},
                    {"rank": 35, "token_str": "[/THINK]", "is_control": False},
                ],
            }
        ),
        encoding="utf-8",
    )

    calls: list[list[dict[str, Any]]] = []

    class FakeTekkenV15Tokenizer:
        bos_token_id = 1
        eos_token_id = 2
        think_start_id = 34
        think_end_id = 35

        def __init__(self, path: Path):
            self.path = Path(path)

        @classmethod
        def from_file(cls, path: str | Path) -> "FakeTekkenV15Tokenizer":
            return cls(Path(path))

        def encode(self, text: str, *, bos: bool = False, eos: bool = False) -> list[int]:
            base = [64 + (b % 200) for b in text.encode("utf-8")]
            return ([1] if bos else []) + base + ([2] if eos else [])

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(max(32, min(126, i - 64))) for i in ids if i >= 64)

        def encode_chat_for_sft(self, messages: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
            calls.append(messages)
            user_ids = [1, 3] + self.encode(messages[0]["content"]) + [4]
            asst_ids = [34, 101, 102, 35, 201, 202, 2]
            full_ids = user_ids + asst_ids
            labels = [IGNORE_INDEX] * len(user_ids) + list(asst_ids)
            return full_ids, labels

    fake_mod = types.ModuleType("layerstream.mistral5_tekken")
    fake_mod.TekkenV15Tokenizer = FakeTekkenV15Tokenizer
    monkeypatch.setitem(sys.modules, "layerstream.mistral5_tekken", fake_mod)

    tok = SimpleTokenizerAdapter.load(model_dir, vocab_size_hint=1024)
    assert getattr(tok, "tekken", False) is True
    assert tok.eos_token_id == 2
    assert tok.bos_token_id == 1

    ds_path = tmp_path / "sft.jsonl"
    ds_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"Optimize kernel {i}"},
                            {"role": "assistant", "content": "void k() {}"},
                        ]
                    }
                )
                for i in range(4)
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    prepared = prepare_dataset(ds_path, tok, max_seq_len=256, seed=7)
    all_rows = prepared.train + prepared.val
    assert len(all_rows) == 4
    assert len(calls) == 4
    for row in all_rows:
        assert row.labels[: len(row.input_ids) - 7] == [IGNORE_INDEX] * (len(row.input_ids) - 7)
        assert row.labels[-7:] == [34, 101, 102, 35, 201, 202, 2]


# ---------------------------------------------------------------------------
# 3. Fixed-Share Span Loss Exact Share Verification
# ---------------------------------------------------------------------------


def test_fixed_share_span_loss_weights_invariant_to_think_length():
    # Compare short 2-token think vs long 200-token think: both must give exact 0.45 / 0.05 / 0.50 shares!
    for think_len in (2, 200):
        prompt_masked = [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]
        think_toks = [DEFAULT_TEKKEN_THINK_START_ID] + [111] * (think_len - 1)
        end_tok = [DEFAULT_TEKKEN_THINK_END_ID]
        code_toks = [222, 223, 224, 2]
        labels = prompt_masked + think_toks + end_tok + code_toks

        sup_idx, y_sup, weights, used_span = compute_fixed_share_token_weights(
            labels,
            think_end_id=DEFAULT_TEKKEN_THINK_END_ID,
            span_shares="0.45,0.05,0.50",
        )
        assert used_span is True
        assert len(sup_idx) == think_len + 1 + len(code_toks)
        assert float(np.sum(weights)) == pytest.approx(1.0, abs=1e-6)
        assert float(np.sum(weights[:think_len])) == pytest.approx(0.45, abs=1e-6)
        assert float(weights[think_len]) == pytest.approx(0.05, abs=1e-6)
        assert float(np.sum(weights[think_len + 1 :])) == pytest.approx(0.50, abs=1e-6)

    # Fallback to uniform mean CE when no [/THINK] token appears or span_shares is None
    plain_labels = [IGNORE_INDEX, IGNORE_INDEX, 200, 201, 202, 2]
    _, _, w_no_end, used_no_end = compute_fixed_share_token_weights(
        plain_labels,
        think_end_id=DEFAULT_TEKKEN_THINK_END_ID,
        span_shares="0.45,0.05,0.50",
    )
    assert used_no_end is False
    assert np.allclose(w_no_end, np.full((4,), 0.25, dtype=np.float32))


# ---------------------------------------------------------------------------
# 4. Full Mock-Model `Mistral5StreamingBackend` Lifecycle + Trainer Resume
# ---------------------------------------------------------------------------


def _install_mock_mistral5_siblings(monkeypatch, *, dim: int = 32, vocab: int = 96, num_layers: int = 6):
    """Install deterministic differentiable MLX mocks for the sibling Mistral 5 contracts."""
    import mlx.core as mx
    import mlx.nn as nn

    fold_calls: list[dict[str, Any]] = []
    loaded_prefix_layers: list[int] = []

    class MockLoRALinear(nn.Module):
        def __init__(self, in_dim: int, out_dim: int, prefix: str, rank: int, alpha: float, seed: int):
            super().__init__()
            rng = np.random.default_rng(seed)
            w_np = (rng.standard_normal((out_dim, in_dim)) * 0.08).astype(np.float32)
            self.weight = mx.array(w_np).astype(mx.bfloat16)
            self.canonical_prefix = prefix
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scale = (self.alpha / float(self.rank)) if self.rank > 0 else 0.0
            self.adapter_enabled = self.rank > 0
            self.freeze(keys=["weight"], strict=False)
            if self.rank > 0:
                a_np = (rng.standard_normal((in_dim, self.rank)) * (1.0 / np.sqrt(in_dim))).astype(np.float32)
                self.lora_a = mx.array(a_np)
                self.lora_b = mx.zeros((self.rank, out_dim), dtype=mx.float32)
                self.unfreeze(keys=["lora_a", "lora_b"], strict=False)

        def __call__(self, x: mx.array) -> mx.array:
            base = x.astype(mx.bfloat16) @ self.weight.T
            if not self.adapter_enabled or self.rank <= 0 or self.scale == 0.0:
                return base
            delta = ((x.astype(mx.float32) @ self.lora_a) @ self.lora_b) * self.scale
            return (base.astype(mx.float32) + delta).astype(mx.bfloat16)

    class MockMistral5Layer(nn.Module):
        def __init__(self, layer_idx: int, lora_rank: int, lora_alpha: float, seed: int):
            super().__init__()
            self.layer_idx = layer_idx
            pfx = f"layers.{layer_idx}"
            self.wq = MockLoRALinear(dim, dim, f"{pfx}.attention.wq", lora_rank, lora_alpha, seed + 1)
            self.wo = MockLoRALinear(dim, dim, f"{pfx}.attention.wo", lora_rank, lora_alpha, seed + 2)
            self.w1 = MockLoRALinear(dim, dim * 2, f"{pfx}.ffn.ffn.w1", lora_rank, lora_alpha, seed + 3)
            self.w2 = MockLoRALinear(dim * 2, dim, f"{pfx}.ffn.ffn.w2", lora_rank, lora_alpha, seed + 4)

        def __call__(self, streams: mx.array) -> mx.array:
            # Mix 3 wide streams -> causal/pointwise transform -> write back into 3 FP32 streams
            mixed = mx.mean(streams.astype(mx.float32), axis=-2).astype(mx.bfloat16)
            attn_out = self.wo(nn.silu(self.wq(mixed))).astype(mx.float32)
            ffn_out = self.w2(nn.relu(self.w1(mixed))).astype(mx.float32)
            upd = mx.expand_dims((attn_out + ffn_out) * 0.25, axis=-2)
            return streams.astype(mx.float32) + upd

    class MockMistral5Params:
        def __init__(self, raw: dict[str, Any]):
            self.dim = int(raw.get("dim", dim))
            self.n_layers = int(raw.get("n_layers", num_layers))
            self.vocab_size = int(raw.get("vocab_size", vocab))
            self.norm_eps = float(raw.get("norm_eps", 1e-5))

        @classmethod
        def from_dict(cls, raw: dict[str, Any]) -> "MockMistral5Params":
            return cls(raw)

        @classmethod
        def from_dir(cls, model_dir: str | Path) -> "MockMistral5Params":
            raw = json.loads((Path(model_dir) / "params.json").read_text())
            return cls(raw)

    class MockMistral5PackLoader:
        def __init__(self, model_dir: str | Path):
            self.model_dir = Path(model_dir)
            self.weight_map: dict[str, str] = {}

        def load_linear_bf16(self, prefix: str) -> mx.array:
            rng = np.random.default_rng(101 if prefix == "tok_embeddings" else 202)
            arr = (rng.standard_normal((vocab, dim)) * 0.15).astype(np.float32)
            return mx.array(arr).astype(mx.bfloat16)

        def load_bf16(self, key: str, *, as_f32: bool = False) -> mx.array:
            if key == "norm.weight":
                w = mx.ones((dim,), dtype=mx.bfloat16)
                return w.astype(mx.float32) if as_f32 else w
            if key == "wide_residual_readout.read_logit":
                r = mx.zeros((3,), dtype=mx.float32)
                return r if as_f32 else r.astype(mx.bfloat16)
            raise KeyError(key)

    def mock_init_wide_streams(emb: mx.array, params: Any = None) -> mx.array:
        del params
        x = emb.astype(mx.float32)
        return mx.stack([x, x, x], axis=-2)

    def mock_readout_wide_streams(
        streams: mx.array,
        norm_weight: mx.array,
        params: Any = None,
        read_logit: mx.array | None = None,
    ) -> mx.array:
        eps = float(getattr(params, "norm_eps", 1e-5))
        gates = mx.sigmoid(read_logit if read_logit is not None else mx.zeros((3,), dtype=mx.float32))
        mixed = mx.sum(streams.astype(mx.float32) * gates.reshape(1, 1, 3, 1), axis=-2).astype(mx.bfloat16)
        xf = mixed.astype(mx.float32)
        inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
        return (xf * inv * norm_weight.astype(mx.float32)).astype(mx.bfloat16)

    def mock_build_mistral5_layer(
        layer_idx: int,
        params: Any,
        loader: Any,
        *,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        lora_targets: Any = None,
        seed: int = 42,
    ) -> MockMistral5Layer:
        del params, loader, lora_targets
        if lora_rank == 0:
            loaded_prefix_layers.append(int(layer_idx))
        return MockMistral5Layer(int(layer_idx), int(lora_rank), float(lora_alpha), int(seed) + int(layer_idx) * 17)

    def mock_collect_lora_tensors(layers_obj: Any) -> dict[str, mx.array]:
        out: dict[str, mx.array] = {}
        items = layers_obj.values() if isinstance(layers_obj, dict) else layers_obj
        for blk in items:
            for attr in ("wq", "wo", "w1", "w2"):
                mod = getattr(blk, attr, None)
                if mod is not None and getattr(mod, "rank", 0) > 0:
                    out[f"{mod.canonical_prefix}.lora_a"] = mod.lora_a
                    out[f"{mod.canonical_prefix}.lora_b"] = mod.lora_b
        return out

    def mock_valid_dsa_cut_layers(params: Any) -> list[int]:
        return list(range(int(params.n_layers)))

    def mock_fold_lora_into_sushi_pack(
        base_pack_dir: str | Path,
        lora_weights: Any,
        out_pack_dir: str | Path,
        *,
        lora_scale: float = 1.0,
    ) -> dict[str, Any]:
        out_p = Path(out_pack_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(base_pack_dir) / "params.json", out_p / "params.json")
        rec = {
            "base_pack_dir": str(base_pack_dir),
            "out_pack_dir": str(out_p),
            "lora_scale": float(lora_scale),
            "num_folded_tensors": len(lora_weights) // 2 if isinstance(lora_weights, dict) else 1,
        }
        (out_p / "fold_manifest.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        fold_calls.append(rec)
        return rec

    codecs_mod = types.ModuleType("layerstream.models.mistral5_codecs")
    codecs_mod.Mistral5PackLoader = MockMistral5PackLoader

    mlx_mod = types.ModuleType("layerstream.models.mistral5_mlx")
    mlx_mod.Mistral5Params = MockMistral5Params
    mlx_mod.build_mistral5_layer = mock_build_mistral5_layer
    mlx_mod.collect_lora_tensors = mock_collect_lora_tensors
    mlx_mod.init_wide_streams = mock_init_wide_streams
    mlx_mod.readout_wide_streams = mock_readout_wide_streams
    mlx_mod.valid_dsa_cut_layers = mock_valid_dsa_cut_layers

    fold_mod = types.ModuleType("layerstream.mistral5_fold")
    fold_mod.fold_lora_into_sushi_pack = mock_fold_lora_into_sushi_pack

    monkeypatch.setitem(sys.modules, "layerstream.models.mistral5_codecs", codecs_mod)
    monkeypatch.setitem(sys.modules, "layerstream.models.mistral5_mlx", mlx_mod)
    monkeypatch.setitem(sys.modules, "layerstream.mistral5_fold", fold_mod)
    return {"fold_calls": fold_calls, "loaded_zero_rank_layers": loaded_prefix_layers}


def _write_mini_mistral5_pack(model_dir: Path, *, dim: int = 32, vocab: int = 96, num_layers: int = 6) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "params.json").write_text(
        json.dumps(
            {
                "dim": dim,
                "n_layers": num_layers,
                "head_dim": 16,
                "hidden_dim": dim * 2,
                "n_heads": 2,
                "n_kv_heads": 1,
                "norm_eps": 1e-5,
                "vocab_size": vocab,
                "max_position_embeddings": 2048,
                "hybrid_layer_pattern": "M-M*M-",
                "unemb_logits_in_fp32": True,
                "squared_relu_tanh_clamp_scale": 16.0,
                "dsa": {
                    "topk": 64,
                    "n_heads": 2,
                    "head_dim": 16,
                    "norm_eps": 1e-6,
                    "sharing": "off,off,off,full,off,off",
                    "fp8_indexer": True,
                    "fp8_kv_cache": True,
                },
                "gdp": {
                    "n_qk_heads": 2,
                    "n_v_heads": 2,
                    "qk_head_dim": 16,
                    "v_head_dim": 16,
                    "conv_kernel_size": 4,
                    "num_householder": 3,
                },
                "moe": {
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "routed_scale": 3.16,
                    "expert_hidden_dim": 64,
                    "num_shared_experts": 1,
                    "expert_latent_dim": 32,
                    "expert_latent_rms_norm": True,
                    "shortcut_moe_pos1": True,
                    "experts_fake_quant": "mxfp4",
                },
                "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
                "sushi_mistral5_pack": {
                    "format": "mistral5_lossless_v1",
                    "pack_version": 1,
                    "trunk_codec": "fast6_g1",
                    "output_codec": "fast8",
                    "embedding_codec": "fast8",
                    "expert_format": "mxfp4",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def test_mistral5_streaming_backend_full_lifecycle(tmp_path: Path, monkeypatch):
    import mlx.core as mx

    dim, vocab, num_layers, boundary_k = 32, 96, 6, 2
    hooks = _install_mock_mistral5_siblings(monkeypatch, dim=dim, vocab=vocab, num_layers=num_layers)

    model_dir = tmp_path / "mini_m5_pack"
    _write_mini_mistral5_pack(model_dir, dim=dim, vocab=vocab, num_layers=num_layers)

    backend = create_backend("mlx", str(model_dir))
    assert isinstance(backend, Mistral5StreamingBackend)
    assert backend.spec.model_type == "mistral5"
    assert backend.spec.boundary_width == dim * 3

    # Build 2 supervised SFT examples containing [THINK] (34) ... [/THINK] (35) ... code ... </s> (2)
    examples: list[TokenizedExample] = []
    for idx, tok_offset in enumerate((40, 55)):
        prompt_ids = [1, 3, 10 + idx, 11 + idx, 4]
        resp_ids = [
            DEFAULT_TEKKEN_THINK_START_ID,
            tok_offset,
            tok_offset + 1,
            tok_offset + 2,
            DEFAULT_TEKKEN_THINK_END_ID,
            tok_offset + 6,
            tok_offset + 7,
            2,
        ]
        full_ids = prompt_ids + resp_ids
        labels = [IGNORE_INDEX] * len(prompt_ids) + resp_ids
        examples.append(
            TokenizedExample(
                example_id=f"ex_{idx}",
                cache_key=token_row_key(full_ids),
                group_id=f"g_{idx}",
                input_ids=full_ids,
                labels=labels,
                prompt_text="prompt",
                response_text="[THINK]...[/THINK]code",
            )
        )

    cache_dir = tmp_path / "cache"
    binding = {
        "model_sha256": backend.streamer.identity_sha256(boundary_k),
        "boundary_layer": boundary_k,
        "hidden_size": dim,
        "backend_family": "hf-causal-lm",
    }
    cache = PackedBoundaryCache(cache_dir, binding, cache_dtype="bf16", stem_ram_cache_gb=0.05)

    # 1. precache_prefix: streams prefix layers 0..1 one at a time, stores [S, 3*dim]
    stats1 = backend.precache_prefix(examples, cache, boundary_k)
    assert stats1["newly_computed"] == 2
    assert stats1["cached_hits"] == 0
    for ex in examples:
        arr = cache.get(ex.cache_key)
        assert arr.shape == (len(ex.input_ids), dim * 3)
        assert np.all(np.isfinite(arr))

    # Second call is a 100% cache hit
    stats2 = backend.precache_prefix(examples, cache, boundary_k)
    assert stats2["newly_computed"] == 0
    assert stats2["cached_hits"] == 2

    # 2. setup_suffix: layers 2..5 with freeze_readout_layers=1 -> layer 5 frozen (lora_rank=0), 2..4 trainable
    cfg = RunConfig(
        model=str(model_dir),
        data="dummy.jsonl",
        output_dir=str(tmp_path / "out"),
        backend="mlx",
        boundary_layer=boundary_k,
        lora_rank=8,
        lora_alpha=16.0,
        freeze_readout_layers=1,
        learning_rate=2e-2,
        warmup_ratio=0.0,
        grad_accum_steps=2,
        ce_chunk_tokens=16,
        grad_checkpoint=True,
        span_shares="0.45,0.05,0.50",
        export_sushi_fold=True,
        steps=3,
    )
    suf_info = backend.setup_suffix(boundary_k, cfg)
    assert suf_info["suffix_layers"] == 4
    assert suf_info["frozen_readout_layers"] == 1
    assert suf_info["trainable_params"] > 0
    # Layers 2, 3, 4 have 4 LoRA projections * 2 tensors = 24 tensors; layer 5 has 0!
    assert suf_info["lora_tensors"] == 3 * 4 * 2

    base_eval_before = backend.evaluate_nll(examples, cache, adapter_enabled=False)

    # 3. Run 3 train_step iterations with span_shares="0.45,0.05,0.50"
    losses: list[float] = []
    for step_i in range(1, 4):
        m = backend.train_step(examples, cache, step=step_i, total_steps=3, config=cfg)
        assert np.isfinite(m["loss"])
        assert np.isfinite(m["grad_norm"]) and m["grad_norm"] > 0.0
        assert m["span_loss_rows"] == len(examples)
        losses.append(m["loss"])

    assert losses[-1] < losses[0], f"Expected training loss to decrease over 3 steps, got {losses}"

    # 4. evaluate_nll: trained adapter beats stock base model (adapter_enabled=False)
    eval_trained = backend.evaluate_nll(examples, cache, adapter_enabled=True)
    eval_stock = backend.evaluate_nll(examples, cache, adapter_enabled=False)
    assert eval_stock["nll"] == pytest.approx(base_eval_before["nll"], abs=1e-5)
    assert eval_trained["nll"] < eval_stock["nll"]

    # 5. save_checkpoint / load_checkpoint exact restoration
    ckpt_dir = tmp_path / "ckpt_step3"
    backend.save_checkpoint(ckpt_dir, {"step": 3, "loss": losses[-1]})
    assert (ckpt_dir / "trainable.safetensors").is_file()
    assert (ckpt_dir / "adapters.safetensors").is_file()
    assert (ckpt_dir / "optimizer.safetensors").is_file()

    # Zero out LoRA B to confirm load_checkpoint restores trained weights
    for blk in backend.suffix_layers.values():
        for attr in ("wq", "wo", "w1", "w2"):
            mod = getattr(blk, attr)
            if getattr(mod, "rank", 0) > 0:
                mod.lora_b = mx.zeros_like(mod.lora_b)
    eval_zeroed = backend.evaluate_nll(examples, cache, adapter_enabled=True)
    assert eval_zeroed["nll"] == pytest.approx(eval_stock["nll"], abs=1e-5)

    meta = backend.load_checkpoint(ckpt_dir)
    assert meta["step"] == 3
    eval_restored = backend.evaluate_nll(examples, cache, adapter_enabled=True)
    assert eval_restored["nll"] == pytest.approx(eval_trained["nll"], abs=1e-5)

    # 6. export_adapters + fold_lora_into_sushi_pack
    export_dir = tmp_path / "exported"
    manifest = backend.export_adapters(export_dir, cfg)
    mlx_st = export_dir / "mlx_adapter" / "adapters.safetensors"
    mlx_cfg = export_dir / "mlx_adapter" / "adapter_config.json"
    assert mlx_st.is_file() and mlx_cfg.is_file()
    exported_tensors = mx.load(str(mlx_st))
    assert len(exported_tensors) == 24
    assert "model.layers.2.attention.wq.lora_a" in exported_tensors
    assert "model.layers.2.attention.wq.lora_b" in exported_tensors
    assert all("layers.5." not in k for k in exported_tensors)
    sushi_cfg = json.loads((export_dir / "sushi_adapter" / "adapter_config.json").read_text())
    assert sushi_cfg["format"] == "layerstream-sushi-wide1"
    assert len(hooks["fold_calls"]) == 1
    assert manifest["sushi_folded_pack_dir"] == str(export_dir / "sushi_folded_pack")
    assert (export_dir / "sushi_folded_pack" / "fold_manifest.json").is_file()

    # 7. studio_eval token_scores hook compatibility (`_get_cached_mx` + `_forward_container`)
    from layerstream.studio_eval import token_scores

    tok_labels, tok_losses, tok_preds = token_scores(backend, cache, examples[0], 8)
    assert len(tok_labels) == examples[0].supervised_tokens
    assert len(tok_losses) == len(tok_labels) == len(tok_preds)
    assert all(np.isfinite(tok_losses))


def test_end_to_end_trainer_train_status_and_resume_with_mistral5(tmp_path: Path, monkeypatch):
    import mlx.core as mx

    from layerstream.mistral5_tekken import TEKKEN_V15_PATTERN

    vocab_sz = 288
    _install_mock_mistral5_siblings(monkeypatch, dim=32, vocab=vocab_sz, num_layers=6)
    model_dir = tmp_path / "trainer_m5_pack"
    _write_mini_mistral5_pack(model_dir, dim=32, vocab=vocab_sz, num_layers=6)

    (model_dir / "tekken.json").write_text(
        json.dumps(
            {
                "config": {
                    "pattern": TEKKEN_V15_PATTERN,
                    "num_vocab_tokens": 256,
                    "default_vocab_size": vocab_sz,
                    "default_num_special_tokens": 32,
                    "version": "v15",
                },
                "vocab": [
                    {
                        "rank": i,
                        "token_bytes": __import__("base64").b64encode(bytes([i])).decode("ascii"),
                        "token_str": None,
                    }
                    for i in range(256)
                ],
                "special_tokens": [
                    {"rank": 1, "token_str": "<s>", "is_control": True},
                    {"rank": 2, "token_str": "</s>", "is_control": True},
                    {"rank": 3, "token_str": "[INST]", "is_control": True},
                    {"rank": 4, "token_str": "[/INST]", "is_control": True},
                    {"rank": 7, "token_str": "[AVAILABLE_TOOLS]", "is_control": True},
                    {"rank": 8, "token_str": "[/AVAILABLE_TOOLS]", "is_control": True},
                    {"rank": 9, "token_str": "[TOOL_RESULTS]", "is_control": True},
                    {"rank": 10, "token_str": "[/TOOL_RESULTS]", "is_control": True},
                    {"rank": 11, "token_str": "[TOOL_CALLS]", "is_control": True},
                    {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
                    {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
                    {"rank": 30, "token_str": "[ARGS]", "is_control": True},
                    {"rank": 31, "token_str": "[MODEL_SETTINGS]", "is_control": True},
                    {"rank": 29, "token_str": "[/MODEL_SETTINGS]", "is_control": True},
                    {"rank": 27, "token_str": "[THINK]", "is_control": False},
                    {"rank": 28, "token_str": "[/THINK]", "is_control": False},
                ],
            }
        ),
        encoding="utf-8",
    )
    mx.save_safetensors(
        str(model_dir / "consolidated-00001.safetensors"),
        {"norm.weight": mx.ones((32,), dtype=mx.float32)},
    )
    (model_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"norm.weight": "consolidated-00001.safetensors"}}),
        encoding="utf-8",
    )

    data_path = tmp_path / "train.jsonl"
    data_path.write_text(
        "\n".join(
            json.dumps({"prompt": f"Kernel prompt {i}", "completion": f"void kern_{i}() {{}}"})
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "m5_run"

    cfg = RunConfig(
        model=str(model_dir),
        data=str(data_path),
        output_dir=str(run_dir),
        backend="mlx",
        boundary_layer=3,
        lora_rank=4,
        lora_alpha=8.0,
        freeze_readout_layers=1,
        steps=2,
        batch_size=1,
        grad_accum_steps=1,
        learning_rate=1e-2,
        save_every_steps=1,
        span_shares="0.45,0.05,0.50",
        cache=CacheConfig(cache_dir=str(tmp_path / "shared_cache"), cache_dtype="bf16"),
        eval=EvalConfig(eval_every_steps=1, max_eval_samples=2),
    )

    trainer = LayerStreamTrainer(cfg)
    summary = trainer.run(resume=False)
    assert summary["state"] == "completed"
    assert summary["step"] == 2

    snap = read_run_snapshot(run_dir)
    assert snap["status"]["state"] == "completed"
    assert snap["status"]["step"] == 2

    from layerstream.preflight import preflight
    from layerstream.verify import inspect_export, verify_adapter

    pf = preflight(str(model_dir), check_files=True, boundary_layer=3)
    assert pf["compatibility"]["status"] != "blocked", f"Issues: {pf['compatibility']['issues']}"
    assert pf["compatibility"]["issues"] == []
    insp = inspect_export(run_dir)
    assert insp["factors_match"] is True
    assert insp["model_type"] == "mistral5"
    ver = verify_adapter(run_dir)
    assert ver["loaded_tensors"] == insp["tensors"]
    assert len(snap["train_curve"]) == 2

    # Resume to step 3 via LayerStreamTrainer(resume=True)
    cfg.steps = 3
    cfg.save(run_dir / "run_config.json")
    resumed_summary = LayerStreamTrainer(cfg).run(resume=True)
    assert resumed_summary["state"] == "completed"
    assert resumed_summary["step"] == 3


def test_real_tekken_v15_fixture_with_data_prepare_dataset_and_span_weights(tmp_path: Path):
    tekken_src = FIXTURES_DIR / "tekken.json"
    assert tekken_src.is_file(), f"Expected staged tekken.json at {tekken_src}"

    tok = SimpleTokenizerAdapter.load(tekken_src, vocab_size_hint=262144)
    assert getattr(tok, "tekken", False) is True
    assert tok.bos_token_id == 1
    assert tok.eos_token_id == 2
    assert getattr(tok, "think_start_id", None) == 34
    assert getattr(tok, "think_end_id", None) == 35

    ds_path = tmp_path / "real_tekken_sft.jsonl"
    ds_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "Write a Metal SIMD sum kernel."},
                            {
                                "role": "assistant",
                                "reasoning_content": "Use simd_sum over float values in each simdgroup.",
                                "content": "kernel void sum_k(device const float* x, device float* y) { y[0] = simd_sum(x[0]); }",
                            },
                        ]
                    }
                ),
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "Vectorize int32 dot product on ARM64."},
                            {
                                "role": "assistant",
                                "content": "<think>Use vdotq_s32 or vmull_s32 lanes.</think>\nint64_t dot() { return 0; }",
                            },
                        ]
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    prepared = prepare_dataset(ds_path, tok, max_seq_len=512, split_validation=False)
    assert len(prepared.train) == 2
    for row in prepared.train:
        assert row.input_ids[0] == 1  # <s>
        assert row.input_ids[-1] == 2  # </s>
        assert 34 in row.labels and 35 in row.labels
        assert row.span_mask is not None
        sup_idx, y_sup, weights, used_span = compute_fixed_share_token_weights(
            row.labels,
            think_end_id=35,
            span_shares="0.45,0.05,0.50",
            span_mask_np=row.span_mask,
        )
        assert used_span is True
        assert len(sup_idx) > 4
        assert float(np.sum(weights)) == pytest.approx(1.0, abs=1e-6)
        end_mask = y_sup == 35
        assert int(np.sum(end_mask)) == 1
        assert float(np.sum(weights[end_mask])) == pytest.approx(0.05, abs=1e-6)


def test_mistral5_backend_with_real_mistral5_mlx_layers(tmp_path: Path, monkeypatch):
    import mlx.core as mx

    from layerstream.models.mistral5_mlx import DenseBF16MoEExperts, DictMistral5Loader

    # 4-sublayer hybrid mini Mistral 5: L0='M' (GDP), L1='-' (Dense), L2='*' (DSA) + L3='E' (Shortcut MoE)
    dim, hidden_dim, vocab, n_layers, boundary_k = 32, 64, 64, 4, 1
    model_dir = tmp_path / "real_mlx_m5"
    model_dir.mkdir()
    params_dict = {
        "dim": dim,
        "n_layers": n_layers,
        "head_dim": 16,
        "hidden_dim": hidden_dim,
        "n_heads": 2,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": vocab,
        "max_position_embeddings": 512,
        "hybrid_layer_pattern": "M-*E",
        "unemb_logits_in_fp32": True,
        "squared_relu_tanh_clamp_scale": 16.0,
        "dsa": {
            "topk": 32,
            "n_heads": 2,
            "head_dim": 16,
            "norm_eps": 1e-6,
            "sharing": "off,off,full,off",
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 16,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "num_householder": 3,
        },
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 48,
            "num_shared_experts": 1,
            "expert_latent_dim": 16,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
        },
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        "sushi_mistral5_pack": {
            "format": "mistral5_lossless_v1",
            "pack_version": 1,
            "trunk_codec": "fast6_g1",
            "output_codec": "fast8",
            "embedding_codec": "fast8",
            "expert_format": "mxfp4",
        },
    }
    (model_dir / "params.json").write_text(json.dumps(params_dict, indent=2), encoding="utf-8")

    rng = np.random.default_rng(7)

    def r_bf16(*shape: int, scale: float = 0.08) -> mx.array:
        return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(mx.bfloat16)

    def r_f32(*shape: int, val: float = 0.0) -> mx.array:
        return mx.full(shape, val, dtype=mx.float32)

    tensors: dict[str, mx.array] = {
        "tok_embeddings.weight": r_bf16(vocab, dim, scale=0.15),
        "output.weight": r_bf16(vocab, dim, scale=0.15),
        "norm.weight": mx.ones((dim,), dtype=mx.bfloat16),
        "wide_residual_readout.read_logit": r_f32(3, val=0.0),
    }

    def add_conn(pfx: str, branch: str) -> None:
        tensors[f"{pfx}.{branch}_connection.reader.read_logit"] = r_f32(3, val=0.0)
        tensors[f"{pfx}.{branch}_connection.writer.write_logit"] = r_f32(3, val=-2.0)
        tensors[f"{pfx}.{branch}_connection.writer.discount.retention_logit"] = r_f32(3, val=4.0)
        tensors[f"{pfx}.{branch}_norm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)

    # L0: GDP ('M')
    add_conn("layers.0", "attention")
    tensors["layers.0.attention.wq.weight"] = r_bf16(32, dim)
    tensors["layers.0.attention.wk.weight"] = r_bf16(96, dim)
    tensors["layers.0.attention.wv.weight"] = r_bf16(96, dim)
    tensors["layers.0.attention.wo.weight"] = r_bf16(dim, 32)
    tensors["layers.0.attention.wo_gate.weight"] = r_bf16(32, dim)
    tensors["layers.0.attention.w_beta.weight"] = r_bf16(6, dim)
    tensors["layers.0.attention.w_decay.weight"] = r_bf16(2, dim)
    tensors["layers.0.attention.q_conv1d.weight"] = r_bf16(32, 4)
    tensors["layers.0.attention.k_conv1d.weight"] = r_bf16(96, 4)
    tensors["layers.0.attention.v_conv1d.weight"] = r_bf16(96, 4)
    tensors["layers.0.attention.o_norm.weight"] = mx.ones((32,), dtype=mx.bfloat16)
    tensors["layers.0.attention.decay.A_log"] = r_f32(2, val=0.5)
    tensors["layers.0.attention.decay.dt_bias"] = r_f32(2, val=0.1)

    # L1: Dense FFN ('-')
    add_conn("layers.1", "ffn")
    tensors["layers.1.ffn.ffn.w1.weight"] = r_bf16(hidden_dim, dim)
    tensors["layers.1.ffn.ffn.w2.weight"] = r_bf16(dim, hidden_dim)

    # L2 + L3: DSA ('*') + Shortcut MoE ('E' absorbed onto L2)
    add_conn("layers.2", "attention")
    tensors["layers.2.attention.wq.weight"] = r_bf16(32, dim)
    tensors["layers.2.attention.wk.weight"] = r_bf16(16, dim)
    tensors["layers.2.attention.wv.weight"] = r_bf16(16, dim)
    tensors["layers.2.attention.wo.weight"] = r_bf16(dim, 32)
    tensors["layers.2.attention.indexer.wq_b.weight"] = r_bf16(32, dim)
    tensors["layers.2.attention.indexer.wk.weight"] = r_bf16(16, dim)
    tensors["layers.2.attention.indexer.weights_proj.weight"] = r_bf16(2, dim)
    tensors["layers.2.attention.indexer.q_input_norm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)
    tensors["layers.2.attention.indexer.q_input_norm.bias"] = mx.zeros((dim,), dtype=mx.bfloat16)
    tensors["layers.2.attention.indexer.k_norm.weight"] = mx.ones((16,), dtype=mx.bfloat16)
    tensors["layers.2.attention.indexer.k_norm.bias"] = mx.zeros((16,), dtype=mx.bfloat16)

    add_conn("layers.2", "ffn")
    tensors["layers.2.shortcut_moe_reader.read_logit"] = r_f32(3, val=0.0)
    tensors["layers.2.shortcut_moe_pre_norm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)
    tensors["layers.2.gate.weight"] = r_bf16(4, dim)
    tensors["layers.2.router_biases"] = r_f32(4, val=0.0)
    tensors["layers.2.routed_expert_down_proj.weight"] = r_bf16(16, dim)
    tensors["layers.2.routed_expert_norm.weight"] = mx.ones((16,), dtype=mx.bfloat16)
    tensors["layers.2.routed_expert_up_proj.weight"] = r_bf16(dim, 16)
    tensors["layers.2.shared_experts.w1.weight"] = r_bf16(48, dim)
    tensors["layers.2.shared_experts.w2.weight"] = r_bf16(dim, 48)
    moe_bank = {2: DenseBF16MoEExperts(r_bf16(4, 48, 16), r_bf16(4, 16, 48))}

    monkeypatch.setattr(
        "layerstream.backends.mistral5_backend._import_mistral5_codecs",
        lambda: (lambda _dir: DictMistral5Loader(tensors, moe_experts=moe_bank)),
    )

    backend = Mistral5StreamingBackend(str(model_dir))
    ex = TokenizedExample(
        example_id="real_0",
        cache_key=token_row_key([1, 3, 10, 4, 34, 21, 22, 35, 25, 26, 2]),
        group_id="g0",
        input_ids=[1, 3, 10, 4, 34, 21, 22, 35, 25, 26, 2],
        labels=[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 34, 21, 22, 35, 25, 26, 2],
        prompt_text="p",
        response_text="r",
    )
    cache = PackedBoundaryCache(
        tmp_path / "real_cache",
        {
            "model_sha256": backend.streamer.identity_sha256(boundary_k),
            "boundary_layer": boundary_k,
            "hidden_size": dim,
            "backend_family": "hf-causal-lm",
        },
        cache_dtype="bf16",
    )
    backend.precache_prefix([ex], cache, boundary_k)
    cfg = RunConfig(
        model=str(model_dir),
        data="d.jsonl",
        output_dir=str(tmp_path / "real_out"),
        backend="mlx",
        boundary_layer=boundary_k,
        lora_rank=4,
        lora_alpha=8.0,
        learning_rate=2e-2,
        warmup_ratio=0.0,
        grad_accum_steps=1,
        grad_checkpoint=True,
        span_shares="0.45,0.05,0.50",
        steps=3,
    )
    backend.setup_suffix(boundary_k, cfg)
    nll_stock = backend.evaluate_nll([ex], cache, adapter_enabled=False)["nll"]
    step_losses = [
        backend.train_step([ex], cache, step=s, total_steps=3, config=cfg)["loss"] for s in (1, 2, 3)
    ]
    assert step_losses[-1] < step_losses[0]
    nll_tuned = backend.evaluate_nll([ex], cache, adapter_enabled=True)["nll"]
    assert nll_tuned < nll_stock

