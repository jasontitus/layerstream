"""Inkling 2 Mini text SFT. Stream the native 42 prefix visits and replay the coda."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def relative_mask(rel, proj, q_offset, size, sliding, extent, left_padding=None, shape_ref=None):
    """Differentiable uncached relative bias. The fused inference kernel has no VJP."""
    if q_offset != 0 or left_padding is not None:
        raise ValueError("Inkling SFT needs unpadded, uncached attention")
    distance = mx.arange(rel.shape[1])[:, None] - mx.arange(size)[None, :]
    scores = (rel @ proj).transpose(0, 2, 1, 3)
    bias = mx.take_along_axis(scores, mx.clip(distance, 0, extent - 1)[None, None], axis=-1)
    bias = mx.where(distance >= extent, 0, bias)
    masked = distance < 0
    if sliding:
        masked = masked | (distance >= sliding)
    return mx.where(masked, -1e30, bias).astype(rel.dtype)


class Readout(nn.Module):
    def __init__(self, cfg, weight):
        super().__init__()
        self.weight = weight
        self.cap = cfg.final_logit_softcapping
        self.vocab = cfg.unpadded_vocab_size

    def __call__(self, x):
        y = x.astype(mx.bfloat16).astype(mx.float32) @ self.weight.T
        if self.cap:
            y = self.cap * mx.tanh(y / self.cap)
        return y[..., : self.vocab]


class Inkling:
    def __init__(self, streamer):
        try:
            from mlx_vlm.models.inkling2 import language
            from mlx_vlm.models.inkling2.inkling2 import Model
        except ImportError as exc:
            raise ImportError("Install mlx-vlm==0.8.4 for Inkling 2 Mini") from exc
        self.language = language
        self.s = streamer
        self.cfg = language.TextConfig.from_dict(streamer.config["text_config"])
        if tuple(self.cfg.layer_indices) != (*range(6), *(tuple(range(6, 18)) * 3), *range(18, 24)):
            raise ValueError("Expected Inkling 2 Mini's 6 + 12 x 3 + 6 layer schedule")
        # Reuse the publisher key conversion without building the VLM or the vision tower.
        self.mapper = SimpleNamespace(config=SimpleNamespace(text_config=self.cfg))
        self.model = Model
        self.published = "model.llm.embed.weight" in streamer.weight_map
        self.quant = {}
        if self.published:
            meta = json.loads((streamer.model_dir / "hf_quant_config.json").read_text())
            self.quant = Model.quantization_from_metadata(self.mapper, meta)
            if not self.quant:
                raise ValueError("Expected Inkling NVFP4/MXFP8 weight metadata")

    def read(self, keys):
        weights = {}
        for key, array, dtype in self.s.iter_tensors_raw(keys):
            value = mx.array(array)
            weights[key] = value.view(mx.bfloat16) if dtype == "BF16" else value
        return self.model.sanitize(self.mapper, weights) if self.published else weights

    def layer(self, index):
        from mlx_vlm.quantization.nvfp4 import replace_scaled_quantized_linears

        layer = self.language.DecoderLayer(self.cfg, index)
        prefix = f"language_model.model.layers.{index}."
        keys = [
            k
            for k in self.s.weight_map
            if k.startswith((prefix, f"model.llm.layers.{index}."))
            or k
            in (
                f"model.llm.attn_res.attn_queries.{index - 1}",
                f"model.llm.attn_res.mlp_queries.{index}",
            )
        ]
        weights = {k.removeprefix(prefix): v for k, v in self.read(keys).items()}
        if self.published:
            nn.quantize(
                layer, class_predicate=lambda path, mod: self.quant.get(prefix + path, False)
            )
            replace_scaled_quantized_linears(layer, weights)
        layer.load_weights(list(weights.items()), strict=True)
        layer.freeze()
        mx.eval(layer.parameters())
        return layer

    def globals(self, ending=False):
        names = (
            (
                "model.llm.unembed.weight",
                "model.llm.norm.weight",
                "model.llm.attn_res.output_query",
                "language_model.lm_head.weight",
                "language_model.model.norm.weight",
                "language_model.model.final_input.query",
            )
            if ending
            else (
                "model.llm.embed.weight",
                "model.llm.embed_norm.weight",
                "model.llm.middle_cycle_cross_pass_queries",
                "model.llm.middle_cycle_cross_pass_kv_queries",
                "language_model.model.embed_tokens.weight",
                "language_model.model.embed_norm.weight",
                "language_model.model.message_queries",
            )
        )
        return self.read([k for k in names if k in self.s.weight_map])

    def precache(self, examples, cache, backend, progress):
        pending = {ex.cache_key: ex for ex in examples if not cache.has(ex.cache_key)}
        if pending:
            weights = self.globals()
            bases = "language_model.model."
            queries = weights[bases + "message_queries"]
            for count, (key, example) in enumerate(pending.items(), 1):
                ids = mx.array([example.input_ids])
                x = mx.fast.rms_norm(
                    weights[bases + "embed_tokens.weight"][ids],
                    weights[bases + "embed_norm.weight"],
                    self.cfg.rms_norm_eps,
                )
                blocks, bank = [], None
                for visit, i in enumerate(self.cfg.layer_indices[:-6]):
                    if i == 6:
                        if visit == 6:
                            start, initial = x, list(blocks)
                        else:
                            states = mx.stack([*blocks[len(initial) + 1 :], x], axis=-2)
                            bank = mx.fast.rms_norm(states.astype(mx.float32), None, 1e-6)
                            x, blocks = start, list(initial)
                    message = None
                    if bank is not None:
                        scores = queries[i - 6] @ bank.swapaxes(-1, -2)
                        message = mx.softmax(scores * x.shape[-1] ** -0.5, axis=-1) @ bank
                    layer = self.layer(i)
                    x = layer(x, blocks, messages=message)
                    mx.eval(x, *blocks)
                    del layer
                    backend._check_memory_limit(f"inkling_prefix_visit_{visit}")
                if len(blocks) != 3:
                    raise ValueError("Expected three prior Inkling residual blocks")
                cache.put(
                    key,
                    np.asarray(mx.concatenate([x, *blocks], axis=-1)[0].astype(mx.float32)),
                    flush=True,
                )
                if progress:
                    progress(
                        {
                            "phase": "precache",
                            "completed_stages": count,
                            "total_stages": len(pending),
                        }
                    )
        return {
            "newly_cached": len(pending),
            "reused": len(examples) - len(pending),
            "boundary_layer": 18,
            "peak_memory_gb": backend.peak_memory_gb(),
        }

    def readout(self):
        w = self.globals(ending=True)
        final = self.language.AttentionResidual(self.cfg)
        final.query = w["language_model.model.final_input.query"]
        norm = nn.RMSNorm(self.cfg.hidden_size, eps=self.cfg.rms_norm_eps)
        norm.weight = w["language_model.model.norm.weight"]
        readout = nn.Sequential(final, norm)
        readout.freeze()
        return readout, Readout(self.cfg, w["language_model.lm_head.weight"])

    def suffix(self, container, hidden, use_ckpt):
        from mlx.nn.utils import checkpoint

        x, *blocks = mx.split(hidden, 4, axis=-1)

        def apply(module):
            def run(residual, prior):
                depth = list(prior)
                with patch.object(self.language, "banded_additive_mask", relative_mask):
                    out = module(residual, depth)
                return out, tuple(depth)

            if use_ckpt and not getattr(module, "_browser_tile", False):
                return checkpoint(module, run)
            return run

        for layer in container.blocks:
            x, blocks = apply(layer)(x, tuple(blocks))
        final, norm = container.norm.layers
        return norm(final(list(blocks), x)[..., 0, :])
