"""Inkling 2 text SFT. Stream native prefix visits and preserve attention residuals."""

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
            raise ImportError("Install mlx-vlm==0.8.4 for Inkling 2 text training") from exc
        self.language = language
        self.s = streamer
        self.cfg = language.TextConfig.from_dict(streamer.config["text_config"])
        if self.cfg.n_layers_per_attn_res_block != 6:
            raise ValueError("Inkling 2 expects six layers per attention residual block")
        if self.cfg.loop_config is None:
            if tuple(self.cfg.layer_indices) != tuple(range(48)):
                raise ValueError("Expected Inkling 2 Small's 48 distinct layers")
            self.boundary = 47
        else:
            if tuple(self.cfg.layer_indices) != (
                *range(6),
                *(tuple(range(6, 18)) * 3),
                *range(18, 24),
            ):
                raise ValueError("Expected Inkling 2 Mini's 6 + 12 x 3 + 6 layer schedule")
            self.boundary = 18
        # Each block start pushes the incoming residual (including the embedding).
        # Mini restores its prelude stack on each repeated core visit.
        self.streams = 1 + len(range(0, self.boundary, self.cfg.n_layers_per_attn_res_block))
        self.prefix = self.cfg.layer_indices[: self.cfg.layer_indices.index(self.boundary)]
        # Reuse the publisher key conversion without building the VLM or the vision tower.
        self.mapper = SimpleNamespace(config=SimpleNamespace(text_config=self.cfg))
        self.model = Model
        self.published = "model.llm.embed.weight" in streamer.weight_map
        if (
            not self.published
            and "language_model.model.embed_tokens.weight" not in streamer.weight_map
        ):
            raise ValueError("Expected publisher Inkling 2 or unpacked MLX-VLM text weights")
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
        mapped = self.published and self.boundary == 47
        if mapped:
            keys = [k for k in keys if ".mlp.experts." not in k]
        weights = {k.removeprefix(prefix): v for k, v in self.read(keys).items()}
        if mapped:
            from .inkling_pack import projections

            for path, view in projections(self.s, index):
                weights[path] = mx.array(np.ascontiguousarray(view))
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

    def prefill(self, token_rows, backend, progress=None):
        """Yield (original row index, BF16 boundary tensor) for ragged token lists.

        Each visit reads one frozen layer once for the group. No row padding,
        masking or shared recurrent state. Cap aggregate resident state, allowing
        a single longer row as in the original per-example path.
        """
        # Budget extra buffers for Mini's initial stack, FP32 cross-pass bank
        # and the concatenated boundary. Layer workspaces are per row.
        state_bytes = self.cfg.hidden_size * (self.streams + 8) * 2
        max_tokens = max(1, (256 << 20) // state_bytes)
        batches = []
        start = total = 0
        for index, tokens in enumerate(token_rows):
            if not len(tokens):
                raise ValueError("Inkling needs a nonempty prompt")
            if index > start and (index - start >= 64 or total + len(tokens) > max_tokens):
                batches.append((start, index))
                start, total = index, 0
            total += len(tokens)
        if total:
            batches.append((start, len(token_rows)))

        for group, (begin, end) in enumerate(batches):
            weights = self.globals()
            bases = "language_model.model."
            queries = weights[bases + "message_queries"] if self.cfg.loop_config else None
            rows = []
            for tokens in token_rows[begin:end]:
                x = mx.fast.rms_norm(
                    weights[bases + "embed_tokens.weight"][mx.array([tokens])],
                    weights[bases + "embed_norm.weight"],
                    self.cfg.rms_norm_eps,
                )
                mx.eval(x)
                rows.append(SimpleNamespace(x=x, blocks=[], bank=None))
            del weights

            for visit, i in enumerate(self.prefix):
                layer = self.layer(i)
                for row in rows:
                    if self.cfg.loop_config and i == 6:
                        if visit == 6:
                            row.start, row.initial = row.x, list(row.blocks)
                        else:
                            states = mx.stack([*row.blocks[len(row.initial) + 1 :], row.x], axis=-2)
                            row.bank = mx.fast.rms_norm(states.astype(mx.float32), None, 1e-6)
                            row.x, row.blocks = row.start, list(row.initial)
                    message = None
                    if row.bank is not None:
                        scores = queries[i - 6] @ row.bank.swapaxes(-1, -2)
                        message = mx.softmax(scores * row.x.shape[-1] ** -0.5, axis=-1) @ row.bank
                    row.x = layer(row.x, row.blocks, messages=message)
                    mx.eval(row.x, *row.blocks)
                del layer
                backend._check_memory_limit(f"inkling_prefix_visit_{visit}")
                if progress:
                    progress(
                        {
                            "phase": "precache",
                            "completed_stages": group * len(self.prefix) + visit + 1,
                            "total_stages": len(batches) * len(self.prefix),
                            "stage": f"layer_{i}",
                            "rows": len(rows),
                            "peak_memory_gb": backend.peak_memory_gb(),
                        }
                    )
            for index, row in enumerate(rows, begin):
                if len(row.blocks) != self.streams - 1:
                    raise ValueError("Unexpected Inkling residual stack at the cache boundary")
                yield index, mx.concatenate([row.x, *row.blocks], axis=-1)

    def precache(self, examples, cache, backend, progress):
        pending = {ex.cache_key: ex for ex in examples if not cache.has(ex.cache_key)}
        keys = list(pending)
        for i, hidden in self.prefill([ex.input_ids for ex in pending.values()], backend, progress):
            cache.put(keys[i], np.asarray(hidden[0].astype(mx.float32)), flush=True)
        return {
            "newly_cached": len(pending),
            "reused": len(examples) - len(pending),
            "boundary_layer": self.boundary,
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

        x, *blocks = mx.split(hidden, self.streams, axis=-1)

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
        return norm(final(list(blocks), x)[..., 0, :]).astype(x.dtype)
