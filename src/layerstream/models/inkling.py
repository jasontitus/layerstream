"""Inkling 2 text SFT. Stream native prefix visits and preserve attention residuals."""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..backends.mlx_device import on_mlx_cuda, to_device


def relative_bias(scores, size, sliding, extent):
    """Map [B, H, L, extent] biases by backward distance to a [B, H, L, size] additive mask.

    Equivalent bit for bit to gathering column clip(q - s) with take_along_axis, using only
    layout ops: each reversed row is zero-padded to `size + extent` and re-read with one less
    column per row, which shifts row q right by q and puts distance d at column q - d. The
    padding supplies the zero bias past `extent`. It is differentiable and avoids the
    [B, H, L, size] index tensor (108 ms -> 12 ms on an RTX 3090 at 3,584 tokens).
    Requires an uncached query block (query q at key position q) with L <= size.
    """
    batch, heads, length, width_in = scores.shape
    if width_in != extent or length > size:
        raise ValueError("relative_bias expects [B, H, L, extent] scores with L <= size")
    width = size + extent
    padded = mx.pad(scores[..., ::-1], [(0, 0), (0, 0), (0, 0), (0, width - extent)])
    flat = padded.reshape(batch, heads, length * width)[..., : length * (width - 1)]
    bias = flat.reshape(batch, heads, length, width - 1)[..., extent - 1 : extent - 1 + size]
    distance = mx.arange(length)[:, None] - mx.arange(size)[None, :]
    masked = distance < 0
    if sliding:
        masked = masked | (distance >= sliding)
    return mx.where(masked, mx.array(-1e30, scores.dtype), bias)


def _ordered_gather(x, indices):
    """Give each route its own slot so backward uses a fixed reduction.

    Repeated gather indices otherwise accumulate low-precision gradients in
    a scheduling-dependent order on Metal. Forward still sorts by expert.
    """
    routes = indices.shape[-1]
    flat = indices.flatten()
    order = mx.argsort(flat)
    values = x.flatten(0, -3)
    copies = mx.broadcast_to(values[:, None], (values.shape[0], routes, *values.shape[1:]))
    return copies.flatten(0, 1)[order], flat[order], mx.argsort(order)


def relative_mask(rel, proj, q_offset, size, sliding, extent, left_padding=None, shape_ref=None):
    """Differentiable uncached relative bias. The fused inference kernel has no VJP."""
    if q_offset != 0 or left_padding is not None:
        raise ValueError("Inkling SFT needs unpadded, uncached attention")
    scores = (rel @ proj).transpose(0, 2, 1, 3)
    return relative_bias(scores, int(size), int(sliding), int(extent)).astype(rel.dtype)


def cuda_inference_mask(original):
    """Wrap mlx-vlm's banded mask: its fused kernel is Metal-only and the generic gather is slow."""

    def mask(rel, proj, q_offset, size, sliding, extent, left_padding=None, shape_ref=None):
        if int(q_offset) != 0 or left_padding is not None or rel.shape[1] > int(size):
            return original(rel, proj, q_offset, size, sliding, extent, left_padding, shape_ref)
        return relative_mask(rel, proj, 0, size, sliding, extent)

    return mask


class Readout(nn.Module):
    def __init__(self, cfg, weight):
        super().__init__()
        # Each CE chunk promotes the BF16 head to FP32 for the matmul. On MLX CUDA the backward
        # pass keeps those 1.85 GiB copies of a 201k x 2,304 head live together: a 4,096-token
        # step peaked at 24.2 GiB and spilled to host memory (31 s). Holding one exact FP32 copy
        # costs 0.93 GiB more and gives a 15.3 GiB, 1.8 s step with the same logits.
        self.weight = weight.astype(mx.float32) if on_mlx_cuda() else weight
        self.cap = cfg.final_logit_softcapping
        self.vocab = cfg.unpadded_vocab_size

    def __call__(self, x):
        y = x.astype(mx.bfloat16).astype(mx.float32) @ self.weight.T
        if self.cap:
            y = self.cap * mx.tanh(y / self.cap)
        return y[..., : self.vocab]


def expert_mode() -> str:
    """Return "dense" on MLX CUDA and "quantized" elsewhere; LAYERSTREAM_INKLING_EXPERTS overrides.

    With device-resident weights, one 3,584-token Inkling 2 Mini expert pass on an RTX 3090
    takes ~250 ms through the NVFP4 gather kernel and ~25 ms as sorted BF16 gather_mm.
    """
    requested = os.environ.get("LAYERSTREAM_INKLING_EXPERTS", "auto").strip().lower()
    if requested in ("dense", "quantized"):
        return requested
    if requested != "auto":
        raise ValueError("LAYERSTREAM_INKLING_EXPERTS must be auto, dense or quantized")
    return "dense" if on_mlx_cuda() else "quantized"


def dense_expert_weight_supported(proj) -> bool:
    """Only quantized experts take the slow gather kernel; unquantized ones keep native precision."""
    kind = type(proj).__name__
    return kind in ("QuantizedSwitchLinear", "ScaledQuantizedSwitchLinear") and (
        "pre_quant_scale" not in proj
    )


def dense_expert_weight(proj):
    """Return (BF16 expert weights [experts, out, in], FP32 per-expert output factor or None).

    NVFP4 codes times their FP8 block scales are exact in BF16, so dequantizing straight to
    BF16 loses nothing and needs no FP32 copy. The per-expert global scale stays in FP32 and
    is applied to each route's output, as the quantized projection does.
    """
    if not dense_expert_weight_supported(proj):
        return None, None
    weight = mx.dequantize(
        proj.weight,
        proj.scales,
        proj.get("biases"),
        group_size=proj.group_size,
        bits=proj.bits,
        mode=proj.mode,
        dtype=mx.bfloat16,
    )
    factor = None
    if type(proj).__name__ == "ScaledQuantizedSwitchLinear":
        scale = proj.global_scale.astype(mx.float32).reshape(-1)
        scale = mx.broadcast_to(scale, (weight.shape[0],))
        factor = proj.apply_scale(mx.ones_like(scale), scale)
    return weight, factor


class DenseExperts(nn.Module):
    """Routed GLU experts as sorted BF16 gather_mm in place of the quantized gather kernels.

    Resident mode dequantizes once (1.9 GiB per Mini layer) for briefly loaded prefix layers.
    Otherwise each call dequantizes, so pinned suffix layers keep their packed size and
    checkpointing releases the BF16 copy. MLX CUDA's unquantized gather_mm fails for some
    unsorted inputs, so routes are always sorted.
    """

    NAMES = ("up_proj", "gate_proj", "down_proj")

    def __init__(self, switch, resident):
        super().__init__()
        self.activation = switch.activation
        self.resident = resident
        projections = [getattr(switch, name) for name in self.NAMES]
        self.bias = [p.bias if "bias" in p else None for p in projections]
        if resident:
            pairs = [dense_expert_weight(p) for p in projections]
            self.dense = [w for w, _ in pairs]
            self.factors = [f for _, f in pairs]
        else:
            # Not named *_proj so SparseMoE's NVFP4 decode check never selects .masked().
            self.packed = projections
        self.freeze()

    @classmethod
    def supports(cls, switch):
        return all(
            hasattr(switch, name) and dense_expert_weight_supported(getattr(switch, name))
            for name in cls.NAMES
        )

    def weights(self):
        if self.resident:
            return list(zip(self.dense, self.factors))
        return [dense_expert_weight(p) for p in self.packed]

    def __call__(self, x, indices, weights=None, shared=None, residual=None):
        if weights is not None or shared is not None or residual is not None:
            raise ValueError("DenseExperts returns unweighted routes for SparseMoE")
        up_w, gate_w, down_w = self.weights()
        routes = indices.shape[-1]
        flat = mx.stop_gradient(indices.reshape(-1))
        order = mx.stop_gradient(mx.argsort(flat))
        inverse = mx.stop_gradient(mx.argsort(order))
        idx = flat[order]
        # Gather a permutation of repeated tokens, as SafeSwitchGLU does, so the backward
        # pass writes each slot once instead of scattering `routes` gradients per token.
        tokens = x.reshape(-1, x.shape[-1])
        repeated = mx.broadcast_to(tokens[:, None], (tokens.shape[0], routes, tokens.shape[-1]))
        rows = repeated.reshape(-1, 1, tokens.shape[-1])[order].astype(mx.bfloat16)

        def project(h, dense, bias):
            w, factor = dense
            out = mx.gather_mm(h, w.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=True)
            if factor is not None:
                out = (out.astype(mx.float32) * factor[idx][:, None, None]).astype(mx.bfloat16)
            return out if bias is None else out + bias[idx][:, None, :].astype(out.dtype)

        up = project(rows, up_w, self.bias[0])
        gate = project(rows, gate_w, self.bias[1])
        out = project(self.activation(up, gate), down_w, self.bias[2])
        return out[inverse].reshape(*indices.shape, -1).astype(x.dtype)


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
        self.experts = expert_mode()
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
            weights[key] = to_device(value.view(mx.bfloat16) if dtype == "BF16" else value)
        return self.model.sanitize(self.mapper, weights) if self.published else weights

    def layer(self, index, resident=False):
        """Load one frozen decoder layer. `resident` keeps dense experts for repeated prefix rows."""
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
                weights[path] = to_device(mx.array(np.ascontiguousarray(view)))
        if self.published:
            nn.quantize(
                layer, class_predicate=lambda path, mod: self.quant.get(prefix + path, False)
            )
            replace_scaled_quantized_linears(layer, weights)
        layer.load_weights(list(weights.items()), strict=True)
        moe = getattr(layer, "mlp", None)
        switch = getattr(moe, "switch_mlp", None)
        if self.experts == "dense" and switch is not None and DenseExperts.supports(switch):
            moe.switch_mlp = DenseExperts(switch, resident=resident)
        layer.freeze()
        mx.eval(layer.parameters())
        return layer

    def inference_mask(self):
        """On MLX CUDA, build prefix attention masks with `relative_bias` instead of a gather."""
        if not on_mlx_cuda():
            return nullcontext()
        return patch.object(
            self.language,
            "banded_additive_mask",
            cuda_inference_mask(self.language.banded_additive_mask),
        )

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

    def prefill(self, token_rows, backend, progress=None, *, recurrent_layers=None):
        """Yield (original row index, BF16 boundary tensor) for ragged token lists.

        Each visit reads one frozen layer once for the group. No row padding,
        masking or shared recurrent state. Cap aggregate resident state, allowing
        a single longer row as in the original per-example path.
        """
        # Budget extra buffers for Mini's initial stack, FP32 cross-pass bank
        # and the concatenated boundary. Layer workspaces are per row.
        state_bytes = self.cfg.hidden_size * (self.streams + 8) * 2
        state_cap = 256 << 20
        limit = getattr(backend, "memory_limit_bytes", None)
        if self.experts == "dense" and limit:
            # Dense experts make each row cheap, so layer reads dominate. Group more rows per
            # read within a quarter of the device budget (about 5 GiB of a 20 GiB limit).
            state_cap = max(state_cap, int(limit) // 4)
        max_tokens = max(1, state_cap // state_bytes)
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
                # Only immutable modules can cross visits. Residuals, attention
                # and cross-pass messages belong to the current token history.
                layer = recurrent_layers.get(i) if recurrent_layers is not None else None
                if layer is None:
                    layer = self.layer(i, resident=True)
                    if (
                        recurrent_layers is not None
                        and self.experts != "dense"
                        and self.cfg.loop_config
                        and 6 <= i < 18
                        and backend.usable_limit_gb >= 16
                        and backend.active_memory_gb() < backend.usable_limit_gb - 6
                    ):
                        recurrent_layers[i] = layer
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
                    with self.inference_mask():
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
        from mlx_vlm.models import switch_layers

        x, *blocks = mx.split(hidden, self.streams, axis=-1)

        def apply(module):
            def run(residual, prior):
                depth = list(prior)
                with (
                    patch.object(self.language, "banded_additive_mask", relative_mask),
                    patch.object(switch_layers, "_gather_sort", _ordered_gather),
                ):
                    out = module(residual, depth)
                return out, tuple(depth)

            if use_ckpt and not getattr(module, "_browser_tile", False):
                return checkpoint(module, run)
            return run

        for layer in container.blocks:
            x, blocks = apply(layer)(x, tuple(blocks))
        final, norm = container.norm.layers
        return norm(final(list(blocks), x)[..., 0, :]).astype(x.dtype)
