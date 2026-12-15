"""Ephemeral one-token replay over stock, right-padded Qwen4 histories."""

import math

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache


class ReplayAttention:
    """Keep original rotary positions, masking gaps before the appended token."""

    def __init__(self, keys, values, lengths):
        self.keys, self.values = keys, values
        self.offset = self.rope_offset = keys.shape[2]
        self.replay_lengths = lengths

    @property
    def kv(self):
        return self

    def replay_mask(self):
        slots = mx.arange(self.offset + 1)
        return ((slots < self.replay_lengths[:, None]) | (slots == self.offset))[:, None, None, :]

    def update_and_fetch(self, k, v):
        return mx.concatenate([self.keys, k], axis=2), mx.concatenate([self.values, v], axis=2)


def state_for(layer, state, lengths, rows):
    k = state["k"][rows]
    v = state["v"][rows]
    if not layer.is_linear:
        return ReplayAttention(k, v, lengths[rows])
    c = ArraysCache(2)
    c[0], c[1] = k, v
    return c


class TailPolicy(nn.Module):
    """Gate additional paths, optionally learning one logit per layer or per expert."""

    def __init__(self, strength, compensation, kind="fixed", experts=256):
        super().__init__()
        if (
            kind not in ("fixed", "layer", "expert", "relative")
            or not 0 < strength < 2
            or not 0 <= compensation <= 1
        ):
            raise ValueError("Invalid expert gate")
        self.kind = kind
        self.strength = strength
        self.compensation = compensation
        if kind in ("layer", "expert"):
            self.delta = mx.zeros((1 if kind == "layer" else experts,), dtype=mx.float32)

    def __call__(self, indices, weights, trained):
        core = weights[..., :trained]
        tail = weights[..., trained:]
        if self.kind in ("layer", "expert"):
            delta = self.delta if self.kind == "layer" else self.delta[indices[..., trained:]]
            # Coordinate scaling gives these zero-init scalars a useful update
            # at LoRA learning rates. Range (0,2), initial value strength.
            g = 2 * mx.sigmoid(math.log(self.strength / (2 - self.strength)) + delta * 200)
        elif self.kind == "relative":
            g = self.strength * mx.minimum(
                1, tail / mx.maximum(mx.min(core, axis=-1, keepdims=True), 1e-12)
            )
        else:
            g = self.strength
        weighted = (tail * g).astype(core.dtype)
        out = mx.concatenate([core, weighted], axis=-1)
        if self.compensation:
            out = out / (1 + self.compensation * weighted.sum(axis=-1, keepdims=True))
        return out.astype(core.dtype)
