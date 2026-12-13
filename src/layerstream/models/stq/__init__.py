"""Frozen Qwen projections for Sushi's mixed STQ packs.

decode.py is adapted from mlx-stq-trainer (see LICENSE). By default only
the trellis and scales persist across steps. An optional bounded cache
keeps frozen matrices in the same FP32 compute format used by the VJP.
"""

import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .decode import StqDecode, decode, hadamard128, stq_mm


def _stq_fused_enabled() -> bool:
    return os.environ.get("LAYERSTREAM_STQ_FUSED", "").strip().lower() in ("1", "true", "yes", "on")


class STQLinear(nn.Module):
    def __init__(self, trellis, suh, svh, config):
        super().__init__()
        self.trellis, self.suh, self.svh = trellis, suh, svh
        self.input_dims = trellis.shape[-3] * 16
        self.output_dims = trellis.shape[-2] * 16
        self.routed = trellis.ndim == 4
        banks = trellis.shape[:-3]
        if (
            trellis.ndim not in (3, 4)
            or suh.shape != (*banks, self.input_dims)
            or svh.shape != (*banks, self.output_dims)
            or self.input_dims % 128
            or self.output_dims % 128
        ):
            raise ValueError(f"Invalid STQ geometry {trellis.shape}, {suh.shape}, {svh.shape}")
        block = config["expert_quant" if self.routed else "trunk_quant"]
        self.decoder = StqDecode.from_block(block)
        self.decoder.row(trellis.shape[-1])
        self.freeze()
        # Keep derived arrays outside the MLX module tree and optimizer state.
        object.__setattr__(self, "_resident", None)

    @property
    def decoded_bytes(self):
        return 4 * self.input_dims * self.output_dims * (self.trellis.shape[0] if self.routed else 1)

    def cache_frozen_matrix(self):
        if self.routed:
            matrix = decode(self.trellis.flatten(0, 1), self.decoder, out_dtype=mx.float32)
            weights = matrix.reshape(-1, self.input_dims, self.output_dims)
            mx.eval(weights)
        else:
            weights = []
            for start in range(0, self.output_dims, 8192):
                tn_off = start // 16
                tn_cnt = min(8192, self.output_dims - start) // 16
                weights.append(
                    decode(self.trellis, self.decoder, tn_off=tn_off, tn_count=tn_cnt, out_dtype=mx.float32)
                )
                mx.eval(weights[-1])
        object.__setattr__(self, "_resident", (self.trellis, weights))

    def _project(self, x, ids, transpose):
        left, right = (self.svh, self.suh) if transpose else (self.suh, self.svh)
        if self.routed:
            left, right = left[ids][..., None, :], right[ids][..., None, :]
        h = hadamard128(x.astype(mx.float32) * left)
        pinned = self._resident
        weights = pinned[1] if pinned is not None and pinned[0] is self.trellis else None
        fused = _stq_fused_enabled()
        if self.routed:
            if weights is None:
                routes = np.asarray(ids)
                active, inverse = np.unique(routes, return_inverse=True)
                pack = self.trellis[mx.array(active)].flatten(0, 1)
                w_dtype = mx.float16 if fused else mx.float32
                m = decode(pack, self.decoder, out_dtype=w_dtype).reshape(-1, self.input_dims, self.output_dims)
                local = mx.array(inverse.reshape(routes.shape).astype(np.int32))
            else:
                m = weights.astype(mx.float16) if fused else weights
                local = ids.astype(mx.int32)
            if transpose:
                m = m.swapaxes(-1, -2)
            if fused:
                y = mx.gather_mm(h.astype(mx.float16), m, rhs_indices=local).astype(mx.float32)
            else:
                y = mx.gather_mm(h, m, rhs_indices=local)
        else:
            if weights is None and fused:
                y = stq_mm(h, self.trellis, self.decoder, transpose=transpose)
            else:
                # Tile the vocabulary axis. Tile boundaries coincide with H128 blocks.
                parts = []
                h_in = h.astype(mx.float16) if fused else h
                for start in range(0, self.output_dims, 8192):
                    if weights is None:
                        tn_off = start // 16
                        tn_cnt = min(8192, self.output_dims - start) // 16
                        m = decode(
                            self.trellis,
                            self.decoder,
                            tn_off=tn_off,
                            tn_count=tn_cnt,
                            out_dtype=mx.float32,
                        )
                    else:
                        m = weights[start // 8192].astype(mx.float16) if fused else weights[start // 8192]
                    part = h_in[..., start : start + 8192] @ m.T if transpose else h_in @ m
                    parts.append(part.astype(mx.float32) if fused else part)

                y = sum(parts) if transpose else mx.concatenate(parts, axis=-1)
        return (hadamard128(y) * right).astype(x.dtype)

    def __call__(self, x, indices=None, *, sorted_indices=False):
        if self.routed:
            x = mx.broadcast_to(x, (*indices.shape, 1, self.input_dims))

        @mx.custom_function
        def frozen(inp):
            return self._project(inp, indices, False)

        @frozen.vjp
        def backward(primals, cotangent, output):
            return (self._project(cotangent, indices, True),)

        return frozen(x)
