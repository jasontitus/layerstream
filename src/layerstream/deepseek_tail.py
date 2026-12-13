"""Optional sparse execution of the final block for single-span DeepSeek SFT.

Attention still processes the entire input. No later block consumes the last
FFN's prompt outputs, so routed experts before the first *prediction* position
can be omitted. Keep the original token coordinates for forward and backward.
"""

import numpy as np


def _filter_slots(slots, rows):
    for experts, row in zip(slots, rows, strict=True):
        first = row["loss_start"] - 1
        if not 0 <= first < len(row["input_ids"]) - 1:
            raise ValueError("Invalid completion span")
        for i, (tokens, routes) in enumerate(experts):
            # Preserve the original GEMM shape for every expert that contributes.
            # Filtering individual positions can change the kernel's rounding.
            if len(tokens) and not np.any(tokens >= first):
                experts[i] = tokens[:0], routes[:0]


def forward(model, rows, lora, scale, *, training=False):
    from exl3_mlx import stqtrain as engine

    if model.layers != (39,):
        raise ValueError("Prompt expert skipping is only valid at the final DeepSeek layer")

    class FinalLayer(engine.Layer):
        def _moe_forward(self, slots, xs, ws, xlora=None, *, idxs=None):
            if slots is None or xlora is not None:
                raise ValueError("Prompt expert skipping requires standard frozen STQ experts")
            # The engine keeps this exact slots object in the tape for backward.
            _filter_slots(slots, rows)
            return super()._moe_forward(slots, xs, ws, xlora, idxs=idxs)

    hs, pres, state = model._load_rows(rows)
    layer = FinalLayer(model.weights[39], scale, keep_ffn_side=training)
    ys, ps, tape = layer.forward(hs, pres, lora[39], state)
    return ys, ps, (layer, hs, pres, state, tape)


def logprobs(model, rows, lora, scale):
    from exl3_mlx import hc
    from exl3_mlx.suffix import chunked_nll_tokens

    ys, ps, _ = forward(model, rows, lora, scale)
    result = []
    for y, p, row in zip(ys, ps, rows, strict=True):
        hidden = hc.final_collapse(y, p, model.norm, model.cfg["rms_norm_eps"])
        start = row["loss_start"]
        nll, _ = chunked_nll_tokens(hidden[start - 1 :], model.head, row["input_ids"][start:])
        result.append(-np.array(nll, np.float32))
    return result


def gradients(model, rows, lora, scale, scales):
    from exl3_mlx import block
    from exl3_mlx.suffix import row_head_tokens

    ys, ps, (layer, hs, pres, state, tape) = forward(model, rows, lora, scale, training=True)
    dhs, dps = [], []
    for y, p, row, fn in zip(ys, ps, rows, scales, strict=True):
        _, _, dh, dp, _ = row_head_tokens(
            y,
            p,
            model.norm,
            model.cfg["rms_norm_eps"],
            row["input_ids"],
            row["loss_start"],
            model.head,
            fn,
        )
        dhs.append(dh)
        dps.append(dp)
    before = block.STATS["route_flips_recompute"]
    _, _, grads = layer.backward(hs, pres, lora[39], state, tape, dhs, dps, per_row=True)
    flips = block.STATS["route_flips_recompute"] - before
    return [({39: grad}, dict(route_flips_recompute=flips)) for grad in grads]
