"""Measure local training-head loss and hidden gradient with increasing supervision.

Uses real output weights, random hidden states and synthetic target IDs. A transfer
floor excludes phone compute, queuing, TLS and copies. No phone or network is used.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from layerstream.loss import mlx_chunked_ce_loss
from layerstream.models.stq import STQLinear
from layerstream.shards import SafetensorsShardStreamer


def qwen(root):
    weights = SafetensorsShardStreamer(root)
    keys = weights.keys_for_non_layer("head") or weights.keys_for_non_layer("embed")
    raw = {k.rsplit(".", 1)[1]: mx.array(a) for k, a, _ in weights.iter_tensors_raw(keys)}
    head = STQLinear(**raw, config=weights.config)
    mx.eval(head.parameters())

    def step(x, y):
        labels = np.concatenate([[-100], y])
        return mx.value_and_grad(
            lambda z: mlx_chunked_ce_loss(z, labels, head, chunk_tokens=32)[0]
        )(x[None])

    return head.input_dims, head.output_dims, step


def deepseek(root):
    from exl3_mlx import stq, suffix

    decoder = stq.quant_from_config(str(root / "config.json"), "trunk_quant")
    head = suffix.head_dense(str(root / "model-globals.safetensors"), decoder)
    mx.eval(head)

    def step(x, y):
        rows = x[:-1]
        losses, _ = suffix.chunked_nll_tokens(rows, head, y, chunk=128)
        np.array(losses, np.float32)
        dx = suffix.chunked_nll_backward(
            rows, head, y, np.full(len(y), 1 / len(y), np.float32), chunk=128
        )
        return losses.mean(), dx

    return head.shape[1], head.shape[0], step


def measure(loader, path, mbps):
    d, v, step = loader(path)
    for n in (4, 16, 64, 128, 160, 256, 512):
        x = mx.random.normal((n + 1, d)).astype(mx.bfloat16)
        y = np.arange(n, dtype=np.int32) % v
        mx.eval(x)
        times = []
        for _ in range(6):
            start = time.perf_counter()
            loss, dx = step(x, y)
            mx.eval(loss, dx)
            times.append(1000 * (time.perf_counter() - start))
            if not mx.isfinite(loss).item() or not mx.isfinite(dx).all().item():
                raise ValueError("Non-finite head result")
        median = statistics.median(times[1:])
        size = n * (8 * d + 4)
        print(
            json.dumps(
                dict(
                    model=loader.__name__,
                    rows=n,
                    local_ms=median,
                    wire_bytes=size,
                    effective_mbps=mbps,
                    transfer_floor_ms=size * 8 / (mbps * 1000),
                    minimum_mbps=size * 8 / (median * 1000),
                    samples_ms=times[1:],
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qwen", type=Path)
    p.add_argument("--deepseek", type=Path)
    p.add_argument("--mbps", type=float, default=200)
    args = p.parse_args()
    if args.mbps <= 0 or not (args.qwen or args.deepseek):
        p.error("Supply a local model and positive throughput")
    mx.set_memory_limit(20 << 30)
    mx.set_cache_limit(256 << 20)
    mx.random.seed(42)
    for loader in (qwen, deepseek):
        if path := getattr(args, loader.__name__):
            measure(loader, path.expanduser(), args.mbps)
            mx.clear_cache()
