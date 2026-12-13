"""Synchronous, row-parallel layer-39 LoRA on a trusted MLX ring."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np


def allocation(text, total):
    counts = tuple(int(v) for v in text.split(","))
    if not 2 <= len(counts) <= 16 or min(counts) < 1 or sum(counts) != total:
        raise ValueError("Provide 2–16 positive row counts summing to --grad-accum")
    return counts


class Ring:
    def __init__(self, cfg, text):
        from .config import resolve_model_spec

        self.counts = allocation(text, cfg.grad_accum_steps)
        if (
            not cfg.require_cache
            or cfg.cache_only
            or not resolve_model_spec(cfg.model).model_type.startswith("deepseek_v41")
        ):
            raise ValueError("Use --deepseek-rows with DeepSeek and --require-cache")
        if not os.getenv("MLX_HOSTFILE") or not os.getenv("MLX_RANK"):
            raise ValueError("Launch all DeepSeek ranks with mlx.launch --backend ring")
        import mlx.core as mx

        self.mx = mx
        self.group = mx.distributed.init(strict=True, backend="ring")
        if self.group.size() != len(self.counts):
            raise ValueError("Supply one row count per MLX rank")
        self.rank = self.group.rank()
        start = sum(self.counts[: self.rank])
        self.offsets = range(start, start + self.counts[self.rank])
        if self.rank:
            folder = Path(cfg.output_dir)
            cfg.output_dir = str(folder.with_name(folder.name + f".rank-{self.rank}"))

    def gather(self, vector):
        v = self.mx.array(vector[None])
        gathered = self.mx.distributed.all_gather(v, group=self.group, stream=self.mx.cpu)
        return np.array(gathered)

    def verify(self, cfg, receipt, params):
        # Local paths and memory budgets can differ. Every numerical input must agree.
        meta = dict(
            rows=self.counts,
            receipt=receipt,
            steps=cfg.steps,
            seed=cfg.seed,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            lr=cfg.learning_rate,
            clip=cfg.max_grad_norm,
        )
        h = hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode())
        for name, p in sorted(params.items()):
            h.update(repr((name, p.shape, str(p.dtype))).encode())
            h.update(p.tobytes())
        signatures = self.gather(np.frombuffer(h.digest(), dtype=np.uint8))
        if not np.all(signatures == signatures[0]):
            raise ValueError("Ranks disagree on data, model state or optimizer settings")

    def reduce(self, grads, stop):
        # All ranks sum in rank order and apply the same global clip and Adam step.
        # Only small adapter gradients and one stop bit travel on this ring.
        keys = sorted(grads)
        flat = np.concatenate([grads[k].reshape(-1) for k in keys] + [np.array([stop], np.float32)])
        rows = self.gather(flat)
        if not np.isfinite(rows).all():
            raise FloatingPointError("Invalid gradient on DeepSeek worker")
        total = rows[:, :-1].sum(axis=0, dtype=np.float32)
        pos = 0
        for k in keys:
            n = grads[k].size
            grads[k][...] = total[pos : pos + n].reshape(grads[k].shape)
            pos += n
        return bool(rows[:, -1].any())
