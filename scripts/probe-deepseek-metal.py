"""Compare exact DeepSeek 1017 decoders on a reproducible slice of a routed training block."""

import argparse
import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np
from exl3_mlx import block, stq

from layerstream.deepseek_loops import _block_decoder

MODES = ("trainer", "metal", "metal-f32")


def sample(view):
    """Use the trainer's reader for real packed experts, without loading the unrelated attention weights."""
    config = json.loads((view / "config.json").read_text())
    cfg = config.get("text_config", config)

    class Experts:
        read_raw = block.LayerWeights.read_raw
        decode_raw = block.LayerWeights.decode_raw

    weights = Experts()
    weights.config = cfg
    weights.layer = 24
    weights.banks_path = str(view / "model-layer-24.safetensors")
    weights.group_sizes = stq.layer_group_sizes(weights.banks_path, weights.layer)
    if len(weights.group_sizes) != 4 or min(weights.group_sizes) < 8:
        raise ValueError("Expected the four DeepSeek 1017 expert groups")
    weights.expert_dec = stq.StqDecode.from_block(config["expert_quant"])
    weights.limit = cfg["swiglu_limit"]
    layer = block.Layer(weights, 1.0)
    rng = np.random.default_rng(400)
    offsets = np.cumsum([0] + weights.group_sizes[:-1])
    active = np.array([int(offset) + j for offset in offsets for j in range(8)])
    k, h, n = cfg["num_experts_per_tok"], cfg["hidden_size"], 256
    ids = np.stack([rng.choice(active, k, replace=False) for _ in range(n)])
    slots = [block.expert_slots(ids, layer.n_exp)]
    xs = [mx.array(rng.normal(size=(n, h)).astype(np.float32)).astype(mx.bfloat16)]
    ws = [mx.array(rng.uniform(0, 0.3, (n, k)).astype(np.float32))]
    cots = [mx.array(rng.normal(size=(n, h)).astype(np.float32))]
    mx.eval(xs, ws, cots)

    def run(mode):
        with _block_decoder(block, mode):
            block.set_fast(
                prefetch=4, lazy_decode=True, expert_cache_gb=0, expert_f32=mode == "metal-f32"
            )
            start = time.perf_counter()
            y = layer._moe_forward(slots, xs, ws)
            dx, dw, _ = layer._moe_backward(slots, xs, ws, cots)
            mx.eval(y, dx, dw)
            elapsed = time.perf_counter() - start
        digest = hashlib.sha256()
        for value in y + dx + dw:
            array = np.asarray(value.astype(mx.float32))
            if not np.isfinite(array).all() or not np.any(array):
                raise ValueError(f"{mode} produced invalid outputs")
            digest.update(array.tobytes())
        result = digest.hexdigest()
        print(json.dumps(dict(mode=mode, seconds=elapsed, sha256=result)), flush=True)
        return elapsed, result

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", type=Path, help="DeepSeek study fit-6/view directory")
    parser.add_argument("--single", choices=MODES, help="One pass for dispatch profiling")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    mx.set_cache_limit(256 << 20)
    mx.set_memory_limit(6 << 30)
    run = sample(args.view)
    if args.single:
        run(args.single)
        return
    times = defaultdict(list)
    expected = None
    for i in range(args.rounds + 1):
        for mode in MODES + MODES[::-1] if i else MODES:
            seconds, digest = run(mode)
            if expected is None:
                expected = digest
            elif digest != expected:
                raise ValueError(f"Output or gradient mismatch for {mode}")
            if i:
                times[mode].append(seconds)
    print(json.dumps({"median_seconds": {k: statistics.median(v) for k, v in times.items()}}))


if __name__ == "__main__":
    main()
