"""Fit an existing Sushi loop using a guarded independent training and validation pair."""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

from layerstream.deepseek_eval import sha
from layerstream.eval_guard import Guard
from layerstream.livecodebench import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "adapter", "bank", "data", "validation", "cache", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--family", choices=["qwen", "deepseek"], required=True)
    parser.add_argument(
        "--depth",
        required=True,
        type=int,
        choices=range(1, 9),
        help="DeepSeek depth 1 trains a single-pass control with the core and coda LoRAs active.",
    )
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--gate-mult", type=float, default=5)
    parser.add_argument("--resident-gb", type=float, default=6)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--gradient-bank",
        choices=["populate", "only"],
        help="DeepSeek screening. Average every training row in one optimizer update. Cache each row gradient or require all hits.",
    )
    parser.add_argument(
        "--skip-loss-validation",
        action="store_true",
        help="DeepSeek only. Keep the split checks, skip validation forwards and evaluate generated answers separately.",
    )
    args = parser.parse_args()
    if args.gradient_bank and (args.family != "deepseek" or args.steps != 1):
        parser.error("--gradient-bank requires --family deepseek --steps 1")
    if args.skip_loss_validation and args.family != "deepseek":
        parser.error("--skip-loss-validation requires DeepSeek")
    if args.family == "qwen" and args.depth not in (2, 3):
        parser.error("The Qwen4 bridge has two trained transitions. Choose two or three passes.")
    if (
        args.steps < 1
        or args.max_tokens < 2
        or not 0 <= args.resident_gb <= 24
        or any(not math.isfinite(x) or x <= 0 for x in (args.lr, args.gate_mult))
    ):
        parser.error("Invalid training settings")
    args.val_data = args.validation
    guard = Guard(load(args.bank, entire=True))
    # Include held development answers in the guard when the caller supplies a study.
    for parent in (args.cache.parent,):
        if (parent / "study.json").exists():
            for pattern in ("*/answers.jsonl", "trial-*/eval/answers.jsonl"):
                for journal in parent.glob(pattern):
                    for line in journal.read_text().splitlines():
                        guard.protect(json.loads(line)["text"], answer=True)
    check = guard.scan(args)
    if not all(check["checked"].values()):
        parser.error("Empty training or validation set")
    args.out.mkdir(exist_ok=False, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    if min(shutil.disk_usage(p).free for p in (args.out, args.cache)) < 3 * 2**30:
        parser.error("Less than 3 GiB free for cache and exports")
    start = time.monotonic()

    def log(event, **info):
        line = json.dumps(
            dict(event=event, elapsed_s=round(time.monotonic() - start, 4), **info),
            allow_nan=False,
            default=str,
        )
        with (args.out / "events.jsonl").open("a") as f:
            print(line, file=f)
        print(line, flush=True)

    log(
        "start",
        args=vars(args),
        guard=check,
        train_sha=sha(args.data),
        val_sha=sha(args.validation),
    )
    if args.family == "deepseek":
        from layerstream.deepseek_loops import fit
    else:
        from layerstream.qwen_bridges import fit
    fit(args, log)
    log("complete")


if __name__ == "__main__":
    main()
