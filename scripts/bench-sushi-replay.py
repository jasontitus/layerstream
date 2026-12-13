"""Compare in-process native Sushi LoRA verification with uncached greedy decoding."""

import argparse
import json
import time
from pathlib import Path

from layerstream.config import RunConfig
from layerstream.deepseek_answers import check_bank, model_stamp
from layerstream.deepseek_data import Encoder
from layerstream.deepseek_eval import checked_adapter, sha
from layerstream.livecodebench import load, prompt
from layerstream.sushi_session import Session, command


def check_pair(replay, fresh, source):
    if replay["run"] != fresh["run"] or any(
        row["question"] != source["question"]
        or row["prompt"] != source["prompt"]
        or row.get("assistant_prefix") != source.get("assistant_prefix")
        for row in (replay, fresh)
    ):
        raise ValueError("Mismatched question or adapter")
    ids = replay["ids"]
    if ids != fresh["ids"] or replay["stop"] != fresh["stop"]:
        raise ValueError("Native verification disagreed with fresh generation")
    shared = next(
        (i for i, (x, y) in enumerate(zip(source["ids"], ids)) if x != y),
        min(len(source["ids"]), len(ids)),
    )
    if shared != replay["accepted"]:
        raise ValueError("Incorrect accepted prefix")
    if replay["rebuilt"] > 31 or (shared == len(ids) and replay["fallback"]):
        raise ValueError("Invalid checkpoint or unexpected fallback")
    return shared


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--bank", type=Path, default=Path("runs/livecodebench-v6/test6.jsonl"))
    ap.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 4, 12, 14])
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--budget", type=int, default=28)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--code-first", action="store_true", help="Prefill the assistant's opening Python fence"
    )
    ap.add_argument(
        "--plain-indices",
        type=int,
        nargs="+",
        default=[],
        help="Use standard prompts for these indices even with --code-first",
    )
    ap.add_argument("--plain-limit", type=int)
    ap.add_argument(
        "--record-first-adapter",
        action="store_true",
        help="Record the first adapter instead of base",
    )
    args = ap.parse_args()
    model = args.model.resolve()
    enc = Encoder(model)
    bank = load(args.bank)
    if (
        not 1 <= args.tokens <= 1536
        or (args.plain_limit is not None and not 1 <= args.plain_limit <= 1536)
        or any(i < 0 or i >= len(bank) for i in args.indices)
    ):
        ap.error("Invalid token limit or bank index")
    questions = [bank[i] for i in args.indices]
    protected = load(args.bank, entire=True)
    variants = {}
    for run in args.runs:
        cfg = RunConfig.load(run / "run_config.json")
        if Path(cfg.model).resolve() != model or cfg.boundary_layer != 39:
            ap.error("Expected a layer 39 adapter for the selected model")
        check_bank(cfg, run, protected)
        folder = (run / "exported_adapters/deepseek").resolve()
        meta = checked_adapter(folder, model, cfg)
        variants[str(run)] = dict(adapter=str(folder), sha256=meta["adapter_sha256"])
    cmd = command(args.binary, model, args.budget)
    with args.out.open("x") as out, args.out.with_suffix(".log").open("x") as log:

        def save(row):
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)

        save(
            dict(
                command=cmd,
                binary=sha(args.binary),
                stamp=model_stamp(model),
                variants=variants,
                cap=args.tokens,
                code_first=args.code_first,
                plain_indices=args.plain_indices,
                plain_limit=args.plain_limit,
            )
        )
        t = time.monotonic()
        with Session(cmd, log, enc.encoder) as worker:
            print("loaded", round(time.monotonic() - t, 3), flush=True)
            for index, q in zip(args.indices, questions, strict=True):
                query = prompt(q)
                prefix = (
                    "```python\n" if args.code_first and index not in args.plain_indices else ""
                )
                limit = args.tokens if prefix else (args.plain_limit or args.tokens)
                ids = enc.encoder.ids(enc.chat.prompt_text(query, thinking=False) + prefix)

                def ask(mode, run):
                    row = worker.ask(mode, ids, limit, variants.get(run, {}))
                    row.update(
                        question=q["question_id"],
                        prompt=query,
                        assistant_prefix=prefix,
                        limit=limit,
                        run=run,
                        text=prefix + row["text"],
                    )
                    save(row)
                    print(
                        q["question_id"],
                        mode,
                        run,
                        len(row["ids"]),
                        row["stop"],
                        row["accepted"],
                        round(row["wall"], 3),
                        flush=True,
                    )
                    return row

                source = ask(
                    "record", next(iter(variants)) if args.record_first_adapter else "base"
                )
                control = ask("verify", source["run"])
                check_pair(control, source, source)
                for run in variants:
                    if index % 2:
                        fresh = ask("fresh", run)
                        replay = ask("verify", run)
                    else:
                        replay = ask("verify", run)
                        fresh = ask("fresh", run)
                    check_pair(replay, fresh, source)
                    print(
                        f"Exact match at {fresh['wall'] / replay['wall']:.2f}x, "
                        f"{replay['rebuilt']} steps rebuilt",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
