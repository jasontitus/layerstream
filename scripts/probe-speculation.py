"""Check greedy DSpark agreement and estimate opportunity for verified reuse across checkpoints."""

import argparse
import json
import re
import runpy
import time
from pathlib import Path

from layerstream.deepseek_data import Encoder
from layerstream.deepseek_eval import sha
from layerstream.progression import completion, digest, payload

api = runpy.run_path(str(Path(__file__).with_name("grade-progression.py")))
PROMPTS = [
    "Write one fenced Python function flow(loads, cap). Return the fewest contiguous chunks with sum at most cap covering this nonempty list of nonnegative integers in order, or -1 if impossible. Give only code.",
    "Write a Python function bursts(events, gap) taking a list of (time, sensor) pairs in arbitrary order. Return a dictionary of the longest burst length by sensor. Consecutive timestamps in a burst differ by at most gap. Count duplicate readings just once. Return one Python code block.",
]


def overlap(prior, now, width):
    index = {tuple(prior[j - width : j]): prior[j] for j in range(width, len(prior))}
    hits = sum(index.get(tuple(now[j - width : j])) == now[j] for j in range(width, len(now)))
    return dict(tokens=len(now), hits=hits)


def agreement(a, b):
    prefix = next((k for k, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b)))
    return dict(
        prefix=prefix,
        old_length=len(a),
        new_length=len(b),
        identical=a == b,
        lookup={str(n): overlap(a, b, n) for n in (4, 8, 16)},
    )


def trial(folder, config, depth, enabled, i, encoder, loaded=False):
    p = dict(config, dspark=enabled or loaded)
    body = payload(p, dict(starter_code="", question_content=""))
    if loaded:
        body["enable_mtp"] = enabled
    body["messages"][0]["content"] = PROMPTS[i]
    label = f"probe-{i}-t{depth}-spec{int(enabled)}"
    if loaded:
        label += "-loaded"
    started = time.monotonic()
    with api["sushi"](folder, p, depth > 1, label, depth=depth) as (port, log):
        begin = time.monotonic()
        response = api["call"](port, "/v1/chat/completions", body)
        secs = time.monotonic() - begin
        item = completion(response, body)
        msg = response["choices"][0]["message"]
        internal = msg.get("reasoning_content") or msg.get("reasoning")
        ids = [encoder.ids(internal), encoder.ids(item["text"])]
        text = log.read_text(errors="replace")
        if depth > 1 and (
            f"active at depth {depth} (6 trained" not in text
            or f"cd_omega={p['omega']:.2f}" not in text
        ):
            raise ValueError("Wrong recurrence")
        if f"reasoning budget {p['reasoning_budget_tokens']}: enforced in-stream" not in text:
            raise ValueError("Missing thought limit")
        spec = api["speculation"](text)
        if not enabled and spec and spec["attempts"]:
            raise ValueError("Unexpected speculation")
    timing = re.findall(
        r"prefill: ([\d.]+) tok/s, decode: ([\d.]+) tok/s", log.read_text(errors="replace")
    )
    rec = dict(
        label=label,
        tokens=item["tokens"],
        seconds=secs,
        wall_s=time.monotonic() - started,
        tps=item["tokens"] / secs,
        spec=spec,
        decode_tps=float(timing[-1][1]) if timing else None,
        finish=item["finish_reason"],
        reasoning_sha=digest(internal),
        answer_sha=digest(item["text"]),
        digest=digest([internal, item["text"], item["finish_reason"], item["tokens"]]),
    )
    print(label, rec["tokens"], round(rec["tps"], 2), spec, flush=True)
    return rec, ids


def main(args):
    p = json.loads((args.parent / "generation-settings.json").read_text())
    binary = args.binary.resolve()
    p.update(
        binary=str(binary),
        context=36864,
        max_tokens=args.tokens,
        reasoning_budget_tokens=args.tokens * 2 // 3,
    )
    enc = Encoder(Path(p["model"])).encoder
    rows = []
    for i in range(args.start, args.prompts):
        if args.serial_only:
            for depth in (1, 6):
                rec, _ = trial(args.parent, p, depth, False, i, enc)
                rows.append(rec)
        elif args.candidate:
            results = [
                trial(folder, p, 6, args.dspark, i, enc) for folder in (args.parent, args.candidate)
            ]
            records = [record for record, _ in results]
            comparison = {}
            for j, channel in enumerate(["reasoning", "answer"]):
                a, b = [ids[j] for _, ids in results]
                comparison[channel] = agreement(a, b)
            rows.append(dict(records=records, overlap=comparison))
        else:
            for d in [1, 6]:
                order = [False, True] if (i + (d == 6)) % 2 == 0 else [True, False]
                runs = {on: trial(args.parent, p, d, on, i, enc, args.loaded) for on in order}
                pair = {on: runs[on][0] for on in order}
                matched = pair[True]["digest"] == pair[False]["digest"]
                engaged = bool(pair[True]["spec"] and pair[True]["spec"].get("attempts"))
                result = dict(
                    depth=d,
                    channels={
                        name: agreement(runs[False][1][j], runs[True][1][j])
                        for j, name in enumerate(["reasoning", "answer"])
                    },
                    off=pair[False],
                    on=pair[True],
                    matched=matched,
                    engaged=engaged,
                    speedup=pair[True]["tps"] / pair[False]["tps"],
                )
                rows.append(result)
                print(
                    "matched",
                    matched,
                    "engaged",
                    engaged,
                    "speedup",
                    round(result["speedup"], 3),
                    flush=True,
                )
        api["write"](args.output, dict(binary=sha(binary), rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument(
        "--serial-only", action="store_true", help="Measure a reference build with DSpark disabled"
    )
    parser.add_argument(
        "--loaded", action="store_true", help="Load DSpark on both arms and switch it per request"
    )
    parser.add_argument("--start", type=int, choices=[0, 1], default=0)
    parser.add_argument("--dspark", action="store_true")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--prompts", type=int, choices=[1, 2], default=2)
    main(parser.parse_args())
