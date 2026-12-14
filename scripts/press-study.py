"""Print-room API evaluation using original synthetic tickets and a local state simulator."""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

# Profile numbers identify product defaults. They do not encode bit positions.
PROFILES = {
    (False, False, False): 5,
    (False, True, False): 7,
    (True, False, False): 2,
    (True, True, False): 4,
    (False, False, True): 3,
    (False, True, True): 1,
    (True, False, True): 8,
    (True, True, True): 6,
}
GUIDE = """Set the print slot using one plain function call press(slot,profile). No Markdown or explanation.
Profile IDs by ink, sides and quality
mono simplex draft 5
mono duplex draft 7
color simplex draft 2
color duplex draft 4
mono simplex final 3
mono duplex final 1
color simplex final 8
color duplex final 6
Use the latest confirmed choices. Example: slot 5, color, both sides, draft -> press(5,4).
Job: """


def wrap(m, text):
    if m == "q4":
        return (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
            + GUIDE
            + text
            + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>"
        + GUIDE
        + text
        + "<|end_message|><|message_model|><|content_text|>"
    )


def ticket(style, slot, ink, sides, quality):
    c = "color" if ink else "mono"
    d = "duplex" if sides else "simplex"
    f = "final" if quality else "draft"
    col = "full color" if ink else "black and white"
    side = "both sides" if sides else "one side"
    finish = "finished" if quality else "rough"
    alt = "mono" if ink else "color"
    flip = "simplex" if sides else "duplex"
    old = "draft" if quality else "final"
    if style == "direct":
        return f"Slot {slot}: {c}, {d}, {f}."
    if style == "description":
        return f"Send a {finish} copy in {col} on {side} through position {slot}."
    if style == "revision":
        return f"Revise bay {slot} from {alt} to {c}. Keep {f} quality. Drop {flip}; go with {d}."
    if style == "brief":
        return f"At #{slot} the operator approved {f} stock settings, {col}, printed on {side}."
    if style == "edit":
        return f"At the {old} stage the client asked about {alt}. Confirmed for slot {slot} instead: {side}, {c}, {f}."
    if style == "plain":
        return f"Please run the {f} version on slot {slot} using {col}, {side} of each sheet."
    if style == "note":
        return f"{c.upper()} / {d.upper()} / {f.upper()} | queue position {slot}"
    if style == "override":
        return f"Slot {slot} was booked {flip}, {c}, {old}. Change to {d} and {f} quality without changing the ink."
    if style == "distractor":
        return f"The quote for slot {(slot + 3) % 10} listed {alt} and {old}. Actual order is for {slot} in {col}, {f} quality on {side}."
    raise ValueError(style)


def examples():
    groups = {"train": [], "dev": [], "test": []}
    for bits, code in PROFILES.items():
        for slot in range(10):
            j = (slot - code) % 10
            if j < 4:
                part = "train"
                styles = ["direct", "description", "revision"]
            elif j < 6:
                part = "dev"
                styles = [("brief", "edit")[(j + code) % 2]]
            else:
                part = "test"
                styles = [("plain", "note", "override", "distractor")[(j + code) % 4]]
            for style in styles:
                groups[part].append(
                    dict(
                        id=f"{part}-{slot}-{code}-{style}",
                        family=style,
                        slot=slot,
                        settings=bits,
                        prompt=ticket(style, slot, *bits),
                        reference=f"press({slot},{code})",
                    )
                )
    for rows in groups.values():
        random.Random(917).shuffle(rows)
    return groups


def write(p, rows):
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("x") as f:
        for row in rows:
            print(json.dumps(row), file=f)


def queues():
    """New document layout families and nonoverlapping two-digit slot ranges."""
    out = {}
    rng = random.Random(9761)

    def options(bits):
        return " ".join(
            (
                "color" if bits[0] else "mono",
                "duplex" if bits[1] else "simplex",
                "final" if bits[2] else "draft",
            )
        )

    for part, lo, hi, n in (("train", 10, 40, 48), ("dev", 40, 60, 16), ("test", 60, 100, 32)):
        slots = list(range(lo, hi))
        rng.shuffle(slots)
        combos = list(PROFILES)
        rows = []
        for i in range(n):
            slot = slots[i % len(slots)]
            state = combos[i % 8]
            # Never reuse a target pair in the subsequent block.
            other = slots[(i + 7) % len(slots)]
            decoy = combos[(i + rng.randrange(1, 8)) % 8]
            first = (i // 8 + i) % 2 == 0
            a, b = options(state), options(decoy)

            def combine(x, y, sep):
                return sep.join([x, y] if first else [y, x])

            def add(family, text, source="paired"):
                rows.append(
                    dict(
                        id=f"{part}-{i}-{family}",
                        family=family,
                        slot=slot,
                        settings=state,
                        prompt=text,
                        source=source,
                        reference=f"press({slot},{PROFILES[state]})",
                        slots=100,
                        first=first,
                    )
                )

            if part == "train":
                add("single", f"Release job {slot} with {a}.", "single")
                if (i // 8) % 3 == 0:
                    add(
                        "log",
                        combine(f"Approved slot {slot}: {a}", f"Rejected slot {other}: {b}", " | "),
                    )
                elif (i // 8) % 3 == 1:
                    add(
                        "manifest", combine(f"{a} @ {slot} [ready]", f"{b} @ {other} [void]", " / ")
                    )
                else:
                    add(
                        "message",
                        combine(
                            f"Run slot {slot} in {a}.", f"Slot {other} in {b} is cancelled.", " "
                        ),
                    )
            elif part == "dev":
                add(
                    "release" if first else "block",
                    combine(
                        f"Slot {slot} ({a}) got sign-off.",
                        f"Slot {other} ({b}) is still pending.",
                        " ",
                    ),
                )
            elif (i // 8) < 2:
                add(
                    "table-first" if first else "table-last",
                    "slot ; settings ; permission\n"
                    + combine(f"{slot} ; {a} ; YES", f"{other} ; {b} ; NO", "\n"),
                )
            else:
                add(
                    "memo-first" if first else "memo-last",
                    combine(
                        f"Go ahead with {a} on unit {slot}.",
                        f"Leave unit {other} untouched despite the {b} request.",
                        " ",
                    ),
                )
        rng.shuffle(rows)
        out[part] = rows
    return out


def prepare(root, paired=False):
    from layerstream.use_cases import load_suite

    start = time.perf_counter()
    g = queues() if paired else examples()
    suite = root / "suite.jsonl"
    write(
        suite,
        (
            dict(**r, kind="exact", use_case=r["family"], split="dev" if s == "dev" else "holdout")
            for s in ["dev", "test"]
            for r in g[s]
        ),
    )
    load_suite(suite)
    pool = root / "pool.jsonl"
    write(
        pool,
        (
            dict(prompt=r["prompt"], completion=r["reference"], source_id=r["id"])
            for r in g["train"]
        ),
    )
    subprocess.run(
        [sys.executable, "-m", "layerstream.eval_guard", "--suite", suite, "--data", pool],
        check=True,
    )
    for m in ("q4", "mini"):
        for part, rows in g.items():
            write(
                root / m / (part + ".jsonl"),
                (
                    dict(
                        prompt=wrap(m, r["prompt"]),
                        completion=r["reference"],
                        source_id=r["id"],
                        source=r.get(
                            "source", "edits" if r["family"] == "revision" else "ordinary"
                        ),
                        preserve_prompt=True,
                    )
                    for r in rows
                ),
            )
    write(
        root / "design.json",
        [
            dict(
                paired=paired,
                train=96,
                dev=16,
                test=32,
                min_correct=26,
                min_net=4,
                rates=[0.0001, 0.0003],
                screen=48,
                steps=144,
                tokens=10 if paired else 9,
                guide_sha=hashlib.sha256(GUIDE.encode()).hexdigest(),
                prepare_s=time.perf_counter() - start,
            )
        ],
    )


def read(path):
    return json.loads(path.read_text())


def execute(output, slots=10):
    """Apply a parsed request to empty slots. Never evaluate the output as code."""
    from layerstream.search import integer_call

    call = integer_call(output)
    if not call or call[0] != "press" or len(call[1]) != 2:
        return None
    slot, profile = call[1]
    if slot not in range(slots) or profile not in range(1, 9):
        return None
    state = [None] * slots
    # Separate firmware interpretation. Each tuple means color, duplex, final.
    state[slot] = (profile in (2, 4, 6, 8), profile in (1, 4, 6, 7), profile in (1, 3, 6, 8))
    return state


def check(job, output, capped):
    import re

    slot = job["slot"]
    slots = job.get("slots", 10)
    wanted = [None] * slots
    wanted[slot] = tuple(job["settings"])
    if execute(job["reference"], slots) != wanted:
        raise ValueError("Reference disagrees with print settings")
    actual = execute(output, slots)
    # Secondary diagnostic only. Recover one intact command inside extra text,
    # including a closed call without the final stop token.
    found = re.findall(r"(?<![A-Za-z0-9_.])press[ \t]*\([^()]*\)", output)
    recovered = execute(found[0], slots) if len(found) == 1 else None
    return dict(
        ok=not capped and actual == wanted,
        recovered=recovered == wanted,
        literal=not capped and output.strip() == job["reference"],
        capped=capped,
        valid=actual is not None,
        wrong_slot=actual is not None and actual[slot] is None,
        wrong_profile=actual is not None
        and actual[slot] is not None
        and actual[slot] != wanted[slot],
    )


def compare(pairs):
    from math import comb

    scores = {}
    for side in ("before", "after"):
        scores[side] = {k: sum(row[side][k] for row in pairs) for k in pairs[0][side]}
    for key in ("ok", "recovered"):
        gained = sum(row["after"][key] and not row["before"][key] for row in pairs)
        lost = sum(row["before"][key] and not row["after"][key] for row in pairs)
        n = gained + lost
        scores[key] = dict(
            gained=gained,
            lost=lost,
            paired_p=min(1, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n),
        )
    return dict(n=len(pairs), **scores)


def simulate(m, bank, observed):
    records = []
    for job, row in zip(bank, observed, strict=True):
        if row["prompt"] != wrap(m, job["prompt"]) or row["expected"] != job["reference"]:
            raise ValueError("Mismatched question bank")
        item = dict(job=job)
        for key in ("before", "after"):
            item[key] = check(job, row[key], row[key + "_capped"])
            if item[key]["ok"] != row[key + "_match"]:
                raise ValueError("Simulation disagrees with grading")
            item[key + "_text"] = row[key]
        records.append(item)
    return dict(
        overall=compare(records),
        groups={
            name: compare([r for r in records if r["job"]["family"] == name])
            for name in sorted({r["family"] for r in bank})
        },
        rows=records,
    )


def report(root):
    import csv
    from html import escape

    from layerstream.practice import _pairs
    from layerstream.search import integer_call
    from layerstream.trainer import _atomic_write_json

    design = read(root / "design.json")
    if design["guide_sha"] != hashlib.sha256(GUIDE.encode()).hexdigest():
        raise ValueError("Changed instructions")
    banks = queues() if design.get("paired") else examples()
    html = [
        """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>LayerStream · Print jobs</title><style>
    body{font:16px/1.55 system-ui;max-width:1000px;color:#18334d;padding:20px;margin:2% auto}code,pre{white-space:pre-wrap}
    table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:.45em;border-bottom:1px solid #d5e0ea;text-align:right}
    th:first-child,td:first-child{text-align:left}th{background:#ecf2f7}details{margin:.7em 0}summary{cursor:pointer}
    a,b{color:#036657}.scroll{overflow:auto}</style><h1>Print jobs · Simulated API</h1>
    <p>96 training tickets · 16 development jobs · 32 reserved jobs. Both arms receive the full lookup table and the same example.
    The target is at least 26 correct final jobs and a net gain of four. A completed call must change the right slot to the requested settings.</p>
    <p>Recovered counts one complete call inside extra text, including at the cap, to check whether formatting alone explains the gain. It does not affect selection.</p>"""
    ]
    html.append(
        "<details><summary>Shared instructions</summary><pre>" + escape(GUIDE) + "</pre></details>"
    )
    summaries = {}
    times = []
    for m, title in [("q4", "Qwen4"), ("mini", "Inkling 2 Mini")]:
        p = root / m
        out = p / "search"
        if not (out / "search.json").exists():
            continue
        s = read(out / "search.json")
        if s["state"] != "Complete" or s["score"] != "integer-call":
            continue
        dev = {}
        for trial in s["trials"]:
            dev[trial["name"]] = simulate(
                m, banks["dev"], read(out / trial["name"] / "answers.json")["answers"]
            )
        result = dict(winner=s["winner"], dev=dev)
        final = s.get("test-answers_s", 0)
        cold = (
            read(p / "prepare/status.json")["timings"]["wall_sec"]
            if (p / "prepare/status.json").exists()
            else s["cache_s"]
        )
        search = (
            s["elapsed_s"] - final - (0 if (p / "prepare/status.json").exists() else s["cache_s"])
        )
        timing = dict(
            model=m,
            initial_cache_s=cold,
            search_incl_verify_s=search,
            verify_s=s.get("verify_s", 0),
            final_s=final,
            total_s=cold + search + final,
        )
        if s["winner"]:
            raw = read(out / "test-answers.json")
            pairs = _pairs(
                raw["scores"]["base"]["comparisons"],
                raw["scores"]["final"]["comparisons"],
                normalize=integer_call,
            )
            if raw["overlap"] or raw["dropped"] or pairs["questions"] != design["test"]:
                raise ValueError("Incomplete held-out generation")
            test = simulate(m, banks["test"], pairs["answers"])
            result["test"] = test
            t = test["overall"]
            result["meets_target"] = (
                t["after"]["ok"] >= design["min_correct"]
                and t["after"]["ok"] - t["before"]["ok"] >= design["min_net"]
            )
            timing.update(
                stock_s=raw["generation"]["seconds"]["base"],
                adapter_s=raw["generation"]["seconds"]["final"],
            )
        summaries[m] = result
        result["seconds"] = timing
        times.append(timing)
        html.append(f"<h2>{title}</h2>")
        verdict = (
            ("Meets target" if result.get("meets_target") else "Below target")
            if s["winner"]
            else "No development win. Final bank closed."
        )
        html.append(
            f'<p><b>{verdict}</b> · <a href="{m}/search/search.html">Search report</a> · <a href="{m}/search/trials.csv">Trial timings</a></p>'
        )
        html.append(
            f"<p>Preparation {cold:.1f} s · Search {search:.1f} s · Final {final:.1f} s · Total {timing['total_s'] / 60:.1f} min.</p>"
        )
        html.append(
            '<div class="scroll"><table><tr><th>Jobs<th>Stock<th>Tuned<th>Recovered<th>Fixed<th>Broken<th>Cutoffs</tr>'
        )
        views = {**dev}
        if "test" in result:
            views["Reserved"] = result["test"]
        for label, stats in views.items():
            segments = {label: stats["overall"]}
            if label == "Reserved":
                segments.update(stats["groups"])
            for name, v in segments.items():
                a, b = v["before"], v["after"]
                html.append(
                    f"<tr><td>{escape(name)}<td>{a['ok']}/{v['n']}<td>{b['ok']}/{v['n']}<td>{a['recovered']} → {b['recovered']}<td>{v['ok']['gained']}<td>{v['ok']['lost']}<td>{a['capped']} → {b['capped']}</tr>"
                )
            print(m, label, stats["overall"])
        html.append("</table></div>")
        if design.get("paired"):
            html.append(
                "<h3>Development accuracy by position of the approved job</h3>"
                '<div class="scroll"><table><tr><th>Trial<th>Approved first<th>Approved last</tr>'
            )
            for label, stats in dev.items():
                cells = []
                for group in ("release", "block"):
                    part = stats["groups"][group]
                    cells.append(
                        f"<td>{part['before']['ok']} → {part['after']['ok']} of {part['n']}"
                    )
                html.append(f"<tr><td>{escape(label)}{''.join(cells)}</tr>")
            html.append("</table></div>")
        selected = (
            "Reserved"
            if "Reserved" in views
            else ("confirm-all" if "confirm-all" in views else next(iter(views)))
        )
        chosen = views[selected]
        html.append(f"<h3>Generated calls · {escape(selected)}</h3>")
        for status in ["Regression", "Fixed", "Both wrong", "Both correct"]:
            values = []
            for r in chosen["rows"]:
                category = {
                    (True, False): "Regression",
                    (False, True): "Fixed",
                    (False, False): "Both wrong",
                    (True, True): "Both correct",
                }[r["before"]["ok"], r["after"]["ok"]]
                if status != category:
                    continue
                text = [
                    escape(r[x + "_text"]) + (" (cap)" if r[x]["capped"] else "")
                    for x in ("before", "after")
                ]
                values.append(
                    f"<p>{escape(r['job']['prompt'])}<br>Expected <code>{escape(r['job']['reference'])}</code> · Stock <code>{text[0]}</code> · Tuned <code>{text[1]}</code></p>"
                )
            html.append(
                f"<details><summary>{status} ({len(values)})</summary>{''.join(values)}</details>"
            )
    if not times:
        raise ValueError("No finished search")
    _atomic_write_json(root / "results.json", summaries)
    (root / "results.html").write_text("".join(html))
    with (root / "timings.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in times for k in row)))
        w.writeheader()
        w.writerows(times)


def run(root, m, model):
    p = root / m
    d = read(root / "design.json")
    args = [
        sys.executable,
        "-m",
        "layerstream.cli",
        "search",
        "--model",
        model,
        "--output",
        p / "search",
        "--data",
        p / "train.jsonl",
        "--val-data",
        p / "dev.jsonl",
        "--test-data",
        p / "test.jsonl",
        "--cache-dir",
        p / "cache",
        "--rates",
        *d["rates"],
        "--screen-steps",
        d["screen"],
        "--steps",
        d["steps"],
        "--tokens",
        d["tokens"],
        "--max-seq-len",
        192,
        "--score",
        "integer-call",
        "--min-test-correct",
        d["min_correct"],
        "--min-test-gain",
        d["min_net"],
    ]
    if d.get("paired"):
        args.extend(["--confirm-without", "paired"])
    subprocess.run(list(map(str, args)), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "run", "report"])
    parser.add_argument("--model", type=Path)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--family", choices=["q4", "mini"])
    parser.add_argument("root", type=Path)
    a = parser.parse_args()
    if a.stage == "prepare":
        prepare(a.root.resolve(), a.paired)
    elif a.stage == "report":
        report(a.root.resolve())
    elif a.model and a.family:
        run(a.root.resolve(), a.family, a.model.resolve())
    else:
        parser.error("Supply --model and --family")
