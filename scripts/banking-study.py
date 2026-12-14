"""Paired routing and retention test using a pinned subset of PolyAI Banking77."""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from layerstream.eval_guard import Guard, words
from layerstream.use_cases import load_suite

REV = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
HASHES = {
    "train": "8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a",
    "test": "1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341",
}
ROUTES = {
    "card_payment_not_recognised": ("Unknown", "customer denies making a card payment"),
    "declined_card_payment": ("Failed", "card payment declined"),
    "pending_card_payment": ("Pending", "card payment still processing"),
    "reverted_card_payment?": ("Return", "card payment reversed or reverted"),
    "transaction_charged_twice": ("Duplicate", "same transaction billed twice"),
    "extra_charge_on_statement": ("Extra", "unexpected additional charge"),
    "Refund_not_showing_up": ("Missing", "expected refund has not arrived"),
    "request_refund": ("Request", "wants a refund or purchase dispute"),
}
CONTROL = {
    "lost_or_stolen_card": ("Card", "lost or stolen card"),
    "lost_or_stolen_phone": ("Phone", "lost or stolen phone"),
    "change_pin": ("Change", "wants to change PIN"),
    "pin_blocked": ("Blocked", "PIN locked or blocked"),
}


def prompt(family, table, text):
    rules = "\n".join(f"{tag} = {rule}" for tag, rule in table.values())
    body = f"Route this support ticket. Reply with exactly one queue name from the left column.\n{rules}\nTicket: {text}"
    if family == "q4":
        return (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
            + body
            + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>"
        + body
        + "<|end_message|><|message_model|><|content_text|>"
    )


def write(p, rows):
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("x") as f:
        for r in rows:
            print(json.dumps(r), file=f)


def source(root, part):
    import pyarrow.parquet as pq

    p = root / "raw" / (part + ".parquet")
    if hashlib.sha256(p.read_bytes()).hexdigest() != HASHES[part]:
        raise ValueError("Banking77 checksum mismatch")
    t = pq.read_table(p)
    names = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    rows = [
        (f"{part}-{i}", names[r["label"]], r["text"].strip()) for i, r in enumerate(t.to_pylist())
    ]
    random.Random(120071).shuffle(rows)
    return rows


def prepare(root):
    start = time.perf_counter()
    train, test = source(root, "train"), source(root, "test")
    used = set()
    protected = []

    def take(data, table, n):
        groups = {k: [] for k in table}
        guard = Guard(protected)
        for rid, k, text in data:
            if k not in table or len(groups[k]) >= n:
                continue
            key = words(text)
            if not key or key in used or guard.match(text):
                continue
            if len(key) < 14 and any(
                key == old[i : i + len(key)] for old in used for i in range(len(old) - len(key) + 1)
            ):
                continue
            used.add(key)
            protected.append(dict(question_content=text))
            groups[k].append(dict(id=rid, intent=k, prompt=text, reference=table[k][0]))
        if any(len(g) != n for g in groups.values()):
            raise ValueError("Insufficient examples")
        batch = [r for g in groups.values() for r in g]
        random.Random(1214).shuffle(batch)
        return batch

    reserved = take(test, ROUTES, 15) + take(test, CONTROL, 5)
    dev = take(train, ROUTES, 4)
    pool = take(train, ROUTES, 16)
    suite = root / "suite.jsonl"
    write(
        suite,
        (
            dict(
                **r,
                split=part,
                kind="exact",
                use_case="routing" if r["intent"] in ROUTES else "retention",
            )
            for part, bank in [("dev", dev), ("holdout", reserved)]
            for r in bank
        ),
    )
    load_suite(suite)
    write(
        root / "pool.jsonl",
        (dict(prompt=r["prompt"], completion=r["reference"], source_id=r["id"]) for r in pool),
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "layerstream.eval_guard",
            "--suite",
            suite,
            "--data",
            root / "pool.jsonl",
        ],
        check=True,
    )
    for m in ("q4", "mini"):
        for part, rows in (("train", pool), ("dev", dev), ("test", reserved)):
            write(
                root / m / (part + ".jsonl"),
                (
                    dict(
                        prompt=prompt(m, ROUTES if r["intent"] in ROUTES else CONTROL, r["prompt"]),
                        completion=r["reference"],
                        preserve_prompt=True,
                        source_id=r["id"],
                        source="questions" if "?" in r["prompt"] else "statements",
                    )
                    for r in rows
                ),
            )
    write(
        root / "design.json",
        [
            dict(
                revision=REV,
                train=128,
                dev=32,
                test=120,
                control=20,
                threshold=0.8,
                min_gain=0.05,
                max_control_loss=1,
                prepare_s=time.perf_counter() - start,
            )
        ],
    )


def run(root, m, model):
    p = root / m
    cmd = [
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
        "--screen-steps",
        48,
        "--steps",
        160,
        "--rates",
        0.00015,
        0.00035,
        "--confirm-rates",
        2,
        "--tokens",
        3,
        "--max-seq-len",
        256,
    ]
    args = list(map(str, cmd))
    plan = json.loads(subprocess.check_output([*args, "--plan-only"]))
    write(p / "plan.json", [plan])
    print(m, plan["groups"], plan["plan"]["fits_in_memory"], plan["max_trials"], flush=True)
    subprocess.run(args, check=True)


def fetch(root):
    from urllib.request import urlopen

    start = time.perf_counter()
    folder = root / "raw"
    folder.mkdir(exist_ok=True, parents=True)
    for split, sha in HASHES.items():
        path = folder / f"{split}.parquet"
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError("Existing file differs from pinned Banking77")
            continue
        url = f"https://huggingface.co/datasets/PolyAI/banking77/resolve/{REV}/data/{split}-00000-of-00001.parquet"
        with urlopen(url, timeout=90) as response:
            data = response.read(16 << 20)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("Incorrect download")
        with path.open("xb") as f:
            f.write(data)
    print(f"Fetched and verified in {time.perf_counter() - start:.3f} s")


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def predict(pool, queries):
    """Fixed ridge classifier over normalized word and character TF-IDF features."""
    import math
    from collections import Counter

    import numpy as np

    def features(text):
        tokens = words(text)
        norm = " " + " ".join(tokens) + " "
        return Counter(
            [("word", w) for w in tokens]
            + [("pair", a, b) for a, b in zip(tokens, tokens[1:])]
            + [("char", norm[i : i + n]) for n in (3, 4, 5) for i in range(len(norm) - n + 1)]
        )

    train = [features(r["prompt"]) for r in pool]
    df = Counter(k for row in train for k in row)
    lookup = {
        k: (j, 1 + math.log((1 + len(pool)) / (1 + count)))
        for j, (k, count) in enumerate(df.items())
    }

    def matrix(data):
        x = np.zeros((len(data), len(df)))
        for i, counts in enumerate(data):
            for key, count in counts.items():
                if key in lookup:
                    j, idf = lookup[key]
                    x[i, j] = (1 + math.log(count)) * idf
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)

    labels = sorted({r["completion"] for r in pool})
    y = np.array([[int(r["completion"] == label) for label in labels] for r in pool])
    x = matrix(train)
    weights = x.T @ np.linalg.solve(x @ x.T + 0.5 * np.eye(len(train)), y)
    scores = matrix([features(q["prompt"]) for q in queries]) @ weights
    return [labels[j] for j in scores.argmax(axis=1)]


def compare(before, after):
    from math import comb

    if not before or len(before) != len(after):
        raise ValueError("Unpaired predictions")
    gains = sum(y and not x for x, y in zip(before, after, strict=True))
    losses = sum(x and not y for x, y in zip(before, after, strict=True))
    n = gains + losses
    p = min(1, 2 * sum(comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n)
    return dict(
        n=len(before),
        stock=sum(before),
        tuned=sum(after),
        fixed=gains,
        broken=losses,
        delta_pp=100 * (gains - losses) / len(before),
        paired_p=p,
    )


def useful(route, control, design):
    return (
        route["n"] == design["test"]
        and control["n"] == design["control"]
        and route["tuned"] >= design["threshold"] * route["n"]
        and route["tuned"] - route["stock"] >= design["min_gain"] * route["n"]
        and control["stock"] - control["tuned"] <= design["max_control_loss"]
    )


def parse_queue(text, table):
    """Secondary diagnostic. Accept one literal queue name wrapped in Markdown."""
    import re

    match = re.fullmatch(r"(?:\*\*([A-Za-z]+)\*\*|`([A-Za-z]+)`|([A-Za-z]+))", text.strip())
    if not match:
        return None
    value = next(x for x in match.groups() if x)
    return {tag.casefold(): tag for tag, _ in table.values()}.get(value.casefold())


def plain_check(root, family):
    """Development-only sensitivity check after selection, without further tuning."""
    from layerstream.practice import _pairs

    p = root / family
    summary = json.loads((p / "search/search.json").read_text())
    if summary["state"] != "Complete" or not summary["winner"]:
        raise ValueError("Complete selection before the prompt check")
    path = p / "plain-dev.jsonl"
    items = records(p / "dev.jsonl")
    if len(items) != 32:
        raise ValueError("Only the 32 development tickets are eligible")
    for item in items:
        item["prompt"] = item["prompt"].replace(
            "from the left column.\n",
            "from the left column. Use plain text only. No Markdown, bold, punctuation or explanation.\n",
            1,
        )
    write(path, items)
    start = time.perf_counter()
    cmd = [
        sys.executable,
        "-m",
        "layerstream.cli",
        "eval",
        p / "search" / summary["winner"],
        "--engine",
        "builtin",
        "--fresh",
        "--answers-only",
        "--tokens",
        3,
        "--limit",
        32,
        "--dataset",
        path,
    ]
    result = json.loads(subprocess.check_output(list(map(str, cmd))))
    elapsed = time.perf_counter() - start
    a, b = (result["scores"][name]["comparisons"] for name in ("base", "final"))
    if result["dropped"] or result["overlap"] or result["rows"] != 32:
        raise ValueError("Incomplete development check")
    for row, output in zip(items, a, strict=True):
        if (row["prompt"], row["completion"]) != (output["prompt"], output["expected"]):
            raise ValueError("Mismatched prompt check")
    score = _pairs(a, b)
    score.update(elapsed_s=elapsed, generation=result["generation"])
    write(p / "plain-score.json", [score])
    print(family, {k: v for k, v in score.items() if k != "answers"})


def grade(p, questions, baseline, design):
    search = json.loads((p / "search/search.json").read_text())
    if search["state"] != "Complete" or not search["winner"] or "test" not in search:
        raise ValueError("No verified final evaluation")
    result = json.loads((p / "search/test-answers.json").read_text())
    answers = result["scores"]
    if result["dropped"] or result["overlap"] or result["rows"] != len(questions):
        raise ValueError("Incomplete evaluation")
    rows = []
    for q, a, b in zip(
        questions, answers["base"]["comparisons"], answers["final"]["comparisons"], strict=True
    ):
        table = ROUTES if q["use_case"] == "routing" else CONTROL
        if (
            a["prompt"] != b["prompt"]
            or a["prompt"] != prompt(p.name, table, q["prompt"])
            or q["reference"] != a["expected"]
            or q["reference"] != b["expected"]
        ):
            raise ValueError("Question or reference changed")
        item = dict(
            id=q["id"],
            intent=q["intent"],
            case=q["use_case"],
            expected=q["reference"],
            linear=baseline.get(q["id"]),
        )
        for key, r in [("stock", a), ("tuned", b)]:
            answer = r["output"].strip()
            item[key] = answer
            item[key + "_cap"] = r["truncated"]
            item[key + "_ok"] = not r["truncated"] and answer == q["reference"]
            item[key + "_first"] = answer.split()[:1] == [q["reference"]]
            item[key + "_parsed"] = parse_queue(answer, table) == q["reference"]
        rows.append(item)
    if len({q["id"] for q in rows}) != len(rows):
        raise ValueError("Duplicate ticket")

    def measure(group):
        out = compare([x["stock_ok"] for x in group], [x["tuned_ok"] for x in group])
        out.update(
            caps=[sum(x[k + "_cap"] for x in group) for k in ("stock", "tuned")],
            first=[sum(x[k + "_first"] for x in group) for k in ("stock", "tuned")],
            parsed=compare([x["stock_parsed"] for x in group], [x["tuned_parsed"] for x in group]),
        )
        if all(x["linear"] is not None for x in group):
            out["linear"] = sum(x["linear"] == x["expected"] for x in group)
            out["vs_linear"] = compare(
                [x["linear"] == x["expected"] for x in group], [x["tuned_ok"] for x in group]
            )
        return out

    checks = {k: measure([x for x in rows if x["case"] == k]) for k in ["routing", "retention"]}
    by_label = {
        name: measure([x for x in rows if x["intent"] == name]) for name in [*ROUTES, *CONTROL]
    }
    if any(by_label[k]["n"] != 15 for k in ROUTES) or any(by_label[k]["n"] != 5 for k in CONTROL):
        raise ValueError("Unbalanced test split")
    if any(
        sum(v[k] for v in checks.values()) != search["test"][field]
        for k, field in (("stock", "before"), ("tuned", "after"))
    ):
        raise ValueError("Grading mismatch")
    picks = [x for x in search["trials"] if x["name"] == search["winner"]]
    win = picks[0]
    times = dict(
        cache=search["cache_s"],
        search=search["elapsed_s"] - search["cache_s"] - search["test-answers_s"],
        verify_in_search=search["verify_s"],
        test=search["test-answers_s"],
        stock_generation=result["generation"]["seconds"]["base"],
        tuned_generation=result["generation"]["seconds"]["final"],
        total=search["elapsed_s"],
    )
    return dict(
        **checks,
        pass_gate=useful(checks["routing"], checks["retention"], design),
        by_label=by_label,
        recipe={
            k: win[k] for k in ("name", "omit", "lr", "steps", "stock", "correct", "unique_rows")
        },
        seconds=times,
        answers=rows,
    )


def report(root):
    import csv
    from html import escape

    design = records(root / "design.json")[0]
    complete = {}
    for m in ("q4", "mini"):
        path = root / m / "search/search.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        if result["state"] == "Complete":
            complete[m] = result
        elif result["trials"] and result["trials"][0]["stock"] == result["questions"]:
            # A safe stop on an older runner can leave the search marked as screening.
            for status in path.parent.glob("*/status.json"):
                interrupted = json.loads(status.read_text())
                if interrupted.get("state") == "stopped":
                    result["stopped_s"] = interrupted["timings"]["wall_sec"]
                    complete[m] = result
                    break
    if not any("test" in s for s in complete.values()):
        raise ValueError("No completed holdout to report")
    questions = [q for q in records(root / "suite.jsonl") if q["split"] == "holdout"]
    primary = [r for r in questions if r["use_case"] == "routing"]
    pool = records(root / "pool.jsonl")
    start = time.perf_counter()
    baseline = dict(zip([r["id"] for r in primary], predict(pool, primary), strict=True))
    elapsed = time.perf_counter() - start
    scores = {
        m: grade(root / m, questions, baseline, design) for m, r in complete.items() if "test" in r
    }
    for m, score in scores.items():
        path = root / m / "plain-score.json"
        if path.exists():
            score["plain_dev"] = {k: v for k, v in records(path)[0].items() if k != "answers"}
    from layerstream.trainer import _atomic_write_json

    closed = {}
    for m, s in complete.items():
        if m not in scores:
            closed[m] = dict(
                stock=s["trials"][0]["stock"],
                questions=s["questions"],
                trials=[x["correct"] for x in s["trials"]],
                cache=s["cache_s"],
                total=s["elapsed_s"] + s.get("stopped_s", 0),
                partial_trial_s=s.get("stopped_s", 0),
            )
    _atomic_write_json(
        root / "results.json", dict(design=design, models=scores, linear_s=elapsed, closed=closed)
    )
    html = [
        """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>LayerStream · Ticket routing</title><style>
    body{font:16px/1.55 system-ui;max-width:980px;margin:3% auto;padding:20px;color:#172d3f}
    h1,h2{letter-spacing:-.025em}table{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse}
    td,th{padding:6px 9px;text-align:right;border-bottom:1px solid #d7e3ea}
    td:first-child,th:first-child{text-align:left}th{background:#eff5f7}
    b,a{color:#00675a}summary{cursor:pointer;padding:6px 0}.scroll{overflow:auto}
    .fail{color:#a53715}small{color:#586671}</style>
    <h1>Routing support tickets</h1>
    <p>Both models get the same eight queue definitions as stock. One queue name must be generated and the answer must end within three tokens. Wrong labels, extra text and cutoffs count as misses.</p>
    <p>The secondary parser accepts a single queue name regardless of case, also in Markdown bold or backticks, even at the cutoff. This check was added after seeing development outputs. It uses the saved answers and never selects an adapter.</p>
    <p><b>Decision rule</b> · At least 96/120 correct on card-payment and refund tickets, a gain of six or more, and a net loss of at most one on 20 separate card, phone and PIN questions.</p>"""
    ]
    html.append(
        f"<p>Text classifier trained on the same 128 candidates · {sum(baseline[x['id']] == x['reference'] for x in primary)}/120 · {elapsed:.3f} s to fit and predict.</p>"
    )
    times = []
    for m, title in (("q4", "Qwen4"), ("mini", "Inkling 2 Mini")):
        if m not in complete:
            continue
        html.append(f"<h2>{title}</h2>")
        if m not in scores:
            seen = closed[m]
            html.append(f"""<p>Development only. Stock {seen["stock"]}/{seen["questions"]}.
            Completed trials scored {", ".join(map(str, seen["trials"]))} out of {seen["questions"]}.
            No gain. Reserved set closed. Measured time {seen["total"]:.1f} s including {seen["partial_trial_s"]:.1f} s of interrupted work.
            <a href="{m}/search/trials.csv">Trial timings</a></p>""")
            times.append(
                dict(
                    model=m,
                    cache=seen["cache"],
                    search=seen["total"] - seen["cache"],
                    total=seen["total"],
                )
            )
            continue
        r = scores[m]
        print(m, r["pass_gate"], r["routing"], r["retention"], r["seconds"])
        a, c = r["routing"], r["retention"]
        decision = "Meets the rule" if r["pass_gate"] else "Below the rule"
        html.append(f"""<p><b>{decision}</b> · Routing {a["stock"]} → {a["tuned"]} of 120 ({a["delta_pp"]:+.1f} points)
        · {a["fixed"]} fixed, {a["broken"]} broken · paired exact p = {a["paired_p"]:.4g}
        · Control {c["stock"]} → {c["tuned"]} of 20.</p>
        <p>With the parser, routing {a["parsed"]["stock"]} → {a["parsed"]["tuned"]} of 120
        · {a["parsed"]["fixed"]} fixed, {a["parsed"]["broken"]} broken · paired exact p = {a["parsed"]["paired_p"]:.4g}
        · Control {c["parsed"]["stock"]} → {c["parsed"]["tuned"]} of 20.
        Routing cutoffs {a["caps"][0]} → {a["caps"][1]}.</p>
        <div class="scroll"><table><tr><th>Queue<th>Tickets<th>Text classifier<th>Stock<th>Tuned<th>Fixed<th>Broken</tr>""")
        for key, v in r["by_label"].items():
            html.append(
                f"<tr><td>{escape(key.replace('_', ' '))}<td>{v['n']}<td>{v.get('linear', '–')}<td>{v['stock']}<td>{v['tuned']}<td>{v['fixed']}<td>{v['broken']}</tr>"
            )
        html.append("</table></div>")
        if "plain_dev" in r:
            plain = r["plain_dev"]
            html.append(
                f"""<p>Development only, with an explicit ban on Markdown. Stock {plain["before"]}/32 · adapter {plain["after"]}/32 · {plain["elapsed_s"]:.1f} s. This extra check is excluded from the main timings.</p>"""
            )
        t = r["seconds"]
        times.append(dict(model=m, **t))
        html.append(f"""<p>Cache {t["cache"]:.1f} s · Search and reload {t["search"]:.1f} s · Final check {t["test"]:.1f} s · Total <b>{t["total"] / 60:.1f} minutes</b>.
        <a href="{m}/search/search.html">Development trials</a> · <a href="{m}/search/trials.csv">Trial timings</a></p>""")
        for label, was, now in [
            ("Gains", False, True),
            ("Regressions", True, False),
            ("Both wrong", False, False),
            ("Both right", True, True),
        ]:
            items = [
                (q, row)
                for q, row in zip(questions, r["answers"], strict=True)
                if row["stock_ok"] == was and row["tuned_ok"] == now
            ]
            html.append(f"<details><summary>{label} on both banks ({len(items)})</summary>")
            for q, row in items:

                def show(key):
                    return escape(row[key]) + (" (cap)" if row[key + "_cap"] else "")

                html.append(
                    f"<p>{escape(q['prompt'])}<br><small>{row['case']} · Expected {escape(q['reference'])} · Stock {show('stock')} · Tuned {show('tuned')}</small></p>"
                )
            html.append("</details>")
    html.append("""<p><a href="timings.csv">Timing totals</a> · <a href="results.json">Scores</a></p>
    <p>Balanced study subset from <a href="https://huggingface.co/datasets/PolyAI/banking77">PolyAI Banking77</a> (Casanueva et al., 2020, CC BY 4.0). Queue mapping, sampling and control tasks added for this experiment. One training seed. Public training exposure is unknown.</p>""")
    (root / "results.html").write_text("".join(html))
    with (root / "timings.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in times for k in row)))
        writer.writeheader()
        writer.writerows(times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "run", "fetch", "report", "plain-dev"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--family", choices=["q4", "mini"])
    a = parser.parse_args()
    if a.stage == "prepare":
        prepare(a.root.resolve())
    elif a.stage == "report":
        report(a.root.resolve())
    elif a.stage == "fetch":
        fetch(a.root.resolve())
    elif a.stage == "plain-dev" and a.family:
        plain_check(a.root.resolve(), a.family)
    elif a.model and a.family:
        run(a.root.resolve(), a.family, a.model.resolve())
    else:
        parser.error("Specify --model and --family")
