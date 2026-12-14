"""Balanced subset of DAIR.AI Emotion. Original examples from Saravia et al. (2018)."""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
CODES = "ABCDEF"
PIN = "cab853a1dbdf4c42c2b3ef2173804746df8825fe"
HASHES = {
    "train": "10817f0f2ea42358bc62f69a09dfb8bd71701727df6d5a387bea742f3ea06417",
    "validation": "c70f0e660b5ebd1ea9a37d2a851f516f08a6d6477cdfc11be204e22a2f1102fd",
    "test": "6f8407fa1ca9c310f55781f082ed73812f6551e8dda2c61973123a121869245b",
}


def prompt(family, text):
    body = (
        "Which emotion does the writer express? A sadness, B joy, C love, D anger, E fear, F surprise. Reply with just the letter.\n"
        + text
    )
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


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as f:
        for r in rows:
            print(json.dumps(r), file=f)


def prepare(root):
    started = time.monotonic()
    import pyarrow.parquet as pq

    from layerstream.eval_guard import Guard, words
    from layerstream.use_cases import load_suite

    seen = set()
    banks = {}
    protected = []
    for split, n in [("test", 20), ("validation", 8), ("train", 32)]:
        path = root / "raw" / (split + ".parquet")
        if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[split]:
            raise ValueError("Unexpected data file")
        data = pq.read_table(path)
        if (
            json.loads(data.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
            != LABELS
        ):
            raise ValueError("Label mapping changed")
        rows = list(enumerate(data.to_pylist()))
        random.Random(20261214).shuffle(rows)
        picked = [[] for _ in LABELS]
        guard = Guard(protected)
        for i, row in rows:
            text = row["text"].strip()
            group = picked[row["label"]]
            key = words(text)
            if len(group) == n or not key or key in seen or guard.match(text):
                continue
            seen.add(key)
            group.append((i, text, CODES[row["label"]]))
            protected.append(dict(question_content=text))
            if all(len(g) == n for g in picked):
                break
        if any(len(g) != n for g in picked):
            raise ValueError("Insufficient examples")
        # Shuffle within each balanced six-example block.
        blocks = list(zip(*picked, strict=True))
        rng = random.Random(831)
        banks[split] = [r for group in blocks for r in rng.sample(group, len(group))]
    suite = root / "suite.jsonl"
    write(
        suite,
        (
            dict(
                id=f"emotion-{s}-{i}",
                prompt=t,
                reference=c,
                use_case="emotion",
                kind="exact",
                split=role,
            )
            for s, role in [("validation", "dev"), ("test", "holdout")]
            for i, t, c in banks[s]
        ),
    )
    load_suite(suite)
    pool = root / "pool.jsonl"
    write(
        pool, (dict(prompt=t, completion=c, source_id=f"train-{i}") for i, t, c in banks["train"])
    )
    subprocess.run(
        [sys.executable, "-m", "layerstream.eval_guard", "--suite", suite, "--data", pool],
        check=True,
    )
    for family in ("q4", "mini"):
        for split, rows in banks.items():
            write(
                root / family / (split + ".jsonl"),
                (
                    dict(
                        prompt=prompt(family, t),
                        completion=c,
                        preserve_prompt=True,
                        source_id=f"{split}-{i}",
                    )
                    for i, t, c in rows
                ),
            )
    save(root / "data-timing.json", {"wall_s": time.monotonic() - started})


def cli(args):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "layerstream.cli", *map(str, args)], text=True
        )
    )


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)


def cache(root, family, model):
    q = family == "q4"
    p = root / family
    common = [
        "--model",
        model,
        "--backend",
        "mlx",
        "--target-memory-gb",
        24,
        "--boundary-layer",
        38 if q else 18,
        "--max-seq-len",
        192,
        "--cache-dtype",
        "bf16",
        "--lora-rank",
        8 if q else 4,
        "--stem-ram-gb",
        0,
    ]
    plan_start = time.monotonic()
    plan = cli(
        [
            "plan",
            *common,
            "--check-files",
            "--strict",
            "--est-examples",
            240,
            "--avg-tokens",
            84,
            "--json",
        ]
    )
    plan["wall_s"] = time.monotonic() - plan_start
    save(p / "plan.json", plan)
    start = time.monotonic()
    result = cli(
        [
            "train",
            *common,
            *(["--stq-resident-gb", 5] if q else []),
            "--cache-only",
            "--cache-dir",
            p / "cache",
            "--data",
            p / "train.jsonl",
            "--val-data",
            p / "validation.jsonl",
            "--output",
            p / "prepare",
            "--grad-accum",
            1,
            "--lora-alpha",
            16 if q else 8,
            "--steps",
            192,
            "--ce-chunk-tokens",
            32,
        ]
    )
    result["wall_s"] = time.monotonic() - start
    save(p / "cache.json", result)
    print(family, "prepared", result["wall_s"])


def read(p):
    return json.loads(p.read_text())


def search(root, family):
    from layerstream.cli import main
    from layerstream.config import RunConfig

    p = root / family
    cfg = RunConfig.load(p / "prepare" / "run_config.json")
    return main(
        list(
            map(
                str,
                [
                    "search",
                    "--model",
                    cfg.model,
                    "--output",
                    p / "search",
                    "--data",
                    p / "train.jsonl",
                    "--val-data",
                    p / "validation.jsonl",
                    "--cache-dir",
                    p / "cache",
                    "--screen-steps",
                    48,
                    "--steps",
                    192,
                    "--rates",
                    0.0001,
                    0.0003,
                    0.0006,
                    "--tokens",
                    3,
                    "--max-seq-len",
                    192,
                ],
            )
        )
    )


def summarize(rows):
    import math
    import re

    def label(text):
        match = re.match(r"^([A-F])\b", text.strip())
        return match.group(1) if match else None

    def flags(r, who):
        text = r[who + "_output"]
        return [
            label(text) == r["expected"],
            not r[who + "_truncated"] and text.strip() == r["expected"],
            r[who + "_truncated"],
        ]

    pairs = [(flags(r, "base"), flags(r, "adapter")) for r in rows]

    def report(index):
        a, b = zip(*[(a[index], b[index]) for a, b in pairs], strict=True)
        wins = sum(y and not x for x, y in zip(a, b))
        losses = sum(x and not y for x, y in zip(a, b))
        n = wins + losses
        return dict(
            stock=sum(a),
            tuned=sum(b),
            wins=wins,
            losses=losses,
            paired_p=min(1, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n),
        )

    return dict(
        n=len(rows),
        decision=report(0),
        exact=report(1),
        caps=[sum(a[2] for a in col) for col in zip(*pairs)],
        classes={
            name: [
                sum(flags(r, who)[0] for r in rows if r["expected"] == code)
                for who in ("base", "adapter")
            ]
            for code, name in zip(CODES, LABELS, strict=True)
        },
    )


def trials(root, family, names):
    from layerstream.config import RunConfig
    from layerstream.trainer import LayerStreamTrainer
    from layerstream.warm import Session, signature

    p = root / family
    data = (p / "train.jsonl").read_text().splitlines()
    session = Session()
    sig = None
    for name in names:
        n, rate = {
            "half": (96, 0.0003),
            "full": (192, 0.0003),
            "gentle": (192, 0.0001),
            "bold": (192, 0.0006),
        }[name]
        run = p / name
        run.mkdir()
        cfg = RunConfig.load(p / "prepare" / "run_config.json")
        cfg.cache_only = False
        cfg.require_cache = True
        cfg.output_dir = str(run)
        cfg.data = str(run / "examples.jsonl")
        write(Path(cfg.data), (json.loads(line) for line in data[:n]))
        cfg.steps = cfg.save_every_steps = cfg.eval.eval_every_steps = n
        cfg.eval.max_eval_samples = 48
        cfg.eval.generate_bank = cfg.eval.compare_generations = True
        cfg.eval.max_new_tokens = 3
        cfg.learning_rate = rate
        cfg.stq_resident_gb = 13 if family == "q4" else 0
        if sig is not None and sig != signature(cfg):
            raise ValueError("Model changed")
        sig = signature(cfg)
        start = time.monotonic()
        trainer = LayerStreamTrainer(cfg)
        trainer.resident = session
        result = trainer.run()
        elapsed = round(time.monotonic() - start, 3)
        output = result["eval_report"]["builtin"]
        rows = output["comparisons"]
        if (
            len(rows) != 48
            or result["step"] != n
            or result["state"] != "completed"
            or result["precache"]["reused"] != 48 + n
        ):
            raise ValueError("Incomplete run")
        reference = p / "half" / "eval_report.json"
        if name != "half":
            old = read(reference)["builtin"]["comparisons"]
            for r, o in zip(rows, old, strict=True):
                for k in ["prompt", "expected", "base_output", "base_truncated"]:
                    if r[k] != o[k]:
                        raise ValueError("Validation changed")
        score = summarize(rows)
        score.update(seconds=elapsed, generation=output["generation"], steps=n, lr=rate)
        save(run / "score.json", score)
        print(family, name, score, flush=True)
        del trainer


def finish(root, family):
    from layerstream.use_cases import load_suite, register_questions

    p = root / family
    # Maximize development accuracy, then completed exact matches and prefer the shorter run.
    results = {
        s: read(p / s / "score.json")
        for s in ("half", "full", "gentle", "bold")
        if (p / s / "score.json").exists()
    }
    search = p / "search" / "search.json"
    if search.exists():
        report = read(search)
        if report["state"] != "Complete" or "test" in report:
            raise ValueError("Finish screening without opening the test bank")
        for row in report["trials"]:
            if not row["name"].startswith("confirm-"):
                continue
            candidate = "search/" + row["name"]
            comparison = read(p / candidate / "eval_report.json")["builtin"]["comparisons"]
            score = summarize(comparison)
            score.update(steps=row["steps"], lr=row["lr"], seconds=row["seconds"])
            results[candidate] = score
    elif len(results) < 3:
        raise ValueError("Complete three trials first")
    name = max(
        results,
        key=lambda s: (
            results[s]["decision"]["tuned"],
            results[s]["exact"]["tuned"],
            -results[s]["steps"],
        ),
    )
    metric = results[name]
    if any(metric[k]["tuned"] <= metric[k]["stock"] for k in ("decision", "exact")):
        raise ValueError("No decision and exact-match gain on development. Keep test closed.")
    run = p / name
    print("Selected", name, metric["decision"], flush=True)
    if search.exists() and name == "search/" + (report["winner"] or ""):
        verified = read(p / "search" / "verify.json")
        verified["wall_s"] = report["verify_s"]
    else:
        started = time.monotonic()
        verified = cli(["verify", run])
        verified["wall_s"] = time.monotonic() - started
    save(run / "verification.json", verified)
    d, t = load_suite(root / "suite.jsonl")
    save(p / "selection.json", dict(name=name, development=results))
    register_questions(p / "ledger.sqlite3", d, t, finish=True)
    start = time.monotonic()
    r = cli(
        [
            "eval",
            run,
            "--engine",
            "builtin",
            "--fresh",
            "--answers-only",
            "--dataset",
            p / "test.jsonl",
            "--tokens",
            3,
            "--limit",
            120,
        ]
    )
    elapsed = time.monotonic() - start
    save(run / "test-answers.json", r)
    if r["rows"] != 120 or r["overlap"] or r["dropped"]:
        raise ValueError("Incomplete test coverage")
    rows = []
    for a, b, q in zip(
        r["scores"]["base"]["comparisons"], r["scores"]["final"]["comparisons"], t, strict=True
    ):
        if (
            a["prompt"] != b["prompt"]
            or q["question_content"] not in a["prompt"]
            or a["expected"] != b["expected"]
            or a["expected"] != q["reference"]
        ):
            raise ValueError("Test bank mismatch")
        rows.append(
            dict(
                expected=a["expected"],
                base_output=a["output"],
                base_truncated=a["truncated"],
                adapter_output=b["output"],
                adapter_truncated=b["truncated"],
            )
        )
    score = summarize(rows)
    score.update(seconds=elapsed, generation=r["generation"], recipe=name)
    save(p / "final.json", score)
    print(family, "held out", score, flush=True)


def fetch(root):
    """Download only the pinned, checksummed data without running dataset code."""
    from urllib.request import urlopen

    start = time.monotonic()
    raw = root / "raw"
    raw.mkdir(exist_ok=True, parents=True)
    for split, sha in HASHES.items():
        path = raw / (split + ".parquet")
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError("Unrecognized existing file")
            continue
        with urlopen(
            f"https://huggingface.co/datasets/dair-ai/emotion/resolve/{PIN}/split/{split}-00000-of-00001.parquet",
            timeout=90,
        ) as response:
            data = response.read(16 << 20)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("Unexpected parquet checksum")
        with path.open("xb") as f:
            f.write(data)
    save(root / "download.json", dict(revision=PIN, wall_s=time.monotonic() - start))


def breakdown(p, elapsed):
    """Partition wall time. For older runs reconstruct boundaries from the original log."""
    status = read(p / "status.json")
    times = status.get("timings", {}).get("phases_sec")
    if times:
        train = times.get("training", 0)
        val = times.get("validating", 0)
        export = times.get("exporting", 0)
        generate = times.get("evaluating", 0) + times.get("generating", 0)
        source = "monotonic"
    else:
        events = [json.loads(line) for line in (p / "events.jsonl").read_text().splitlines()]

        def ts(key):
            return [e["ts"] for e in events if e["event"] == key]

        train = ts("train_step")[-1] - ts("validation")[0]
        val = (
            ts("validation")[0]
            - ts("suffix_ready")[-1]
            + ts("validation")[-1]
            - ts("train_step")[-1]
        )
        exported = (p / "export_manifest.json").stat().st_mtime
        export = max(0, exported - ts("checkpoint_saved")[-1])
        generate = ts("evaluation_complete")[-1] - exported
        source = "events and original manifest timestamp"
    overhead = elapsed - train - val - export - generate
    if min(train, val, export, generate, overhead) < -0.05:
        raise ValueError("Unreliable timing boundaries")
    return dict(
        train_s=train,
        validation_s=val,
        export_s=export,
        generation_s=generate,
        other_s=overhead,
        source=source,
    )


def timings(root):
    import csv

    records = []
    for name in ("download", "data-timing"):
        path = root / (name + ".json")
        if path.exists():
            measured = read(path)
            records.append(
                dict(
                    model="shared",
                    stage=name,
                    wall_s=measured["wall_s"],
                    source=measured.get("source", "monotonic"),
                )
            )
    for family in ("mini", "q4"):
        p = root / family
        if not (p / "cache.json").exists():
            continue
        total = 0

        def add(stage, wall, **details):
            nonlocal total
            total += wall
            records.append(
                dict(model=family, stage=stage, wall_s=wall, cumulative_s=total, **details)
            )

        if "wall_s" in read(p / "plan.json"):
            add("preflight", read(p / "plan.json")["wall_s"])
        add("cache", read(p / "cache.json")["wall_s"])
        for name in ("half", "full", "gentle", "bold"):
            trial = p / name
            if not (trial / "score.json").exists():
                continue
            s = read(trial / "score.json")
            add(
                name,
                s["seconds"],
                steps=s["steps"],
                questions=s["n"],
                **breakdown(trial, s["seconds"]),
                **s["exact"],
                lr=s["lr"],
                decision_before=s["decision"]["stock"],
                decision_after=s["decision"]["tuned"],
                sweeps=s["generation"]["prefix_passes"],
            )
        checked = None
        if (p / "search" / "search.json").exists():
            search = read(p / "search" / "search.json")
            spent = 0
            for trial in search["trials"]:
                trial_path = p / "search" / trial["name"]
                gen = trial["generation"]
                paired = summarize(read(trial_path / "eval_report.json")["builtin"]["comparisons"])
                if paired["exact"]["tuned"] != trial["correct"]:
                    raise ValueError("Different grading rules")
                add(
                    trial["name"],
                    trial["seconds"],
                    steps=trial["steps"],
                    questions=search["questions"],
                    **breakdown(trial_path, trial["seconds"]),
                    stock=trial["stock"],
                    tuned=trial["correct"],
                    wins=trial["gained"],
                    losses=trial["lost"],
                    paired_p=paired["exact"]["paired_p"],
                    decision_before=paired["decision"]["stock"],
                    decision_after=paired["decision"]["tuned"],
                    sweeps=gen["prefix_passes"],
                    lr=trial["lr"],
                    omitted=trial["omit"],
                    base_s=gen.get("seconds", {}).get("base"),
                    adapter_s=gen.get("seconds", {}).get("final"),
                )
                spent += trial["seconds"]
            if "verify_s" in search:
                checked = "search/" + search["winner"]
                add("verify " + checked, search["verify_s"])
                spent += search["verify_s"]
            if "elapsed_s" in search:
                add("search setup and reporting", max(0, search["elapsed_s"] - spent))
        if (p / "selection.json").exists():
            r = read(p / "selection.json")
            if checked != r["name"]:
                add("verify " + r["name"], read(p / r["name"] / "verification.json")["wall_s"])
        if (p / "final.json").exists():
            s = read(p / "final.json")
            add(
                "test " + s["recipe"],
                s["seconds"],
                questions=s["n"],
                **s["exact"],
                decision_before=s["decision"]["stock"],
                decision_after=s["decision"]["tuned"],
                generation_s=sum(s["generation"].get("seconds", {}).values()) or None,
                sweeps=s["generation"]["prefix_passes"],
                base_s=s["generation"].get("seconds", {}).get("base"),
                adapter_s=s["generation"].get("seconds", {}).get("final"),
            )
    keys = list(dict.fromkeys(key for item in records for key in item))
    with (root / "timings.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(
            {k: round(v, 6) if isinstance(v, float) else v for k, v in item.items()}
            for item in records
        )
    render(root, records)


def render(root, records):
    from html import escape

    html = [
        """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LayerStream · Emotion study</title>
<style>
body{font:16px/1.55 system-ui;color:#183449;max-width:1030px;margin:auto;padding:24px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:6px;text-align:right;border-bottom:1px solid #d4dde5}
th:first-child,td:first-child{text-align:left}summary{cursor:pointer;padding:8px 0}
.scroll{overflow:auto}a,b{color:#086c62}code{white-space:pre-wrap}
.pair{display:inline-block;width:45%;min-width:105px;margin-right:10px}
.pair div{height:9px;margin:3px 0;border-radius:2px;background:#92a7b6}
.pair .tuned{background:#087969}
</style><h1>Emotion classification</h1>
<p>192 training candidates · 48 development questions · 120 reserved questions.
Each question asks for one letter. Only finished, exact answers count.
Scores refer to balanced samples from DAIR.AI Emotion. One seed per model.</p>"""
    ]
    for family, title in (("q4", "Qwen4"), ("mini", "Inkling 2 Mini")):
        p = root / family
        rows = [r for r in records if r["model"] == family]
        if not rows:
            continue
        html.append(f"<h2>{title}</h2>")
        if (p / "final.json").exists():
            final = read(p / "final.json")
            e = final["exact"]
            html.append(f"""<p>Holdout <b>{e["stock"]} → {e["tuned"]} / {final["n"]}</b>
 · {e["wins"]} gains · {e["losses"]} regressions · paired exact p = {e["paired_p"]:.3g}
 · {escape(final["recipe"])}</p>""")
            results = read(p / final["recipe"] / "test-answers.json")["scores"]

            def answer(r):
                return escape(r["output"]) + (" (cap)" if r["truncated"] else "")

            def correct(r):
                return not r["truncated"] and r["output"].strip() == r["expected"]

            html.append(
                "<p>Gray shows stock. Green shows the adapter. Each class has 20 questions. "
                "The last column counts how often the model returned that label across all 120 questions.</p>"
                '<div class="scroll"><table><tr><th>Label<th>Correct out of 20<th>Change<th>Times predicted</tr>'
            )
            for code, name in zip(CODES, LABELS, strict=True):
                counts = []
                for variant in ("base", "final"):
                    answers = results[variant]["comparisons"]
                    counts.append(
                        (
                            sum(correct(a) and a["expected"] == code for a in answers),
                            sum(
                                not a["truncated"] and a["output"].strip() == code for a in answers
                            ),
                        )
                    )
                (a, predicted_a), (b, predicted_b) = counts
                html.append(
                    f'<tr><td>{code} · {name}<td><div class="pair"><div style="width:{5 * a}%"></div>'
                    f'<div class="tuned" style="width:{5 * b}%"></div></div>{a} → {b}'
                    f"<td>{b - a:+d}<td>{predicted_a} → {predicted_b}</tr>"
                )
            html.append("</table></div>")
            changes = {"Gains": [], "Regressions": [], "Both incorrect": [], "Both correct": []}
            for a, b in zip(
                results["base"]["comparisons"], results["final"]["comparisons"], strict=True
            ):
                cat = {
                    (False, True): "Gains",
                    (True, False): "Regressions",
                    (True, True): "Both correct",
                    (False, False): "Both incorrect",
                }[correct(a), correct(b)]
                question = (
                    a["prompt"].split("Reply with just the letter.\n", 1)[-1].split("<|", 1)[0]
                )
                changes[cat].append(
                    f"<p>{escape(question)}<br>Expected <b>{escape(a['expected'])}</b> · Stock <code>{answer(a)}</code> · Adapter <code>{answer(b)}</code></p>"
                )
            html.append(
                "<p>" + " · ".join(f"{k} {v}" for k, v in zip(CODES, LABELS, strict=True)) + "</p>"
            )
            for group, items in changes.items():
                html.append(
                    f"<details><summary>{group} ({len(items)})</summary>{''.join(items)}</details>"
                )
        if (p / "search" / "search.html").exists():
            html.append(
                f'<p><a href="{family}/search/search.html">Inspect development answers and group effects</a></p>'
            )
        html.append(
            '<div class="scroll"><table><tr><th>Stage<th>Stock<th>Tuned<th>Train s<th>Validate s<th>Generate s<th>Wall s<th>Cumulative s</tr>'
        )
        for r in rows:

            def fmt(k):
                x = r.get(k)
                return "–" if x is None else f"{x:.2f}" if isinstance(x, float) else escape(str(x))

            html.append(
                "<tr>"
                + "".join(
                    "<td>" + fmt(k) + "</td>"
                    for k in [
                        "stage",
                        "stock",
                        "tuned",
                        "train_s",
                        "validation_s",
                        "generation_s",
                        "wall_s",
                        "cumulative_s",
                    ]
                )
                + "</tr>"
            )
        html.append("</table></div>")
    html.append("""<p>Times in seconds. Cumulative time sums measured stages, including any pilot runs.
Shared data setup, pauses and diagnostics are excluded. Development generation includes evaluation overhead.
The final check uses a fresh set and reports generation within a separate evaluation process.
See <a href="timings.csv">all timings</a>.</p>""")
    (root / "results.html").write_text("".join(html))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage", choices=["fetch", "prepare", "cache", "trials", "search", "finish", "report"]
    )
    ap.add_argument("root", type=Path)
    ap.add_argument("--family", choices=["mini", "q4"])
    ap.add_argument("--model", type=Path)
    ap.add_argument("--trials", nargs="+", default=["half", "full", "gentle"])
    a = ap.parse_args()
    if a.stage in ("cache", "trials", "search", "finish") and not a.family:
        ap.error("Choose --family mini or q4")
    if a.stage == "cache" and not a.model:
        ap.error("Specify --model")
    if a.stage == "fetch":
        fetch(a.root.resolve())
    elif a.stage == "report":
        timings(a.root.resolve())
    elif a.stage == "prepare":
        prepare(a.root.resolve())
    elif a.stage == "cache":
        cache(a.root.resolve(), a.family, a.model.resolve())
    elif a.stage == "trials":
        trials(a.root.resolve(), a.family, a.trials)
    elif a.stage == "search":
        raise SystemExit(search(a.root.resolve(), a.family))
    elif a.stage == "finish":
        finish(a.root.resolve(), a.family)
