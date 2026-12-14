"""Paired layer search on a previously prepared DAIR.AI Emotion study."""

import argparse
import hashlib
import json
import random
import runpy
import subprocess
import sys
import time
from pathlib import Path

study = runpy.run_path(str(Path(__file__).with_name("emotion-study.py")))


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare(base, root):
    import pyarrow.parquet as pq

    from layerstream.eval_guard import Guard, words
    from layerstream.use_cases import load_suite

    start = time.monotonic()
    original = rows(base / "suite.jsonl")
    pool = rows(base / "pool.jsonl")
    prior = [r["prompt"] for r in original + pool]
    guard = Guard([dict(question_content=text) for text in prior])
    path = base / "raw/test.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest() != study["HASHES"]["test"]:
        raise ValueError("Unexpected Emotion test file")
    table = pq.read_table(path)
    if (
        json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
        != study["LABELS"]
    ):
        raise ValueError("Unexpected Emotion labels")
    data = list(enumerate(table.to_pylist()))
    random.Random(721419).shuffle(data)
    reserved = {r["id"] for r in original}
    seen = set(map(words, prior))
    bank = [[] for _ in study["LABELS"]]
    for i, row in data:
        text = row["text"].strip()
        key = words(text)
        group = bank[row["label"]]
        if (
            len(group) >= 12
            or not key
            or key in seen
            or f"emotion-test-{i}" in reserved
            or guard.match(text)
        ):
            continue
        group.append((i, text, study["CODES"][row["label"]]))
        seen.add(key)
        guard.protect(text)
    if any(len(group) != 12 for group in bank):
        raise ValueError("Could not fill balanced independent split")
    chosen = [r for group in bank for r in group]
    random.Random(1216).shuffle(chosen)
    suite = root / "suite.jsonl"
    study["write"](
        suite,
        original
        + [
            dict(
                id=f"emotion-test-{i}",
                prompt=t,
                reference=label,
                use_case="emotion",
                kind="exact",
                split="holdout",
            )
            for i, t, label in chosen
        ],
    )
    load_suite(suite)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "layerstream.eval_guard",
            "--suite",
            str(suite),
            "--data",
            str(base / "pool.jsonl"),
        ],
        check=True,
    )
    for family in ("q4", "mini"):
        for split, data in [
            ("train", pool),
            ("validation", [r for r in original if r["split"] == "dev"]),
        ]:
            inputs = rows(base / family / (split + ".jsonl"))
            if [(r["prompt"], r["completion"]) for r in inputs] != [
                (study["prompt"](family, r["prompt"]), r.get("completion", r.get("reference")))
                for r in data
            ]:
                raise ValueError("Cached study input mismatch")
        study["write"](
            root / family / "reserved.jsonl",
            (
                dict(
                    prompt=study["prompt"](family, t),
                    completion=c,
                    preserve_prompt=True,
                    source_id=f"test-{i}",
                )
                for i, t, c in chosen
            ),
        )
    study["save"](
        root / "design.json",
        dict(
            prepare_s=time.monotonic() - start,
            seed=721419,
            minimum=36,
            net=7,
            rates=[0.0001, 0.0003],
            screen=48,
            steps=192,
            confirm=2,
        ),
    )


def scan(base, root, family):
    p = base / family
    dest = root / family
    d = study["read"](root / "design.json")
    model = study["read"](p / "prepare/run_config.json")["model"]
    args = [
        "search",
        "--model",
        model,
        "--data",
        p / "train.jsonl",
        "--val-data",
        p / "validation.jsonl",
        "--test-data",
        dest / "reserved.jsonl",
        "--cache-dir",
        p / "cache",
        "--output",
        dest / "search",
        "--scan-layers",
        "--screen-steps",
        d["screen"],
        "--steps",
        d["steps"],
        "--rates",
        *d["rates"],
        "--confirm-top",
        d["confirm"],
        "--tokens",
        3,
        "--max-seq-len",
        192,
        "--min-test-correct",
        d["minimum"],
        "--min-test-gain",
        d["net"],
    ]
    subprocess.run([sys.executable, "-m", "layerstream.cli", *map(str, args)], check=True)


def summarize_test(reserved, raw):
    from layerstream.practice import _pairs

    base = raw["scores"]["base"]["comparisons"]
    tuned = raw["scores"]["final"]["comparisons"]
    if (
        raw["overlap"]
        or raw["dropped"]
        or [(r["prompt"], r["expected"]) for r in base]
        != [(r["prompt"], r["completion"]) for r in reserved]
    ):
        raise ValueError("Mismatched reserved messages")
    pairs = _pairs(base, tuned)["answers"]
    items = [
        dict(
            expected=r["expected"],
            base_output=r["before"],
            adapter_output=r["after"],
            base_truncated=r["before_capped"],
            adapter_truncated=r["after_capped"],
        )
        for r in pairs
    ]
    result = study["summarize"](items)
    result["exact_classes"] = {
        name: [
            sum(r["expected"] == code and r[side + "_match"] for r in pairs)
            for side in ["before", "after"]
        ]
        for code, name in zip(study["CODES"], study["LABELS"], strict=True)
    }
    result["predictions"] = {
        name: [
            sum(not r[side + "_capped"] and r[side].strip() == code for r in pairs)
            for side in ("before", "after")
        ]
        for code, name in zip(study["CODES"], study["LABELS"], strict=True)
    }
    return result, pairs


def report(root):
    from html import escape

    from layerstream.trainer import _atomic_write_json

    d = study["read"](root / "design.json")
    html = [
        """<!doctype html><meta charset="utf-8"><meta name=viewport content="width=device-width, initial-scale=1">
<title>Emotion · Layer scan</title><style>body{margin:3% auto;padding:1em;max-width:960px;font:16px/1.5 system-ui;color:#18334d}table{width:100%;border-collapse:collapse}th,td{padding:.45em;border-bottom:1px solid #d5e0ea;text-align:right;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}pre{white-space:pre-wrap}summary,a{color:#00664a;cursor:pointer}details{padding:.5em 0}</style>
<h1>Emotion classification · Layer scan</h1>
<p>192 training examples · 48 development questions · 72 new test messages, 12 per emotion. Both models use the same splits. Each receives all six label meanings. A correct answer must finish within three tokens and give only the requested letter.</p>
<p>We reused the training and development caches. The test requires 36 correct answers and a net gain of seven. Each winner is compared with its own stock model. Differences between recipes on development are exploratory.</p>"""
    ]
    results = {}
    for family, title in [("q4", "Qwen4"), ("mini", "Inkling 2 Mini")]:
        p = root / family / "search"
        if not (p / "search.json").exists():
            continue
        s = study["read"](p / "search.json")
        if s["state"] != "Complete":
            continue
        html.append(
            f'<h2>{title}</h2><a href="{family}/search/search.html">Layer and source comparisons</a> · <a href="{family}/search/trials.csv">Trial timings</a>'
        )
        elapsed = s["elapsed_s"]
        final = s.get("test-answers_s", 0)
        result = dict(
            decision=s["decision"],
            recipe=s["development_recipe"],
            search_including_verify_s=elapsed - final,
            final_s=final,
            elapsed_s=elapsed,
            trials=len(s["trials"]),
        )
        results[family] = result
        if not s["winner"]:
            html.append("<p>Kept stock. No test generation.</p>")
            continue
        bank = rows(p.parent / "reserved.jsonl")
        raw = study["read"](p / "test-answers.json")
        score, pairs = summarize_test(bank, raw)
        result["scores"] = score
        result["generation_s"] = raw["generation"]["seconds"]
        exact = score["exact"]
        before, after = exact["stock"], exact["tuned"]
        if (
            len(pairs) != 72
            or (before, after) != (s["test"]["before"], s["test"]["after"])
            or (after >= d["minimum"] and after - before >= d["net"])
            != (s["decision"] == "meets_target")
        ):
            raise ValueError("Disagreement with search")
        recipe = s["development_recipe"]
        selected = next(r for r in s["trials"] if r["name"] == s["winner"])
        verdict = "Target met" if s["decision"] == "meets_target" else "Keep stock · below target"
        html.append(f"""<h3>{verdict} · {before} → {after} of 72</h3>
<p>Development {selected["stock"]} → {selected["correct"]} of 48. Layers {", ".join(map(str, recipe["layers"]))}, rank {recipe["rank"]}, rate {recipe["rate"]}, {recipe["steps"]} updates. Retained groups {escape(", ".join(recipe["sources"]))}.</p>
<p>On the test set, {exact["wins"]} fixed, {exact["losses"]} broken. Two-sided paired exact p = {exact["paired_p"]:.4g} (unadjusted). Cutoffs {score["caps"][0]} → {score["caps"][1]}. Counting a correct leading label even with extra text gives {score["decision"]["stock"]} → {score["decision"]["tuned"]}.</p>
<p>{len(s["trials"])} trials including verification in {elapsed - final:.1f} s. Final evaluation {final:.1f} s. Total {elapsed / 60:.2f} min.</p>
<p>Correct answers by class and how often each label was predicted across all 72 messages. The balanced test contains 12 of each.</p>
<table><tr><th>Class<th>Stock<th>Tuned<th>Net<th>Times predicted<br>stock → tuned</tr>""")
        for name, (a, b) in score["exact_classes"].items():
            x, y = score["predictions"][name]
            html.append(f"<tr><td>{name}<td>{a}/12<td>{b}/12<td>{b - a:+}<td>{x} → {y}</tr>")
        html.append("</table>")
        names = dict(zip(study["CODES"], study["LABELS"], strict=True))

        def answer(r, side):
            text = r[side].strip()
            return escape(names.get(text, text)) + (" (cut off)" if r[side + "_capped"] else "")

        for tag, condition in [
            ("Regressions", (True, False)),
            ("Fixes", (False, True)),
            ("Both wrong", (False, False)),
            ("Both correct", (True, True)),
        ]:
            changed = [r for r in pairs if (r["before_match"], r["after_match"]) == condition]
            html.append(f"<details><summary>{tag} ({len(changed)})</summary>")
            for r in changed:
                text = r["prompt"].split("Reply with just the letter.\n", 1)[1].split("<|", 1)[0]
                html.append(
                    f"<p>{escape(text)}<br>Expected {names[r['expected']]} · Stock {answer(r, 'before')} · Tuned {answer(r, 'after')}</p>"
                )
            html.append("</details>")
    if not results:
        raise ValueError("No completed searches")
    _atomic_write_json(root / "results.json", results)
    (root / "results.html").write_text("".join(html))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "q4", "mini", "report"])
    parser.add_argument("base", type=Path)
    parser.add_argument("root", type=Path)
    a = parser.parse_args()
    if a.stage == "prepare":
        prepare(a.base.resolve(), a.root.resolve())
    elif a.stage == "report":
        report(a.root.resolve())
    else:
        scan(a.base.resolve(), a.root.resolve(), a.stage)
