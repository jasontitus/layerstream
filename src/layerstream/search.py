"""Small, bounded searches over example groups and LoRA rates on one Mac."""

from __future__ import annotations

import copy
import csv
import gc
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter
from html import escape
from pathlib import Path

from . import warm
from .config import CacheConfig, RunConfig, lora_targets, parse_lora_layers, resolve_model_spec
from .data import SimpleTokenizerAdapter, tokenize_records
from .practice import _pairs
from .preflight import preflight
from .quant_cache import default_shared_cache_dir
from .shards import SafetensorsShardStreamer
from .trainer import LayerStreamTrainer, _atomic_write_json
from .use_cases import register_questions


def integer_call(text):
    """Parse a single positional call as data. No generated code is executed."""
    match = re.fullmatch(r"([A-Za-z_][A-Za-z_0-9]*)[ \t]*\(([^()]*)\)", text.strip())
    if match is None:
        return None
    args = [value.strip() for value in match[2].split(",")]
    if not all(re.fullmatch(r"-?(?:0|[1-9][0-9]{0,18})", value) for value in args):
        return None
    return match[1], tuple(map(int, args))


def add_search(sub):
    p = sub.add_parser(
        "search",
        help="Compare LoRA layers, rates and training sources using generated answers",
    )
    for name in ("model", "output", "data", "val-data", "test-data", "cache-dir"):
        p.add_argument("--" + name, type=Path, required=name not in ("test-data", "cache-dir"))
    p.add_argument(
        "--group-by",
        help="Training JSONL field identifying data sources. Defaults to source or length thirds.",
    )
    p.add_argument("--rates", type=float, nargs="+", default=[0.0001, 0.0003, 0.0006])
    p.add_argument("--screen-steps", type=int, default=48)
    p.add_argument(
        "--confirm-top",
        "--confirm-rates",
        dest="confirm_rates",
        metavar="N",
        type=int,
        default=1,
        help="Confirm the top N combinations of layers, sites, rank and learning rate on the full pool",
    )
    p.add_argument("--steps", type=int, default=192, help="Updates per confirmation run")
    ranks = p.add_mutually_exclusive_group()
    ranks.add_argument("--rank", type=int)
    ranks.add_argument(
        "--ranks", type=int, nargs="+", help="LoRA ranks to compare, with alpha twice the rank"
    )
    p.add_argument(
        "--boundary-layer", type=int, help="First uncached layer (Qwen4 default 38, Mini fixed 18)"
    )
    layers = p.add_mutually_exclusive_group()
    layers.add_argument(
        "--scan-layers",
        action="store_true",
        help="Compare all suffix layers and each half separately",
    )
    layers.add_argument(
        "--layer-sets", nargs="+", help="Absolute layer selections, e.g. all 18-20 21,23"
    )
    p.add_argument(
        "--sites",
        nargs="+",
        choices=("default", "attention", "mlp"),
        default=["default"],
        help="Projection families to compare (Mini supports attention only)",
    )
    p.add_argument(
        "--confirm-without",
        help="Always confirm the effect of excluding this source instead of selecting an omission from screening",
    )
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument(
        "--min-dev-gain",
        type=int,
        default=1,
        help="Required net gain in completed development answers. Stop after one trial if impossible.",
    )
    p.add_argument(
        "--min-test-correct",
        type=int,
        help="Minimum count of completed correct answers on the final bank",
    )
    p.add_argument(
        "--min-test-gain",
        type=int,
        help="Minimum net improvement over stock on the final bank (default 1)",
    )
    p.add_argument(
        "--score",
        choices=("exact", "integer-call"),
        default="exact",
        help="Compare trimmed text or a function name and ordered integer arguments",
    )
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--target-memory-gb", type=float, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--plan-only", action="store_true")
    p.set_defaults(func=search)


def scan_grid(a, spec):
    """One cache boundary, matched screens for every requested adapter configuration."""
    q4 = spec.model_type.startswith("qwen4")
    k = a.boundary_layer if a.boundary_layer is not None else (38 if q4 else 18)
    if not q4 and k != 18:
        raise ValueError("Inkling Mini requires boundary layer 18")
    if not spec.min_safe_boundary <= k < spec.num_layers:
        raise ValueError(
            f"Choose a boundary between {spec.min_safe_boundary} and {spec.num_layers - 1}"
        )
    suffix = list(range(k, spec.num_layers))
    if a.scan_layers:
        mid = len(suffix) // 2
        if not mid:
            raise ValueError("Layer scanning needs at least two uncached layers")
        sets = [suffix, suffix[:mid], suffix[mid:]]
    else:
        sets = [
            suffix if name == "all" else parse_lora_layers(name)
            for name in (a.layer_sets or ["all"])
        ]
    if any(not set(ids).issubset(suffix) for ids in sets):
        raise ValueError(
            f"Select only layers {k} through {suffix[-1]}. For earlier Qwen4 layers lower --boundary-layer and build a separate cache."
        )
    ranks = a.ranks or [a.rank if a.rank is not None else (8 if q4 else 4)]
    if min(ranks) <= 0:
        raise ValueError("Choose positive LoRA ranks")
    if (
        len(set(map(tuple, sets))) != len(sets)
        or len(set(ranks)) != len(ranks)
        or len(set(a.sites)) != len(a.sites)
        or (not q4 and {"default", "attention"}.issubset(a.sites))
    ):
        raise ValueError(
            "Choose distinct layer sets, ranks and sites. Mini default already uses attention."
        )
    for sites in a.sites:
        if sites != "default":
            lora_targets(spec.model_type, sites)
    count = len(sets) * len(a.sites) * len(ranks) * len(a.rates)
    if count > 24 or not 1 <= a.confirm_rates <= count:
        raise ValueError(
            f"Requested {count} screens. Use at most 24, and confirm between one and the screen count."
        )
    return k, [
        dict(layers=ids, sites=sites, rank=r) for ids in sets for sites in a.sites for r in ranks
    ]


def records(path, seen):
    data = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if (
            not isinstance(row, dict)
            or not all(
                isinstance(row.get(k), str) and row[k].strip() for k in ("prompt", "completion")
            )
            or set(row).intersection(
                ("messages", "instruction", "conversations", "chosen", "rejected")
            )
        ):
            raise ValueError(f"Expected prompt and completion strings at {path.name} line {i}")
        key = " ".join(row["prompt"].casefold().split())
        if key in seen:
            raise ValueError(f"Duplicate or overlapping prompt at {path.name} line {i}")
        seen.add(key)
        data.append(row)
    if not data:
        raise ValueError(f"No examples in {path}")
    return data


def groups(rows, field):
    if not field and any("source" in row for row in rows):
        field = "source"
    if field:
        labels = [r.get(field) for r in rows]
        if not all(isinstance(v, str) and v.strip() for v in labels):
            raise ValueError(f"Each row needs a nonempty {field} string")
        if len(set(labels)) > 8:
            raise ValueError("Use up to eight source groups, not individual record IDs")
        return labels
    lengths = sorted(len(r["prompt"]) for r in rows)
    a, b = lengths[len(rows) // 3], lengths[len(rows) * 2 // 3]
    return [
        "short" if len(r["prompt"]) < a else "long" if len(r["prompt"]) > b else "medium"
        for r in rows
    ]


def draft(rows, labels, steps, seed, exclude=None):
    """Keep retained positions fixed. Replace omitted rows from the unused pool first."""
    order = list(range(len(rows)))
    rng = random.Random(seed)
    rng.shuffle(order)
    # A small source can otherwise be invisible to every screening comparison.
    if steps < len(set(labels)):
        raise ValueError("Increase --screen-steps to include every group")
    counts = Counter(labels[i] for i in order[:steps])
    for pos in range(steps, len(order)):
        label = labels[order[pos]]
        if not counts[label]:
            replace = next(i for i in range(steps) if counts[labels[order[i]]] > 1)
            counts[labels[order[replace]]] -= 1
            counts[label] += 1
            order[replace], order[pos] = order[pos], order[replace]
    control = order[:steps]
    if exclude is None:
        return control
    available = [i for i in order if labels[i] != exclude]
    if not available:
        raise ValueError("Removing that group would leave no training rows")
    replacements = [i for i in order[steps:] if labels[i] != exclude]
    selected = []
    for i in control:
        if labels[i] != exclude:
            selected.append(i)
            continue
        if not replacements:
            replacements = available.copy()
            rng.shuffle(replacements)
        same = next(
            (j for j in replacements if rows[i]["completion"] == rows[j]["completion"]),
            replacements[0],
        )
        replacements.remove(same)
        selected.append(same)
    return selected


def rank(row):
    return row["correct"], -row["lost"], -row["capped"], -row["steps"]


def dump_rows(path, rows):
    with path.open("x") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)


def contrasts(rows, answers):
    """Compare the same question with and without one training group."""
    for row in rows:
        if row["omit"] is None:
            continue
        control = next(
            r
            for r in rows
            if r["omit"] is None
            and r.get("adapter") == row.get("adapter")
            and r["lr"] == row["lr"]
            and r["steps"] == row["steps"]
            and r["name"].split("-")[0] == row["name"].split("-")[0]
        )
        gains, losses = [], []
        for i, (a, b) in enumerate(
            zip(answers[control["name"]], answers[row["name"]], strict=True)
        ):
            if (a["prompt"], a["expected"]) != (b["prompt"], b["expected"]):
                raise ValueError("Mismatched development questions")
            if a["after_match"] != b["after_match"]:
                (gains if a["after_match"] else losses).append(i)
        yield dict(
            included=control["name"],
            excluded=row["name"],
            group=row["omit"],
            steps=row["steps"],
            gained=gains,
            lost=losses,
            net=len(gains) - len(losses),
        )


def trial_times(out, rows):
    """Use measured end-to-end duration as the denominator, including cache checks."""
    for row in rows:
        timing = row.get("timings")
        if timing is None:
            timing = json.loads((out / row["name"] / "status.json").read_text()).get("timings", {})
        phases = timing.get("phases_sec", {})
        seconds = row["generation"].get("seconds", {})
        yield dict(
            trial=row["name"],
            layers=",".join(map(str, row.get("adapter", {}).get("layers", []))),
            sites=row.get("adapter", {}).get("sites"),
            rank=row.get("adapter", {}).get("rank"),
            rate=row["lr"],
            updates=row["steps"],
            correct=row["correct"],
            stock=row["stock"],
            gained=row["gained"],
            lost=row["lost"],
            capped=row["capped"],
            total_s=row["seconds"],
            train_s=phases.get("training"),
            validate_s=phases.get("validating"),
            export_s=phases.get("exporting"),
            stock_s=seconds.get("base"),
            adapter_s=seconds.get("final"),
            answer_hits=row["generation"].get("answer_hits"),
            prefix_passes=row["generation"].get("prefix_passes"),
        )


def adapter_label(row):
    if "adapter" not in row:
        return ""
    adapter = row["adapter"]
    layers = ", ".join(map(str, adapter["layers"]))
    return f"Layers {layers} · {adapter['sites']} sites · rank {adapter['rank']}"


def final_decision(summary):
    """Keep the development winner for audit even if independent results reject it."""
    if summary["state"] != "Complete":
        return "pending"
    if not summary.get("winner"):
        return "keep_stock"
    if "test" not in summary:
        return "development_only"
    test = summary["test"]
    if test["after"] < summary.get("min_test_correct", 0) or (
        test["after"] - test["before"] < summary.get("min_test_gain", 1)
    ):
        return "keep_stock"
    return "meets_target"


def publish(out, summary):
    summary["decision"] = final_decision(summary)
    rows = summary["trials"]
    screens = [r for r in rows if r["name"].startswith("screen-rate-")]
    leader = max(screens, key=rank, default=None)
    summary["screen_leader"] = leader["name"] if leader else None
    summary["development_recipe"] = None
    if summary.get("winner"):
        picked = next(r for r in rows if r["name"] == summary["winner"])
        summary["development_recipe"] = dict(
            **picked["adapter"],
            alpha=2 * picked["adapter"]["rank"],
            boundary_layer=summary["boundary_layer"],
            rate=picked["lr"],
            steps=picked["steps"],
            sources=[k for k in summary["groups"] if k != picked["omit"]],
            config=picked["name"] + "/run_config.json",
            examples=picked["name"] + "/examples.jsonl",
        )
    answers = {
        row["name"]: json.loads((out / row["name"] / "answers.json").read_text())["answers"]
        for row in rows
    }
    summary["contrasts"] = list(contrasts(rows, answers))
    times = list(trial_times(out, rows))
    if times:
        with (out / "trials.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(times[0]))
            writer.writeheader()
            writer.writerows(times)
    _atomic_write_json(out / "search.json", summary)
    html = [
        """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LayerStream search</title>
<style>body{max-width:1040px;margin:4% auto;font:16px/1.55 system-ui;color:#162836;padding:1em}th,td{padding:.45em .7em;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th{background:#ebf2f6}b{color:#046853}summary{cursor:pointer}pre{white-space:pre-wrap}</style>
<h1>Generated answer search</h1>"""
    ]
    html.append(
        f"<p>{escape(summary['state'])} · {summary['questions']} development questions · {escape(summary.get('score', 'exact'))} scoring · finished answers only. Each run starts from stock. Gains and losses compare against stock.</p>"
    )
    if "test" in summary:
        t = summary["test"]
        verdict = (
            "Final target met"
            if summary["decision"] == "meets_target"
            else "Keep stock · final target missed"
        )
        html.append(
            f"<h2>{verdict}</h2><p>Final questions, stock {t['before']}/{t['questions']}, adapter {t['after']}/{t['questions']}. "
            f"{t['wins']} gains, {t['regressions']} regressions. "
            f"Required {summary.get('min_test_correct', 0)} correct and a net gain of {summary.get('min_test_gain', 1)} or more.</p>"
        )
    elif summary["decision"] == "development_only":
        html.append("<h2>Development only</h2><p>No independent final check was run.</p>")
    elif summary["decision"] == "keep_stock":
        if summary.get("stop_reason") == "perfect_stock":
            html.append(
                "<h2>Keep stock</h2><p>Stock answered every development question correctly. Search stopped early and left the final questions unused.</p>"
            )
        elif summary.get("stop_reason") == "insufficient_headroom":
            html.append(
                f"<h2>Choose harder questions</h2><p>Stock missed only {summary['questions'] - rows[0]['stock']}. A gain of {summary['min_dev_gain']} is impossible. Search stopped before the final check.</p>"
            )
        else:
            html.append(
                f"<h2>Keep stock</h2><p>No confirmation reached the required net gain of {summary.get('min_dev_gain', 1)} on development. No final questions were used.</p>"
            )
    if summary["development_recipe"]:
        recipe = summary["development_recipe"]
        html.append(
            f"<h2>Development choice · {escape(picked['name'])}</h2>"
            f"<p>{escape(adapter_label(picked))} · rate {picked['lr']} · {picked['steps']} updates</p>"
            f"<p>Sources · {escape(', '.join(recipe['sources']))} · "
            f"<a href='{escape(recipe['examples'])}'>Training pool</a> · "
            f"<a href='{escape(recipe['config'])}'>Run configuration</a></p>"
        )
    if leader and len(summary.get("adapters", [])) > 1:
        html.append(
            f"<p>Best short trial · {escape(leader['name'])} · {escape(adapter_label(leader))} · rate {leader['lr']} · {leader['correct']}/{summary['questions']} correct. Only longer trials can qualify.</p>"
        )
    if "cache_s" in summary:
        if rows:
            html.append(f"<p>Stock <b>{rows[0]['stock']}/{summary['questions']}</b></p>")
        html.append(
            f"<p>{summary['elapsed_s']:.1f} s elapsed · {summary['cache_s']:.1f} s preparing the training cache</p>"
        )
        if rows:
            html.append('<a href="trials.csv">Trial timings</a>')
    html.append(
        "<p>Candidate pool · "
        + " · ".join(f"{escape(k)} ({v})" for k, v in summary["groups"].items())
        + "</p>"
    )
    html.append(
        "<div style='overflow:auto'><table><tr><th>Trial<th>Layers<th>Sites<th>Rank<th>Omitted<th>Rate<th>Steps<th>Correct<th>Gains<th>Losses<th>Capped<th>Train s<th>Generate s<th>Total s</tr>"
    )
    for row, timing in zip(rows, times, strict=True):
        seconds = row["generation"].get("seconds", {})
        html.append(
            "<tr>"
            + "".join(
                "<td>" + escape(str(x)) + "</td>"
                for x in [
                    row["name"],
                    timing["layers"],
                    timing["sites"],
                    timing["rank"],
                    row["omit"] or "None",
                    row["lr"],
                    row["steps"],
                    row["correct"],
                    row["gained"],
                    row["lost"],
                    row["capped"],
                    round(timing["train_s"], 2) if timing["train_s"] is not None else "—",
                    round(sum(seconds.values()), 2) if seconds else "—",
                    row["seconds"],
                ]
            )
            + "</tr>"
        )
    html.append("</table></div>")
    if summary["contrasts"]:
        html.append(
            "<h2>Effect of keeping each group</h2><p>Positive values mean more correct answers with the group included. Expand a comparison to see which questions changed at the same rate and update count.</p>"
        )
        for d in summary["contrasts"]:
            stage = "Confirmation" if d["excluded"].startswith("confirm") else "Screen"
            html.append(
                f"<details><summary>{stage} · {escape(d['group'])} · {d['steps']} updates · "
                f"<b>{d['net']:+d}</b> ({len(d['gained'])} gained, {len(d['lost'])} lost)</summary>"
            )
            for i in d["gained"] + d["lost"]:
                a = answers[d["included"]][i]
                b = answers[d["excluded"]][i]
                html.append(
                    f"<pre>{escape(a['prompt'])}</pre><p>Expected <b>{escape(a['expected'])}</b> · "
                    f"With group {escape(a['after'])}{' (cap)' if a['after_capped'] else ''} · "
                    f"Without {escape(b['after'])}{' (cap)' if b['after_capped'] else ''}</p><hr>"
                )
            html.append("</details>")
    for row in rows:
        html.append(f"<details><summary>{escape(row['name'])} · compare answers</summary>")
        for r in answers[row["name"]]:
            html.append(
                "<pre>"
                + escape(r["prompt"])
                + "</pre><p>Expected <b>"
                + escape(r["expected"])
                + "</b> · Stock "
                + escape(r["before"])
                + (" (cap)" if r["before_capped"] else "")
                + " · Adapter "
                + escape(r["after"])
                + (" (cap)" if r["after_capped"] else "")
                + "</p><hr>"
            )
        html.append("</details>")
    (out / "search.html").write_text("".join(html))


def search(a, *, describe=False, exposure=None, finish_only=False):
    start = time.monotonic()
    out = a.output.expanduser().resolve()
    model = a.model.expanduser().resolve()
    spec = resolve_model_spec(str(model))
    if not warm.supported_model(spec):
        raise ValueError("Use Qwen4 STQ or MLX 4-bit with BF16 n-grams, or Inkling 2 Mini NVFP4")
    stq = spec.native_quant == "stq_4"
    if spec.model_type.startswith("qwen4"):
        from .qwen_pack import check_bf16

        check_bf16(model)
    if (
        not 1 <= a.screen_steps <= a.steps
        or not 1 <= a.tokens <= 128
        or not 1 <= len(a.rates) <= 6
        or not all(math.isfinite(r) and r > 0 for r in a.rates)
        or len(set(a.rates)) != len(a.rates)
    ):
        raise ValueError(
            "Choose 1–6 distinct positive rates, allow 1–128 answer tokens and a confirmation budget at least as long as screening"
        )
    k, adapters = scan_grid(a, spec)
    size = max(adapter["rank"] for adapter in adapters)
    seen = set()
    train = records(a.data, seen)
    val = records(a.val_data, seen)
    if not 1 <= a.min_dev_gain <= len(val):
        raise ValueError("Choose --min-dev-gain between one and the development bank size")
    test = records(a.test_data, seen) if a.test_data else []
    if a.min_test_correct is not None or a.min_test_gain is not None:
        if (
            not test
            or (a.min_test_gain is not None and not 1 <= a.min_test_gain <= len(test))
            or (a.min_test_correct is not None and not 0 <= a.min_test_correct <= len(test))
        ):
            raise ValueError(
                "Final thresholds need --test-data, a positive gain and counts within the bank size"
            )
    normalize = integer_call if a.score == "integer-call" else str.strip
    if any(normalize(row["completion"]) is None for row in train + val + test):
        raise ValueError("Expected calls like route(7,4) for integer-call scoring")
    labels = groups(train, a.group_by)
    if a.confirm_without is not None and (a.confirm_without not in labels or len(set(labels)) < 2):
        raise ValueError(
            "--confirm-without requires an existing group and at least one other group"
        )
    screen = min(len(train), a.screen_steps)
    control = draft(train, labels, screen, a.seed)
    if len(train) < 2 or len(val) > 10000 or len(test) > 10000:
        raise ValueError("Use at least two training examples and up to 10,000 questions per split")
    tok = SimpleTokenizerAdapter.load(model, spec.vocab_size)
    ids = set()
    banks = {}
    total = 0
    for group, rows in [("train", train), ("validation", val), ("test", test)]:
        if not rows:
            continue
        enc, dropped = tokenize_records(tok, "sft", a.max_seq_len, rows, group)
        if dropped or len(enc) != len(rows):
            raise ValueError("Increase --max-seq-len to avoid dropping examples")
        if group != "train":
            banks[group] = [(r.prompt_text, r.response_text) for r in enc]
        for row in enc:
            pos = next(i for i, v in enumerate(row.labels) if v != -100)
            key = tuple(row.input_ids[:pos])
            if not key or key in ids:
                raise ValueError("Duplicate or overlapping tokenized prompts")
            ids.add(key)
            if group != "test":
                total += row.seq_len
    plan = preflight(
        str(model),
        backend="mlx",
        check_files=True,
        target_memory_gb=a.target_memory_gb,
        boundary_layer=k,
        lora_rank=size,
        max_seq_len=a.max_seq_len,
        cache_dtype="bf16",
        stem_ram_cache_gb=0,
        est_num_examples=len(train) + len(val),
        avg_tokens_per_example=math.ceil(total / (len(train) + len(val))),
    )
    if plan["compatibility"]["issues"] or not plan["fits_in_memory"] or plan["boundary_layer"] != k:
        raise ValueError(
            "Check checkpoint and memory. " + " ".join(plan["compatibility"]["issues"])
        )
    cache = a.cache_dir or default_shared_cache_dir(
        out.parent, str(model), SafetensorsShardStreamer(model).identity_sha256(k), k, "bf16"
    )
    cache = cache.expanduser().resolve()
    binding = cache / "binding.json"
    if binding.is_file():
        bound_k = json.loads(binding.read_text())["binding"]["boundary_layer"]
        if bound_k != k:
            raise ValueError(
                f"Cache uses boundary {bound_k}, requested {k}. Choose a separate --cache-dir or omit that flag."
            )
    n_groups = len(set(labels))
    summary = dict(
        state="Preparing",
        score=a.score,
        min_dev_gain=a.min_dev_gain,
        min_test_correct=a.min_test_correct or 0,
        min_test_gain=a.min_test_gain or 1,
        groups=dict(Counter(labels)),
        questions=len(val),
        trials=[],
        rates=a.rates,
        screen_steps=screen,
        screen_groups=dict(Counter(labels[i] for i in control)),
        boundary_layer=k,
        adapters=adapters,
        max_trials=len(adapters) * len(a.rates)
        + a.confirm_rates
        + (n_groups + 1 if n_groups > 1 else 0),
        confirm_rates=a.confirm_rates,
        confirm_without=a.confirm_without,
        rank=size if len({r["rank"] for r in adapters}) == 1 else None,
        preflight_rank=size,
        seed=a.seed,
        steps=a.steps,
        cache=str(cache),
        preflight_s=round(time.monotonic() - start, 3),
    )
    if describe:
        return dict(**summary, plan=plan)
    if a.plan_only:
        print(json.dumps(dict(**summary, plan=plan), indent=2))
        return 0

    def grade(group, base, adapted):
        # Both sides could agree on the same stale or substituted bank.
        if [(r["prompt"], r["expected"]) for r in base] != banks[group]:
            raise ValueError(f"Generated answers do not match the requested {group} bank")
        return _pairs(base, adapted, normalize=normalize)

    if not finish_only:
        out.mkdir(mode=0o700, parents=True)
    ledger = cache / "search-exposure.sqlite3"
    exposed = [dict(question_content=r["prompt"]) for r in train + val]
    holdout = [dict(question_content=r["prompt"]) for r in test]
    if finish_only:
        summary = json.loads((out / "search.json").read_text())
        if (
            not test
            or summary.get("decision") != "development_only"
            or not re.fullmatch(r"confirm-(?:all|subset)(?:-\d+)?", summary.get("winner") or "")
        ):
            raise ValueError("Choose a completed development winner with unused final questions")
        if summary["cache"] != str(cache):
            raise ValueError("The model or cache changed after selection")
        summary["min_test_gain"] = a.min_test_gain or 1
        summary["min_test_correct"] = a.min_test_correct or 0
        start -= summary["elapsed_s"]
    register_questions(ledger, exposed, holdout)
    if exposure:
        exposure(False)
    if finish_only:
        return _finish(a, out, summary, start, test, ledger, exposed, holdout, exposure, grade)
    dump_rows(out / "pool.jsonl", train)
    dump_rows(out / "validation.jsonl", val)
    cfg = RunConfig(
        model=str(model),
        data=str(out / "pool.jsonl"),
        val_data=str(out / "validation.jsonl"),
        output_dir=str(out / "prepare"),
        backend="mlx",
        quant_mode=spec.native_quant,
        boundary_layer=k,
        lora_rank=size,
        lora_alpha=2 * size,
        grad_accum_steps=1,
        max_seq_len=a.max_seq_len,
        target_memory_gb=a.target_memory_gb,
        cache_only=True,
        seed=a.seed,
        ce_chunk_tokens=32,
        cache=CacheConfig(cache_dir=str(cache), cache_dtype="bf16", stem_ram_cache_gb=0),
    )
    cfg.stq_resident_gb = 5 if stq else 0
    publish(out, summary)
    print(f"Preparing {len(train)} rows and {len(val)} questions", flush=True)
    mark = time.monotonic()
    try:
        ready = LayerStreamTrainer(cfg).run()
        if ready["state"] != "completed":
            raise ValueError("Cache preparation interrupted")
    except (Exception, KeyboardInterrupt):
        summary["state"] = "Cache preparation failed or interrupted"
        summary["elapsed_s"] = round(time.monotonic() - start, 3)
        publish(out, summary)
        raise
    summary["cache_s"] = round(time.monotonic() - mark, 3)
    summary["precache"] = ready["precache"]
    cfg.cache_only = False
    cfg.require_cache = True
    cfg.stq_resident_gb = min(13, max(0, a.target_memory_gb - 11)) if stq else 0
    cfg.eval.generate_bank = cfg.eval.compare_generations = True
    cfg.eval.max_new_tokens = a.tokens
    cfg.eval.max_eval_samples = len(val)
    session = None
    active = None
    baseline = None

    def trial(name, indices, lr, steps, adapter, omit=None):
        summary["state"] = f"Running {name}"
        summary["elapsed_s"] = round(time.monotonic() - start, 3)
        publish(out, summary)
        try:
            return run_trial(name, indices, lr, steps, adapter, omit)
        except (Exception, KeyboardInterrupt) as error:
            if isinstance(error, KeyboardInterrupt) or summary.get("interrupted_trial") == name:
                summary.update(state="Interrupted", interrupted_trial=name)
            else:
                summary["state"] = f"Failed during {name}. Check {name}/status.json"
            summary["elapsed_s"] = round(time.monotonic() - start, 3)
            publish(out, summary)
            raise

    def run_trial(name, indices, lr, steps, adapter, omit):
        nonlocal baseline, session, active
        mark = time.monotonic()
        run = out / name
        run.mkdir()
        dump_rows(run / "examples.jsonl", (train[i] for i in indices))
        c = copy.deepcopy(cfg)
        c.data = str(run / "examples.jsonl")
        c.output_dir = str(run)
        c.learning_rate = lr
        c.lora_rank = adapter["rank"]
        c.lora_alpha = 2 * c.lora_rank
        if adapter["layers"] != list(range(k, spec.num_layers)):
            c.lora_layers = adapter["layers"].copy()
        if adapter["sites"] != "default":
            c.target_modules = lora_targets(spec.model_type, adapter["sites"])
        if active != adapter:
            # Reuse only adapter-independent stock validation. Drop the old
            # suffix before allocating a different set of trainable factors.
            previous = getattr(session, "stock_validation", None)
            session = None
            gc.collect()
            session = warm.Session()
            session.stock_validation = previous
            active = adapter
        c.steps = c.save_every_steps = c.eval.eval_every_steps = steps
        trainer = LayerStreamTrainer(c)
        trainer.resident = session
        result = trainer.run()
        if result["state"] != "completed" or result["step"] != steps:
            summary["interrupted_trial"] = name
            raise ValueError("Search interrupted")
        ev = result["eval_report"]["builtin"]
        scores = ev["comparisons"]
        if len(scores) != len(val):
            raise ValueError("Incomplete development evaluation")

        def outputs(key):
            return [
                dict(
                    prompt=r["prompt"],
                    expected=r["expected"],
                    output=r[key + "_output"],
                    truncated=r[key + "_truncated"],
                )
                for r in scores
            ]

        base = outputs("base")
        if baseline is None:
            baseline = base
        if baseline != base:
            raise ValueError("Stock answers changed between trials")
        pairs = grade("validation", base, outputs("adapter"))
        _atomic_write_json(run / "answers.json", pairs)
        row = dict(
            name=name,
            adapter=adapter,
            omit=omit,
            lr=lr,
            steps=steps,
            stock=pairs["before"],
            correct=pairs["after"],
            gained=pairs["wins"],
            lost=pairs["regressions"],
            capped=pairs["capped_after"],
            stock_capped=pairs["capped_before"],
            seconds=round(time.monotonic() - mark, 3),
            generation=ev["generation"],
            timings=result["timings"],
            indices=indices,
            unique_rows=len(set(indices)),
        )
        summary["trials"].append(row)
        summary["state"] = "Screening" if name.startswith("screen") else "Confirming"
        summary["elapsed_s"] = round(time.monotonic() - start, 3)
        publish(out, summary)
        print(
            name,
            adapter_label(row),
            omit,
            lr,
            f"{row['stock']} -> {row['correct']}/{len(val)}",
            row["seconds"],
            "s",
            flush=True,
        )
        return row

    rates = []
    screens = ((adapter, lr) for adapter in adapters for lr in a.rates)
    for i, (adapter, lr) in enumerate(screens):
        row = trial(f"screen-rate-{i + 1}", control, lr, screen, adapter)
        rates.append(row)
        if len(val) - row["stock"] < a.min_dev_gain:
            summary.update(
                state="Complete",
                winner=None,
                stop_reason="perfect_stock"
                if row["stock"] == len(val)
                else "insufficient_headroom",
                elapsed_s=round(time.monotonic() - start, 3),
            )
            publish(out, summary)
            print(
                f"Stock missed {len(val) - row['stock']}/{len(val)}. A gain of {a.min_dev_gain} is impossible. Choose harder questions. "
                "Stopped early without opening the final set."
            )
            print(out / "search.html")
            return 0
    best = max(rates, key=rank)
    omitted = []
    if len(set(labels)) > 1:
        for i, label in enumerate(sorted(set(labels))):
            examples = draft(train, labels, screen, a.seed, label)
            if examples != control:
                omitted.append(
                    trial(
                        f"screen-group-{i + 1}",
                        examples,
                        best["lr"],
                        screen,
                        best["adapter"],
                        label,
                    )
                )
    summary["effects"] = {r["omit"]: best["correct"] - r["correct"] for r in omitted}
    finalists = [
        trial("confirm-all", list(range(len(train))), best["lr"], a.steps, best["adapter"])
    ]
    for i, rate in enumerate(sorted(rates, key=rank, reverse=True)[1 : a.confirm_rates], 2):
        finalists.append(
            trial(f"confirm-all-{i}", list(range(len(train))), rate["lr"], a.steps, rate["adapter"])
        )
    if omitted:
        pick = (
            next(r for r in omitted if r["omit"] == a.confirm_without)
            if a.confirm_without is not None
            else max(omitted, key=rank)
        )
        if a.confirm_without is not None or rank(pick) > rank(best):
            finalists.append(
                trial(
                    "confirm-subset",
                    [i for i, v in enumerate(labels) if v != pick["omit"]],
                    best["lr"],
                    a.steps,
                    best["adapter"],
                    pick["omit"],
                )
            )
    winner = max(finalists, key=rank)
    summary["winner"] = (
        winner["name"] if winner["correct"] - winner["stock"] >= a.min_dev_gain else None
    )
    summary["state"] = "Development complete"
    publish(out, summary)
    session = None
    gc.collect()
    return _finish(a, out, summary, start, test, ledger, exposed, holdout, exposure, grade)


def _finish(a, out, summary, start, test, ledger, exposed, holdout, exposure, grade):
    winner = next(
        (trial for trial in summary["trials"] if trial["name"] == summary["winner"]), None
    )
    if summary["winner"]:
        path = out / summary["winner"]

        def stage(name, cmd):
            summary["state"] = (
                "Verifying adapter" if name == "verify" else "Evaluating final questions"
            )
            summary["elapsed_s"] = round(time.monotonic() - start, 3)
            publish(out, summary)
            print(summary["state"], flush=True)
            mark = time.monotonic()
            r = json.loads(
                subprocess.check_output(
                    [sys.executable, "-m", "layerstream.cli", *map(str, cmd)], text=True
                )
            )
            summary[name + "_s"] = round(time.monotonic() - mark, 3)
            _atomic_write_json(out / (name + ".json"), r)
            return r

        try:
            stage("verify", ["verify", path])
            if test:
                dump_rows(out / "test.jsonl", test)
                register_questions(ledger, exposed, holdout, finish=True)
                if exposure:
                    exposure(True)
                r = stage(
                    "test-answers",
                    [
                        "eval",
                        path,
                        "--engine",
                        "builtin",
                        "--fresh",
                        "--answers-only",
                        "--tokens",
                        a.tokens,
                        "--limit",
                        len(test),
                        "--dataset",
                        out / "test.jsonl",
                    ],
                )
                if r["dropped"] or r["overlap"] or r["rows"] != len(test):
                    raise ValueError("Incomplete test coverage")
                measured = grade(
                    "test", r["scores"]["base"]["comparisons"], r["scores"]["final"]["comparisons"]
                )
                if measured["questions"] != len(test):
                    raise ValueError("Incomplete test generations")
                summary["test"] = {k: v for k, v in measured.items() if k != "answers"}
        except (Exception, KeyboardInterrupt) as error:
            summary["state"] = (
                "Interrupted" if isinstance(error, KeyboardInterrupt) else "Final check failed"
            )
            summary["elapsed_s"] = round(time.monotonic() - start, 3)
            publish(out, summary)
            raise
    summary["state"] = "Complete"
    summary["elapsed_s"] = round(time.monotonic() - start, 3)
    publish(out, summary)
    if summary["winner"]:
        print(
            f"Development choice {winner['name']} · {adapter_label(winner)} · rate {winner['lr']} · {winner['steps']} updates · "
            f"{winner['stock']} → {winner['correct']}/{summary['questions']} on development"
        )
    else:
        print(f"Keep stock. No confirmation reached the required net gain of {a.min_dev_gain}.")
    if "test" in summary:
        t = summary["test"]
        print(
            f"Holdout {t['before']} → {t['after']}/{t['questions']} · "
            f"{t['wins']} gains · {t['regressions']} regressions"
        )
        print(
            "Final target met."
            if summary["decision"] == "meets_target"
            else "Keep stock. The adapter missed the final target."
        )
    elif summary["decision"] == "development_only":
        print("Development only. No independent final check was run.")
    print(f"{len(summary['trials'])} trials · {summary['elapsed_s']:.1f} seconds total")
    print(out / "search.html")
    return 0
