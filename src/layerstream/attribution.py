"""Retrospective evidence from recorded SFT updates. No model or tokenizer is loaded."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import datasets
from .data import _extract_sft_pair
from .telemetry import json_file


def _validation(event, n):
    scores = event.get("questions")
    if not isinstance(scores, list) or len(scores) != n:
        raise ValueError("Validation is missing per-question scores")
    for score in scores:
        loss = score.get("nll")
        if (
            type(loss) not in (int, float)
            or not math.isfinite(loss)
            or type(score.get("exact")) is not bool
        ):
            raise ValueError("Invalid question measurement")
    return scores


def _trace(run):
    cfg = json_file(run / "run_config.json", {})
    bank = json_file(run / "questions.json", {})
    status = json_file(run / "status.json", {})
    questions = bank.get("rows", [])
    if status.get("state") not in ("completed", "stopped") or cfg.get("objective") != "sft":
        raise ValueError("Select a finished supervised run")
    if not bank.get("id") or not 1 <= len(questions) <= 256:
        raise ValueError("Missing question bank")
    if any(q.get("overlap") is not False for q in questions):
        raise ValueError("Question bank overlaps training. Use separate validation questions.")
    if cfg.get("warmstart_from"):
        raise ValueError("Use a fresh run. The frozen baseline omits warm-start adapter weights.")
    updates = []
    scores = {}
    total = 0
    with (run / "events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            step = event.get("step")
            if event.get("event") == "train_step":
                keys = event.get("row_ids")
                if (
                    not isinstance(keys, list)
                    or not keys
                    or not all(
                        isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key) for key in keys
                    )
                ):
                    raise ValueError("Missing training row IDs. Select a run with row tracking.")
                if step != len(updates) + 1 or not scores:
                    raise ValueError("Incomplete or repeated updates. Select a contiguous run.")
                total += len(keys)
                if total > 250_000:
                    raise ValueError("Attribution supports up to 250,000 sampled examples per run")
                lr = event.get("lora_lr", event.get("lr"))
                if type(lr) not in (int, float) or not math.isfinite(lr) or lr < 0:
                    raise ValueError("Missing learning-rate measurements")
                if not cfg.get("train_full_suffix") and step <= cfg.get("freeze_lora_steps", 0):
                    lr = 0
                updates.append((lr, keys))
            elif event.get("event") == "validation":
                if len(scores) >= 10001:
                    raise ValueError("Attribution supports up to 10,001 validation measurements")
                if step != len(updates) or step in scores:
                    raise ValueError("Missing or repeated updates between validation records")
                scores[step] = _validation(event, len(questions))
    if len(scores) < 2 or status.get("step") != len(updates):
        raise ValueError("Need a frozen baseline and a later validation with recorded updates")
    return dict(config=cfg, bank=bank, run=run, updates=updates, scores=scores)


def _intervals(trace):
    # A validation measures the combined effect of all updates since the prior one.
    # Keep a mixed window together even when one example occurred more often.
    groups = defaultdict(list)
    steps = list(trace["scores"])
    for a, b in zip(steps, steps[1:]):
        exposures = Counter(key for lr, ids in trace["updates"][a:b] if lr > 0 for key in ids)
        if exposures:
            groups[tuple(sorted(exposures.items()))].append((a, b))
    if not groups:
        raise ValueError("No measured interval contains an update with a positive learning rate")
    return groups


def _rank(groups, scores, index):
    candidates = []
    for examples, intervals in groups.items():
        changes = [scores[b][index]["nll"] - scores[a][index]["nll"] for a, b in intervals]
        gains = losses = 0
        for a, b in intervals:
            start, end = scores[a][index]["exact"], scores[b][index]["exact"]
            gains += end and not start
            losses += start and not end
        # Surface most-exposed examples first so repeated rows are never hidden behind hex order.
        top_examples = sorted(examples, key=lambda pair: (-pair[1], pair[0]))[:12]
        candidates.append(
            dict(
                delta=math.fsum(changes) / len(changes),
                better=sum(d < 0 for d in changes),
                worse=sum(d > 0 for d in changes),
                intervals=len(changes),
                steps=intervals[:8],
                gains=gains,
                losses=losses,
                examples=top_examples,
                unique=len(examples),
            )
        )
    ordered = sorted(candidates, key=lambda g: g["delta"])
    return dict(
        improved=[g for g in ordered if g["delta"] < 0][:5],
        regressed=[g for g in reversed(ordered) if g["delta"] > 0][:5],
        unchanged=sum(x["delta"] == 0 for x in ordered),
    )


def _marginal_examples(trace):
    """Compute exposure-share-weighted marginal NLL delta & exact-match flips per individual training row."""
    scores = trace["scores"]
    steps = list(scores)
    n_q = len(trace["bank"]["rows"])
    per_row = defaultdict(
        lambda: dict(
            exposures=0,
            intervals=0,
            weighted_delta=0.0,
            better_intervals=0,
            worse_intervals=0,
            exact_gains=0,
            exact_losses=0,
        )
    )
    for a, b in zip(steps, steps[1:]):
        counts = Counter(key for lr, ids in trace["updates"][a:b] if lr > 0 for key in ids)
        if not counts:
            continue
        total_exp = sum(counts.values())
        mean_nll_delta = (
            math.fsum(scores[b][i]["nll"] - scores[a][i]["nll"] for i in range(n_q)) / n_q
        )
        interval_gains = sum(
            scores[b][i]["exact"] and not scores[a][i]["exact"] for i in range(n_q)
        )
        interval_losses = sum(
            scores[a][i]["exact"] and not scores[b][i]["exact"] for i in range(n_q)
        )
        for key, cnt in counts.items():
            share = cnt / total_exp
            rec = per_row[key]
            rec["exposures"] += cnt
            rec["intervals"] += 1
            rec["weighted_delta"] += share * mean_nll_delta
            rec["better_intervals"] += int(mean_nll_delta < 0)
            rec["worse_intervals"] += int(mean_nll_delta > 0)
            rec["exact_gains"] += interval_gains
            rec["exact_losses"] += interval_losses

    entries = [
        dict(
            key=key,
            exposures=rec["exposures"],
            intervals=rec["intervals"],
            marginal_nll_delta=round(rec["weighted_delta"], 6),
            mean_interval_delta=round(rec["weighted_delta"] / max(1, rec["intervals"]), 6),
            better_intervals=rec["better_intervals"],
            worse_intervals=rec["worse_intervals"],
            exact_gains=rec["exact_gains"],
            exact_losses=rec["exact_losses"],
        )
        for key, rec in per_row.items()
    ]
    helpful = sorted(
        (e for e in entries if e["marginal_nll_delta"] < 0),
        key=lambda e: (e["marginal_nll_delta"], -e["exposures"], e["key"]),
    )[:10]
    harmful = sorted(
        (e for e in entries if e["marginal_nll_delta"] > 0),
        key=lambda e: (-e["marginal_nll_delta"], -e["exposures"], e["key"]),
    )[:10]
    return dict(helpful=helpful, harmful=harmful, unique_rows=len(entries))


def _match(a, b):
    """Demand the same optimization setup and one substitution in observed draws."""
    if a["bank"]["id"] != b["bank"]["id"] or a["run"] == b["run"]:
        raise ValueError("Choose two different runs with the same question bank")
    ignored = {"data", "val_data", "output_dir", "tracker", "save_total_limit", "save_every_steps"}

    def settings(cfg):
        return {k: v for k, v in cfg.items() if k not in ignored}

    if settings(a["config"]) != settings(b["config"]):
        raise ValueError("Match settings including model, seed, optimizer, adapter and cache")
    steps = list(a["scores"])
    if (
        steps != list(b["scores"])
        or steps[-1] != len(a["updates"])
        or steps[-1] != len(b["updates"])
    ):
        raise ValueError("Match update counts and validation steps, including the final update")
    if a["scores"][0] != b["scores"][0]:
        raise ValueError("Frozen measurements differ. Check the base model and validation bank.")
    changes = Counter()
    for (lr_a, left), (lr_b, right) in zip(a["updates"], b["updates"]):
        if lr_a != lr_b or len(left) != len(right) or (not lr_a and left != right):
            raise ValueError("Learning rates, frozen draws or batch sizes differ")
        changes.update((x, y) for x, y in zip(left, right) if x != y and lr_a > 0)
    if len(changes) != 1:
        raise ValueError(
            "Need exactly one repeated or single row substitution with all other draws in the same order"
        )
    (old, new), count = next(iter(changes.items()))
    return dict(old=old, new=new, count=count, run=b["run"].name, scores=b["scores"][steps[-1]])


def _previews(supervisor, trace, wanted):
    run = trace["run"]
    sidecar = run / "attribution.json"
    bank = trace["bank"]
    data = (supervisor.workspace_dir / Path(trace["config"]["data"]).expanduser()).resolve()
    rows = {}
    if sidecar.resolve() == sidecar and sidecar.is_file():
        index = json_file(sidecar, {})
        if index.get("bank") != bank["id"] or len(index.get("rows", [])) != bank["train_count"]:
            raise ValueError("Training preview index no longer matches the question bank")
        version = next(
            (
                v["version"]
                for v in datasets.library(supervisor.workspace_dir)
                if Path(v["paths"]["train"]).resolve() == data
            ),
            None,
        )
        for item in index["rows"]:
            key = item["key"]
            if key not in wanted:
                continue
            record = rows.setdefault(
                key, dict(prompt=item["prompt"], answer=item["answer"], ids=[])
            )
            if len(record["ids"]) < 10:
                record["ids"].append(item["id"])
            m = re.fullmatch(r"row_(\d+)", item["id"])
            if version and m and "index" not in record:
                record.update(version=version, index=int(m[1]))
    elif (
        data.parent.parent == (supervisor.runs_root / ".experiments").resolve()
        and data.resolve() == data
        and re.fullmatch(r"draw-\d+\.jsonl", data.name)
    ):
        # Experiments predating the preview index retain a checksummed row-key list.
        keys = data.with_suffix(".jsonl.keys")
        plan = json_file(data.parent / "plan.json", {})
        if keys.resolve() != keys or not keys.is_file() or not data.is_file():
            return rows
        raw, ids = data.read_text(), keys.read_text()
        if any(
            datasets.digest(text) != plan.get("files", {}).get(p.name)
            for p, text in [(data, raw), (keys, ids)]
        ):
            raise ValueError("Experiment draw changed since planning")
        for i, (key, line) in enumerate(zip(json.loads(ids), raw.strip().split("\n"), strict=True)):
            if key in wanted:
                prompt_preview = line[:320]
                answer_preview = ""
                try:
                    parsed = json.loads(line)
                    p_txt, a_txt, _ = _extract_sft_pair(parsed)
                    prompt_preview = p_txt[:320]
                    answer_preview = a_txt[:320]
                except (ValueError, TypeError):
                    pass
                rows[key] = dict(prompt=prompt_preview, answer=answer_preview, ids=[f"row_{i}"])
    return rows


def handle(supervisor, action, body):
    if action != "analyze":
        raise ValueError("Unknown attribution action")
    trace = _trace(supervisor.studio_run(body["run"]))
    groups = _intervals(trace)
    scores = trace["scores"]
    end = max(scores)
    items = []
    wanted = set()
    for i, question in enumerate(trace["bank"]["rows"]):
        ranked = _rank(groups, scores, i)
        items.append(dict(question=question, start=scores[0][i], end=scores[end][i], **ranked))
        for g in ranked["improved"] + ranked["regressed"]:
            wanted.update(k for k, _ in g["examples"])
    example_ranking = _marginal_examples(trace)
    for bucket in (example_ranking["helpful"], example_ranking["harmful"]):
        wanted.update(e["key"] for e in bucket)
    swap = None
    if body.get("peer"):
        peer = _trace(supervisor.studio_run(body["peer"]))
        swap = _match(trace, peer)
        wanted.add(swap["old"])
        swap["example"] = _previews(supervisor, peer, {swap["new"]}).get(swap["new"])

    recommendations = []
    regressed_q = [idx for idx, it in enumerate(items) if it["end"]["nll"] > it["start"]["nll"]]
    lost_exact_q = [
        idx for idx, it in enumerate(items) if it["start"]["exact"] and not it["end"]["exact"]
    ]
    if example_ranking["harmful"]:
        top_bad = example_ranking["harmful"][0]
        recommendations.append(
            dict(
                action="inspect_harmful_training_row",
                key=top_bad["key"],
                reason=(
                    f"Row {top_bad['key'][:12]} had +{top_bad['marginal_nll_delta']:.4f} marginal NLL "
                    f"across {top_bad['exposures']} exposure(s); inspect or replace and verify with --peer."
                ),
            )
        )
    if lost_exact_q:
        recommendations.append(
            dict(
                action="repair_regressed_questions",
                questions=lost_exact_q,
                reason=f"{len(lost_exact_q)} validation question(s) lost exact match between step 0 and step {end}.",
            )
        )
    elif regressed_q and len(regressed_q) > len(items) // 2:
        recommendations.append(
            dict(
                action="reduce_lr_or_steps",
                questions=regressed_q,
                reason=f"{len(regressed_q)}/{len(items)} validation questions increased NLL by step {end}.",
            )
        )

    return dict(
        items=items,
        groups=len(groups),
        intervals=sum(map(len, groups.values())),
        last=end,
        unscored=len(trace["updates"]) - end,
        example_ranking=example_ranking,
        recommendations=recommendations,
        previews=_previews(supervisor, trace, wanted),
        swap=swap,
    )


def _cmd_attribution(args):
    from .supervisor import JobSupervisor

    try:
        ws = Path(args.workspace).expanduser().resolve(strict=True)
        sup = JobSupervisor(ws)
        body = dict(run=str(Path(args.run_dir).expanduser()))
        if args.peer:
            body["peer"] = str(Path(args.peer).expanduser())
        res = handle(sup, "analyze", body)
        if args.question is not None:
            if not 0 <= args.question < len(res["items"]):
                raise ValueError(f"--question index must be in 0..{len(res['items']) - 1}")
            res["items"] = [res["items"][args.question]]
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


def add_commands(sub):
    p = sub.add_parser(
        "attribution",
        help="Analyze recorded training updates to identify helpful and harmful training examples (JSON)",
    )
    p.add_argument("run_dir", help="Completed or stopped SFT run directory")
    p.add_argument("--peer", help="Optional matched single-row-substitution run directory")
    p.add_argument("--workspace", default=".", help="Workspace root containing runs/ and datasets/")
    p.add_argument("--question", type=int, default=None, help="Filter output to one 0-based question index")
    p.set_defaults(func=_cmd_attribution)
