"""Retrospective evidence from recorded SFT updates. No model or tokenizer is loaded."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import datasets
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
    if not bank.get("id") or not 1 <= len(questions) <= 32:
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
        candidates.append(
            dict(
                delta=math.fsum(changes) / len(changes),
                better=sum(d < 0 for d in changes),
                worse=sum(d > 0 for d in changes),
                intervals=len(changes),
                steps=intervals[:8],
                gains=gains,
                losses=losses,
                examples=list(examples[:12]),
                unique=len(examples),
            )
        )
    ordered = sorted(candidates, key=lambda g: g["delta"])
    return dict(
        improved=[g for g in ordered if g["delta"] < 0][:5],
        regressed=[g for g in reversed(ordered) if g["delta"] > 0][:5],
        unchanged=sum(x["delta"] == 0 for x in ordered),
    )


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
    data = supervisor.workspace_dir / Path(trace["config"]["data"]).expanduser()
    rows = {}
    if sidecar.resolve() == sidecar and sidecar.is_file():
        index = json_file(sidecar, {})
        if index.get("bank") != bank["id"] or len(index.get("rows", [])) != bank["train_count"]:
            raise ValueError("Training preview index no longer matches the question bank")
        version = next(
            (
                v["version"]
                for v in datasets.library(supervisor.workspace_dir)
                if v["paths"]["train"] == str(data)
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
        data.parent.parent == supervisor.runs_root / ".experiments"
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
                rows[key] = dict(prompt=line[:320], answer="", ids=[f"row_{i}"])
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
    swap = None
    if body.get("peer"):
        peer = _trace(supervisor.studio_run(body["peer"]))
        swap = _match(trace, peer)
        wanted.add(swap["old"])
        swap["example"] = _previews(supervisor, peer, {swap["new"]}).get(swap["new"])
    return dict(
        items=items,
        groups=len(groups),
        intervals=sum(map(len, groups.values())),
        last=end,
        unscored=len(trace["updates"]) - end,
        previews=_previews(supervisor, trace, wanted),
        swap=swap,
    )
