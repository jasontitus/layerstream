"""Retrospective evidence from recorded SFT or DPO updates. No model or tokenizer is loaded."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import datasets
from .data import _extract_sft_pair
from .telemetry import json_file


_METRICS = ("nll", "code_head_nll", "code_top1_miss", "dpo_margin", "exec_pass")
_HIGHER_IS_BETTER = {"dpo_margin", "exec_pass"}


def _validation(event, questions):
    scores = event.get("questions")
    if not isinstance(scores, list) or len(scores) != len(questions):
        raise ValueError("Validation is missing per-question scores")
    for i, score in enumerate(scores):
        if not isinstance(score, dict) or type(score.get("infra_error", False)) is not bool:
            raise ValueError("Invalid question measurement")
        local = questions[i]
        if score.get("pair_id") != local.get("pair_id"):
            raise ValueError("DPO validation pair IDs do not match the question bank")
        if "example_id" in score and "example_id" in local and score["example_id"] != local["example_id"]:
            raise ValueError("Validation example IDs do not match the question bank")
        if score.get("infra_error"):
            continue
        if type(score.get("exact")) is not bool:
            raise ValueError("Invalid question measurement")
        for metric in _METRICS:
            value = score.get(metric)
            if value is None or (metric == "exec_pass" and type(value) is bool):
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid question measurement for {metric}")
    return scores


def _delta(start, end, metric):
    """Positive means worse. A missing endpoint isn't evidence of no change."""
    if start.get("infra_error") or end.get("infra_error"):
        return None
    left, right = start.get(metric), end.get(metric)
    if left is None or right is None:
        return None
    return left - right if metric in _HIGHER_IS_BETTER else right - left


def _changes(before, after, metric):
    return [
        (i, delta)
        for i, (left, right) in enumerate(zip(before, after, strict=True))
        if (delta := _delta(left, right, metric)) is not None
    ]


def _trace_events(stream, cfg, bank, expected=None):
    """Bind the journal to its bank, not just to the latest run configuration."""
    kind = "warmstart" if cfg.get("warmstart_from") else "frozen"
    policy = bank.get("baseline_policy_id")
    if (
        bank.get("baseline_kind", "frozen") != kind
        or (kind == "warmstart" and not policy)
        or (expected is not None and expected["baseline_kind"] != kind)
        or any(bank.get("baseline_" + k, cfg.get(k)) != cfg.get(k) for k in ("model", "warmstart_from"))
    ):
        raise ValueError(f"Inconsistent {kind} baseline provenance in the question bank")
    seen_baseline = False
    for line in stream:
        event = json.loads(line)
        name = event.get("event")
        if name not in ("validation", "train_step", "resumed_checkpoint"):
            continue
        # A legacy frozen run may acquire its first policy fingerprint at
        # migration. Never backdate this evidence or allow a subsequent change.
        if name == "resumed_checkpoint" and seen_baseline and policy is None:
            policy = event.get("baseline_policy_id")
        if event.get("baseline_kind", "frozen" if policy is None else None) != kind:
            raise ValueError(f"Historical event must record baseline_kind={kind}")
        if (
            event.get("baseline_policy_id") != policy
            or (policy is not None and (not isinstance(policy, str) or not policy))
            or (expected is not None and policy is not None and expected["baseline_policy_id"] != policy)
        ):
            raise ValueError(f"Inconsistent {kind} baseline policy identity in historical events")
        if name == "validation" and event.get("step") == 0:
            frozen, warmstart = kind == "frozen", kind == "warmstart"
            if (
                seen_baseline or event.get("stock_t1", frozen) is not frozen
                or event.get("adapter_enabled", warmstart) is not warmstart
            ):
                raise ValueError(f"Step-0 validation contradicts the {kind} baseline")
            seen_baseline = True
        if not seen_baseline:
            raise ValueError("Missing step-0 baseline before recorded updates")
        yield event
    if not seen_baseline:
        raise ValueError("Missing step-0 baseline")


def validate_resume_trace(root, saved, *, proposed=None, rows=None, freeze_lora_steps=None, committed_step=None):
    """Check the journal against the checkpoint even for runs without a question bank."""
    path = root / "questions.json"
    bank = None
    if saved["objective"] in ("sft", "dpo"):
        if path.is_file():
            bank = json.loads(path.read_text())
        elif proposed is not None and saved.get("encoding_version") != 1:
            raise ValueError("Missing historical validation question bank")
    if bank is not None and rows is not None:
        questions = bank["rows"]
        if proposed is None or len(questions) != len(proposed["rows"]):
            raise ValueError("Validation question bank dimensions changed")
        if "version" not in bank:
            matched = datasets.matches_question_bank(bank, rows[:32])
        else:
            matched = (bank["version"] == proposed["version"] and bank["id"] == proposed["id"]
                       and [q["id"] for q in questions] == [q["id"] for q in proposed["rows"]])
        if not matched or any(a.get("overlap") is not b["overlap"]
                              for a, b in zip(questions, proposed["rows"], strict=True)):
            raise ValueError("Validation question bank identities or training overlap changed")
    cfg = json.loads((root / "run_config.json").read_text())
    with (root / "events.jsonl").open() as stream:
        events = _trace_events(stream, cfg, bank, saved) if bank is not None else map(json.loads, stream)
        for event in events:
            if event.get("event") == "train_step":
                if committed_step is not None and event["step"] > committed_step:
                    raise ValueError("events.jsonl contains training steps beyond the selected checkpoint")
                if ("eligible_update" not in event and freeze_lora_steps is not None
                        and freeze_lora_steps != cfg.get("freeze_lora_steps", 0)):
                    raise ValueError("Cannot change freeze_lora_steps without historical update eligibility")
            elif bank is not None and event.get("event") == "validation":
                _validation(event, bank["rows"])


def _trace(run):
    cfg = json_file(run / "run_config.json", {})
    bank = json_file(run / "questions.json", {})
    status = json_file(run / "status.json", {})
    questions = bank.get("rows", [])
    if status.get("state") not in ("completed", "stopped") or cfg.get("objective") not in ("sft", "dpo"):
        raise ValueError("Select a finished SFT or DPO run")
    if not bank.get("id") or not 1 <= len(questions) <= 256:
        raise ValueError("Missing question bank")
    if any(q.get("overlap") is not False for q in questions):
        raise ValueError("Question bank overlaps training. Use separate validation questions.")
    dpo = cfg["objective"] == "dpo"
    if dpo:
        pair_ids = [q.get("pair_id") for q in questions]
        validation_keys = {q.get("id") for q in questions}
        if (
            not all(pair_ids) or len(set(pair_ids)) != len(questions)
            or not all(validation_keys) or len(validation_keys) != len(questions)
        ):
            raise ValueError("Need complete DPO validation pairs with distinct IDs")
    baseline_kind = "warmstart" if cfg.get("warmstart_from") else "frozen"
    baseline_policy_id = bank.get("baseline_policy_id")
    updates = []
    scores = {}
    total = 0
    with (run / "events.jsonl").open() as stream:
        for event in _trace_events(stream, cfg, bank):
            step = event.get("step")
            if event.get("event") == "resumed_checkpoint":
                baseline_policy_id = event.get("baseline_policy_id")
            elif event.get("event") == "train_step":
                keys = event.get("pair_keys" if dpo else "row_ids")
                if (
                    not isinstance(keys, list)
                    or not keys
                    or not all(
                        isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key) for key in keys
                    )
                ):
                    if dpo:
                        raise ValueError("Missing training pair_keys. Select a DPO run with pair tracking.")
                    raise ValueError("Missing training row IDs. Select a run with row tracking.")
                if dpo:
                    if "row_ids" in event and (
                        not isinstance(event["row_ids"], list) or len(event["row_ids"]) != 2 * len(keys)
                    ):
                        raise ValueError("Incomplete DPO pair exposures")
                    if not validation_keys.isdisjoint(keys):
                        raise ValueError("Question bank overlaps training. Use separate validation pairs.")
                if step != len(updates) + 1 or not scores:
                    raise ValueError("Incomplete or repeated updates. Select a contiguous run.")
                total += len(keys)
                if total > 250_000:
                    raise ValueError("Attribution supports up to 250,000 sampled examples per run")
                lr = event.get("lora_lr", event.get("lr"))
                if type(lr) not in (int, float) or not math.isfinite(lr) or lr < 0:
                    raise ValueError("Missing learning-rate measurements")
                eligible = event.get("eligible_update", bool(cfg.get("train_full_suffix"))
                                     or step > cfg.get("freeze_lora_steps", 0))
                if type(eligible) is not bool:
                    raise ValueError("Invalid recorded update eligibility")
                if not eligible:
                    lr = 0
                updates.append((lr, keys))
            elif event.get("event") == "validation":
                if len(scores) >= 10001:
                    raise ValueError("Attribution supports up to 10,001 validation measurements")
                if step != len(updates) or step in scores:
                    raise ValueError("Missing or repeated updates between validation records")
                scores[step] = _validation(event, questions)
    if len(scores) < 2 or status.get("step") != len(updates):
        raise ValueError("Need a step-0 baseline and a later validation with recorded updates")
    return dict(config=cfg, bank=bank, run=run, updates=updates, scores=scores,
                baseline_kind=baseline_kind, baseline_policy_id=baseline_policy_id)


def _intervals(trace, metric="nll"):
    # Keep mixed windows together. Execution measurements can be sparser than
    # validation: include *all* intervening updates between two verifier calls.
    groups = defaultdict(list)
    scores = trace["scores"]
    updates = trace["updates"]
    if not any(updates[i][0] > 0 for i in range(max(scores))):
        raise ValueError("No measured interval contains an update with a positive learning rate")
    previous = {}
    for b, questions in scores.items():
        # Only questions with the same two consecutive observations belong
        # together. A third question may have measurements inside this window.
        windows = defaultdict(dict)
        for i, right in enumerate(questions):
            if right.get("infra_error") or right.get(metric) is None:
                if metric != "exec_pass":
                    previous.pop(i, None)  # Preserve adjacent-validation NLL accounting.
                continue
            if i in previous:
                a = previous[i]
                windows[a][i] = _delta(scores[a][i], right, metric)
            previous[i] = b
        for a, matched in windows.items():
            exposures = Counter(key for i in range(a, b) if updates[i][0] > 0 for key in updates[i][1])
            if exposures:
                groups[tuple(sorted(exposures.items()))].append((a, b, matched))
    return groups


def _rank(groups, scores, index):
    candidates = []
    for examples, intervals in groups.items():
        changes = []
        matched = []
        gains = losses = 0
        for a, b, deltas in intervals:
            if index not in deltas:
                continue
            left, right = scores[a][index], scores[b][index]
            changes.append(deltas[index])
            if len(matched) < 8:
                matched.append((a, b))
            start, end = left["exact"], right["exact"]
            gains += end and not start
            losses += start and not end
        if not changes:
            continue
        # Surface most-exposed examples first so repeated rows are never hidden behind hex order.
        top_examples = sorted(examples, key=lambda pair: (-pair[1], pair[0]))[:12]
        candidates.append(
            dict(
                delta=math.fsum(changes) / len(changes),
                better=sum(d < 0 for d in changes),
                worse=sum(d > 0 for d in changes),
                intervals=len(changes),
                steps=matched,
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


def _marginals(scores, groups, metric, *, wanted=None):
    """Sum interval means weighted by share of that interval's positive-LR draws."""
    per_row = defaultdict(
        lambda: dict(
            exposures=0,
            intervals=0,
            matched_questions=0,
            marginal_metric_delta=0.0,
            better_intervals=0,
            worse_intervals=0,
            exact_gains=0,
            exact_losses=0,
        )
    )
    for examples, intervals in groups.items():
        total_exp = sum(count for _, count in examples)
        if wanted is not None:
            examples = [(key, count) for key, count in examples if key in wanted]
            if not examples:
                continue
        for a, b, matched in intervals:
            before, after = scores[a], scores[b]
            mean = math.fsum(matched.values()) / len(matched)
            gains = sum(after[i]["exact"] and not before[i]["exact"] for i in matched)
            losses = sum(before[i]["exact"] and not after[i]["exact"] for i in matched)
            for key, count in examples:
                rec = per_row[key]
                if metric != "exec_pass":
                    rec["exposures"] += count
                rec["intervals"] += 1
                rec["matched_questions"] += len(matched)
                rec["marginal_metric_delta"] += (count / total_exp) * mean
                rec["better_intervals"] += mean < 0
                rec["worse_intervals"] += mean > 0
                rec["exact_gains"] += gains
                rec["exact_losses"] += losses
    return per_row


def _marginal_examples(trace, metric="nll", *, groups=None):
    if groups is None:
        groups = _intervals(trace, metric)
    scores = trace["scores"]
    rows = _marginals(scores, groups, metric)
    if metric == "exec_pass":
        # Overlapping question windows can charge the same draw in two
        # interval means, but the reported exposure count is physical draws.
        covered = 0
        for a, b in sorted((a, b) for intervals in groups.values() for a, b, _ in intervals):
            for step in range(max(a, covered), b):
                lr, keys = trace["updates"][step]
                if lr > 0:
                    for key in keys:
                        rows[key]["exposures"] += 1
            covered = max(covered, b)
    for key, rec in rows.items():
        rec["key"] = key
    helpful = sorted(
        (e for e in rows.values() if e["marginal_metric_delta"] < 0),
        key=lambda e: (e["marginal_metric_delta"], -e["exposures"], e["key"]),
    )[:10]
    harmful = sorted(
        (e for e in rows.values() if e["marginal_metric_delta"] > 0),
        key=lambda e: (-e["marginal_metric_delta"], -e["exposures"], e["key"]),
    )[:10]
    # Legacy NLL uses its own matched questions and windows, even when the
    # selected metric is sparse. Round only for display, after ranking.
    ranked = helpful + harmful
    nll = rows
    if metric != "nll" and ranked:
        wanted = {r["key"] for r in ranked}
        nll = _marginals(scores, _intervals(trace), "nll", wanted=wanted)
    for rec in ranked:
        key = rec["key"]
        rec["marginal_nll_delta"] = round(nll[key]["marginal_metric_delta"], 6) if key in nll else None
        rec["mean_interval_delta"] = round(rec["marginal_metric_delta"] / rec["intervals"], 6)
    return dict(metric=metric, helpful=helpful, harmful=harmful, unique_rows=len(rows))


def _match(a, b, metric="nll"):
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
    if a["baseline_policy_id"] != b["baseline_policy_id"]:
        raise ValueError("Step-0 baseline policy identities differ")

    def baseline(trace):
        for local, score in zip(trace["bank"]["rows"], trace["scores"][0], strict=True):
            for key in ("pair_id", "example_id"):
                if key in score and score[key] != local.get(key):
                    raise ValueError(f"Validation {key} does not match its local question bank")
            yield local["id"], {k: v for k, v in score.items() if k not in ("example_id", "pair_id")}

    if list(baseline(a)) != list(baseline(b)):
        raise ValueError("Step-0 measurements differ. Check the initial policy and validation bank.")
    changes = Counter()
    for (lr_a, left), (lr_b, right) in zip(a["updates"], b["updates"]):
        if lr_a != lr_b or len(left) != len(right) or (not lr_a and left != right):
            raise ValueError("Learning rates, frozen draws or batch sizes differ")
        changes.update((x, y) for x, y in zip(left, right) if x != y and lr_a > 0)
    if len(changes) != 1:
        raise ValueError(
            "Need exactly one repeated or single row or pair substitution with all other draws in the same order"
        )
    (old, new), count = next(iter(changes.items()))
    final = b["scores"][steps[-1]]
    matched = _changes(a["scores"][steps[-1]], final, metric)
    return dict(
        old=old, new=new, count=count, run=b["run"].name, scores=final, metric=metric,
        matched_questions=len(matched),
        delta=math.fsum(d for _, d in matched) / len(matched) if matched else None,
        deltas=dict(matched),
    )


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
            if "rejected" in item:
                record["rejected"] = item["rejected"]
            m = re.fullmatch(r"(?:row|row_pair)_(\d+)", item["id"])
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
    metric = body.get("metric", "nll")
    if metric not in _METRICS:
        raise ValueError(f"Unknown attribution metric: {metric}")
    trace = _trace(supervisor.studio_run(body["run"]))
    groups = _intervals(trace, metric)
    scores = trace["scores"]
    end = max(scores)
    items = []
    wanted = set()
    for i, question in enumerate(trace["bank"]["rows"]):
        ranked = _rank(groups, scores, i)
        start, last = scores[0][i], scores[end][i]
        items.append(dict(question=question, start=start, end=last, delta=_delta(start, last, metric), **ranked))
        for g in ranked["improved"] + ranked["regressed"]:
            wanted.update(k for k, _ in g["examples"])
    example_ranking = _marginal_examples(trace, metric, groups=groups)
    for bucket in (example_ranking["helpful"], example_ranking["harmful"]):
        wanted.update(e["key"] for e in bucket)
    swap = None
    if body.get("peer"):
        peer = _trace(supervisor.studio_run(body["peer"]))
        swap = _match(trace, peer, metric)
        wanted.add(swap["old"])
        swap["example"] = _previews(supervisor, peer, {swap["new"]}).get(swap["new"])

    recommendations = []
    matched = [idx for idx, it in enumerate(items) if it["delta"] is not None]
    regressed_q = [i for i in matched if items[i]["delta"] > 0]
    lost_exact_q = [
        i for i in matched if items[i]["start"]["exact"] and not items[i]["end"]["exact"]
    ]
    unit = "pair" if trace["config"]["objective"] == "dpo" else "row"
    if example_ranking["harmful"]:
        top_bad = example_ranking["harmful"][0]
        recommendations.append(
            dict(
                action=f"inspect_harmful_training_{unit}",
                key=top_bad["key"],
                metric=metric,
                reason=(
                    f"{unit.title()} {top_bad['key'][:12]} was associated with a "
                    f"{top_bad['marginal_metric_delta']:.6g} worsening in {metric} "
                    f"across {top_bad['exposures']} exposure(s); inspect or replace and verify with --peer."
                ),
            )
        )
    if metric == "nll" and lost_exact_q:
        recommendations.append(
            dict(
                action="repair_regressed_questions",
                questions=lost_exact_q,
                reason=f"{len(lost_exact_q)} validation question(s) lost exact match between step 0 and step {end}.",
            )
        )
    elif len(regressed_q) > len(matched) // 2:
        recommendations.append(
            dict(
                action="reduce_lr_or_steps",
                questions=regressed_q,
                metric=metric,
                reason=f"{len(regressed_q)}/{len(matched)} matched validation questions worsened on {metric} by step {end}.",
            )
        )

    return dict(
        metric=metric,
        higher_is_better=metric in _HIGHER_IS_BETTER,
        delta_convention="positive is worse; marginal deltas sum exposure-share-weighted means over matched questions",
        baseline_kind=trace["baseline_kind"],
        baseline_policy_id=trace["baseline_policy_id"],
        unit=unit,
        matched_questions=len(matched),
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
        body = dict(run=str(Path(args.run_dir).expanduser()), metric=args.metric)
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
    p.add_argument("run_dir", help="Completed or stopped SFT or DPO run directory")
    p.add_argument("--peer", help="Optional matched single-row or single-pair substitution run directory")
    p.add_argument("--metric", choices=_METRICS, default="nll", help="Recorded metric; positive deltas mean worse")
    p.add_argument("--workspace", default=".", help="Workspace root containing runs/ and datasets/")
    p.add_argument("--question", type=int, default=None, help="Filter output to one 0-based question index")
    p.set_defaults(func=_cmd_attribution)
