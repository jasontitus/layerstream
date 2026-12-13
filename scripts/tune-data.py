"""Interactive, local DeepSeek data ablations. One JSON command per stdin line."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from layerstream.config import CacheConfig, RunConfig
from layerstream.deepseek_answers import check_bank, check_questions, model_stamp
from layerstream.deepseek_data import Encoder, prepare_dataset
from layerstream.deepseek_eval import checked_adapter, prefix_identity, row_key, sha
from layerstream.eval_guard import Contamination, Guard
from layerstream.livecodebench import grade_one, load, prompt
from layerstream.sushi_session import Session, command
from layerstream.use_cases import Scorecard, load_suite, measure, register_questions, rule_grade


def write(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, indent=2, ensure_ascii=False)


def emit(**result):
    print(json.dumps(result, ensure_ascii=False), flush=True)


def split_bank(rows, dev, hold):
    if not dev or not hold or len(set(dev + hold)) != len(dev + hold):
        raise ValueError("Select unique, disjoint development and final questions")
    by_id = {q["question_id"]: q for q in rows}
    if not set(dev + hold).issubset(by_id):
        raise ValueError("Unknown question ID in the evaluation split")
    return [by_id[i] for i in dev], [by_id[i] for i in hold]


def compare(base, trial):
    if base.keys() != trial.keys():
        raise ValueError("Incomplete comparison")
    wins, losses, pending, changed = [], [], [], []
    for key, b in base.items():
        t = trial[key]
        if t["ids"] != b["ids"]:
            changed.append(key)
        if "unfinished" in (b["grade"], t["grade"]):
            pending.append(key)
        elif t["grade"].startswith("passed") != b["grade"].startswith("passed"):
            (wins if t["grade"].startswith("passed") else losses).append(key)
    return dict(wins=wins, regressions=losses, incomplete=pending, changed=changed)


def feedback(results):
    failed = [
        k for k, v in results.items() if v["grade"].startswith("failed") or v["grade"] == "empty"
    ]
    incomplete = [k for k, v in results.items() if v["grade"] == "unfinished"]
    return dict(failed=failed, incomplete=incomplete, all_passed=not failed and not incomplete)


def read_job(line, root, trials, budget):
    job = json.loads(line)
    if not isinstance(job, dict):
        raise ValueError("Send a trial object or finish command")
    if set(job) == {"finish"} and isinstance(job["finish"], str) and job["finish"] in trials:
        return job
    if set(job) != {"name", "data", "why"} or len(trials) >= budget:
        raise ValueError(
            "Send name, data and why within the trial budget or finish a completed trial"
        )
    name = job["name"]
    if (
        not isinstance(name, str)
        or not re.fullmatch("[a-z][a-z0-9_-]{0,39}", name)
        or name == "base"
        or (root / name).exists()
        or (root / "pool" / name).exists()
    ):
        raise ValueError("Use a new short lowercase trial name")
    if not isinstance(job["why"], str) or not job["why"].strip():
        raise ValueError("Describe what the changed examples should teach")
    if (
        not isinstance(job["data"], list)
        or not job["data"]
        or not all(isinstance(x, str) and Path(x).is_file() for x in job["data"])
    ):
        raise ValueError("Supply a nonempty list of local JSONL files")
    return job


def train(cfg, folder):
    cfg.validate()
    cfg.save(folder / "config.json")
    with (folder / "trainer.log").open("x") as f:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "layerstream.cli",
                "train",
                "--config",
                str(folder / "config.json"),
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )


def import_cache(source, dest):
    # Copy receipts intact. Immutable local state files can share disk blocks.
    source = source.resolve(strict=True)
    record = json.loads((source / "deepseek_states.json").read_text())
    dest.mkdir()
    for key in record["states"]:
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("Invalid state key")
        rel = Path("states") / key / "state.safetensors"
        file = (source / rel).resolve(strict=True)
        if not file.is_relative_to(source):
            raise ValueError("State outside cache")
        (dest / rel).parent.mkdir(parents=True)
        try:
            (dest / rel).hardlink_to(file)
        except OSError:
            shutil.copyfile(file, dest / rel)
    write(dest / "deepseek_states.json", record)


def missing_rows(pool, ds, identity):
    known = {"train": set(), "validation": set()}
    for receipt in pool.glob("*/deepseek_states.json"):
        data = json.loads(receipt.read_text())
        if data["prefix"] != identity:
            raise ValueError("Frozen model fingerprint changed")
        for split in known:
            known[split].update(data[split])
    if known["train"] & known["validation"]:
        raise ValueError("A cached example changed split")
    for examples, other in [(ds.train, "validation"), (ds.val, "train")]:
        if any(row_key(ex) in known[other] for ex in examples):
            raise ValueError("Cannot reuse a row from the opposite split")
    return [i for i, ex in enumerate(ds.train) if row_key(ex) not in known["train"]], any(
        row_key(ex) not in known["validation"] for ex in ds.val
    )


def make_trial(args, root, encoder, bank, identity, trial, paths):
    folder = root / trial
    data = folder / "examples.jsonl"
    records = []
    for path in paths:
        records.extend(json.loads(s) for s in Path(path).read_text().splitlines() if s.strip())
    if not records:
        raise ValueError("Empty training set")
    if isinstance(bank, Guard):
        for i, record in enumerate(records, 1):
            bank.check(record, f"training row {i}")
    folder.mkdir()
    lines = [json.dumps(x, ensure_ascii=False) + "\n" for x in records]
    data.write_text("".join(lines))
    cfg = RunConfig(
        model=str(args.model),
        data=str(data),
        val_data=str(root / "validation.jsonl"),
        output_dir=str(folder / "run"),
        backend="mlx",
        target_memory_gb=24,
        boundary_layer=39,
        quant_mode="stq_175",
        lora_rank=4,
        lora_alpha=8,
        batch_size=1,
        steps=args.steps,
        learning_rate=args.lr,
        grad_accum_steps=args.accum,
        max_seq_len=args.seq,
        seed=args.seed,
        deepseek_group_size=8,
        deepseek_expert_cache_gb=4,
        deepseek_skip_prompt_experts=True,
        require_cache=True,
        cache=CacheConfig(cache_dir=str(root / "pool"), cache_dtype="bf16"),
    )
    write(folder / "screening.json", check_questions(cfg, bank))
    ds = prepare_dataset(
        cfg.data, encoder, val_data_path=cfg.val_data, max_seq_len=args.seq, seed=cfg.seed
    )
    if ds.dropped_overlong:
        raise ValueError("Overlong examples would silently change the trial. Increase --seq")
    write(
        folder / "rows.json",
        [
            dict(
                row=i + 1, key=row_key(ex), source_id=records[i].get("source_id"), tokens=ex.seq_len
            )
            for i, ex in enumerate(ds.train)
        ],
    )
    prep_start = time.monotonic()
    missing, val = missing_rows(root / "pool", ds, identity)
    if missing or val:
        if args.cached_only:
            raise ValueError("Uncached data in --cached-only mode")
        producer = folder / "prepare"
        producer.mkdir()
        subset = producer / "new.jsonl"
        subset.write_text("".join(lines[i] for i in (missing or [0])))
        create = RunConfig.from_dict(cfg.to_dict())
        create.require_cache = False
        create.cache_only = True
        create.data = str(subset)
        create.output_dir = str(root / "pool" / trial)
        emit(event="preparing", trial=trial, missing=len(missing), validation_rows=len(ds.val))
        train(create, producer)
    write(
        folder / "cache-stats.json",
        dict(
            rows=len(records),
            missing=len(missing),
            validation_missing=val,
            preparation_s=time.monotonic() - prep_start if missing or val else 0.0,
        ),
    )
    emit(
        event="training", trial=trial, rows=len(records), already_cached=len(records) - len(missing)
    )
    train(cfg, folder)
    run = Path(cfg.output_dir)
    check_bank(cfg, run, bank)
    adapter = run / "exported_adapters/deepseek"
    meta = checked_adapter(adapter, args.model, cfg)
    return dict(adapter=str(adapter), sha256=meta["adapter_sha256"]), Counter(
        row_key(ex) for ex in ds.train
    )


def question_input(encoder, q):
    prefix = "" if "rule" in q else "```python\n"
    query = q["question_content"] if "rule" in q else prompt(q)
    return encoder.encoder.ids(encoder.chat.prompt_text(query, thinking=False) + prefix), prefix


def evaluate(session, encoder, rows, limit, mode, adapter, grades, final=False):
    results = {}
    for slot, q in enumerate(rows):
        label = q["question_id"]
        ids, prefix = question_input(encoder, q)
        ans = session.ask(mode, ids, limit, adapter, slot if not final else 0)
        if mode == "record":
            control = session.ask("verify", ids, limit, adapter, slot)
            ans["control_s"] = control["wall"]
            if (
                control["ids"] != ans["ids"]
                or control["stop"] != ans["stop"]
                or control["accepted"] != len(ans["ids"])
                or control["fallback"]
            ):
                raise RuntimeError("Base replay mismatch")
        ans["text"] = prefix + ans["text"]
        key = (final, label, ans["text"], ans["stop"])
        grade_start = time.monotonic()
        ans["grade_reused"] = key in grades
        if key not in grades:
            grades[key] = (
                rule_grade(ans, q["rule"])
                if "rule" in q
                else grade_one(
                    q,
                    dict(text=ans["text"], finish_reason="stop" if ans["stop"] else "length"),
                    public_only=not final,
                )
            )
        ans["grade_s"] = time.monotonic() - grade_start
        ans["grade"] = grades[key]
        results[label] = ans
        if final:
            continue
        emit(
            event="answer",
            question=label,
            grade=ans["grade"],
            steps=len(ans["ids"]),
            accepted=ans["accepted"],
            seconds=round(ans["wall"], 3),
        )
    return results


def timings(results):
    rows = list(results.values())
    return dict(
        generation_s=sum(a["wall"] for a in rows),
        control_s=sum(a.get("control_s", 0) for a in rows),
        grading_s=sum(a["grade_s"] for a in rows),
        grades_reused=sum(a["grade_reused"] for a in rows),
        tokens=sum(len(a["ids"]) for a in rows),
        accepted=sum(a["accepted"] for a in rows),
        fallbacks=sum(bool(a["fallback"]) for a in rows),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "binary", "validation", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    sources = ap.add_mutually_exclusive_group()
    sources.add_argument("--bank", type=Path, default=Path("runs/livecodebench-v6/test6.jsonl"))
    ap.add_argument("--cache", action="append", type=Path, default=[])
    ap.add_argument("--dev", nargs="+", default=[])
    ap.add_argument("--holdout", nargs="+", default=[])
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--budget", type=int, default=28)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--max-trials", type=int, default=6)
    ap.add_argument("--cached-only", action="store_true")
    sources.add_argument(
        "--suite", type=Path, help="Use a local use-case JSONL instead of LiveCodeBench"
    )
    ap.add_argument(
        "--protect-answers",
        type=Path,
        action="append",
        default=[],
        help="Previous base.json or answers.json",
    )
    ap.add_argument(
        "--previous",
        type=Path,
        action="append",
        default=[],
        help="Include a compatible prior run and protect its generated answers",
    )
    args = ap.parse_args()
    ledger = Path(__file__).resolve().parents[1] / "runs" / "evaluation-history.sqlite3"
    if args.suite:
        if args.dev or args.holdout:
            ap.error("Use splits in the suite")
        dev, hold = load_suite(args.suite)
        bank = Guard(dev + hold)
    else:
        protected = load(args.bank, entire=True)
        dev, hold = split_bank(protected, args.dev, args.holdout)
        bank = Guard(protected)
        subprocess.run(
            ["docker", "image", "inspect", "python:3.12-slim"],
            stdout=subprocess.DEVNULL,
            check=True,
            timeout=20,
        )
    for path in args.protect_answers:
        for answer in json.loads(path.read_text()).values():
            bank.protect(answer["text"], answer=True)
    if not (
        1 <= args.tokens <= 1536
        and len(dev) <= 8
        and args.tokens * len(dev) <= 3072
        and 1 <= args.max_trials <= 64
    ):
        ap.error("Use 1–8 dev questions, at most 1,536 steps each and 3,072 total, and 1–64 trials")
    args.model = args.model.resolve()
    enc = Encoder(args.model)
    identity = prefix_identity(args.model)
    root = args.out.resolve()
    for q in dev + hold:
        ids, _ = question_input(enc, q)
        if not 2 <= len(ids) <= 2048 or len(ids) + args.tokens > 3072:
            ap.error("Question exceeds context")
    root.mkdir(mode=0o700, parents=True)
    (root / "pool").mkdir()
    shutil.copyfile(args.validation, root / "validation.jsonl")
    if not bank.scan_path(root / "validation.jsonl", "validation"):
        raise ValueError("Empty validation set")
    for i, source in enumerate(args.cache):
        import_cache(source, root / "pool" / f"seed-{i}")
    cmd = command(args.binary, args.model, args.budget)
    stamp = model_stamp(args.model)
    protocol = dict(
        source=sha(args.suite or args.bank),
        dev=[q["question_id"] for q in dev],
        holdout=[q["question_id"] for q in hold],
        binary=sha(args.binary),
        model=stamp,
        tokens=args.tokens,
        budget=args.budget,
        template="suite-v1" if args.suite else "lcb-v1",
    )
    card = Scorecard(root, protocol)
    write(
        root / "session.json",
        dict(
            args=json.loads(json.dumps(vars(args), default=str)),
            binary=sha(args.binary),
            command=cmd,
            model=stamp,
            bank=protocol["source"],
            protocol=protocol,
            protected_answers=[sha(p) for p in args.protect_answers],
        ),
    )
    register_questions(ledger, dev, hold)
    trials = {}
    grades = {}
    launch = time.monotonic()
    with (root / "sushi.log").open("x") as log, Session(cmd, log, enc.encoder) as session:
        ready = time.monotonic()
        base = evaluate(session, enc, dev, args.tokens, "record", {}, grades)
        write(
            root / "base-timing.json",
            dict(startup_s=ready - launch, elapsed_s=time.monotonic() - ready, **timings(base)),
        )
        write(root / "base.json", base)
        for answer in base.values():
            bank.protect(answer["text"], answer=True)
        for number, path in enumerate(args.previous, 1):
            card.previous(path, dev, base, bank, number)
        scores = card.add("dev", "base", dev, base, base)
        emit(event="ready", use_cases=scores, results=str(root / "base.json"), **feedback(base))
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                job = read_job(line, root, trials, args.max_trials)
            except ValueError as exc:
                if not sys.stdin.isatty():
                    raise
                emit(event="invalid_request", message=str(exc))
                continue
            if model_stamp(args.model) != stamp:
                raise ValueError("The loaded model changed on disk")
            if "finish" in job:
                name = job["finish"]
                winner = trials[name][0]
                if sha(Path(winner["adapter"]) / "adapter.safetensors") != winner["sha256"]:
                    raise ValueError("Selected adapter changed")
                register_questions(ledger, dev, hold, finish=True)
                write(root / "selection.json", dict(trial=name, **winner))
                begin = time.monotonic()
                before = evaluate(session, enc, hold, args.tokens, "fresh", {}, grades, True)
                midpoint = time.monotonic()
                emit(event="final_base_complete", seconds=round(midpoint - begin, 2))
                after = evaluate(session, enc, hold, args.tokens, "fresh", winner, grades, True)
                end = time.monotonic()
                write(
                    root / "final-timing.json",
                    dict(
                        base=dict(elapsed_s=midpoint - begin, **timings(before)),
                        selected=dict(elapsed_s=end - midpoint, **timings(after)),
                        changed=sum(before[k]["ids"] != after[k]["ids"] for k in before),
                    ),
                )
                control = card.add("holdout", "base", hold, before, before)
                scores = card.add("holdout", name, hold, before, after)
                write(root / "holdout.json", dict(base=control, selected=scores))
                emit(event="finished", trial=name, use_cases=scores)
                break
            name = job["name"]
            start = time.monotonic()
            try:
                adapter, groups = make_trial(args, root, enc, bank, identity, name, job["data"])
            except Contamination as exc:
                if not sys.stdin.isatty():
                    raise
                emit(event="blocked", reason=str(exc))
                continue
            trained = time.monotonic()
            answers = evaluate(session, enc, dev, args.tokens, "verify", adapter, grades)
            write(root / name / "answers.json", answers)
            for answer in answers.values():
                bank.protect(answer["text"], answer=True)
            scores = measure(dev, base, answers)
            deltas = {
                k: dict(
                    **compare(v[2], answers), added=dict(groups - v[1]), removed=dict(v[1] - groups)
                )
                for k, v in trials.items()
            }
            trials[name] = adapter, groups, answers
            report = dict(
                job=job,
                use_cases=scores,
                adapter=adapter,
                examples=groups,
                versus=deltas,
                baseline=compare(base, answers),
                status=feedback(answers),
                timing=timings(answers),
                training_s=trained - start,
                evaluation_s=time.monotonic() - trained,
            )
            write(root / name / "result.json", report)
            card.add("dev", name, dev, base, answers)
            emit(
                event="trial",
                use_cases=scores,
                name=name,
                status=report["status"],
                vs_base=report["baseline"],
                vs_trials={
                    k: {a: b for a, b in v.items() if a not in ("added", "removed")}
                    for k, v in deltas.items()
                },
                seconds=round(time.monotonic() - start, 2),
                report=str(root / name / "result.json"),
            )


if __name__ == "__main__":
    main()
