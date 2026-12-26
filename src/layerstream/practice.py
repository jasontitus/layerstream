"""Small, reproducible single-machine adapter comparisons on generated answers."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

# Separate sets of independently phrased customer messages. Rotation keeps the
# training budget balanced even for small runs. These are synthetic exercises.
_MESSAGES = {
    "PAY": (
        "My statement shows two fees|Can you correct my invoice?|Where is my refund?|You charged me twice|Change my payment card|The price on this bill is wrong|Please resend the receipt|My purchase was declined",
        "I need a tax invoice|Why was my payment rejected?",
        "I see a duplicate charge|Please return my money|My receipt is missing",
    ),
    "BOX": (
        "When will my package arrive?|My shipment is late|Where can I track the parcel?|The courier went to the wrong house|Can I redirect delivery?|My order arrived damaged|Send my package by air|The box never came",
        "My delivery is missing|I need a tracking link",
        "Can I change the shipping address?|My parcel was empty|The courier lost my order",
    ),
    "KEY": (
        "I forgot my password|The login code expired|How do I unlock my account?|Please reset my credentials|My sign in keeps failing|The reset link is invalid|The app won't let me log in|My account is locked",
        "I can't remember my password|The login link is broken",
        "How do I reset my password?|My account won't unlock|I cannot sign in",
    ),
}


def examples(skill, split):
    idx = ("train", "validation", "test").index(split)
    for i, group in enumerate(zip(*(v[idx].split("|") for v in _MESSAGES.values()), strict=True)):
        for j, (label, message) in enumerate(zip(_MESSAGES, group, strict=True)):
            ticket = str((101, 440, 870)[idx] + 7 * i + 3 * j)
            task = f"Ticket {ticket}: {message}"
            if skill == "routing":
                prompt, reply = "Route this ticket. Reply with only the internal queue code.", label
            elif skill == "extract":
                prompt, reply = "Return only the ticket number.", ticket
            elif skill == "json":
                prompt, reply = (
                    "Return compact JSON with the internal queue.",
                    json.dumps({"queue": label}, separators=(",", ":")),
                )
            elif skill == "tools":
                prompt, reply = (
                    "Write the dispatch call for this ticket.",
                    f'dispatch({ticket}, "{label}")',
                )
            elif skill == "style":
                prompt, reply = (
                    "Acknowledge the ticket in our house style.",
                    f"Logged #{ticket}. Thanks!",
                )
            elif skill == "code":
                prompt, reply = (
                    "Write one Python assignment storing the ticket ID in our constant.",
                    f"TICKET_ID = {ticket}",
                )
            else:
                raise ValueError(f"Unknown exercise {skill}")
            yield {"prompt": f"{prompt}\n{task}\nAnswer:\n", "completion": reply}


def add_parser(sub):
    p = sub.add_parser("practice", help="Compare generated answers on a small local SFT task")
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--skill",
        choices=("routing", "extract", "json", "tools", "style", "code"),
        default="routing",
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        help="Use train.jsonl, validation.jsonl and optionally test.jsonl instead of the synthetic exercise",
    )
    p.add_argument(
        "--layers", type=int, help="Number of final layers to adapt (default 2, Mini uses 6)"
    )
    p.add_argument("--steps", type=int, default=48, help="Number of optimizer updates per trial")
    p.add_argument("--rank", type=int, default=4)
    p.add_argument(
        "--lora-sites", choices=["attention", "mlp"], help="Restrict LoRA to a projection family"
    )
    p.add_argument("--lr", type=float, default=0.0006)
    p.add_argument("--target-memory-gb", type=float, default=24)
    p.add_argument("--max-seq-len", type=int, default=128)
    p.add_argument("--tokens", type=int, help="Greedy answer limit, including the stop token")
    p.add_argument(
        "--score",
        choices=("exact", "label", "json", "number", "regex", "integer-call", "tool-call"),
        default=None,
        help="Grading rule (defaults to json for --skill json, tool-call for --skill tools, else exact)",
    )
    p.add_argument(
        "--cache-dir", type=Path, help="Reuse matching training and answer histories across runs"
    )
    p.add_argument(
        "--compare", type=Path, help="Compare validation answers against an earlier practice run"
    )
    p.add_argument(
        "--test",
        action="store_true",
        help="Also reveal the final test results once. Retires the test split in the workspace ledger.",
    )
    p.add_argument(
        "--plan-only", action="store_true", help="Check data and files without starting training"
    )
    p.set_defaults(func=cmd_practice)


def _pairs(base, adapted, *, normalize=str.strip, matcher=None):
    """Pair actual predictions, counting unfinished predictions as misses."""
    if not base or len(base) != len(adapted):
        raise ValueError("Missing or unpaired responses")
    seen = set()
    detail = []
    for left, right in zip(base, adapted, strict=True):
        if (
            left["prompt"] != right["prompt"]
            or left["expected"] != right["expected"]
            or left["prompt"] in seen
            or not isinstance(left["expected"], str)
            or not left["expected"].strip()
        ):
            raise ValueError("The question banks differ, repeat prompts or lack reference text")
        seen.add(left["prompt"])

        if matcher is not None:
            def match(row, exp=left["expected"]):
                return row["truncated"] is False and bool(matcher(exp, row["output"]))
        else:
            reference = normalize(left["expected"])
            if reference is None:
                raise ValueError("Invalid grading reference")

            def match(row, ref=reference):
                return row["truncated"] is False and normalize(row["output"]) == ref

        detail.append(
            dict(
                prompt=left["prompt"],
                expected=left["expected"],
                before=left["output"],
                after=right["output"],
                before_match=match(left),
                after_match=match(right),
                before_capped=left["truncated"],
                after_capped=right["truncated"],
            )
        )
    return dict(
        questions=len(base),
        before=sum(r["before_match"] for r in detail),
        after=sum(r["after_match"] for r in detail),
        wins=sum(not r["before_match"] and r["after_match"] for r in detail),
        regressions=sum(r["before_match"] and not r["after_match"] for r in detail),
        capped_before=sum(r["before_capped"] for r in detail),
        capped_after=sum(r["after_capped"] for r in detail),
        answers=detail,
    )


def _dataset(args):
    from .eval_guard import Guard, words
    from .lab import strip_chat_wrappers

    splits = {}
    seen = {}
    for split in ("train", "validation", "test"):
        if split == "test" and not args.test:
            continue
        if args.data_dir:
            path = args.data_dir / (split + ".jsonl")
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        else:
            rows = list(examples(args.skill, split))
        if not rows or (split != "train" and len(rows) > 10000):
            raise ValueError(f"Expected a nonempty {split} and at most 10,000 evaluation rows")
        for row in rows:
            if not isinstance(row, dict) or not all(
                isinstance(row.get(k), str) and row[k].strip() for k in ("prompt", "completion")
            ):
                raise ValueError(f"{split} must contain prompt/completion string pairs")
            raw_key = " ".join(row["prompt"].casefold().split())
            w_tokens = words(strip_chat_wrappers(row["prompt"]))
            word_key = ("words", w_tokens) if w_tokens else ("raw", raw_key)
            for key in dict.fromkeys((raw_key, word_key)):
                if key in seen:
                    raise ValueError(f"Repeated prompt in {seen[key]} and {split}")
                seen[key] = split
            if any(
                k in row
                for k in ("messages", "conversations", "instruction", "text", "chosen", "rejected")
            ):
                raise ValueError(f"Ambiguous prompt/completion record in {split}")
        splits[split] = rows

    all_prompts = [
        strip_chat_wrappers(r["prompt"])
        for part in splits.values()
        for r in part
    ]
    eval_rows = splits["validation"] + splits.get("test", [])
    guard = Guard(
        [
            dict(
                question_content=strip_chat_wrappers(r["prompt"]),
                reference=r["completion"],
                family=r.get("group_id"),
            )
            for r in eval_rows
        ],
        corpus_prompts=all_prompts,
    )
    for idx, r in enumerate(splits["train"], 1):
        guard.check(
            dict(
                prompt=strip_chat_wrappers(r["prompt"]),
                completion=r["completion"],
                group_id=r.get("group_id"),
            ),
            f"train row {idx}",
        )
    if "test" in splits:
        test_guard = Guard(
            [
                dict(
                    question_content=strip_chat_wrappers(r["prompt"]),
                    reference=r["completion"],
                    family=r.get("group_id"),
                )
                for r in splits["test"]
            ],
            corpus_prompts=all_prompts,
        )
        for idx, r in enumerate(splits["validation"], 1):
            test_guard.check(
                dict(
                    prompt=strip_chat_wrappers(r["prompt"]),
                    completion=r["completion"],
                    group_id=r.get("group_id"),
                ),
                f"validation row {idx}",
            )
    return splits


def _stage(out, name, command):
    print(f"{name} …", file=sys.stderr, flush=True)
    start = time.monotonic()
    log = out / (name + ".log")
    with log.open("x") as err:
        result = subprocess.run(
            [sys.executable, "-m", "layerstream.cli", *map(str, command)],
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        )
    if result.returncode:
        raise ValueError(f"{name} failed. See {log}\n" + log.read_text()[-800:])
    report = json.loads(result.stdout)
    elapsed = round(time.monotonic() - start, 3)
    (out / (name + ".json")).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report, elapsed


def run(args):
    from .config import lora_targets, resolve_model_spec, supports_direct_answers
    from .data import SimpleTokenizerAdapter, _ByteFallbackTokenizer, tokenize_records
    from .lab import strip_chat_wrappers
    from .preflight import preflight
    from .search import score_pairs, validate_references
    from .trainer import _atomic_write_json
    from .use_cases import register_questions

    if not 1 <= args.steps or args.rank < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Choose a positive rank, step count and learning rate")
    model = args.model.expanduser().resolve()
    out = args.output.expanduser().resolve()
    if not (model / "config.json").is_file():
        raise ValueError("Choose an installed local checkpoint with config.json")
    spec = resolve_model_spec(str(model))
    if args.lora_sites:
        lora_targets(spec.model_type, args.lora_sites)
    if not supports_direct_answers(spec.model_type):
        raise ValueError(
            "Practice needs local MLX answer generation. For DeepSeek use train with the native STQ recipe."
        )
    layers = (
        args.layers
        if args.layers is not None
        else (6 if spec.model_type.startswith("inkling2_loop") else 2)
    )
    limit = (
        args.tokens
        if args.tokens is not None
        else (6 if not args.data_dir and args.skill == "routing" else 24)
    )
    if not 1 <= layers <= spec.num_layers or not 1 <= limit <= 128:
        raise ValueError("Choose a valid suffix and an answer budget between 1 and 128 tokens")
    score_mode = getattr(args, "score", None) or (
        "json"
        if not args.data_dir and args.skill == "json"
        else "tool-call"
        if not args.data_dir and args.skill == "tools"
        else "exact"
    )
    k = spec.num_layers - layers
    splits = _dataset(args)
    validate_references(
        score_mode, splits["train"], splits["validation"] + splits.get("test", [])
    )
    tok = SimpleTokenizerAdapter.load(model, spec.vocab_size)
    if isinstance(getattr(tok, "impl", None), _ByteFallbackTokenizer):
        raise ValueError("Choose a model with its local tokenizer for repeatable comparisons")
    total = 0
    used = 0
    identities = set()
    for name, rows in splits.items():
        encoded, dropped = tokenize_records(tok, "sft", args.max_seq_len, rows, name)
        if dropped or len(encoded) != len(rows):
            raise ValueError(f"Some {name} rows would be dropped. Increase --max-seq-len.")
        for row in encoded:
            start = next((i for i, label in enumerate(row.labels) if label != -100), 0)
            prefix = tuple(row.input_ids[:start])
            if not prefix or prefix in identities:
                raise ValueError("Missing or repeated tokenized question")
            identities.add(prefix)
        total += sum(r.seq_len for r in encoded)
        used += len(rows)
    plan = preflight(
        str(model),
        backend="mlx",
        check_files=True,
        target_memory_gb=args.target_memory_gb,
        boundary_layer=k,
        lora_rank=args.rank,
        max_seq_len=args.max_seq_len,
        cache_dtype="bf16",
        stem_ram_cache_gb=0,
        est_num_examples=used,
        avg_tokens_per_example=math.ceil(total / used),
    )
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return int(bool(plan["compatibility"]["issues"]) or not plan["fits_in_memory"])
    if plan["compatibility"]["issues"]:
        raise ValueError(" ".join(plan["compatibility"]["issues"]))
    if not plan["fits_in_memory"] or plan["boundary_layer"] != k:
        raise ValueError("Requested layers exceed the fit estimate. Review practice --plan-only.")

    ledger = out.parent / ".practice-exposure.sqlite3"
    exposed = [
        dict(question_content=strip_chat_wrappers(r["prompt"]), family=r.get("group_id"))
        for r in splits["train"] + splits["validation"]
    ]
    holdout = [
        dict(question_content=strip_chat_wrappers(r["prompt"]), family=r.get("group_id"))
        for r in splits.get("test", [])
    ]
    register_questions(ledger, exposed, holdout, finish=False)

    previous = None
    if args.compare:
        previous = json.loads((args.compare / "practice.json").read_text())
        if previous["limit"] != limit:
            raise ValueError("Use the same answer budget for both runs")
        old = json.loads((args.compare / "validation-answers.json").read_text())["scores"]["final"][
            "comparisons"
        ]
        if [(r["prompt"].strip(), r["expected"]) for r in old] != [
            (r["prompt"].strip(), r["completion"]) for r in splits["validation"]
        ]:
            raise ValueError("Keep validation prompts and labels fixed when comparing runs")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = out / "examples"
    data.mkdir()
    for name, rows in splits.items():
        (data / (name + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    _atomic_write_json(out / "preflight.json", plan)
    tag = hashlib.sha256(f"{model}:{k}".encode()).hexdigest()[:16]
    cache = (args.cache_dir or (out.parent / ".practice-cache" / tag)).expanduser().resolve()
    times = {}
    summary = dict(
        model=str(model),
        boundary=k,
        limit=limit,
        steps=args.steps,
        rank=args.rank,
        lora_sites=args.lora_sites or "default",
        lr=args.lr,
        score=score_mode,
        skill="custom" if args.data_dir else args.skill,
        seconds=times,
        cache=str(cache),
    )
    training, times["train"] = _stage(
        out,
        "training",
        [
            "train",
            "--backend",
            "mlx",
            "--model",
            model,
            "--output",
            out,
            "--data",
            data / "train.jsonl",
            "--val-data",
            data / "validation.jsonl",
            "--cache-dir",
            cache,
            "--cache-dtype",
            "bf16",
            "--max-seq-len",
            args.max_seq_len,
            "--target-memory-gb",
            args.target_memory_gb,
            "--boundary-layer",
            k,
            "--steps",
            args.steps,
            "--lr",
            args.lr,
            "--lora-rank",
            args.rank,
            *(["--lora-sites", args.lora_sites] if args.lora_sites else []),
            "--lora-alpha",
            2 * args.rank,
            "--grad-accum",
            1,
            "--stem-ram-gb",
            0,
            "--ce-chunk-tokens",
            32,
            "--no-gen-compare",
        ],
    )
    if training["state"] != "completed" or training["step"] != args.steps:
        raise ValueError("Training stopped before reaching its planned budget")
    _, times["verify"] = _stage(out, "verification", ["verify", out])
    summary["precache"] = json.loads((out / "status.json").read_text()).get("precache")
    summary["exports"] = training["exports"]
    for name in ("validation", "test") if args.test else ("validation",):
        if name == "test":
            register_questions(ledger, exposed, holdout, finish=True)
        command = [
            "eval",
            out,
            "--engine",
            "builtin",
            "--fresh",
            "--answers-only",
            "--tokens",
            limit,
            "--limit",
            len(splits[name]),
        ]
        if name == "test":
            command += ["--dataset", data / "test.jsonl"]
        report, times[name] = _stage(out, name + "-answers", command)
        if report["overlap"] or report["dropped"] or report["rows"] != len(splits[name]):
            raise ValueError("Evaluation must cover all independent prompts")
        scores = report["scores"]
        final = scores["final"]["comparisons"]
        summary[name] = score_pairs(
            scores["base"]["comparisons"],
            final,
            score_mode=score_mode,
            meta_rows=splits[name],
        )
        if previous and name == "validation":
            summary["vs_previous"] = score_pairs(
                old, final, score_mode=score_mode, meta_rows=splits[name]
            )
        _atomic_write_json(out / "practice.json", summary)
        for key in [name] + (["vs_previous"] if previous and name == "validation" else []):
            r = summary[key]
            print(
                f"{key}   {r['before']} → {r['after']} of {r['questions']} completed matches, "
                f"{r['wins']} gained, {r['regressions']} lost, {r['capped_before']} → {r['capped_after']} capped"
            )
    print(out / "practice.json")
    return 0


def cmd_practice(args):
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        print(f"Practice stopped. {exc}", file=sys.stderr)
        return 1
