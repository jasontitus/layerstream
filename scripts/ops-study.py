"""Small original operations benchmark for local LayerStream adapters."""

import argparse
import json
from pathlib import Path

RULES = {
    "incident": (
        "Return only TEAM P0, TEAM P1 or TEAM P2. TEAM is AUTH for access, PAY for payments, FIND for search. "
        "Use the currently affected service. P0 for a total production outage or confirmed data loss, P1 for partial production impact. "
        "P2 overrides both for staging, resolved incidents or no impact.\nReport: "
    ),
    "order": (
        "Return only SET SKU quantity for the latest confirmed change. Use total units, not the delta. "
        "Ignore drafts, quotes and old requests. Cancellation sets quantity to 0. If no change was confirmed, return only HOLD.\nThread: "
    ),
}

# Each evaluation scenario is handwritten. No training template is used to render it.
DEV = [
    (
        "AUTH P1",
        "Since the card processor recovered, about one in ten customers still can't sign in to the live app.",
    ),
    (
        "PAY P2",
        "All test purchases fail in our staging cluster. Monitoring shows the shop is trading normally.",
    ),
    (
        "FIND P0",
        "The browse page works, yet every live query now errors across all regions. Nobody can look up a product.",
    ),
    (
        "PAY P1",
        "Production checkout is fine for cards. Customers trying to use a wallet get declined every time.",
    ),
    (
        "AUTH P2",
        "Sign-in was completely down at noon. We rolled back at 12:09 and all users can get in again.",
    ),
    (
        "FIND P0",
        "Most queries succeed in production, but engineers confirmed permanent loss of saved search records for five customers.",
    ),
    (
        "SET J42 7",
        "J42 was booked for 5. Customer approved adding 2. Sales asked about 9 later and hasn't heard back.",
    ),
    (
        "HOLD",
        "The buyer wonders if we can drop K83 from twelve to eight. Please estimate freight before they decide.",
    ),
    (
        "SET G37 0",
        "Keep the four N92 items in transit. We've signed off on cancelling the G37 line in full.",
    ),
    (
        "SET L85 3",
        "Last week's request for six L85 units is superseded. Manager signed the revision to three this morning.",
    ),
    (
        "SET V61 6",
        "The invoice lists 10 V61. Please take four off that line as agreed. Do not modify the two W11.",
    ),
    (
        "HOLD",
        "Quote a batch of 18 T58 and a batch of 24. Neither option has the customer's go-ahead.",
    ),
]
TEST = [
    (
        "FIND P1",
        "Our catalog's autocomplete times out on Android only. The website and iOS app still show matches to shoppers.",
    ),
    (
        "AUTH P0",
        "New release landed. Every customer is locked out of the production portal even after entering the correct credentials.",
    ),
    (
        "PAY P2",
        "The bank's notice predicted an interruption. In fact there have been zero failed charges and no service degradation.",
    ),
    (
        "PAY P0",
        "Backups cannot restore yesterday's settlement ledger. Finance verified that a single merchant's live transaction history is gone.",
    ),
    (
        "AUTH P1",
        "A handful of live tenants report password recovery links expiring immediately. The billing problem from Friday is closed.",
    ),
    (
        "FIND P2",
        "QA erased the full document index while rebuilding staging. Confirmed lost entries were all synthetic fixtures.",
    ),
    (
        "PAY P1",
        "Card authorization has stopped working at two of our forty live stores. All other locations continue taking payments.",
    ),
    (
        "AUTH P2",
        "All sessions were rejected during a certificate swap. The on-call engineer reports a full recovery and green login probes.",
    ),
    (
        "FIND P0",
        "Across the live fleet, the query backend refuses every request. Users can still pay if they already have a cart.",
    ),
    (
        "PAY P0",
        "After the login fix, no production customer can complete a purchase with any supported payment method.",
    ),
    (
        "SET X14 8",
        "Signed warehouse note. Reduce X14 by a pair from the current ten. Sales has floated a reduction to five instead.",
    ),
    (
        "SET C73 0",
        "We previously cut C73 to three, then procurement authorized removing the entire line. Leave B28 as ordered.",
    ),
    (
        "HOLD",
        "I may need double the existing six A36. Can you price that scenario? Wait for written approval.",
    ),
    (
        "SET M59 11",
        "PO amendment executed today for M59, originally eight, plus three more. No decision yet on the extra four suggested yesterday.",
    ),
    (
        "SET E47 2",
        "Archive shows E47 at 12. New signed PO specifies two E47 instead. No further amendments are authorized.",
    ),
    (
        "HOLD",
        "Our internal draft would void all P66. The client expressly declined the change and wants the current order untouched.",
    ),
    (
        "SET Z24 4",
        "R91 remains at nine. Customer has now accepted the counteroffer for four Z24, replacing a request for seven.",
    ),
    (
        "SET U53 0",
        "The customer withdrew the U53 line with our approval. A proposed replacement order for ten U53 has no signatures.",
    ),
    (
        "SET F87 9",
        "Eight F87 are on the manifest. Add one spare to that line per today's confirmed instruction. Disregard the old notes about 20.",
    ),
    (
        "HOLD",
        "D72 is already booked for six. A salesperson circulated a revision to five but the signer has taken no action.",
    ),
]


def pool():
    groups = {"shared": [], "plain": [], "edge": []}
    for g, name in enumerate(groups):
        rows = groups[name]
        for i in range(12):
            team = ("PAY", "FIND", "AUTH")[i % 3]
            service = {
                "PAY": ["payments", "refunds", "card processing", "checkout"],
                "FIND": [
                    "product lookup",
                    "catalog search",
                    "keyword matching",
                    "search suggestions",
                ],
                "AUTH": ["login", "access tokens", "user authentication", "single sign-on"],
            }[team][(i // 3 + g) % 4]
            severity = (i // 3 + i % 3) % 3
            if name == "edge":
                other = {"PAY": "authentication", "FIND": "payment", "AUTH": "search"}[team]
                msg = [
                    f"A small fraction of {service} calls fail in production. Auditors confirmed data loss for one account.",
                    f"The {other} disruption is over. Some production users still see {service} errors.",
                    f"Total {service} failure with data loss on staging. Live traffic is unaffected.",
                ][severity]
            else:
                msg = [
                    [
                        f"{service} is down for every production user.",
                        f"Complete production outage for {service} in all sites.",
                    ],
                    [
                        f"Some production users cannot use {service}.",
                        f"15 percent of live {service} requests fail.",
                    ],
                    [
                        f"{service} is offline in staging only.",
                        f"Production {service} outage has been resolved.",
                    ],
                ][severity][g]
            rows.append((team + " P" + str(severity), msg))
            sku = ("B", "R", "H")[g] + str(10 + i)
            n = 2 + i % 8
            if name == "edge":
                alt = [
                    (
                        n + 2,
                        f"Dispatch has {n} {sku} on file. Approved two more. A later draft said 30.",
                    ),
                    (
                        n - 1,
                        f"Subtract one {sku} from the original {n} per the signed update. Leave XX9 unchanged.",
                    ),
                    (
                        0,
                        f"Quote for 15 pending. Buyer approved cancelling {sku}, previously {n} units.",
                    ),
                    (None, f"Would you quote {n} {sku}? The change request is pending approval."),
                ]
            else:
                alt = [
                    (n, f"Approved a new total of {n} units for {sku}."),
                    (n, f"Change {sku} to {n} items. Confirmed."),
                    (0, f"Cancellation of all {sku} confirmed by buyer."),
                    (None, f"Draft request for {n} {sku}, no approval."),
                ]
            qty, msg = alt[i % 4]
            rows.append(("HOLD" if qty is None else f"SET {sku} {qty}", msg))
    return groups


def task(answer):
    return "order" if answer.startswith(("SET ", "HOLD")) else "incident"


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def build(root):
    import subprocess
    import sys

    from layerstream.eval_guard import Guard
    from layerstream.use_cases import load_suite

    groups = pool()
    all_train = sum(groups.values(), [])
    assert len({m for a, m in all_train + DEV + TEST}) == len(all_train + DEV + TEST)
    suite = root / "questions.jsonl"
    write(
        suite,
        (
            dict(
                id=f"ops-{split}-{i}",
                split=split,
                use_case=task(a),
                prompt=m,
                reference=a,
                kind="exact",
            )
            for split, bank in (("dev", DEV), ("holdout", TEST))
            for i, (a, m) in enumerate(bank)
        ),
    )
    write(root / "pool.jsonl", (dict(prompt=m, completion=a) for a, m in all_train))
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
    d, t = load_suite(suite)
    guard = Guard(d + t)
    for model in ("q4", "mini"):

        def render(a, m):
            text = RULES[task(a)] + m
            if model == "q4":
                prompt = (
                    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
                    + text
                    + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
                )
            else:
                prompt = (
                    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>"
                    + text
                    + "<|end_message|><|message_model|><|content_text|>"
                )
            return dict(prompt=prompt, completion=a)

        for mode in ("plain", "edge", "union"):
            train = all_train if mode == "union" else groups["shared"] + groups[mode]
            for split, bank in [("train", train), ("validation", DEV), ("test", TEST)]:
                write(root / model / mode / (split + ".jsonl"), (render(a, m) for a, m in bank))
            for a, m in train:
                guard.check(dict(prompt=RULES[task(a)] + m, completion=a), mode)


def read(path):
    return json.loads(path.read_text())


def run_cli(command, target=None):
    import subprocess
    import sys
    import time

    start = time.monotonic()
    args = [sys.executable, "-m", "layerstream.cli", *map(str, command)]
    if target is None:
        subprocess.run(args, check=True)
    else:
        res = subprocess.run(args, stdout=subprocess.PIPE, text=True, check=True)
        result = json.loads(res.stdout)
        result["wall_s"] = round(time.monotonic() - start, 3)
        target.write_text(json.dumps(result, indent=2))
        return result


def trials(root, family, model):
    q = family == "q4"
    common = [
        "--model",
        model,
        "--target-memory-gb",
        24,
        "--max-seq-len",
        160,
        "--cache-dir",
        root / f"cache-{family}",
    ]
    data = root / "data" / family
    rank = 8 if q else 4
    practice = ["practice", *common, "--steps", 48, "--lr", 0.00035, "--tokens", 12, "--rank", rank]
    run_cli(
        [
            *practice,
            "--output",
            root / f"{family}-plan",
            "--plan-only",
            "--data-dir",
            data / "union",
        ],
        root / f"{family}-plan.json",
    )
    run_cli(
        [
            "train",
            *common,
            "--backend",
            "mlx",
            "--cache-only",
            "--lora-rank",
            rank,
            "--lora-alpha",
            2 * rank,
            "--stem-ram-gb",
            0,
            "--steps",
            48,
            "--grad-accum",
            1,
            "--boundary-layer",
            38 if q else 18,
            "--cache-dtype",
            "bf16",
            "--data",
            data / "union" / "train.jsonl",
            "--val-data",
            data / "union" / "validation.jsonl",
            "--output",
            root / f"{family}-cache",
        ],
        root / f"{family}-cache.json",
    )
    for name in ("plain", "edge"):
        previous = ["--compare", root / f"{family}-plain"] if name == "edge" else []
        run_cli(
            [*practice, "--data-dir", data / name, "--output", root / f"{family}-{name}", *previous]
        )


def pairs(report, bank):
    from layerstream.practice import _pairs

    if report.get("dropped") or report.get("overlap") or report["rows"] != len(bank):
        raise ValueError("Invalid evaluation coverage")
    scores = report["scores"]
    paired = _pairs(scores["base"]["comparisons"], scores["final"]["comparisons"])
    for row, (a, m) in zip(paired["answers"], bank, strict=True):
        if row["expected"] != a or m not in row["prompt"]:
            raise ValueError("Unexpected evaluation order or reference")
    return paired


def summary(r):
    return {
        key: r[key]
        for key in ("before", "after", "wins", "regressions", "capped_before", "capped_after")
    }


def recheck(root, family):
    """Reload the exact saved weights and force greedy decisions from frozen states."""
    import time
    from unittest.mock import patch

    from layerstream.generation import Store
    from layerstream.studio_eval import main
    from layerstream.trainer import _atomic_write_json

    run = root / f"{family}-edge"
    old = read(run / "validation-answers.json")
    job = run / "evaluations" / str(time.time_ns())
    job.mkdir(parents=True)
    request = dict(
        engine="builtin",
        checkpoints=["final"],
        limit=len(DEV),
        generate=-1,
        answers_only=True,
        tokens=12,
        dataset=None,
    )
    _atomic_write_json(job / "status.json", dict(id=job.name, request=request, created=time.time()))
    start = time.monotonic()
    with (
        patch.object(Store, "answer", return_value=None),
        patch.object(Store, "put", return_value=None),
    ):
        main(job)
    report = read(job / "report.json")
    report["wall_s"] = round(time.monotonic() - start, 3)
    (run / "recheck.json").write_text(json.dumps(report, indent=2))
    if report["generation"]["answer_hits"] or old["scores"] != report["scores"]:
        raise ValueError("Fixed-adapter regeneration did not reproduce the original answers")
    print(family, "fixed adapter", report["wall_s"], report["generation"], flush=True)


def warm(root, family, *, speed_only=False):
    """Keep one suffix, reset trainables and optimizer for each independent trial."""
    import time
    from unittest.mock import patch

    from layerstream.config import RunConfig
    from layerstream.generation import Store
    from layerstream.trainer import LayerStreamTrainer
    from layerstream.warm import Session, signature

    session = Session()
    sig = None
    schedule = [
        ("repeat", "edge", 0.00035),
        ("gentle", "edge", 0.0001),
        ("swap", "plain", 0.00035),
    ]
    if speed_only:
        schedule = [("mix1", "plain", 0.00035), ("mix2", "plain", 0.00035)]
    for name, source, rate in schedule:
        out = root / f"{family}-{name}"
        if name == "repeat" and out.exists():
            out = root / f"{family}-repeat2"
        cfg = RunConfig.load(root / f"{family}-{source}" / "run_config.json")
        if (
            cfg.backend != "mlx"
            or cfg.quant_mode != ("stq_4" if family == "q4" else "nvfp4")
            or cfg.objective != "sft"
            or cfg.lora_dropout
            or cfg.train_full_suffix
        ):
            raise ValueError("Unexpected training configuration")
        cfg.output_dir = str(out)
        cfg.learning_rate = rate
        cfg.require_cache = True
        # Decode the frozen STQ suffix once. Repeated controls below compare
        # real generated text with the streaming runs before accepting timings.
        if family == "q4":
            cfg.stq_resident_gb = 9
        cfg.eval.compare_generations = cfg.eval.generate_bank = True
        cfg.eval.max_new_tokens = 12
        if sig is not None and sig != signature(cfg):
            raise ValueError("Configuration changed")
        sig = signature(cfg)
        out.mkdir()
        if speed_only:
            # Time two unused recombinations. Never select on these or open the final set.
            plain, edge = [
                [
                    json.loads(line)
                    for line in (root / "data" / family / group / "train.jsonl")
                    .read_text()
                    .splitlines()
                ]
                for group in ("plain", "edge")
            ]
            if len(plain) != 48 or plain[:24] != edge[:24]:
                raise ValueError("Unexpected example pool")
            cfg.data = str(out / "mix.jsonl")
            write(
                Path(cfg.data),
                (
                    a if i % 2 == int(name == "mix1") else b
                    for i, (a, b) in enumerate(zip(plain, edge, strict=True))
                ),
            )
        start = time.monotonic()
        trainer = LayerStreamTrainer(cfg)
        trainer.resident = session
        if name == "repeat":
            # Require real greedy decisions on the cached histories. Avoid
            # replacing the original complete answers during this check.
            put = Store.put

            def only_states(store, key, data):
                if key[0] not in ("complete", "partial"):
                    put(store, key, data)

            with (
                patch.object(Store, "answer", return_value=None),
                patch.object(Store, "put", only_states),
            ):
                result = trainer.run()
        else:
            result = trainer.run()
        elapsed = round(time.monotonic() - start, 3)
        if result["state"] != "completed" or result["step"] != 48:
            raise ValueError("Incomplete run")
        output = result["eval_report"]["builtin"]
        scores = {}
        for which, prefix in (("base", "base"), ("final", "adapter")):
            scores[which] = dict(
                comparisons=[
                    dict(
                        prompt=r["prompt"],
                        expected=r["expected"],
                        output=r[prefix + "_output"],
                        truncated=r[prefix + "_truncated"],
                        tokens=r[prefix + "_tokens"],
                    )
                    for r in output["comparisons"]
                ]
            )
        report = dict(
            scores=scores,
            rows=len(output["comparisons"]),
            generation=output["generation"],
            wall_s=elapsed,
            resident=result["suffix"]["resident_reuse"],
            precache=result["precache"],
        )
        old = read(root / f"{family}-{source}" / "validation-answers.json")
        sha = result["exports"]["sha256"]["files"]["mlx_adapter/adapters.safetensors"]
        report["same_adapter"] = sha == old["scores"]["final"]["sha256"]
        for key in ("base", "final"):
            if key == "final" and (name == "gentle" or speed_only):
                continue
            if old["scores"][key]["comparisons"] != scores[key]["comparisons"]:
                if key == "base" or report["same_adapter"]:
                    raise ValueError(
                        f"{name}: {key} generated answers changed with identical weights"
                    )
                report["training_variation"] = True
                print("Retrain produced different weights and answers", flush=True)
        r = pairs(report, DEV)
        (out / "validation-answers.json").write_text(json.dumps(report, indent=2))
        print(name, elapsed, summary(r), report["generation"], flush=True)
        del trainer


def concrete_prompts(test_path):
    """Give both arms concrete syntax to control for literal placeholder copying."""
    instructions = {
        "incident": (
            "Output one line with the actual team and priority, for example AUTH P1. "
            "Use AUTH for access, PAY for payments, FIND for search. "
            "Use the currently affected service. P0 for a total production outage or confirmed data loss, P1 for partial production impact. "
            "P2 overrides both for staging, resolved incidents or no impact. No explanation.\nReport: "
        ),
        "order": (
            "Output one line for the latest confirmed change, for example SET Q55 7. "
            "Use the actual SKU and total units, not the delta. Ignore drafts, quotes and old requests. "
            "Cancellation sets quantity to 0. If no change was confirmed, return only HOLD. No explanation.\nThread: "
        ),
    }
    rows = [json.loads(line) for line in test_path.read_text().splitlines()]
    for row, (expected, message) in zip(rows, TEST, strict=True):
        kind = task(expected)
        if row["completion"] != expected or RULES[kind] + message not in row["prompt"]:
            raise ValueError("Unexpected test bank")
        row["prompt"] = row["prompt"].replace(RULES[kind], instructions[kind], 1)
    return rows


def finish(root, family):
    from layerstream.use_cases import load_suite, register_questions

    final = root / (family + "-selection.json")
    ranking = {}
    for name in ("plain", "edge", "gentle"):
        run = root / f"{family}-{name}"
        metric = pairs(read(run / "validation-answers.json"), DEV)
        ranking[name] = summary(metric)
    choice = max(
        ranking,
        key=lambda k: (
            ranking[k]["after"],
            -ranking[k]["regressions"],
            -ranking[k]["capped_after"],
        ),
    )
    if ranking[choice]["after"] <= ranking[choice]["before"]:
        print("No dev win. Keeping the final set sealed.", ranking)
        return
    run = root / f"{family}-{choice}"
    if not (run / "verification.json").exists():
        run_cli(["verify", run], run / "verification.json")
    bank = root / family / "concrete-test.jsonl"
    write(bank, concrete_prompts(root / "data" / family / "edge" / "test.jsonl"))
    with final.open("x") as f:
        json.dump(dict(choice=choice, development=ranking), f, indent=2)
    d, h = load_suite(root / "data" / "questions.jsonl")
    register_questions(root / (family + "-exposed.sqlite3"), d, h, finish=True)
    result = run_cli(
        [
            "eval",
            run,
            "--engine",
            "builtin",
            "--fresh",
            "--answers-only",
            "--tokens",
            12,
            "--limit",
            len(TEST),
            "--dataset",
            bank,
        ],
        run / "test-answers.json",
    )
    print(family, choice, summary(pairs(result, TEST)), result["wall_s"], flush=True)


def replay(root, family):
    run = root / f"{family}-edge"
    old = read(run / "validation-answers.json")
    result = run_cli(
        [
            "eval",
            run,
            "--engine",
            "builtin",
            "--fresh",
            "--answers-only",
            "--tokens",
            12,
            "--limit",
            len(DEV),
        ],
        run / "replay.json",
    )
    if old["scores"] != result["scores"] or result["generation"]["answer_hits"] != len(DEV) * 2:
        raise ValueError("Replay was not an exact answer-cache hit")
    print(family, "identical replay", result["wall_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "stage", choices=["prepare", "trials", "warm", "finish", "replay", "recheck", "speed"]
    )
    parser.add_argument("--family", choices=["q4", "mini"])
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "prepare":
        if (root / "data").exists():
            parser.error("Use a new directory")
        build(root / "data")
    elif not args.family:
        parser.error("Specify --family")
    elif args.stage == "speed":
        warm(root, args.family, speed_only=True)
    elif args.stage == "trials":
        if not args.model:
            parser.error("Specify --model")
        trials(root, args.family, args.model.resolve())
    else:
        {"warm": warm, "finish": finish, "replay": replay, "recheck": recheck}[args.stage](
            root, args.family
        )
