"""Run isolated T=6 training and answer comparisons without allocating a benchmark holdout."""

import argparse
import fcntl
import json
import os
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

from concise_methods import examples
from loop_diagnostics import NAMES, cases, question

from layerstream.deepseek_eval import sha
from layerstream.livecodebench import extract, missing_grade, run_case
from layerstream.progression import digest, pack_stamp, payload, receipt_digest

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE / "grade-progression.py"))
write = api["write"]
ARMS = {"stock": 1, "t3": 3, "t6": 6, "no-coda": 6, "entry": 6, "concise": 6}
BASE = ("stock", "t3", "t6", "no-coda")


def read(path):
    return json.loads(path.read_text())


def pin(path, obj):
    if not path.exists():
        write(path, obj)
    if read(path) != obj:
        raise ValueError(f"Changed inputs at {path}")


def source(root):
    plan = root / "plan.json"
    p = read(plan)
    if (root / "plan.sha256").read_text() != sha(plan) or p != read(
        root / "generation-settings.json"
    ):
        raise ValueError("Different parent study")
    for path, expected in [
        (p["binary"], p["binary_sha"]),
        (p["metallib"], p["metallib_sha"]),
        (p["bank"], p["bank_sha"]),
        *((root / k, v) for k, v in p["files"].items()),
    ]:
        if sha(Path(path)) != expected:
            raise ValueError("Parent input changed")
    if pack_stamp(p["model"]) != p["pack_stamp"]:
        raise ValueError("Different pack")
    return p


def checked_weights(root):
    parent = root / "fit-6"
    weights = read(parent / "done.json")["weights"]
    if runpy.run_path(str(HERE / "progress-1017.py"))["verify"](parent / "adapter", 6) != weights:
        raise ValueError("Different adapter")
    return weights


def no_coda(root, out):
    src = root / "fit-6" / "adapter"
    dest = out / "fit-6" / "adapter"
    dest.mkdir(parents=True, exist_ok=True)
    meta = read(src / "loop.json")
    if meta["coda"] != [36, 37]:
        raise ValueError("Unexpected coda")
    del meta["adapters"]["coda"]
    meta.update(coda=[], coda_lora_layers=0)
    if (dest / "coda").exists():
        raise ValueError("Unexpected coda in ablation")
    for name in ("core", "entry.safetensors"):
        if not (dest / name).exists():
            (dest / name).symlink_to((src / name).resolve())
        if (dest / name).resolve() != (src / name).resolve():
            raise ValueError("Unexpected ablation weights")
    pin(dest / "loop.json", meta)


def raw(args):
    return "\n".join(json.dumps(a, allow_nan=False) for a in args)


def verify_data(out):
    manifest = []
    for row, tests in examples():
        name = row["source_id"].removeprefix("concise-method-")
        code = extract({"finish_reason": "stop", "text": row["completion"]})
        if not code or len(tests) < 12:
            raise ValueError(name)
        for args, expected in tests:
            result = run_case(code, name, raw(args))
            if result is None or json.dumps(json.loads(result)) != json.dumps(expected):
                raise ValueError(f"Failed reference {name}")
        manifest.append([digest(row), digest(tests)])
    pin(out / "verified.json", manifest)


def screen(root, target):
    guard, _, _ = runpy.run_path(str(HERE / "contest-curriculum.py"))["protection"](root)
    for name in NAMES:
        guard.protect(question(name))
        guard.methods.add(name.casefold())
    for other in [root.parent / "progressive-1017", root / "followup" / "answers"]:
        for file in other.glob("*.json"):
            if file.name.startswith("dev-") or file.parent.name == "answers":
                guard.protect(read(file)["text"], answer=True)
    for f in [target / "T6.jsonl", target / "validation.jsonl"]:
        guard.scan_path(f, f.name)
    return len(guard.answers)


def prepare(root, out, trial):
    parent = source(root)
    weights = checked_weights(root)
    target = out / trial
    target.mkdir(exist_ok=True)
    entry = trial == "entry"
    if not entry:
        if read(out / "verified.json") != [[digest(r), digest(t)] for r, t in examples()]:
            raise ValueError("Unverified curriculum")
        rows = [r for r, _ in examples()]
        data = "".join(json.dumps(row) + "\n" for row in rows)
    else:
        data = (root / "T6.jsonl").read_text()
    for name, text in [
        ("T6.jsonl", data),
        ("validation.jsonl", (root / "validation.jsonl").read_text()),
    ]:
        path = target / name
        if not path.exists():
            with path.open("x") as f:
                f.write(text)
        if path.read_text() != text:
            raise ValueError("Different data")
    if not (target / "cache").exists():
        (target / "cache").symlink_to(root / "cache")
    if (target / "cache").resolve() != (root / "cache").resolve():
        raise ValueError("Different boundary cache")
    protected = screen(root, target)
    print(
        trial, "screened against bank, diagnostics and", protected, "previous answers", flush=True
    )
    source_dir = root / "fit-6" / "adapter"
    p = {
        k: parent[k]
        for k in (
            "binary",
            "binary_sha",
            "model",
            "bank",
            "bank_sha",
            "seed",
            "train_max_tokens",
            "validation_rows",
        )
    }
    p.update(
        training_only=True,
        entry_only=entry,
        skip_initial=True,
        depths=[6],
        initial_depth=6,
        adapter=str(source_dir),
        initial_weights=weights,
        initial_meta=sha(source_dir / "loop.json"),
        steps=len(data.splitlines()),
        batch=1,
        lr=1e-4 if entry else 3e-5,
        gate_mult=20 if entry else 5,
        balance=True,
        lam_stop=0.0,
        stop_ce_mask_below=0,
        checkpoint_interval=5 if entry else 6,
        files={k: sha(target / k) for k in ("T6.jsonl", "validation.jsonl")},
    )
    pin(target / "plan.json", p)
    return target


def grade(name, answer):
    code = extract(answer)
    if not code:
        return missing_grade(code), 0
    passed = 0
    for args, expected in cases(name):
        result = run_case(code, name, raw(args))
        if result is None:
            return "runtime", passed
        try:
            value = json.loads(result)
        except ValueError:
            return "format", passed
        if type(value) is not int or value != expected:
            return "wrong", passed
        passed += 1
    if passed != 12:
        raise ValueError("Expected twelve checks")
    return "passed", passed


def compare(results):
    """Keep the four-task screen separate from benchmark selection."""
    report = {}
    for arm in ARMS:
        rows = {n: results[f"{n}-{arm}"] for n in NAMES}
        report[arm] = dict(
            passed=[n for n, a in rows.items() if a["grade"] == "passed"],
            unfinished=sum(a["grade"] == "unfinished" for a in rows.values()),
            tokens=sum(a["tokens"] for a in rows.values()),
        )
    baseline = set(report["t6"]["passed"])
    threshold = max(len(baseline), len(report["stock"]["passed"]))
    eligible = [
        arm
        for arm in ("entry", "concise")
        if not report[arm]["unfinished"]
        and len(report[arm]["passed"]) > threshold
        and baseline.issubset(report[arm]["passed"])
    ]
    winner = min(
        eligible, key=lambda arm: (-len(report[arm]["passed"]), report[arm]["tokens"]), default=None
    )
    return dict(arms=report, advance=winner)


def design(root, out):
    p = source(root)
    base_weights = checked_weights(root)
    p.update(max_tokens=3584, reasoning_budget_tokens=2048)
    prompts = {}
    for name in NAMES:
        request = payload(p, dict(starter_code="", question_content=""))
        request["messages"][0]["content"] = (
            "Solve the following task in Python 3. Return just one fenced Python block with the "
            "complete class Solution. Use concise executable code, with no comments or explanation.\n\n"
            + question(name)
        )
        prompts[name] = request
    lock = dict(
        parent=sha(root / "plan.json"),
        weights=base_weights,
        arms=ARMS,
        prompts={k: digest(v) for k, v in prompts.items()},
        tests={k: digest(list(cases(k))) for k in NAMES},
        rule="Report all arms. Each problem requires all 12 cases. No model selection on benchmark holdout.",
    )
    pin(out / "design.json", lock)
    return p, prompts, lock


def evaluate(root, out, trial):
    p, prompts, lock = design(root, out)
    answers = out / "answers"
    answers.mkdir(exist_ok=True)
    results = {}
    if trial == "base":
        no_coda(root, out / "no-coda")
    for i, name in enumerate(NAMES):
        for arm in BASE[i:] + BASE[:i] if trial == "base" else [trial]:
            if (root / "PAUSE").exists():
                raise SystemExit(75)
            target = root if arm in ("stock", "t3", "t6") else out / arm
            weights = lock["weights"] if arm in BASE else checked_weights(target)
            files = target / "fit-6" / "adapter"
            tag = f"{name}-{arm}"
            path = answers / (tag + ".json")
            key = digest([lock, tag, weights, sha(files / "loop.json"), p["omega"]])
            if path.exists():
                answer = read(path)
                if answer["pin"] != key or answer["receipt_sha"] != receipt_digest(answer):
                    raise ValueError("Invalid saved generation")
            else:
                print(time.ctime(), tag, "generating", flush=True)
                write(out / "current.json", dict(tag=tag, started=time.time(), phase="generating"))
                start = time.monotonic()
                answer = api["generate"](target, p, ARMS[arm], tag, prompts[name])
                answer.update(pin=key, seconds=time.monotonic() - start)
                answer["receipt_sha"] = receipt_digest(answer)
                write(path, answer)
            if "grade" not in answer:
                answer["grade"], answer["passed_prefix"] = grade(name, answer)
                answer["receipt_sha"] = receipt_digest(answer)
                write(path, answer)
            results[tag] = {
                k: answer[k]
                for k in ("tokens", "seconds", "grade", "reasoning_capped", "passed_prefix")
            }
            write(out / f"{trial}-scores.json", results)
            print(time.ctime(), tag, answer["tokens"], answer["grade"], flush=True)
    write(out / "current.json", dict(phase="complete", trial=trial))

    if all((out / f"{k}-scores.json").exists() for k in ("base", "entry", "concise")):
        all_rows = {}
        for name in NAMES:
            for arm in ARMS:
                tag = f"{name}-{arm}"
                answer = read(answers / (tag + ".json"))
                if answer["receipt_sha"] != receipt_digest(answer):
                    raise ValueError("Corrupt answer")
                all_rows[tag] = answer
        pin(out / "comparison.json", compare(all_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["verify", "prepare", "base", "entry", "concise"])
    parser.add_argument("--fit-only", action="store_true", help="Stop before long generation")
    args = parser.parse_args()
    if args.fit_only and args.action not in ("entry", "concise"):
        parser.error("--fit-only requires entry or concise")
    root = args.root.resolve()
    out = root / "followup"
    out.mkdir(exist_ok=True)
    if args.action == "verify":
        verify_data(out)
        return
    if args.action == "prepare":
        design(root, out)
        no_coda(root, out / "no-coda")
        for trial in ("entry", "concise"):
            prepare(root, out, trial)
        return
    with (root / "worker.lock").open("a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root / "results.json").exists() or (root / "PAUSE").exists():
            raise ValueError("Parent study incomplete or paused")
        if args.action != "base":
            if shutil.disk_usage(root).free < 5 * 2**30:
                raise RuntimeError("Insufficient space")
            target = prepare(root, out, args.action)
            env = dict(os.environ, LAYERSTREAM_DEEPSEEK_DECODE="metal-f32")
            subprocess.run(
                [sys.executable, "-u", str(HERE / "progress-1017.py"), str(target)],
                env=env,
                check=True,
            )
            if not (target / "fit-6" / "done.json").exists():
                raise SystemExit(75)
            if args.fit_only:
                return
        evaluate(root, out, args.action)


if __name__ == "__main__":
    main()
