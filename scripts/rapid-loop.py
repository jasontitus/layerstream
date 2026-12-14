"""Cached two-question DeepSeek diagnostic. No benchmark selection or holdout access."""

import argparse
import fcntl
import json
import runpy
import signal
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from rapid_examples import NAMES, cases, stress_cases, task, training_row

from layerstream import livecodebench as lcb
from layerstream.deepseek_data import Encoder
from layerstream.deepseek_eval import sha
from layerstream.eval_guard import Guard
from layerstream.loop_panel import prompt_ids
from layerstream.progression import digest, receipt_digest

HERE = Path(__file__).resolve().parent
quick = runpy.run_path(str(HERE / "quick-loop-check.py"))
api = quick["api"]
read, write = api["read"], api["write"]
verify = runpy.run_path(str(HERE / "progress-1017.py"))["verify"]


def cached(path, build):
    if path.exists():
        row = read(path)
        if row.get("receipt_sha") != receipt_digest(row) or row["key"] != path.stem:
            raise ValueError("Invalid cache receipt")
        return row, True
    row = dict(build(), key=path.stem)
    row["receipt_sha"] = receipt_digest(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, row)
    return row, False


def grade(name, response, inputs=cases):
    code = lcb.extract(response)
    if not code:
        return dict(grade=lcb.missing_grade(code), passed=0)
    passed = total = 0
    for args, expected in inputs(name):
        total += 1
        output = lcb.run_case(code, name, api["raw"](args))
        if output is not None and output.strip() == str(expected):
            passed += 1
    if not total:
        raise ValueError("No checks")
    return dict(grade="pass" if passed == total else "failed", passed=passed)


def checked_grade(out, name, response, inputs=cases):
    identity = [
        name,
        task(name),
        list(inputs(name)),
        lcb.extract(response),
        sha(Path(lcb.__file__)),
        sha(Path(__file__)),
    ]
    return cached(
        out / "grades" / (digest(identity) + ".json"), lambda: grade(name, response, inputs)
    )


def prepare(out, p):
    row = training_row()
    guard = Guard(lcb.load(p["bank"], entire=True))
    guard.methods.add(NAMES[1].casefold())
    guard.check(row, "generated exercise")
    ex = Encoder(Path(p["model"])).encode(row, "train")
    ids = prompt_ids(p["model"], "deepseek", task(NAMES[0]))
    if ex.input_ids[: len(ids)] != ids:
        raise ValueError("Training and evaluation prefixes disagree")
    check, hit = checked_grade(out, NAMES[0], dict(text=row["completion"], finish_reason="stop"))
    if check["grade"] != "pass":
        raise ValueError("Reference failed")
    path = out / "train.jsonl"
    if not path.exists():
        with path.open("x") as f:
            f.write(json.dumps(row) + "\n")
    if read(path) != row:
        raise ValueError("Unexpected training data")
    print("Prepared one example", ex.seq_len, "tokens, 16 checks, cached", hit)


def requests(p):
    return {
        name: dict(
            model=Path(p["model"]).name,
            prompt=prompt_ids(p["model"], "deepseek", task(name)),
            max_tokens=256,
            temperature=0.0,
            seed=p["seed"],
            top_p=1.0,
            stop=["```"],
        )
        for name in NAMES
    }


def answer_key(p, weights, depth, body):
    return digest([body, depth, p, weights])


def evaluate(root, out, p, depth, weights, *, stress=False):
    started = time.monotonic()
    summary = {}
    with ExitStack() as stack:
        server = None

        def generate():
            nonlocal server
            if server is None:
                server = stack.enter_context(
                    quick["sushi"](root, p, depth > 1, "rapid", depth=depth)
                )
            port, log = server
            response = quick["submit"](port, body)
            logs = log.read_text(errors="replace")
            if depth > 1 and (
                f"active at depth {depth} (6 trained" not in logs
                or f"cd_omega={p['omega']:.2f}" not in logs
            ):
                raise ValueError("Mismatched loop")
            if depth == 1 and "loop: active at depth" in logs:
                raise ValueError("Unexpected loop")
            return response

        for name, body in requests(p).items():
            if (out / "PAUSE").exists() or (root / "PAUSE").exists():
                raise SystemExit(75)
            key = answer_key(p, weights, depth, body)
            path = out / "answers" / (key + ".json")
            if stress and not path.exists():
                raise ValueError("Stress checks require previously generated answers")
            response, hit = cached(path, generate)
            result, reused = checked_grade(out, name, response, stress_cases if stress else cases)
            summary[name] = dict(
                answer=key,
                grade=result["grade"],
                passed=result["passed"],
                tokens=response["tokens"],
                generation_s=0 if hit else response["seconds"],
                cached=hit,
                grade_cached=reused,
            )
            print(time.ctime(), name, summary[name], flush=True)
    print("Evaluation seconds", round(time.monotonic() - started, 2))
    write(
        out
        / (
            ("stress-" if stress else "scores-")
            + digest([row["answer"] for row in summary.values()])
            + ".json"
        ),
        summary,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--stress", action="store_true", help="Run extra cases on cached answers only"
    )
    parser.add_argument("--candidate", type=Path, help="Folder containing fit-6/adapter")
    parser.add_argument("--depth", type=int, choices=[1, 3, 6], default=6)
    parser.add_argument("--omega", type=float, choices=[0.0, 0.3], default=0.3)
    args = parser.parse_args()
    parent, out = args.parent.resolve(), args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    root = (args.candidate or parent).resolve()
    with (parent / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, lambda *_: sys.exit(124))
        signal.alarm(340)
        p = api["source"](parent)
        if args.prepare:
            return prepare(out, p)
        p["omega"] = args.omega if args.depth > 1 else 0.0
        weights = {}
        if args.depth > 1:
            folder = root / "fit-6" / "adapter"
            weights = verify(folder, 6) if args.candidate else api["checked_weights"](parent)
            weights = dict(weights, metadata=sha(folder / "loop.json"))
        evaluate(root, out, p, args.depth, weights, stress=args.stress)


if __name__ == "__main__":
    main()
