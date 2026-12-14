"""Fast matched-depth return-line repairs. Only local synthetic tasks and isolated checks."""

import argparse
import ast
import fcntl
import json
import runpy
import time
from contextlib import ExitStack
from pathlib import Path

from repair_probes import DISCOVERY, TASKS, cases
from tokenizers import Tokenizer

from layerstream import livecodebench as lcb
from layerstream.deepseek_eval import sha
from layerstream.loop_panel import render
from layerstream.progression import digest, receipt_digest

rapid = runpy.run_path(str(Path(__file__).with_name("rapid-loop.py")))
quick, api = rapid["quick"], rapid["api"]


def request(p, tok, name, full=False):
    args, desc = TASKS[name]
    q = dict(
        question_content=desc
        + " All inputs are integers. Replace the missing return expression with one Python expression. No loops or comprehensions. math, comb and gcd are imported.",
        starter_code="class Solution:\n    def solve(self, " + args + "):\n        return ...",
    )
    prefix = (
        "import math\nfrom math import comb, gcd\nclass Solution:\n    def solve(self, "
        + args
        + "):\n        return"
    )
    if full:
        q.update(
            question_content=desc + " All inputs are integers.",
            starter_code="class Solution:\n    def solve(self, " + args + "):\n        pass",
        )
        prefix = ""
    ids = tok.encode(render("deepseek", q) + prefix, add_special_tokens=False).ids
    return dict(
        model=Path(p["model"]).name,
        prompt=ids,
        max_tokens=256 if full else 96,
        temperature=0.0,
        top_p=1.0,
        seed=p["seed"],
        stop=["```"] if full else ["\n", "```"],
    )


def score(name, response, seed, count, full=False, inputs=None):
    if response["finish_reason"] != "stop" or response.get("finish_cause") == "repetition_loop":
        return dict(status="unfinished", passed=0, total=count)
    text = response["text"].strip()
    try:
        body = ast.parse(text, mode="exec" if full else "eval")
    except (ValueError, SyntaxError, RecursionError):
        return dict(status="invalid", passed=0, total=count)
    if not full and any(isinstance(n, (ast.comprehension, ast.Lambda)) for n in ast.walk(body)):
        return dict(status="format", passed=0, total=count)
    code = (
        "import math\nfrom math import comb, gcd\nclass Solution:\n    def solve(self, "
        + TASKS[name][0]
        + "):\n        return "
        + text
        + "\n    def batch(self, rows):\n        return [self.solve(*args) for args in rows]"
    )
    if full:
        code = (
            text
            + "\nOriginal = Solution\nclass Solution:\n    def batch(self, rows):\n        return [Original().solve(*args) for args in rows]"
        )
    tests = list(cases(name, seed, count) if inputs is None else inputs)
    if not tests or len(tests) != count:
        raise ValueError("Unexpected test count")
    ans = lcb.run_case(code, "batch", json.dumps([args for args, _ in tests]))
    try:
        values = json.loads(ans) if ans is not None else None
    except (ValueError, RecursionError):
        values = None
    if not isinstance(values, list) or len(values) != len(tests):
        return dict(status="runtime", passed=0, total=count)
    passed = sum(type(v) is int and v == y for v, (_, y) in zip(values, tests, strict=True))
    return dict(status="pass" if passed == len(tests) else "wrong", passed=passed, total=len(tests))


def eligible(results, depth, target=6):
    """Run stock first, then try loops on misses, then check the single-pass control."""
    if depth == 0:
        return True
    if results["0"]["status"] == "pass":
        return False
    return depth == target or results[str(target)]["status"] == "pass"


def classify(results, target=6):
    """Conservative screen report. A missing control is never a win."""

    def status(depth):
        return results.get(str(depth), {}).get("status")

    if status(0) == "pass":
        return "stock_pass"
    if not status(0) or not status(target):
        return "pending"
    if status(target) != "pass":
        return "target_miss"
    if not status(1):
        return "pending"
    if status(1) == "pass":
        return "one_pass_match"
    if status(0) != "wrong" or status(1) != "wrong":
        return "inspect_control_failure"
    return "candidate"


def generation_key(p, weights, metadata, depth, body):
    # Sushi starts with --no-loop at depth zero, independent of the candidate.
    if depth == 0:
        return digest([p, "stock", depth, body])
    return digest([p, weights, metadata, depth, body])


def answer(dest, key, generate, reuse):
    """Reuse only matching requests, preserving a local receipt for independent audits."""
    path = dest / "answers" / (key + ".json")
    if not path.exists():
        for tag in reuse:
            other = dest.parent / tag / "answers" / path.name
            if other.exists():
                row = api["read"](other)
                if row.get("key") != key or row.get("receipt_sha") != receipt_digest(row):
                    raise ValueError("Invalid source receipt")
                path.parent.mkdir(parents=True, exist_ok=True)
                api["pin"](path, row)
                break
    return rapid["cached"](path, generate)


def grade(out, name, response, seed, count, full):
    tests = list(cases(name, seed, count))
    key = digest(
        [
            sha(Path(__file__)),
            sha(Path(lcb.__file__)),
            TASKS[name],
            full,
            tests,
            response["text"],
            response["finish_reason"],
            response.get("finish_cause"),
        ]
    )
    record, _ = rapid["cached"](
        out / "repairs" / "grades" / (key + ".json"),
        lambda: score(name, response, seed, count, full, tests),
    )
    return {field: record[field] for field in ("status", "passed", "total")}


def run(
    parent,
    candidate,
    out,
    depths,
    names,
    tag,
    seed,
    count,
    misses=False,
    full=False,
    screen=False,
    target=6,
    reuse=(),
    omega=0.0,
    max_tokens=None,
):
    if screen:
        depths = [0, target, 1]
    if any(not t.isidentifier() or t == tag for t in reuse):
        raise ValueError("Invalid source tag")
    p = api["source"](parent)
    p["omega"] = 0.0
    tok = Tokenizer.from_file(str(Path(p["model"]) / "tokenizer.json"))
    folder = candidate / "fit-6/adapter"
    weights = rapid["verify"](folder, 6)
    if api["read"](folder / "loop.json")["control"]:
        raise ValueError("Expected recurrent weights")
    bodies = {name: request(p, tok, name, full) for name in names}
    if max_tokens is not None:
        for body in bodies.values():
            body["max_tokens"] = max_tokens
    dest = out / "repairs" / tag
    dest.mkdir(parents=True, exist_ok=True)
    api["pin"](
        dest / "plan.json",
        dict(
            weights=weights,
            settings=digest(p),
            requests=digest(bodies),
            depths=depths,
            names=names,
            seed=seed,
            count=count,
            misses=misses,
            **({"screen": True} if screen else {}),
            **({"reuse": list(reuse)} if reuse else {}),
            **({"omega": omega} if omega else {}),
        ),
    )
    results = {}
    for depth in depths:
        p = dict(p, omega=omega if depth > 1 else 0.0)
        root = rapid["single_pass_view"](folder, out, weights) if depth == 1 else candidate
        with ExitStack() as stack:
            server = None

            def generate():
                nonlocal server
                if server is None:
                    server = stack.enter_context(
                        quick["sushi"](root, p, depth > 0, "repairs", depth=max(1, depth))
                    )
                port, log = server
                response = quick["submit"](port, body)
                rapid["verify_mode"](
                    log.read_text(errors="replace"), max(1, depth), p["omega"], depth == 1
                )
                return response

            for name, body in bodies.items():
                if (
                    any((path / "PAUSE").exists() for path in (out, parent, candidate, dest))
                    or (Path.home() / ".sushi/runs/QUIET").exists()
                ):
                    raise SystemExit(75)
                if misses and depth != 1 and results[name]["1"]["status"] == "pass":
                    continue
                if screen and not eligible(results.get(name, {}), depth, target):
                    continue
                metadata = sha(root / "fit-6/adapter/loop.json")
                key = generation_key(p, weights, metadata, depth, body)
                if depth == 0:
                    # Preserve earlier same-adapter studies without a fresh stock run.
                    legacy = digest([p, weights, metadata, depth, body])
                    if any(
                        (dest.parent / t / "answers" / (legacy + ".json")).exists()
                        for t in (tag, *reuse)
                    ):
                        key = legacy
                response, hit = answer(dest, key, generate, reuse)
                check = grade(out, name, response, seed, count, full)
                item = dict(
                    answer=key,
                    **check,
                    tokens=response["tokens"],
                    seconds=0 if hit else response["seconds"],
                )
                results.setdefault(name, {})[str(depth)] = item
                api["write"](dest / "results.json", results)
                print(
                    time.ctime(),
                    depth,
                    name,
                    check["status"],
                    check["passed"],
                    response["tokens"],
                    round(item["seconds"], 1),
                    flush=True,
                )
    if screen:
        summary = {}
        for name in names:
            summary.setdefault(classify(results[name], target), []).append(name)
        api["write"](dest / "screen.json", summary)
        print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "candidate", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--depths",
        nargs="+",
        type=int,
        choices=range(7),
        help="Override stock-first screening. 0 means stock, 1 applies both adapters once",
    )
    parser.add_argument("--names", nargs="+", choices=TASKS, default=list(DISCOVERY))
    parser.add_argument(
        "--full", action="store_true", help="Generate an entire method from its signature"
    )
    parser.add_argument("--seed", type=int, default=112)
    parser.add_argument("--count", type=int, default=180)
    parser.add_argument("--max-tokens", type=int, help="Override the answer budget for all arms")
    parser.add_argument(
        "--omega", type=float, default=0.0, help="LoopCD weight for depth >= 2 only"
    )
    parser.add_argument(
        "--target",
        type=int,
        choices=range(2, 7),
        default=6,
        help="Recurrent depth to compare in --screen mode",
    )
    parser.add_argument(
        "--reuse",
        nargs="+",
        default=(),
        help="Prior tags to check for identical generations. Grades require matching tests.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--misses", action="store_true")
    group.add_argument(
        "--screen",
        action="store_true",
        help="Run stock first, target depth on misses, and T1 on each target pass",
    )
    args = parser.parse_args()
    if args.screen and args.depths:
        parser.error("Choose --screen or explicit --depths")
    if args.depths is None:
        args.screen = not args.misses
        args.depths = [1, 6]
    if (
        not args.tag.isidentifier()
        or not 1 <= args.count <= 5000
        or (args.misses and args.depths[0] != 1)
        or (not args.screen and args.target != 6)
        or not 0 <= args.omega <= 1
        or (args.max_tokens is not None and not 1 <= args.max_tokens <= 1024)
        or len(set(args.names)) != len(args.names)
    ):
        parser.error("Invalid session settings")
    with (args.parent / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(**vars(args))
