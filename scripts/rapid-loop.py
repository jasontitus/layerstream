"""Cached two-question DeepSeek diagnostic. No benchmark selection or holdout access."""

import argparse
import fcntl
import inspect
import json
import runpy
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from rapid_examples import DEPENDENCIES, NAMES, TRANSFER, cases, stress_cases, task, training_row
from skill_probes import PROBES as SKILL_PROBES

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
PROBES = NAMES + TRANSFER + DEPENDENCIES + tuple(SKILL_PROBES)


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
        inspect.getsource(grade),
        inspect.getsource(api["raw"]),
    ]
    return cached(
        out / "grades" / (digest(identity) + ".json"), lambda: grade(name, response, inputs)
    )


def prepare(out, p):
    row = training_row()
    guard = Guard(lcb.load(p["bank"], entire=True))
    guard.methods.add(NAMES[1].casefold())
    guard.methods.update(n.casefold() for n in TRANSFER + DEPENDENCIES)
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
    if "panel" in p:
        names = p["panel"]
    else:
        names = (
            DEPENDENCIES if p.get("dependencies") else TRANSFER if p.get("transfer_pair") else NAMES
        )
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
        for name in names
    }


def answer_key(p, weights, depth, body, name=None):
    if "panel" in p:
        # The order and other members of the panel don't change an individual request.
        p = dict(p)
        del p["panel"]
        if name in TRANSFER:
            p["transfer_pair"] = True
        elif name in DEPENDENCIES:
            p["dependencies"] = True
        elif name not in NAMES and name not in SKILL_PROBES:
            raise ValueError("Unknown probe")
    return digest([body, depth, p, weights])


def single_pass_view(folder, out, weights):
    """Bind the same core and coda LoRAs to visit zero in an isolated Sushi view."""
    meta = read(folder / "loop.json")
    meta["control"] = True
    root = out / "one-pass" / digest([str(folder), meta])
    dest = root / "fit-6" / "adapter"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("core", "coda", "entry.safetensors"):
        target = (folder / name).resolve(strict=True)
        link = dest / name
        if not link.is_symlink() and not link.exists():
            link.symlink_to(target)
        if link.resolve(strict=True) != target:
            raise ValueError("Wrong control weights")
    api["pin"](dest / "loop.json", meta)
    if verify(dest, 6) != weights:
        raise ValueError("LoRA weights changed in control view")
    return root


def verify_mode(logs, depth, omega, control):
    if control:
        if (
            depth != 1
            or omega != 0
            or "control export)" not in logs
            or "active at depth 1 (6 trained, 0 extra ring(s), cd_omega=0.00" not in logs
        ):
            raise ValueError("Missing active single-pass LoRA control")
    elif depth > 1:
        if (
            f"active at depth {depth} (6 trained" not in logs
            or f"cd_omega={omega:.2f}" not in logs
            or "control export)" in logs
        ):
            raise ValueError("Mismatched loop")
    elif "loop: active at depth" in logs:
        raise ValueError("Unexpected loop")


def evaluate(
    root,
    out,
    p,
    depth,
    weights,
    *,
    stress=False,
    control=False,
    check_passes=False,
    question=None,
    gate=None,
    replay_only=False,
    prepared=None,
):
    if control and (depth != 1 or not weights or p["omega"] != 0):
        raise ValueError("Expected one pass with adapters and no LoopCD")
    started = time.monotonic()
    if gate is not None:
        if stress or question:
            raise ValueError("A gate requires a panel")
        check_passes = True
    summary = {}
    with ExitStack() as stack:
        server = None

        def generate():
            nonlocal server
            if server is None:
                server = stack.enter_context(
                    quick["sushi"](root, p, depth > 1 or control, "rapid", depth=depth)
                )
            port, log = server
            response = quick["submit"](port, body)
            logs = log.read_text(errors="replace")
            verify_mode(logs, depth, p["omega"], control)
            return response

        prompts = requests(p) if prepared is None else prepared
        if gate is not None:
            if gate not in prompts:
                raise ValueError("Gate outside selected panel")
            prompts = {gate: prompts[gate], **prompts}
        if question is not None:
            if question not in prompts:
                raise ValueError("Question outside the selected pair")
            prompts = {question: prompts[question]}

        def score(name, key, response, hit):
            result, reused = checked_grade(out, name, response, stress_cases if stress else cases)
            item = dict(
                answer=key,
                grade=result["grade"],
                passed=result["passed"],
                tokens=response["tokens"],
                generation_s=0 if hit else response["seconds"],
                cached=hit,
                grade_cached=reused,
            )
            if check_passes and result["grade"] == "pass":
                extra, hot = checked_grade(out, name, response, stress_cases)
                item.update(stress_passed=extra["passed"], stress_cached=hot, grade=extra["grade"])
            print(time.ctime(), name, item, flush=True)
            return item

        # The pinned runner decodes a single sequence. Overlap the CPU sandbox with
        # the next decode, keeping at most one grade in flight. A gate runs first.
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        pending = None
        for name, body in prompts.items():
            if (out / "PAUSE").exists() or (root / "PAUSE").exists():
                raise SystemExit(75)
            key = answer_key(p, weights, depth, body, name)
            path = out / "answers" / (key + ".json")
            if (stress or replay_only) and not path.exists():
                raise ValueError("Replay requires previously generated answers")
            response, hit = cached(path, generate)
            if pending:
                summary[pending[0]] = pending[1].result()
                pending = None
            if name == gate:
                summary[name] = score(name, key, response, hit)
                if summary[name]["grade"] != "pass":
                    print("Gate failed. Skipped", list(prompts)[1:], flush=True)
                    break
            else:
                pending = (name, pool.submit(score, name, key, response, hit))
        if pending:
            summary[pending[0]] = pending[1].result()
    print("Evaluation seconds", round(time.monotonic() - started, 2))
    write(
        out
        / (
            ("stress-" if stress else "checked-" if check_passes else "scores-")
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
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--transfer", action="store_true", help="Run the harder untrained pair")
    group.add_argument("--dependencies", action="store_true", help="Run the DAG and subset pair")
    parser.add_argument(
        "--stress", action="store_true", help="Run extra cases on cached answers only"
    )
    parser.add_argument(
        "--check-passes", action="store_true", help="Require stress checks on every passing program"
    )
    group.add_argument("--panel", nargs="+", choices=PROBES, help="Ordered diagnostic questions")
    parser.add_argument(
        "--gate",
        choices=PROBES,
        help="Require all small and stress tests here before evaluating the rest",
    )
    parser.add_argument("--replay-only", action="store_true", help="Refuse generation cache misses")
    parser.add_argument(
        "--candidate",
        type=Path,
        action="append",
        help="Folder containing fit-6/adapter. Repeat to screen multiple variants.",
    )
    parser.add_argument(
        "--question",
        choices=NAMES + TRANSFER + DEPENDENCIES,
        help="Evaluate one question from the selected pair using its existing cache",
    )
    parser.add_argument("--depth", type=int, choices=[1, 2, 3, 4, 5, 6], default=6)
    parser.add_argument("--omega", type=float, choices=[0.0, 0.3])
    parser.add_argument(
        "--single-pass-lora",
        action="store_true",
        help="For depth 1, apply both LoRA groups once instead of running stock",
    )
    args = parser.parse_args()
    if args.gate and (args.stress or args.question or args.prepare):
        parser.error("--gate runs first on a standard panel")
    if args.panel and len(set(args.panel)) != len(args.panel):
        parser.error("Duplicate panel questions")
    if args.prepare and args.stress:
        parser.error("--stress requires cached answers")
    if args.check_passes and (args.prepare or args.stress):
        parser.error("--check-passes requires a standard evaluation")
    if args.prepare and args.question:
        parser.error("--question is for evaluation only")
    if args.single_pass_lora and args.depth != 1:
        parser.error("--single-pass-lora requires --depth 1")
    if args.depth == 1 and args.candidate and not args.single_pass_lora:
        parser.error(
            "Use --single-pass-lora to evaluate candidates at depth 1 or omit --candidate for stock"
        )
    if args.depth == 1 and args.omega:
        parser.error("LoopCD needs multiple passes")
    parent, out = args.parent.resolve(), args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    with (parent / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, lambda *_: sys.exit(124))
        signal.alarm(340)
        p = api["source"](parent)
        if args.prepare:
            return prepare(out, p)
        if args.transfer:
            p["transfer_pair"] = True
        if args.dependencies:
            p["dependencies"] = True
        if args.panel:
            p["panel"] = args.panel
        p["omega"] = (0.3 if args.omega is None else args.omega) if args.depth > 1 else 0.0
        prepared = requests(p)
        planned = [args.question] if args.question else list(prepared)
        sweep = out / f"sweep-{time.time_ns()}.json"
        rows = []
        for candidate in args.candidate or [None]:
            signal.alarm(340)
            started = time.monotonic()
            root = (candidate or parent).resolve()
            if (parent / "PAUSE").exists() or (root / "PAUSE").exists() or (out / "PAUSE").exists():
                raise SystemExit(75)
            print("Candidate", root, flush=True)
            weights = {}
            if args.depth > 1 or args.single_pass_lora:
                folder = root / "fit-6" / "adapter"
                weights = verify(folder, 6) if candidate else api["checked_weights"](parent)
                if args.single_pass_lora:
                    root = single_pass_view(folder, out, weights)
                    folder = root / "fit-6" / "adapter"
                elif read(folder / "loop.json")["control"]:
                    parser.error("A control checkpoint requires --depth 1 --single-pass-lora")
                weights = dict(weights, metadata=sha(folder / "loop.json"))
            results = evaluate(
                root,
                out,
                p,
                args.depth,
                weights,
                stress=args.stress,
                control=args.single_pass_lora,
                check_passes=args.check_passes,
                question=args.question,
                gate=args.gate,
                replay_only=args.replay_only,
                prepared=prepared,
            )
            if args.gate or args.panel or len(args.candidate or []) > 1:
                rows.append(
                    dict(
                        candidate=str(candidate.resolve() if candidate else parent),
                        depth=args.depth,
                        gate=args.gate,
                        omega=p["omega"],
                        answers=results,
                        skipped=[name for name in planned if name not in results],
                        passed=sum(item["grade"] == "pass" for item in results.values()),
                        elapsed_s=round(time.monotonic() - started, 3),
                    )
                )
                write(sweep, rows)
        if rows:
            print("Sweep", sweep, flush=True)


if __name__ == "__main__":
    main()
