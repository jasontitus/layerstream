"""Paired direct-code comparison on a fixed panel outside earlier benchmark splits."""

import argparse
import fcntl
import hashlib
import json
import runpy
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from layerstream import livecodebench as lcb
from layerstream.deepseek_eval import sha
from layerstream.loop_panel import prompt_ids
from layerstream.progression import digest

rapid = runpy.run_path(str(Path(__file__).with_name("rapid-loop.py")))
api, quick = rapid["api"], rapid["quick"]
SPLITS = (("easy", "leetcode", 2), ("medium", "leetcode", 4), ("hard", "atcoder", 4))


def fresh(p, bank):
    skip = set(lcb.IDS + p["dev"] + p["holdout"] + p["excluded"])
    selected = []
    for difficulty, platform, count in SPLITS:
        available = [
            r
            for r in bank
            if r["platform"] == platform
            and r["difficulty"] == difficulty
            and r["question_id"] not in skip
        ]
        if len(available) < count:
            raise ValueError("Insufficient unused problems")
        selected.extend(
            sorted(
                available,
                key=lambda r: hashlib.sha256(
                    ("rapid-fresh-v1-" + r["question_id"]).encode()
                ).digest(),
            )[:count]
        )
    return selected


def adapter(folder):
    weights = rapid["verify"](folder, 6)
    if api["read"](folder / "loop.json")["control"]:
        raise ValueError("Expected a T6 checkpoint")
    return dict(weights, metadata=sha(folder / "loop.json"))


def run(parent, before, after, out, *, check_wins=False):
    out.mkdir(parents=True, exist_ok=True)
    p = api["source"](parent)
    p["omega"] = 0.0
    questions = fresh(p, lcb.load(p["bank"], entire=True))
    arms = {
        "stock": (parent, 1, {}),
        "before": (before, 6, adapter(before / "fit-6/adapter")),
        "after": (after, 6, adapter(after / "fit-6/adapter")),
    }
    if {k: v for k, v in arms["before"][2].items() if k != "metadata"} == {
        k: v for k, v in arms["after"][2].items() if k != "metadata"
    }:
        raise ValueError("Weights did not change")
    requests = {
        r["question_id"]: dict(
            model=Path(p["model"]).name,
            prompt=prompt_ids(p["model"], "deepseek", r),
            max_tokens=768,
            temperature=0.0,
            seed=p["seed"],
            top_p=1.0,
            stop=["```"],
        )
        for r in questions
    }
    manifest = dict(
        arms={arm: [depth, weights] for arm, (_, depth, weights) in arms.items()},
        settings=digest(p),
        questions=list(requests),
        request_sha=digest(requests),
        bank=lcb.SHA256,
        grader=sha(Path(lcb.__file__)),
        max_tokens=768,
        check_wins=check_wins,
    )
    api["pin"](out / "manifest.json", manifest)

    def check():
        if (
            any((path / "PAUSE").exists() for path in (out, parent, before, after, out.parent))
            or (Path.home() / ".sushi/runs/QUIET").exists()
        ):
            raise SystemExit(75)

    def grade(q, response, arm, answer, hit):
        key = digest(
            [manifest["bank"], manifest["grader"], q["question_id"], lcb.extract(response)]
        )
        grade, reused = rapid["cached"](
            out / "grades" / (key + ".json"), lambda: dict(status=lcb.grade_one(q, response))
        )
        result = dict(
            question=q["question_id"],
            difficulty=q["difficulty"],
            arm=arm,
            answer=answer,
            status=grade["status"],
            tokens=response["tokens"],
            generation_s=response["seconds"],
            cached=hit,
            grade_cached=reused,
        )
        api["write"](out / f"{arm}-{q['question_id']}.json", result)
        return result

    with ThreadPoolExecutor(max_workers=1) as worker:
        futures = []
        for arm in [*arms, *(["one-pass"] if check_wins else [])]:
            selected = questions
            control = arm == "one-pass"
            if control:
                # Confirm whether new solves still work if the same learned
                # matrices are applied just once. Never use this subset as a rate.
                grades = {
                    (r["arm"], r["question"]): r["status"] for r in (f.result() for f in futures)
                }
                selected = [
                    q
                    for q in questions
                    if grades["after", q["question_id"]] == "passed"
                    and any(grades[k, q["question_id"]] != "passed" for k in ("stock", "before"))
                ]
                if not selected:
                    continue
                folder = after / "fit-6/adapter"
                tensors = rapid["verify"](folder, 6)
                root = rapid["single_pass_view"](folder, out, tensors)
                depth = 1
                weights = dict(tensors, metadata=sha(root / "fit-6/adapter/loop.json"))
            else:
                root, depth, weights = arms[arm]
            with ExitStack() as stack:
                server = None

                def generate():
                    nonlocal server
                    if server is None:
                        server = stack.enter_context(
                            quick["sushi"](
                                root, p, depth > 1 or control, "fresh-panel", depth=depth
                            )
                        )
                    port, log = server
                    response = quick["submit"](port, body)
                    rapid["verify_mode"](log.read_text(errors="replace"), depth, 0, control)
                    return response

                for q in selected:
                    check()
                    body = requests[q["question_id"]]
                    key = rapid["answer_key"](p, weights, depth, body)
                    response, hit = rapid["cached"](out / "answers" / (key + ".json"), generate)
                    futures.append(worker.submit(grade, q, response, arm, key, hit))
                    print(
                        time.ctime(),
                        arm,
                        q["question_id"],
                        response["tokens"],
                        "cache" if hit else round(response["seconds"], 1),
                        flush=True,
                    )
                    for task in futures:
                        if task.done():
                            task.result()
        results = [f.result() for f in futures]
    scores = {arm: sum(r["status"] == "passed" for r in results if r["arm"] == arm) for arm in arms}
    api["write"](out / "results.json", dict(scores=scores, rows=results))
    print(json.dumps(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "before", "after", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--check-wins",
        action="store_true",
        help="Replay wins with identical LoRA weights at one pass",
    )
    args = parser.parse_args()
    with (args.parent / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(**vars(args))
