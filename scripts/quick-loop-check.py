"""Bounded code-only generation diagnostic. No benchmark holdout and no training."""

import argparse
import fcntl
import runpy
import time
from pathlib import Path

from layerstream.livecodebench import load
from layerstream.loop_panel import grade_public, prompt_ids, verify_prompt_usage
from layerstream.progression import digest, finish_cause, receipt_digest

api = runpy.run_path(str(Path(__file__).with_name("loop-followup.py")))
sushi = api["api"]["sushi"]
call = api["api"]["call"]
write = api["write"]
read = api["read"]
MODES = {**api["ARMS"], "t6-off": 6}


def first_shared_timeout(root, p):
    """A format diagnostic on the earliest development item both models truncated."""
    for i, key in enumerate(p["dev"], 1):
        saved = [read(root / f"dev-{i}-{arm}.json") for arm in ("stock", "t6")]
        for arm, row in zip(("stock", "t6"), saved, strict=True):
            if (row["id"], row["arm"], row["receipt_sha"]) != (key, arm, receipt_digest(row)):
                raise ValueError("Incorrect baseline receipt")
        if all(a["finish_reason"] == "length" for a in saved):
            return key, i
    raise ValueError("No paired truncation to reproduce")


def submit(port, body):
    started = time.monotonic()
    result = call(port, "/v1/completions", body, timeout=300)
    verify_prompt_usage(result, body["prompt"])
    choice = result["choices"][0]
    tokens = result["usage"]["completion_tokens"]
    if choice["finish_reason"] not in {"stop", "length"} or not 0 < tokens <= body["max_tokens"]:
        raise RuntimeError("Invalid completion")
    return dict(
        text=choice["text"],
        finish_reason=choice["finish_reason"],
        finish_cause=finish_cause(choice),
        tokens=tokens,
        prompt_tokens=len(body["prompt"]),
        seconds=time.monotonic() - started,
    )


def run(root, arms, task=None):
    p = api["source"](root)
    weights = api["checked_weights"](root)
    out = root / "quick-check" / "token-ids"
    if task is None:
        key, index = first_shared_timeout(root, p)
        q = next(q for q in load(p["bank"], entire=True) if q["question_id"] == key)
        check = dict(dev_index=index, public_tests=digest(q["public_test_cases"]))
    else:
        out = out / task
        description, starter = api["question"](task).rsplit("\n\n", 1)
        q = dict(question_content=description, starter_code=starter)
        check = dict(task=task, tests=digest(list(api["cases"](task))))
    out.mkdir(exist_ok=True, parents=True)
    if "no-coda" in arms:
        api["no_coda"](root, out / "no-coda")
    body = dict(
        model=Path(p["model"]).name,
        prompt=prompt_ids(p["model"], "deepseek", q),
        max_tokens=768,
        temperature=0.0,
        seed=p["seed"],
        top_p=1.0,
        stop=["```"],
    )
    lock = dict(weights=weights, check=check, settings=digest(p), request=digest(body), arms=MODES)
    api["pin"](out / "design.json", lock)
    for arm in arms:
        if (root / "PAUSE").exists():
            raise SystemExit(75)
        path = out / (arm + ".json")
        target = out / arm if arm == "no-coda" else root
        candidate = weights
        if arm in ("entry", "concise"):
            target = root / "followup" / arm
            plan = read(target / "plan.json")
            if plan["initial_weights"] != weights or plan["entry_only"] != (arm == "entry"):
                raise ValueError("Different training base or recipe")
            candidate = api["checked_weights"](target)
        depth = MODES[arm]
        settings = dict(p, omega=0.0) if arm == "t6-off" else p
        pin = digest(
            [
                lock,
                arm,
                candidate,
                settings["omega"],
                api["sha"](target / "fit-6/adapter/loop.json"),
            ]
        )
        if path.exists():
            answer = read(path)
            if answer["pin"] != pin or receipt_digest(answer) != answer["receipt_sha"]:
                raise ValueError("Mismatched diagnostic")
        else:
            print(time.ctime(), arm, task or f"dev {index}", "generating", flush=True)
            with sushi(target, settings, depth > 1, "quick-" + arm, depth=depth) as (port, log):
                answer = submit(port, body)
                logs = log.read_text(errors="replace")
                if depth > 1:
                    if (
                        f"active at depth {depth} (6 trained" not in logs
                        or f"cd_omega={settings['omega']:.2f}" not in logs
                    ):
                        raise ValueError("Bad loop configuration")
                elif "loop: active at depth" in logs:
                    raise ValueError("Unexpected loop")
            answer["pin"] = pin
            answer["receipt_sha"] = receipt_digest(answer)
            write(path, answer)
        if "grade" not in answer:
            if task is None:
                answer["grade"] = grade_public(q, answer)
            else:
                answer["grade"], answer["passed_prefix"] = api["grade"](task, answer)
            answer["receipt_sha"] = receipt_digest(answer)
            write(path, answer)
        print(
            time.ctime(),
            arm,
            answer["tokens"],
            answer["grade"],
            digest(answer["text"])[:12],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arms", choices=list(MODES), nargs="+")
    parser.add_argument("--task", choices=api["NAMES"], help="Use a separate original exercise")
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root / "results.json").exists():
            raise ValueError("Wait for the original control to finish")
        run(root, args.arms, args.task)
