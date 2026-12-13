"""Compare layouts and recurrence on two original mini-projects after the contest study."""

import argparse
import fcntl
import json
import runpy
import time
from pathlib import Path

from layerstream.contract_probe import PROJECTS, cases, grade, question
from layerstream.deepseek_eval import sha
from layerstream.livecodebench import load
from layerstream.loop_panel import grade_public
from layerstream.progression import digest, pack_stamp, payload, receipt_digest

grade_api = runpy.run_path(str(Path(__file__).with_name("grade-progression.py")))
generate, write = grade_api["generate"], grade_api["write"]


def run(root):
    study = root / "plan.json"
    if (root / "plan.sha256").read_text() != sha(study):
        raise ValueError("Changed study")
    if not (root / "results.json").exists():
        raise ValueError("Complete main comparison first")
    p = json.loads((root / "generation-settings.json").read_text())
    if p != json.loads(study.read_text()) or sha(Path(p["binary"])) != p["binary_sha"]:
        raise ValueError("Different Sushi configuration")
    if pack_stamp(p["model"]) != p["pack_stamp"] or sha(Path(p["metallib"])) != p["metallib_sha"]:
        raise ValueError("Changed model pack")
    weights = json.loads((root / "fit-6" / "done.json").read_text())["weights"]
    adapter = root / "fit-6" / "adapter"
    if any(sha(adapter / k) != v for k, v in weights.items()):
        raise ValueError("Changed adapter")
    out = root / "contracts"
    out.mkdir(exist_ok=True)
    design = dict(
        study=sha(study),
        weights=weights,
        loop=sha(adapter / "loop.json"),
        prompts=[digest(question(name, split)) for name in PROJECTS for split in (False, True)],
        tests=[digest(list(cases(name))) for name in PROJECTS],
        arms={"stock": [1, 0.0], "t3": [3, p["omega"]], "t6": [6, p["omega"]], "t6-off": [6, 0.0]},
        dev_control="first of each input format",
        grader=sha(Path(__file__).parents[1] / "src/layerstream/contract_probe.py"),
    )
    lock = out / "design.json"
    if not lock.exists():
        write(lock, design)
    if json.loads(lock.read_text()) != design:
        raise ValueError("Changed repair probe")
    # Fixed diagnostic only. Never select on this comparison.
    bank = {q["question_id"]: q for q in load(p["bank"], entire=True)}
    seen = set()
    controls = {}
    for i, key in enumerate(p["dev"], 1):
        q = bank[key]
        kind = "method" if q["starter_code"].strip() else "stdin"
        if kind in seen:
            continue
        seen.add(kind)
        body = payload(p, q)
        tag = f"control-dev-{i}-t6-off"
        path = out / (tag + ".json")
        base = json.loads((root / f"dev-{i}-t6.json").read_text())
        if base["receipt_sha"] != receipt_digest(base) or base["request_sha"] != digest(body):
            raise ValueError("Changed T6 reference")
        pin = digest([design, tag, body])
        if (root / "PAUSE").exists():
            raise SystemExit(75)
        if not path.exists():
            print(time.ctime(), tag, "generating", flush=True)
            start = time.monotonic()
            ans = generate(root, dict(p, omega=0.0), 6, tag, body)
            ans.update(pin=pin, seconds=time.monotonic() - start)
            ans["receipt_sha"] = receipt_digest(ans)
            write(path, ans)
        ans = json.loads(path.read_text())
        if ans["pin"] != pin or ans["receipt_sha"] != receipt_digest(ans):
            raise ValueError("Changed control")
        if "grade" not in ans:
            ans["grade"] = grade_public(q, ans)
            ans["receipt_sha"] = receipt_digest(ans)
            write(path, ans)
        controls[kind] = dict(
            id=key,
            on=base["grade"],
            off=ans["grade"],
            same=ans["text"] == base["text"],
            on_tokens=base["tokens"],
            off_tokens=ans["tokens"],
        )
        write(out / "controls.json", controls)
        print(time.ctime(), tag, ans["grade"], flush=True)
    summary = {}
    for j, (name, split) in enumerate((n, s) for n in PROJECTS for s in (False, True)):
        body = payload(p, dict(starter_code="", question_content=""))
        body["messages"][0]["content"] = question(name, split)
        task = name + ("-multi" if split else "-single")
        summary[task] = {}
        arms = list(design["arms"])
        for arm in arms[j:] + arms[:j]:
            depth, omega = design["arms"][arm]
            if (root / "PAUSE").exists():
                raise SystemExit(75)
            tag = f"repair-{task}-{arm}"
            path = out / (tag + ".json")
            pin = digest([design, task, arm, body])
            if path.exists():
                ans = json.loads(path.read_text())
                if ans["pin"] != pin or ans["receipt_sha"] != receipt_digest(ans):
                    raise ValueError("Different prior answer")
            else:
                print(time.ctime(), tag, "generating", flush=True)
                start = time.monotonic()
                ans = generate(root, dict(p, omega=omega), depth, tag, body)
                ans.update(pin=pin, seconds=time.monotonic() - start)
                ans["receipt_sha"] = receipt_digest(ans)
                write(path, ans)
            if "grade" not in ans:
                ans.update(grade(name, split, ans))
                ans["receipt_sha"] = receipt_digest(ans)
                write(path, ans)
            summary[task][arm] = {
                k: v
                for k, v in ans.items()
                if k in ("tokens", "seconds", "grade", "passed_cases", "reasoning_capped")
            }
            write(out / "summary.json", summary)
            print(time.ctime(), tag, ans["grade"], ans["tokens"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root.resolve()
    with (root / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root)
