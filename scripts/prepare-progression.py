"""Freeze the 1017 depth curriculum and held-out LiveCodeBench comparison."""

import argparse
import ast
import hashlib
import json
import random
from pathlib import Path

from layerstream.deepseek_eval import sha
from layerstream.eval_guard import Guard
from layerstream.livecodebench import load, run_case


def exercises(path):
    result = []
    for part in path.read_text().split("\n@")[1:]:
        header, *body, check = part.strip().splitlines()
        name, desc = header.split(" | ")
        code = "\n".join(body)
        tree = ast.parse(code)
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        assert check.startswith("assert ")
        result.append(
            (
                dict(
                    source_id="original-" + name,
                    prompt=f"Implement {func.name}({ast.unparse(func.args)}) in Python 3. {desc} Return one fenced Python code block.",
                    completion=f"```python\n{code}\n```",
                ),
                code + "\n" + check,
            )
        )
    if len(result) != 52 or len(set(r["source_id"] for r, _ in result)) != 52:
        raise ValueError("Expected 48 tasks and 4 separate validation tasks")
    return result


def panel(rows, retired):
    rng = random.Random(1017)
    by_source = [[], []]
    for q in sorted(rows, key=lambda q: q["question_id"]):
        text = q["question_content"].lower()
        if (
            q["question_id"] in retired
            or q["difficulty"] != "hard"
            or any(
                s in text
                for s in (
                    "any one",
                    "multiple answers",
                    "any of them",
                    "any valid",
                    "any such",
                    "print any",
                    "any order",
                    "accepted if",
                    "multiple solutions",
                )
            )
        ):
            continue
        by_source[int(bool(q["starter_code"]))].append(q)
    seen = set()
    result = [[], []]
    for bucket in by_source:
        rng.shuffle(bucket)
        used = 0
        for row in bucket:
            if row["contest_id"] not in seen:
                seen.add(row["contest_id"])
                result[used % 2].append(row["question_id"])
                used += 1
                if used == 8:
                    break
        if used != 8:
            raise ValueError("Not enough independent contests")
    for items in result:
        rng.shuffle(items)
    return result


def main(dest):
    source = Path("examples/progressive-coding.txt")
    config = json.loads(Path("runs/loop-lab/study.json").read_text())
    rows = load(config["bank"], entire=True)
    guard = Guard(rows)
    retired = set()
    for pattern in ("../mlx-stq-trainer/bench/lcb*.txt", "../dsv41-loop-eval/bench_data/*.txt"):
        for file in Path(".").glob(pattern):
            retired.update(file.read_text().split())
    for path in Path("runs").glob("**/session.json"):
        cfg = json.loads(path.read_text()).get("args", {})
        for split in ("dev", "holdout"):
            retired.update(cfg.get(split, []))
        if "dev" in cfg:
            for pattern in ("base.json", "*/answers.json", "final.json"):
                for file in path.parent.glob(pattern):
                    for item in json.loads(file.read_text()).values():
                        if isinstance(item, dict):
                            guard.protect(item.get("text", ""), answer=True)
    for path in Path("runs/loop-lab").rglob("answers.jsonl"):
        for row in map(json.loads, path.read_text().splitlines()):
            retired.add(row["id"])
            guard.protect(row["text"], answer=True)
    dev, holdout = panel(rows, retired)
    tasks = exercises(source)
    for row, _ in tasks:
        guard.check(row, row["source_id"])
    print(
        "Screened",
        len(tasks),
        "examples against",
        guard.count,
        "questions and",
        len(guard.answers),
        "prior answers",
        flush=True,
    )
    for i in range(0, len(tasks), 4):
        cases = tasks[i : i + 4]
        program = "\n".join(code for _, code in cases) + "\nprint('passed')"
        if run_case(program, None, "") != "passed\n":
            for row, code in cases:
                if run_case(code + "\nprint('passed')", None, "") != "passed\n":
                    raise ValueError("Broken exercise " + row["source_id"])
            raise ValueError("Combined test failed")
    dest.mkdir(exist_ok=True, parents=True)
    files = {}
    for i, key in enumerate(["T3", "T4", "T5", "T6", "validation"]):
        path = dest / (key + ".jsonl")
        data = "".join(json.dumps(r) + "\n" for r, _ in tasks[12 * i : 12 * i + 12])
        if path.exists() and path.read_text() != data:
            raise ValueError("Study already exists with different data")
        if not path.exists():
            path.write_text(data)
        files[path.name] = sha(path)
    plan = dict(
        **config["models"]["deepseek"],
        binary=config["binary"],
        binary_sha=sha(Path(config["binary"])),
        bank=config["bank"],
        bank_sha=sha(Path(config["bank"])),
        dev=dev,
        holdout=holdout,
        excluded=sorted(retired),
        source=sha(source),
        protected_answers=len(guard.answers),
        files=files,
        seed=1017,
        steps=6,
        batch=2,
        lr=0.00005,
        gate_mult=5,
        depths=[3, 4, 5, 6],
        max_tokens=16384,
        reasoning_budget_tokens=12288,
        effort="high",
        memory_gib=36,
        temperature=0,
        omega=0.3,
        criterion="One fixed candidate T6 vs stock. Require more public passes and no more incomplete answers on development. If eligible, run both once on independent contests with public and private tests. Retire that set. No further selection.",
    )
    raw = json.dumps(plan, indent=2).encode()
    with (dest / "plan.json").open("xb") as f:
        f.write(raw)
    print("Locked", hashlib.sha256(raw).hexdigest(), dev, "held", len(holdout))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    main(p.parse_args().dest)
