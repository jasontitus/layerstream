"""Screen the pinned Flash 1017 corpus for native, complete competitive coding solutions."""

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

from layerstream.deepseek_data import Encoder
from layerstream.deepseek_eval import sha
from layerstream.eval_guard import Contamination, Guard, spans, words
from layerstream.livecodebench import load, matches, run_case

SHA = "06015f6c58c71a02d5d07e9f7073637c12a9c447d531c7f902c984eb6e9e7a82"
IO = re.compile(r"^Input[ \t]*\n(.*?)^Output[ \t]*\n(.*?)(?=^Input[ \t]*$|^-----|\Z)", re.S | re.M)


def sample_io(task):
    return [
        (a.strip() + "\n", b.strip())
        for a, b in IO.findall(task.partition("-----Examples-----")[2])
        if a.strip() and b.strip()
    ]


def protection(root):
    from layerstream.contract_probe import PROJECTS, question

    plan = json.loads((root / "plan.json").read_text())
    rows = load(plan["bank"], entire=True)
    guard = Guard(rows)
    for name in PROJECTS:
        for split in (False, True):
            guard.protect(question(name, split))
    ngrams = set().union(*(spans(words(q["question_content"]), 13) for q in rows))
    for p in Path("runs/loop-lab").rglob("answers.jsonl"):
        for a in map(json.loads, p.read_text().splitlines()):
            guard.protect(a["text"], answer=True)
    for p in root.glob("dev-*.json"):
        guard.protect(json.loads(p.read_text())["text"], answer=True)
    for path in (root / "quick-check").rglob("*.json"):
        text = json.loads(path.read_text()).get("text")
        if text:
            guard.protect(text, answer=True)
    for directory in [
        "data-loop-pilot",
        "data-loop-live",
        "use-case-study/trials",
        "harder-lcb/trials",
    ]:
        for pattern in ["base.json", "*/answers.json", "final.json"]:
            for p in (Path("runs") / directory).glob(pattern):
                for answer in json.loads(p.read_text()).values():
                    if isinstance(answer, dict):
                        guard.protect(answer.get("text", ""), answer=True)
    return guard, ngrams, plan


def inspect_row(r, guard, protected, encoder, counts):
    meta = r["meta"]
    if (
        meta["upstream_dataset"] != "open-r1/codeforces"
        or meta["teacher_model"] != "DeepSeek-V4.1-Flash-1017"
        or meta["split"] != "train"
    ):
        return
    counts["codeforces"] += 1
    if not 2420 <= meta["total_tokens"] <= 4300:
        return
    task = r["input"].partition("# Your code here\n```")[2].strip()
    cases = sample_io(task)
    if (
        not task
        or len(cases) < 2
        or any(
            s in task.lower()
            for s in [
                "interactive",
                "any valid",
                "multiple answers",
                "print any",
                "any order",
                "any of them",
                "error does not exceed",
            ]
        )
    ):
        return
    chunks = re.fullmatch(
        r"\s*<think>(.*?)</think>\s*(```python\n(.*?)\n```)\s*", r["output"], re.S
    )
    if not chunks:
        return
    reason, answer, code = chunks.groups()
    if (
        not 220 <= len(code) <= 4000
        or "```" in code
        or len(re.findall(r"(?m)^\s*#", code)) > len(code.splitlines()) * 0.25
    ):
        return
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return
    allowed = {
        "sys",
        "collections",
        "itertools",
        "math",
        "functools",
        "bisect",
        "heapq",
        "operator",
        "array",
        "typing",
        "fractions",
        "string",
        "decimal",
        "statistics",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(n.name not in allowed for n in node.names):
            return
        if isinstance(node, ast.ImportFrom) and node.module not in allowed:
            return
        if isinstance(node, ast.Name) and node.id in {
            "exec",
            "eval",
            "open",
            "compile",
            "__import__",
        }:
            return
    counts["structured"] += 1
    row = dict(
        source_id="codeforces-" + meta["source_id"],
        prompt=task
        + "\n\nSolve in Python 3 using standard input and output. Return one complete fenced Python program.",
        reasoning_content=reason,
        completion=answer,
    )
    if any(not protected.isdisjoint(spans(words(t), 13)) for t in [task, reason, code]):
        counts["excluded_overlap"] += 1
        return
    try:
        guard.check(row, "contest pool")
        ex = encoder.encode(row, "candidate")
    except (Contamination, ValueError):
        counts["excluded_guard"] += 1
        return
    think = len(encoder.encoder.ids(reason))
    if ex.seq_len > 4096 or think < 2048:
        return
    return dict(row=row, id=r["id"], length=ex.seq_len, think=think, code=code, cases=cases)


def collect(source, root, dest):
    if sha(source) != SHA:
        raise ValueError("Wrong source revision")
    guard, protected, plan = protection(root)
    encoder = Encoder(Path(plan["model"]))
    counts = Counter()
    dest.mkdir(exist_ok=True, parents=True)
    seen = set()
    with source.open() as src, (dest / "candidates.jsonl").open("x") as out:
        for line in src:
            rec = inspect_row(json.loads(line), guard, protected, encoder, counts)
            if rec and rec["row"]["source_id"] not in seen:
                seen.add(rec["row"]["source_id"])
                print(json.dumps(rec), file=out)
    print(dict(counts), len(seen), flush=True)


def verify(dest):
    pool = dest / "candidates.jsonl"
    for i, r in enumerate(map(json.loads, pool.open())):
        receipt = dest / f"check-{i}.json"
        if receipt.exists():
            continue
        ok = all(matches(run_case(r["code"], None, raw), out, None) for raw, out in r["cases"])
        receipt.write_text(json.dumps({"id": r["id"], "pass": ok, "tests": len(r["cases"])}))
        print(i, ok, len(r["cases"]), flush=True)


def assemble(source, root, dest, output, binary=None, long_budget=False, dspark=False):
    from contest_checks import VALID, probe, selected
    from contest_methods import methods

    from layerstream.deepseek_data import prepare_dataset
    from layerstream.deepseek_loops import supervision
    from layerstream.progression import digest, pack_stamp, stock_reference

    if sha(source) != SHA:
        raise ValueError("Wrong source revision")
    guard, protected, plan = protection(root)
    encoder = Encoder(Path(plan["model"]))
    by_id = {r["id"]: (i, r) for i, r in selected(dest)}
    checked = []
    for line in source.open():
        item = json.loads(line)
        if item["id"] in by_id:
            i, r = by_id[item["id"]]
            clean = inspect_row(item, guard, protected, encoder, Counter())
            if not clean or digest(clean) != digest(r):
                raise ValueError(f"Task {i} changed or no longer clears screening")
            tests = r["cases"] + [probe(i, t) for t in range(12)]
            receipt = json.loads((dest / f"oracle-{i}.json").read_text())
            if receipt.get("row_sha") != digest(r["row"]):
                raise ValueError("Contest data changed")
            checked.append((r["row"], r["code"], tests, receipt, i in VALID))
    if len(checked) != 11:
        raise ValueError("Missing contest tasks")
    for row, code, name, tests, val in methods():
        receipt = json.loads((dest / f"method-{name}.json").read_text())
        checked.append((row, code, tests, receipt, val))
    splits = {"T6": [], "validation": []}
    audit = []
    for row, code, tests, receipt, val in checked:
        guard.check(row, row["source_id"])
        if (
            receipt["program_sha"] != digest(code)
            or receipt["tests_sha"] != digest(tests)
            or receipt["count"] != len(tests)
            or len(tests) < 12
        ):
            raise ValueError("Invalid program verification receipt")
        split = "validation" if val else "T6"
        ex = encoder.encode(row, row["source_id"])
        r = supervision(ex, None, encoder.encoder, balance=True)
        ntargets = sum(r["loss_mask"]) if "loss_mask" in r else ex.seq_len - r["loss_start"]
        audit.append(
            dict(
                source=row["source_id"],
                split=split,
                seq=ex.seq_len,
                reasoning=r.get("think_tokens", 0),
                targets=ntargets,
                **receipt,
            )
        )
        splits[split].append(row)
    if len({a["source"] for a in audit}) != len(audit):
        raise ValueError("Duplicate source")
    print(
        {
            s: {
                k: sum(a[k] for a in audit if a["split"] == s)
                for k in ("count", "seq", "reasoning", "targets")
            }
            for s in splits
        }
    )
    if output is None:
        return
    if (root / "worker.json").exists() and json.loads((root / "worker.json").read_text())[
        "phase"
    ] != "complete":
        raise ValueError("Wait for first comparison")
    if sha(root / "plan.json") != (root / "plan.sha256").read_text():
        raise ValueError("Previous plan changed")
    prior = json.loads((root / "generation-settings.json").read_text())
    if prior != dict(plan, memory_gib=prior["memory_gib"]):
        raise ValueError("Unexpected changes to prior generation")
    plan = prior.copy()
    bank = {r["question_id"]: r for r in load(plan["bank"], entire=True)}
    if (root / "selection.json").exists() or not (root / "results.json").is_file():
        raise ValueError("Need completed parent with untouched holdout")
    if binary or long_budget or dspark:
        plan["dspark"] = dspark
        if binary:
            plan.update(binary=str(binary.resolve()), binary_sha=sha(binary))
        if long_budget:
            plan.update(max_tokens=32768, reasoning_budget_tokens=28672, context=36864)
    else:
        plan["stock_reference"] = stock_reference(root, plan, bank)
    metal = Path(plan["binary"]).resolve().parents[1] / "lib" / "sushi.metallib"
    plan.update(metallib=str(metal), metallib_sha=sha(metal), pack_stamp=pack_stamp(plan["model"]))
    adapter = root.resolve() / "fit-6" / "adapter"
    plan.update(
        adapter=str(adapter),
        initial_depth=6,
        initial_weights=json.loads((adapter.parent / "done.json").read_text())["weights"],
        initial_meta=sha(adapter / "loop.json"),
        depths=[6],
        steps=len(splits["T6"]),
        batch=1,
        validation_rows=len(splits["validation"]),
        train_max_tokens=4096,
        lr=3e-5,
        gate_mult=5,
        lam_stop=0.2,
        stop_ce_mask_below=2048,
        balance=True,
        source=SHA,
        protected_answers=len(guard.answers),
        previous_plan=sha(root / "plan.json"),
        files={},
    )
    output.mkdir(parents=True, exist_ok=False)
    for key, data in {**splits, "data-audit": audit}.items():
        path = output / (key + ".jsonl")
        path.write_text("".join(json.dumps(x) + "\n" for x in data))
        plan["files"][path.name] = sha(path)
    ds = prepare_dataset(
        output / "T6.jsonl",
        encoder,
        val_data_path=output / "validation.jsonl",
        max_seq_len=4096,
        seed=plan["seed"],
    )
    if ds.dropped_overlong or len(ds.train) != 15 or len(ds.val) != 4:
        raise ValueError("Unexpected split")
    path = output / "plan.json"
    path.write_text(json.dumps(plan, indent=2))
    (output / "plan.sha256").write_text(sha(path))
    print("Locked", sha(path), len(guard.answers), "protected answers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--oracles", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--prepare", type=Path)
    parser.add_argument(
        "--dspark", action="store_true", help="Enable native verified speculation on both arms"
    )
    parser.add_argument(
        "--binary", type=Path, help="Fresh matched generation for both arms on this Sushi build"
    )
    parser.add_argument(
        "--long-budget",
        action="store_true",
        help="Use 32K completions including up to 28K reasoning tokens",
    )
    args = parser.parse_args()
    if not (args.dest / "candidates.jsonl").exists():
        collect(args.source, args.study, args.dest)
    if args.verify:
        verify(args.dest)
    if args.oracles:
        from contest_checks import check, check_pool
        from contest_methods import methods

        check_pool(args.dest)
        for _, code, name, tests, _ in methods():
            (args.dest / f"method-{name}.json").write_text(json.dumps(check(code, name, tests)))
    if args.audit or args.prepare:
        assemble(
            args.source,
            args.study,
            args.dest,
            args.prepare,
            args.binary,
            args.long_budget,
            args.dspark,
        )
