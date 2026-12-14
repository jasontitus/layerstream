"""Prepare disjoint, independently checked training examples for the depth comparison."""

import argparse
import json
import random
from itertools import combinations
from pathlib import Path

from concise_methods import examples as methods
from rapid_examples import DEPENDENCIES, NAMES, TRANSFER, task
from repair_probes import TASKS as REPAIRS
from skill_probes import PROBES

from layerstream import livecodebench
from layerstream.deepseek_eval import sha
from layerstream.eval_guard import Guard
from layerstream.livecodebench import load, run_case
from layerstream.progression import digest

# Each question gets distinct exercises that practice a component skill.
# Exclude debtBands, the memorization control, from all selection logic.
SKILLS = {
    "shortDebts": ("Window expiry", ("expiry", "steadySpans", "singleBeam")),
    "balancedParity": ("Composite keys and parity", ("partner", "state", "toggle")),
    "spacedWays": ("Counting with exclusions", ("reserved", "pigmentPlan", "statusLamps")),
    "finishTime": ("Propagating dependencies", ("labelTrail", "relayClock", "statusLamps")),
    "blankBursts": ("Bit operations and state", ("toggle", "state", "partner")),
}

EXERCISES = {
    "toggle": (
        "activeLines(self, pulses)",
        "There are 32 initially inactive signal lines. Each pulse is an index from 0 through 31 that flips one line. Return the number of active lines after every pulse as a list.",
        """        bits = 0
        result = []
        for line in pulses:
            bits ^= 1 << line
            result.append(bits.bit_count())
        return result""",
    ),
    "expiry": (
        "nearbyTags(self, tags, gap)",
        "For a stream of integer tags, count pairs of equal tags at different indices at distance at most gap. Use one linear scan. gap is positive.",
        """        active = {}
        total = 0
        for i, tag in enumerate(tags):
            if i > gap:
                active[tags[i - gap - 1]] -= 1
            total += active.get(tag, 0)
            active[tag] = active.get(tag, 0) + 1
        return total""",
    ),
    "state": (
        "longestReturn(self, moves)",
        "A rover starts at (0,0) and follows unit moves N,S,E,W. Find the maximum number of steps between two visits to the same point. Include the origin before departure. Return 0 if none. Use linear time.",
        """        first = {(0, 0): 0}
        x = y = best = 0
        for i, c in enumerate(moves, 1):
            x += (c == 'E') - (c == 'W')
            y += (c == 'N') - (c == 'S')
            start = first.setdefault((x, y), i)
            best = max(best, i - start)
        return best""",
    ),
    "partner": (
        "rackMates(self, cables)",
        "Each incoming cable has a rack number and a connector type (0 or 1). For each arrival, report how many earlier cables in that rack have the other connector type. Return the list in arrival order in linear time.",
        """        counts = {}
        result = []
        for rack, kind in cables:
            result.append(counts.get((rack, kind ^ 1), 0))
            counts[rack, kind] = counts.get((rack, kind), 0) + 1
        return result""",
    ),
    "reserved": (
        "usableIds(self, bits, width, suffix)",
        "IDs are unsigned integers of bits bits. ID zero is reserved. How many usable IDs have their low width bits equal to suffix? Assume 1 <= width <= bits and suffix fits in width bits.",
        """        total = 1 << (bits - width)
        return total - (suffix == 0)""",
    ),
}


def checks(key):
    rng = random.Random(338)
    for n in (0, 1, 2, 3, 4, 7, 12, 15, 20, 22, 32, 55):
        if key == "toggle":
            pulses = [rng.choice((0, 1, 5, 31)) for _ in range(n)]
            yield (
                [pulses],
                [sum(pulses[:end].count(i) % 2 for i in range(32)) for end in range(1, n + 1)],
            )
        elif key == "reserved":
            bits = n % 9 + 1
            width = rng.randint(1, bits)
            suffix = rng.randint(1, (1 << width) - 1) if n % 2 else 0
            yield (
                [bits, width, suffix],
                sum(value % (1 << width) == suffix for value in range(1, 1 << bits)),
            )
        elif key == "expiry":
            tags = [rng.randrange(4) for _ in range(n)]
            gap = rng.randint(1, n + 1)
            yield (
                [tags, gap],
                sum(tags[i] == tags[j] and j - i <= gap for i in range(n) for j in range(i + 1, n)),
            )
        elif key == "state":
            path = "".join(rng.choices("NSEW", k=n))
            spans = (path[i:j] for i in range(n) for j in range(i + 1, n + 1))
            yield (
                [path],
                max(
                    (
                        len(s)
                        for s in spans
                        if s.count("N") == s.count("S") and s.count("E") == s.count("W")
                    ),
                    default=0,
                ),
            )
        elif key == "partner":
            cables = [[rng.randrange(4), rng.randrange(2)] for _ in range(n)]
            yield (
                [cables],
                [
                    sum(r == rack and c != kind for r, c in cables[:i])
                    for i, (rack, kind) in enumerate(cables)
                ],
            )
        else:
            raise ValueError(key)


def example(name):
    sig, desc, body = EXERCISES[name]
    return dict(
        source_id="original-skill-" + name,
        prompt=desc
        + " Implement Solution."
        + sig
        + " in Python 3. Return a single fenced code block. Omit explanations and comments.",
        completion="```python\nclass Solution:\n    def " + sig + ":\n" + body + "\n```",
    )


def pool():
    for key in EXERCISES:
        yield key, EXERCISES[key][0].partition("(")[0], example(key), list(checks(key))
    selected = {key for _, keys in SKILLS.values() for key in keys}
    for row, tests in methods():
        method = row["source_id"].removeprefix("concise-method-")
        if method in selected:
            yield method, method, row, tests


def prepare(parent, out):
    p = json.loads((parent / "generation-settings.json").read_text())
    guard = Guard(load(p["bank"], entire=True))
    for _, description in REPAIRS.values():
        guard.protect(description)
    for name in NAMES + TRANSFER + DEPENDENCIES + tuple(PROBES):
        guard.methods.add(name.casefold())
        guard.protect(task(name)["question_content"])
    for path in list((out / "answers").glob("*.json")) + list(parent.glob("dev-*.json")):
        guard.protect(json.loads(path.read_text())["text"], answer=True)
    dest = out / "curriculum"
    verified = dest / "checks"
    verified.mkdir(parents=True, exist_ok=True)
    rows = {}
    for key, method, row, tests in pool():
        guard.check(row, key)
        code = row["completion"].split("\n", 1)[1].rsplit("\n", 1)[0]
        if len(tests) < 12:
            raise ValueError("Insufficient reference checks")
        receipt = digest([row, method, tests, sha(Path(livecodebench.__file__))])
        marker = verified / receipt
        if not marker.exists():
            for inputs, expected in tests:
                answer = run_case(code, method, "\n".join(map(json.dumps, inputs)))
                if answer is None or json.loads(answer) != expected:
                    raise ValueError("Failed independent check for " + key)
            with marker.open("x") as f:
                f.write(receipt)
            print("Verified", key, flush=True)
        elif marker.read_text() != receipt:
            raise ValueError("Corrupt checks for " + key)
        rows[key] = json.dumps(row) + "\n"
    groups = {key: (key,) for key in rows}
    for _, keys in SKILLS.values():
        for n in (2, 3):
            for combo in combinations(sorted(keys), n):
                groups["-".join(combo)] = combo
    groups["both"] = ("expiry", "state")
    for key, group in groups.items():
        rows[key] = "".join(rows[k] for k in group)
    for key, data in rows.items():
        path = dest / (key + ".jsonl")
        if not path.exists():
            with path.open("x") as f:
                f.write(data)
        if path.read_text() != data:
            raise ValueError("Different training set")
    return groups


def history(out, groups, source):
    """Local hints only. The fit command verifies exact cache bindings before use."""
    dest = out / "curriculum"
    hashes = {sha(dest / (key + ".jsonl")): key for key in groups}
    hits = {1: set(), 6: set()}
    fits = {1: {}, 6: {}}
    for path in sorted(out.glob("*/fit-6/events.jsonl")):
        lines = path.read_text().splitlines()
        if not lines or not lines[-1].endswith("}"):
            continue
        events = list(map(json.loads, lines))
        first = events[0]
        args = first.get("args", {})
        depth = args.get("depth")
        key = hashes.get(first.get("train_sha"))
        if (
            events[-1]["event"] != "complete"
            or not key
            or depth not in hits
            or args.get("steps") != 1
            or not args.get("gradient_bank")
            or Path(args["adapter"]).resolve() != source / "fit-6" / "adapter"
        ):
            continue
        gradients = [r["key"] for r in events if r["event"] == "row_gradient"]
        if len(gradients) == len(groups[key]) and all(
            (dest / "cache" / "gradients" / g / "receipt.json").is_file() for g in gradients
        ):
            hits[depth].update(groups[key])
        if (
            args.get("lr") == 0.00065
            and args.get("seed") == 1017
            and args.get("gate_mult") == 3
            and (path.parent / "adapter/loop.json").is_file()
        ):
            fits[depth].setdefault(key, path.parent.parent.name)
    return hits, fits


def select(answers, groups, hits, fits):
    keep = [
        k
        for k, v in answers.items()
        if k in SKILLS and v["grade"] == "pass" and v.get("stress_passed") == 12
    ]
    queue = []
    for gate, result in answers.items():
        if gate not in SKILLS or result["grade"] != "failed":
            continue
        skill, allowed = SKILLS[gate]
        candidates = []
        for name, members in groups.items():
            if not set(members).issubset(allowed) or all(name in fits[t] for t in (1, 6)):
                continue
            missing = {
                t: sorted(set(members) - hits[t]) if name not in fits[t] else [] for t in (1, 6)
            }
            cost = sum(map(len, missing.values()))
            candidates.append(
                dict(
                    gate=gate,
                    skill=skill,
                    mix=name,
                    rows=members,
                    missing=missing,
                    reuse={t: fits[t][name] for t in (1, 6) if name in fits[t]},
                    estimated_new_gradients=cost,
                )
            )
        candidates.sort(
            key=lambda x: (
                x["estimated_new_gradients"],
                len(x["rows"]),
                sorted(allowed.index(row) for row in x["rows"]),
            )
        )
        for index, trial in enumerate(candidates):
            queue.append((index, trial))
    queue.sort(
        key=lambda x: (x[0], x[1]["estimated_new_gradients"], -answers[x[1]["gate"]]["passed"])
    )
    return dict(retention=keep, trials=[item for _, item in queue])


def plan(out, groups, baseline):
    rows = json.loads(baseline.read_text())
    if len(rows) != 1 or rows[0]["skipped"] or rows[0]["depth"] != 1:
        raise ValueError("Select one fully measured T=1 baseline panel")
    source = Path(rows[0]["candidate"]).resolve()
    hits, fits = history(out, groups, source)
    design = select(rows[0]["answers"], groups, hits, fits)
    design.update(
        baseline=sha(baseline),
        source=str(source),
        depths=[1, 6],
        lr=0.00065,
        seed=1017,
        gate_mult=3,
        data={k: sha(out / "curriculum" / (k + ".jsonl")) for k in groups},
    )
    path = out / "curriculum" / ("plan-" + digest(design) + ".json")
    if not path.exists():
        with path.open("x") as f:
            json.dump(design, f, indent=2)
    if digest(json.loads(path.read_text())) != digest(design):
        raise ValueError("Unexpected curriculum plan")
    print("Plan", path)
    print("Retention", design["retention"])
    for trial in design["trials"][:3]:
        print(
            trial["skill"],
            trial["mix"],
            "estimated new gradients",
            trial["estimated_new_gradients"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--baseline", type=Path, help="Prioritize experiments from a single T=1 panel sweep"
    )
    args = parser.parse_args()
    groups = prepare(args.parent, args.out)
    if args.baseline:
        plan(args.out, groups, args.baseline)
