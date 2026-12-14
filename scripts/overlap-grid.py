"""Check saved interval expressions against a finite Cartesian grid of integer cells."""

import argparse
import itertools
import json
import runpy
from pathlib import Path

from layerstream.progression import digest, receipt_digest

repairs = runpy.run_path(str(Path(__file__).with_name("depth-repairs.py")))


def grid():
    groups = {"partial": [], "contained": [], "empty": []}
    for n, w, s in itertools.product(range(1, 9), range(1, 9), range(1, 7)):
        cells = [set(range(i * s, i * s + w)) for i in range(n)]
        for a, width in itertools.product(range(-10, 21), range(1, 11)):
            query = set(range(a, a + width))
            common = [slot for slot in cells if slot & query]
            key = (
                "empty"
                if not common
                else "contained"
                if all(slot <= query for slot in common)
                else "partial"
            )
            groups[key].append(([a, a + width, w, s, n], len(common)))
    return groups


def validate(root):
    groups = grid()
    results = json.loads((root / "results.json").read_text())["windows"]
    report = {}
    seen = {}
    for depth, record in results.items():
        key = record["answer"]
        if len(key) != 64 or not all(c in "0123456789abcdef" for c in key):
            raise ValueError("Invalid answer key")
        response = json.loads((root / "answers" / (key + ".json")).read_text())
        if response["key"] != key or response["receipt_sha"] != receipt_digest(response):
            raise ValueError("Invalid receipt")
        code = digest([response.get("finish_cause"), response["finish_reason"], response["text"]])
        if code not in seen:
            counts = {}
            for group, tests in groups.items():
                passed = 0
                for i in range(0, len(tests), 10000):
                    chunk = tests[i : i + 10000]
                    check = repairs["score"]("windows", response, 0, len(chunk), inputs=chunk)
                    if check["status"] not in ("pass", "wrong"):
                        raise ValueError("Did not obtain a vector of integer answers")
                    passed += check["passed"]
                counts[group] = [passed, len(tests)]
            seen[code] = counts
        report[depth] = dict(code=code, counts=seen[code])
        print(depth, seen[code], flush=True)
    repairs["api"]["write"](root / "grid.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    validate(parser.parse_args().root)
