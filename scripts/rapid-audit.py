"""Audit the non-unique witness in the fixed rapid benchmark using saved submissions only."""

import argparse
import json
import re
import runpy
from pathlib import Path

from layerstream import livecodebench as lcb
from layerstream.deepseek_eval import sha
from layerstream.progression import digest, receipt_digest

QID = "abc396_e"
rapid = runpy.run_path(str(Path(__file__).with_name("rapid-loop.py")))


def valid(raw, output, expected):
    """A feasible nonnegative integer vector with the same sum as the optimum is optimal."""
    if output is None:
        return False
    if expected.strip() == "-1":
        return output.split() == ["-1"]
    n, m, *edges = map(int, raw.split())
    reference = list(map(int, expected.split()))
    if len(reference) != n or len(edges) != 3 * m:
        raise ValueError("Malformed benchmark input")
    parts = output.split()
    if len(parts) != n or any(not re.fullmatch(r"[+]?[0-9]{1,32}", part) for part in parts):
        return False
    values = list(map(int, parts))
    return sum(values) == sum(reference) and all(
        values[edges[i] - 1] ^ values[edges[i + 1] - 1] == edges[i + 2]
        for i in range(0, len(edges), 3)
    )


def semantic(q, response):
    code = lcb.extract(response)
    if not code:
        return dict(status=lcb.missing_grade(code))
    for label, tests in zip(("public", "private"), lcb.cases(q), strict=True):
        if not tests:
            raise ValueError("Missing checks")
        for case in tests:
            output = lcb.run_case(code, None, case["input"])
            if not valid(case["input"], output, case["output"]):
                return dict(status="failed_" + label)
    return dict(status="passed")


def audit(bank, folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["bank"] != lcb.SHA256 or QID not in manifest["questions"]:
        raise ValueError("Wrong study")
    q = next(q for q in lcb.load(bank, entire=True) if q["question_id"] == QID)
    result = json.loads((folder / "results.json").read_text())
    scores = dict(result["scores"])
    statuses = {}
    for row in result["rows"]:
        if row["question"] != QID:
            continue
        arm = row["arm"]
        if arm in statuses or not re.fullmatch("[0-9a-f]{64}", row["answer"]):
            raise ValueError("Invalid result")
        response = json.loads((folder / "answers" / (row["answer"] + ".json")).read_text())
        if response["key"] != row["answer"] or receipt_digest(response) != response["receipt_sha"]:
            raise ValueError("Invalid answer receipt")
        key = digest(
            [lcb.SHA256, sha(Path(__file__)), sha(Path(lcb.__file__)), QID, lcb.extract(response)]
        )
        grade, _ = rapid["cached"](
            folder / "audit" / (key + ".json"), lambda: semantic(q, response)
        )
        statuses[arm] = dict(exact=row["status"], semantic=grade["status"])
        if arm in scores:
            scores[arm] += int(grade["status"] == "passed") - int(row["status"] == "passed")
    if not set(result["scores"]).issubset(statuses):
        raise ValueError("Incomplete benchmark")
    report = dict(
        question=QID, statuses=statuses, scores=scores, source=sha(folder / "results.json")
    )
    rapid["write"](folder / "audit.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args()))))
