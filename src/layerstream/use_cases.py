"""Local question sets and a compact, prompt-free scorecard for data trials."""

import hashlib
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from html import escape
from pathlib import Path

from .eval_guard import Guard, words
from .lab import grade
from .trainer import _atomic_write_json


def register_questions(path, dev, holdout, *, finish=False):
    """Reserve a final check before generation, even across concurrent sessions."""

    def keys(rows):
        prompts = {
            hashlib.sha256(" ".join(words(q["question_content"])).encode()).hexdigest()
            for q in rows
        }

        families = {
            hashlib.sha256(("family/" + " ".join(words(q["family"]))).encode()).hexdigest()
            for q in rows
            if q.get("family")
        }
        return prompts | families

    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS exposed (digest TEXT PRIMARY KEY)")
        db.executemany("INSERT OR IGNORE INTO exposed VALUES (?)", [(k,) for k in keys(dev)])
        final = keys(holdout)
        if any(db.execute("SELECT 1 FROM exposed WHERE digest=?", (k,)).fetchone() for k in final):
            raise ValueError("A final question has already been used. Choose an untouched holdout.")
        if finish:
            db.executemany("INSERT INTO exposed VALUES (?)", [(k,) for k in final])


def load_suite(path):
    rows = []
    seen = set()
    families = {}
    prompts = set()
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        fields = ("id", "use_case", "split", "prompt", "reference", "kind")
        if not isinstance(rec, dict) or any(
            not isinstance(rec.get(k), str) or not rec[k].strip() for k in fields
        ):
            raise ValueError(f"Missing use-case data at row {i}")
        split = rec["split"]
        family = rec.get("family", rec["id"])
        if not isinstance(family, str) or not words(family) or not words(rec["id"]):
            raise ValueError(f"Invalid family or ID at row {i}")
        family = words(family)
        key = words(rec["prompt"])
        if (
            split not in ("dev", "holdout")
            or words(rec["id"]) in seen
            or not key
            or key in prompts
            or families.setdefault(family, split) != split
        ):
            raise ValueError(f"Duplicate question, invalid split or shared family at row {i}")
        kind = rec["kind"]
        if kind not in ("exact", "label", "contains", "number", "json", "json_subset", "regex", "tool_call"):
            raise ValueError("Use exact, label, contains, number, json, json_subset, regex or tool_call grading")
        if kind == "number":
            try:
                ref_num = float(rec["reference"])
                tol_num = float(rec.get("tolerance", 0))
            except (TypeError, ValueError) as exc:
                raise ValueError("Invalid numeric rule") from exc
            if not -1e100 <= ref_num <= 1e100 or not 0 <= tol_num <= 1e100:
                raise ValueError("Invalid numeric rule")
        if kind == "json":
            ref_trim = rec["reference"].strip()
            if ref_trim.startswith(("{", "[")):
                from .lab import _json

                _json(ref_trim)
            elif not any(k.strip() for k in rec["reference"].split(",")):
                raise ValueError("Specify JSON keys or a reference JSON object/array")
        if kind == "json_subset":
            from .lab import _json

            parsed_ref = _json(rec["reference"].strip())
            if not isinstance(parsed_ref, dict) or not parsed_ref:
                raise ValueError("Specify a non-empty JSON object for json_subset")
        if kind == "regex":
            import re as _re

            try:
                _re.compile(rec["reference"])
            except _re.error as exc:
                raise ValueError("Invalid regex pattern") from exc
        if kind == "tool_call":
            from .lab import parse_tool_call

            if parse_tool_call(rec["reference"]) is None:
                raise ValueError("Invalid tool_call reference")
        seen.add(words(rec["id"]))
        prompts.add(key)
        rows.append(
            dict(
                question_id=rec["id"],
                family=rec.get("family"),
                question_content=rec["prompt"],
                reference=rec["reference"],
                use_case=rec["use_case"],
                split=split,
                rule={k: rec[k] for k in ("kind", "reference", "tolerance", "subset") if k in rec},
            )
        )
    dev, hold = ([q for q in rows if q["split"] == s] for s in ("dev", "holdout"))
    if not dev or not hold:
        raise ValueError("Both dev and holdout questions are required")
    for left, right in ((dev, hold), (hold, dev)):
        guard = Guard(left)
        if any(guard.match(q["question_content"]) for q in right):
            raise ValueError("Potentially overlapping dev and holdout prompts")
    return dev, hold


def rule_grade(answer, rule):
    if not answer["stop"]:
        return "unfinished"
    if not answer["text"].strip():
        return "empty"
    return "passed" if grade(answer["text"], rule)["passed"] else "failed"


def measure(rows, base, after):
    grouped = defaultdict(list)
    if set(base) != set(after) or set(base) != {r["question_id"] for r in rows}:
        raise ValueError("All questions are required for comparable scores")
    for row in rows:
        case = row.get("use_case") or (
            "Python methods" if row.get("starter_code") else "Python standard input"
        )
        grouped[case].append(row["question_id"])
    report = []
    for case, questions in grouped.items():
        base_passed = passed = failed = unfinished = gains = losses = changed = 0
        completed_pass = lost_to_limit = 0
        for key in questions:
            orig, curr = base[key], after[key]
            won = curr["grade"].startswith("passed")
            prior = orig["grade"].startswith("passed")
            base_passed += prior
            passed += won
            failed += not won and curr["grade"] != "unfinished"
            unfinished += curr["grade"] == "unfinished"
            completed_pass += won and orig["grade"] == "unfinished"
            lost_to_limit += prior and curr["grade"] == "unfinished"
            changed += curr["ids"] != orig["ids"]
            if "unfinished" not in (curr["grade"], orig["grade"]):
                gains += won and not prior
                losses += prior and not won
        report.append(
            dict(
                use_case=case,
                total=len(questions),
                passed=passed,
                failed=failed,
                incomplete=unfinished,
                cap_to_pass=completed_pass,
                pass_to_cap=lost_to_limit,
                wins=gains,
                regressions=losses,
                net_passed_delta=passed - base_passed,
                changed=changed,
            )
        )
    return report


class Scorecard:
    def __init__(self, root, settings):
        self.root = root
        self.fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        self.history = []

    def previous(self, path, rows, base, guard, number):
        """Recompute a previous run from its dev outputs only. Never import final results."""
        prior = json.loads((path / "scorecard.json").read_text())
        if prior["protocol"] != self.fingerprint:
            raise ValueError("Previous evaluation protocol differs")
        control = json.loads((path / "base.json").read_text())
        if set(control) != set(base) or any(
            control[k][f] != base[k][f] for k in base for f in ("ids", "grade", "stop")
        ):
            raise ValueError("Previous baseline differs")
        for file in sorted(path.glob("*/answers.json"), key=lambda p: p.stat().st_mtime_ns):
            if not (file.parent / "result.json").is_file():
                continue
            answers = json.loads(file.read_text())
            values = measure(rows, base, answers)
            for answer in answers.values():
                guard.protect(answer["text"], answer=True)
            self.history.extend(
                dict(phase="dev", trial=f"Run {number} / {file.parent.name}", **row)
                for row in values
            )

    def add(self, phase, trial, rows, base, answers):
        values = measure(rows, base, answers)
        self.history.extend(dict(phase=phase, trial=trial, **row) for row in values)
        self.render()
        return values

    def render(self):
        _atomic_write_json(
            self.root / "scorecard.json", dict(protocol=self.fingerprint, history=self.history)
        )
        html = [
            """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Use case results</title><style>
body{font:16px system-ui;color:#19324a;margin:4vw auto;max-width:1120px;padding:16px}
p{max-width:74ch;color:#475569}section{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}
th,td{text-align:right;padding:12px 9px;border-bottom:1px solid #dae3ec}
th{background:#eef4fb;font-size:14px}td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}
meter{width:72px;margin-right:8px;accent-color:#087a6b}strong{color:#ae3f16}small{color:#526982}</style>
<h1>Use case results</h1><p>Pass counts include all assigned questions in the denominator. Wins and regressions compare completed answers with the base model. The cap columns show passes gained or lost when one answer reached the token limit. Changed counts questions with different generated tokens.</p>"""
        ]
        for split, title in (("dev", "Development"), ("holdout", "Final check")):
            group = [r for r in self.history if r["phase"] == split]
            html.append(f"<h2>{title}</h2>")
            if not group:
                html.append("<p>No final check recorded.</p>")
                continue
            html.append(
                "<section><table><thead><tr><th>Trial<th>Use case<th>Passed<th>Failed<th>Incomplete<th>Wins<th>Regressions<th>Cap → pass<th>Pass → cap<th>Changed</tr></thead><tbody>"
            )
            for r in group:
                total, n = r["total"], r["passed"]
                html.append(
                    f'<tr><td>{escape(r["trial"])}<td>{escape(r["use_case"])}<td><meter value="{n}" max="{total}"></meter>{n} / {total}'
                )
                for field in (
                    "failed",
                    "incomplete",
                    "wins",
                    "regressions",
                    "cap_to_pass",
                    "pass_to_cap",
                    "changed",
                ):
                    value = r.get(field)
                    if value is None:
                        html.append("<td>—")
                        continue
                    html.append(
                        f"<td><strong>{value}</strong>"
                        if value and field in ("regressions", "incomplete", "pass_to_cap")
                        else f"<td>{value}"
                    )
                html.append("</tr>")
            html.append("</tbody></table></section>")
        html.append(timing_table(self.root))
        html.append(f"<p><small>Evaluation protocol {self.fingerprint[:16]}</small></p>")
        (self.root / "scorecard.html").write_text("".join(html))


def timing_table(root):
    """Summarize measured process time without including any generated content."""
    path = root / "base-timing.json"
    if not path.is_file():
        return ""
    cold = json.loads(path.read_text())
    html = [
        "<h2>Time per round</h2>",
        f"<p>Startup took {cold['startup_s']:.1f} s. Initial development took {cold['elapsed_s']:.1f} s including {cold['generation_s']:.1f} s generating answers, {cold['control_s']:.1f} s verifying replay and {cold['grading_s']:.1f} s grading.</p>",
        "<section><table><thead><tr><th>Trial<th>Cached rows<th>Prepare<th>Train &amp; export<th>Replay &amp; decode<th>Grade<th>Reused grades<th>Fallbacks<th>Total</tr></thead><tbody>",
    ]
    for result in sorted(root.glob("*/result.json"), key=lambda p: p.stat().st_mtime_ns):
        cache = result.parent / "cache-stats.json"
        if not cache.is_file():
            continue
        run = json.loads(result.read_text())
        stats = json.loads(cache.read_text())
        t = run["timing"]
        prep = stats["preparation_s"]
        total = run["training_s"] + run["evaluation_s"]
        html.append(
            f"<tr><td>{escape(result.parent.name)}<td>{stats['rows'] - stats['missing']} / {stats['rows']}<td>{prep:.1f} s<td>{run['training_s'] - prep:.1f} s<td>{t['generation_s']:.1f} s<td>{t['grading_s']:.1f} s<td>{int(t['grades_reused'])}<td>{int(t['fallbacks'])}<td><b>{total:.1f} s</b></tr>"
        )
    html.append(
        "</tbody></table></section><p>Totals include bookkeeping. A fallback means the adapter diverged from the stored answer and needed fresh decoding. Times exclude authoring and idle time between commands.</p>"
    )
    final = root / "final-timing.json"
    if final.is_file():
        timings = json.loads(final.read_text())
        html.append(
            f"<p>Fresh final check including grading took {timings['base']['elapsed_s']:.1f} s for base and {timings['selected']['elapsed_s']:.1f} s for the selected trial.</p>"
        )
    return "".join(html)
