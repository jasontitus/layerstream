"""JSON interface for local tuning assistants. Explicit start, finite budget, no shell hooks."""

import json
from pathlib import Path

from . import autotune, tune_data


def add_tune(sub):
    p = sub.add_parser(
        "tune", help="Inspect local examples, prepare and run a reviewed search (JSON)"
    )
    p.add_argument("--workspace", type=Path, default=Path.cwd())
    commands = p.add_subparsers(dest="operation", required=True)
    operations = {
        "options": "List local models and saved versions",
        "list": "Find plan IDs and job states",
        "inspect": "Check fields and row counts without printing examples",
        "plan": "Save and validate a local copy without starting training",
        "start": "Start a reviewed search in the background",
        "final": "Test a selected adapter once without retraining",
        "status": "Read progress, scores, timings and the selected recipe",
        "diagnose": "Summarize failure categories, slice regressions and next-trial actions",
        "stop": "Stop this job and preserve completed comparisons",
        "answers": "Show development questions and generated answers (may be private)",
    }
    for op, help_text in operations.items():
        cmd = commands.add_parser(op, help=help_text)
        cmd.set_defaults(func=command)
        if op in ("inspect", "plan"):
            cmd.add_argument("files", nargs="*", type=Path)
            cmd.add_argument("--sample", action="store_true")
            cmd.add_argument("--version", help="Saved dataset version")
            cmd.add_argument("--question", help="Column containing the request")
            cmd.add_argument("--answer", help="Column containing the desired answer")
        if op in ("plan", "status"):
            cmd.add_argument(
                "--preview",
                action="store_true",
                help="Include training examples and task instruction in JSON",
            )
        if op == "plan":
            cmd.add_argument("--name", required=True)
            cmd.add_argument("--model", required=True)
            cmd.add_argument(
                "--depth", choices=["quick", "balanced", "thorough"], default="balanced"
            )
            cmd.add_argument("--instruction", default="")
            cmd.add_argument("--format", choices=["plain", "label", "json"], default="plain")
            cmd.add_argument("--memory", type=int, default=24)
            cmd.add_argument(
                "--tokens",
                type=int,
                help="Answer limit including stop token, up to 128. Automatic by default.",
            )
            cmd.add_argument(
                "--exclude", action="append", default=[], help="Omit one source after splitting"
            )
            cmd.add_argument(
                "--max-regressions",
                type=int,
                default=None,
                help="Maximum allowed development regressions over stock",
            )
            cmd.add_argument(
                "--final",
                action="store_true",
                help="Consume unused test questions once after selection",
            )
            cmd.add_argument(
                "--goal", type=int, default=1, help="Minimum extra correct answers on final test"
            )
        if op in ("start", "final", "status", "diagnose", "stop", "answers"):
            cmd.add_argument("id")
        if op == "diagnose":
            cmd.add_argument(
                "--trial", help="Development trial name. Defaults to the selected or leading trial."
            )
        if op == "answers":
            cmd.add_argument(
                "--changes-only", action="store_true", help="Only fixes and regressions"
            )
            cmd.add_argument(
                "--limit", type=int, default=20, help="Maximum answers to print, default 20"
            )
            cmd.add_argument(
                "--offset",
                type=int,
                default=0,
                help="Skip matching answers to page through a trial",
            )
            cmd.add_argument(
                "--trial", help="Development trial name. Defaults to the selected trial."
            )


def inputs(a):
    files = []
    if a.sample:
        files.extend(tune_data.sample())
    if a.version:
        files.append(tune_data.saved(a.workspace.resolve(), a.version))
    for p in a.files:
        if not p.is_file() or p.stat().st_size > tune_data.datasets.LIMIT:
            raise ValueError("Choose a regular UTF-8 example file up to 4 MiB")
        f = tune_data.parse(p.name, p.read_text(encoding="utf-8-sig"))
        files.append(f)
    if not files:
        raise ValueError("Supply one or more files, --version or --sample")
    for f in files:
        for field in ("question", "answer"):
            col = getattr(a, field, None)
            if col:
                if col not in f["fields"]:
                    raise ValueError(
                        f"Column {col!r} was not found in {f['name']}. "
                        f"Available columns: {', '.join(f['fields'])}"
                    )
                f[field] = col
        if f["question"] and f["answer"] and f["question"] == f["answer"]:
            raise ValueError("Choose two different columns for --question and --answer")
    return files


def command(a):
    try:
        workspace = a.workspace.expanduser().resolve(strict=True)
        body = vars(a).copy()
        if a.operation in ("inspect", "plan"):
            body["files"] = inputs(a)
        if a.operation == "inspect":
            result = [
                dict(
                    name=f["name"],
                    rows=len(f["rows"]),
                    fields=f["fields"],
                    question=f["question"],
                    answer=f["answer"],
                )
                for f in body["files"]
            ]
        else:
            result = autotune.action(workspace, a.operation, body)
        if a.operation == "answers":
            if not 1 <= a.limit <= 10000 or a.offset < 0:
                raise ValueError("Choose a limit between 1 and 10,000 and a nonnegative offset")
            if a.changes_only:
                result = [r for r in result if r["before_match"] != r["after_match"]]
            result = dict(
                total=len(result), offset=a.offset, answers=result[a.offset : a.offset + a.limit]
            )
        if a.operation in ("plan", "start", "status", "final") and not getattr(a, "preview", False):
            plan = result.get("plan", result)
            for key in ("preview", "instruction", "original_instruction"):
                plan.pop(key, None)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as e:
        print(json.dumps({"error": str(e)}))
        return 1
