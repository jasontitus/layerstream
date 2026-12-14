"""Reproducible LiveCodeBench v6 prompt-only evaluation and isolated Python checks."""

from __future__ import annotations

import base64
import hashlib
import json
import pickletools
import re
import subprocess
import zlib
from pathlib import Path

from .trainer import _atomic_write_json

SHA256 = "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"
# Same ordered list as mlx-stq-trainer/bench/lcb_v6_20.txt.
IDS = """3697 3714 3750 3751 3764 3770 3783 abc388_c abc388_e abc389_f
abc394_f abc396_g abc397_c abc397_g abc398_c abc400_c arc193_a arc194_e arc195_c arc196_c""".split()


def prompt(row):
    starter = row["starter_code"].strip()
    kind = (
        "Implement the required method inside class Solution."
        if starter
        else ("Read standard input and write the result to standard output.")
    )
    return (
        f"Solve this programming problem in Python 3. {kind} Return one fenced python code block.\n\n"
        + row["question_content"]
        + (f"\n\nStarter code\n```python\n{starter}\n```" if starter else "")
    )


def load(path, *, entire=False):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Expected the pinned LiveCodeBench Lite test6.jsonl checksum")
        f.seek(0)
        rows = {}
        for line in f:
            row = json.loads(line)
            key = row["question_id"]
            if key in rows:
                raise ValueError("Duplicate question ID")
            rows[key] = row
    return list(rows.values()) if entire else [rows[i] for i in IDS]


def prepare(args):
    rows = load(args.source)
    folder = args.dest
    folder.mkdir(parents=True, exist_ok=True)
    bank = folder / "prompts.jsonl"
    data = "".join(
        json.dumps(dict(question_id=r["question_id"], prompt=prompt(r)), ensure_ascii=False) + "\n"
        for r in rows
    )
    if bank.exists() and bank.read_text() != data:
        raise ValueError("Choose an empty bank directory to avoid replacing questions")
    if not bank.exists():
        with bank.open("x") as f:
            f.write(data)
    manifest = dict(
        source_sha256=SHA256,
        prompts_sha256=hashlib.sha256(data.encode()).hexdigest(),
        questions=[
            {k: r[k] for k in ("question_id", "question_title", "platform", "difficulty")}
            for r in rows
        ],
    )
    _atomic_write_json(folder / "bank.json", manifest)
    print(f"Created {len(rows)} evaluation prompts at {bank}")
    return 0


def cases(row):
    # The pinned shard stores compressed JSON in a serialized string. Never unpickle it.
    raw = zlib.decompress(base64.b64decode(row["private_test_cases"], validate=True))
    ops = [(op.name, arg) for op, arg, _ in pickletools.genops(raw)]
    if [name for name, _ in ops] not in (
        ["PROTO", "BINUNICODE", "MEMOIZE", "STOP"],
        ["PROTO", "FRAME", "BINUNICODE", "MEMOIZE", "STOP"],
        ["PROTO", "FRAME", "SHORT_BINUNICODE", "MEMOIZE", "STOP"],
    ):
        raise ValueError("Unsupported test encoding")
    return json.loads(row["public_test_cases"]), json.loads(ops[-3][1])


def extract(response):
    if response["finish_reason"] != "stop" or response.get("finish_cause") == "repetition_loop":
        return None
    text = response["text"].rsplit("</think>", 1)[-1]
    # Treat EOS inside an unfinished final block as incomplete, even after
    # an earlier draft. A literal fence inside a Python expression is data.
    opening = re.compile(r"^[ \t]*```(?:python3?|py)?[ \t]*\r?$(?:\n)?", re.M | re.I)
    closing = re.compile(r"```[ \t]*\r?$", re.M)
    offset, code = 0, text
    while start := opening.search(text, offset):
        end = closing.search(text, start.end())
        if not end:
            return None
        code = text[start.end() : end.start()]
        offset = end.end()
    return code.strip()


def missing_grade(code):
    """extract returns None for truncation and an empty string for an empty answer."""
    return "unfinished" if code is None else "empty"


# No tests, answers, host paths, network access, or Docker socket in the guest.
# The guest receives only one submission and one input at a time.
GUEST = """
import io,sys,json
from typing import *
submission=dict(globals())
code,method,raw=json.loads(sys.stdin.read())
sys.stdin=io.TextIOWrapper(io.BytesIO(raw.encode()),encoding='utf-8')
exec(compile(code,'solution.py','exec'),submission)
if method:
    args=[json.loads(x) for x in raw.splitlines()]
    print(json.dumps(getattr(submission["Solution"](),method)(*args)))
"""


def run_case(code, method, raw):
    import tempfile
    import uuid

    name = "ls-lcb-" + uuid.uuid4().hex
    command = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--name",
        name,
        "-i",
        "--network=none",
        "--user=65534:65534",
        "--read-only",
        "--pids-limit=16",
        "--cpus=1",
        "--memory=512m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--log-driver=none",
        "python:3.12-slim",
        "python",
        "-I",
        "-S",
        "-B",
        "-c",
        GUEST,
    ]
    # Bound the stdout pipe as well as runtime. A malicious answer may print forever.
    with tempfile.TemporaryFile() as stream:
        stream.write(json.dumps([code, method, raw]).encode())
        stream.seek(0)
        import threading

        with subprocess.Popen(
            command, stdin=stream, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        ) as proc:

            def expire():
                proc.kill()

            timer = threading.Timer(12, expire)
            timer.start()
            try:
                output = proc.stdout.read((1 << 20) + 1)
                if len(output) > 1 << 20:
                    proc.kill()
                rc = proc.wait()
            finally:
                timer.cancel()
                if proc.poll() is None or proc.returncode < 0:
                    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
    if rc in (125, 126, 127):
        raise RuntimeError(
            "Docker failed. Start Docker and install python:3.12-slim before grading"
        )
    return output.decode("utf-8", errors="replace") if rc == 0 else None


def matches(output, expected, method):
    if output is None:
        return False
    if method:
        try:
            return json.loads(output) == json.loads(expected)
        except (ValueError, RecursionError):
            return False
    return output.split() == expected.split()


def grade_one(row, response, public_only=False):
    code = extract(response)
    if not code:
        return missing_grade(code)
    method = json.loads(row["metadata"]).get("func_name")
    public, private = cases(row)
    for label, tests in [("public", public), ("private", private)]:
        if public_only and label == "private":
            break
        if not tests:
            raise ValueError("Missing test cases")
        for test in tests:
            if not matches(run_case(code, method, test["input"]), test["output"], method):
                return f"failed_{label}"
    return "passed_public" if public_only else "passed"


def grade(args):
    rows = load(args.source)
    raw = args.report.read_bytes()
    report = json.loads(raw)
    evaluation = report.get("external", report)
    samples = evaluation["samples"]
    if (
        not samples
        or len(samples) > len(rows)
        or any(s["prompt"] != prompt(rows[i]) or s["index"] != i for i, s in enumerate(samples))
    ):
        raise ValueError("Report does not match the ordered v6 bank")
    result = dict(
        source_sha256=SHA256,
        report_sha256=hashlib.sha256(raw).hexdigest(),
        public_only=args.public_only,
        questions={},
    )
    path = args.report.with_suffix(".lcb-public.json" if args.public_only else ".lcb-results.json")
    for row, sample in zip(rows, samples):
        status = grade_one(row, sample["response"], args.public_only)
        result["questions"][row["question_id"]] = status
        print(row["question_id"], status, flush=True)
        _atomic_write_json(path, result)
    return 0


def show_grades(folder, report):
    """Join matching grade receipts to the in-memory Studio view only."""
    from .telemetry import json_file

    for label in ("base", "final"):
        answers = folder / f"{label}.json"
        if answers.is_symlink() or not answers.is_file():
            continue
        for suffix in ("lcb-results", "lcb-public"):
            path = folder / f"{label}.{suffix}.json"
            if path.is_symlink() or not path.is_file():
                continue
            try:
                grades = json_file(path, {})
                raw = answers.read_bytes()
                if (
                    grades.get("source_sha256") != SHA256
                    or grades.get("report_sha256") != hashlib.sha256(raw).hexdigest()
                ):
                    continue
                for sample, row in zip(
                    json.loads(raw)["samples"], report["scores"][label]["comparisons"]
                ):
                    key = sample["question_id"]
                    if (
                        key == row["question_id"]
                        and sample["prompt"] == row["prompt"]
                        and sample["response"]["text"] == row["output"]
                        and key in grades["questions"]
                    ):
                        row.setdefault("grade", grades["questions"][key])
            except (KeyError, ValueError, OSError, TypeError, AttributeError):
                continue


def add_commands(sub):
    parser = sub.add_parser("lcb", help="LiveCodeBench v6 evaluation tools")
    commands = parser.add_subparsers(required=True)
    from .deepseek_answers import compare

    pair = commands.add_parser(
        "compare", help="Sequential base and tuned DeepSeek generations via managed Sushi"
    )
    pair.add_argument("run_dir", type=Path)
    pair.add_argument("source", type=Path, help="Pinned test6.jsonl")
    pair.add_argument("--tokens", type=int, default=2048)
    pair.add_argument("--count", type=int, default=20)
    pair.add_argument(
        "--port", type=int, default=18753, help="First of two consecutive loopback ports"
    )
    budget = pair.add_mutually_exclusive_group()
    budget.add_argument("--ssd-budget", type=int, default=0, help="Legacy Sushi SSD weights budget")
    budget.add_argument("--memory", type=int, default=0, help="Modern Sushi total memory budget")
    pair.set_defaults(func=compare)
    for name, func in (("prepare", prepare), ("grade", grade)):
        cmd = commands.add_parser(name)
        cmd.add_argument("source", type=Path, help="Official Lite test6.jsonl")
        cmd.set_defaults(func=func)
        if name == "prepare":
            cmd.add_argument("dest", type=Path)
        else:
            cmd.add_argument(
                "report", type=Path, help="LayerStream external evaluation report.json"
            )
            cmd.add_argument("--public-only", action="store_true")
