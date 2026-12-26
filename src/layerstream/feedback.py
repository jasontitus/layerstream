"""Opt-in, write-only deployment feedback and local Studio/CLI review."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from . import lab, relay
from .recipes import privacy

LIMIT = 10_000
TTL = 30 * 86400
WINDOW = 100
FIELDS = {"event_id", "deployment", "passed", "latency_ms"}
TEXT = {"prompt", "response", "share_for_training"}


@contextmanager
def _database(workspace):
    folder = workspace / "runs" / ".production"
    path = folder / "feedback.sqlite"
    if path.resolve() != path:
        raise ValueError("Keep production feedback inside the local workspace")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Use an owner-only production feedback folder")
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("PRAGMA secure_delete=ON")
            db.execute("""CREATE TABLE IF NOT EXISTS events(
                id INTEGER PRIMARY KEY AUTOINCREMENT, fingerprint TEXT UNIQUE,
                deployment TEXT, created REAL, passed INTEGER, latency REAL,
                status TEXT, prompt TEXT, response TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS received ON events(created)")
            db.execute("CREATE INDEX IF NOT EXISTS by_site ON events(deployment, id)")
            db.execute("DELETE FROM events WHERE created < ?", (time.time() - TTL,))
        yield db
    finally:
        db.close()


def _sensitive(value):
    return privacy(value) or re.search(
        r"(?i)\bbearer\s+\S+|\b(?:cookie|authorization|token)\s*[:=]|[\x00-\x08\x0b-\x0c\x0e-\x1f]",
        value,
    )


def _ingest(workspace, event, allow_text=False):
    if not isinstance(event, dict) or set(event) not in (FIELDS, FIELDS | TEXT):
        raise ValueError("Unexpected feedback fields")
    site, key = event["deployment"], event["event_id"]
    if (
        not isinstance(site, str)
        or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}", site)
        or _sensitive(site)
    ):
        raise ValueError("Use a public deployment label")
    if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", key):
        raise ValueError("Expected an opaque event ID")
    passed, latency = event["passed"], event["latency_ms"]
    if (
        type(passed) is not bool
        or type(latency) not in (int, float)
        or not 0 <= latency <= 86400000
    ):
        raise ValueError("Expected a pass/fail rating and a finite latency in milliseconds")
    prompt = response = None
    status = "metric"
    if "prompt" in event:
        if not allow_text or event["share_for_training"] is not True or passed:
            raise ValueError("Only explicitly shared failures can include text")
        prompt = lab._text(event["prompt"], 8000)
        response = lab._text(event["response"], 8000, required=False)
        if _sensitive(prompt) or _sensitive(response):
            # Remove the whole pair. Partially masking a prompt could defeat holdout matching.
            prompt = response = None
            status = "redacted"
        else:
            status = "pending"
    fingerprint = hashlib.sha256(f"{site}/{key}".encode()).hexdigest()
    with _database(workspace) as db, db:
        result = db.execute(
            """INSERT INTO events
            (fingerprint,deployment,created,passed,latency,status,prompt,response)
            VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(fingerprint) DO NOTHING""",
            (fingerprint, site, time.time(), passed, latency, status, prompt, response),
        )
        if not result.rowcount:
            return "duplicate"
        db.execute(
            """DELETE FROM events WHERE id <=
            (SELECT id FROM events ORDER BY id DESC LIMIT 1 OFFSET ?)""",
            (LIMIT,),
        )
    return status


class Intake(relay.Handler):
    def do_POST(self):
        if not self.authorized():
            return self.reply(401)
        if self.path != "/v1/feedback":
            return self.reply(404)
        if self.headers.get_content_type() != "application/json":
            return self.reply(415)
        try:
            event = json.loads(self.read_body(65536).decode("utf-8"))
            status = _ingest(self.server.workspace, event, self.server.allow_text)
        except (ValueError, TypeError, RecursionError):
            return self.reply(400)
        except (OSError, sqlite3.Error):
            return self.reply(503)
        self.reply(200, json.dumps({"status": status}).encode(), "application/json")


def _window(rows):
    if not rows:
        return None
    n = len(rows)
    return dict(
        n=n,
        pass_pct=100 * sum(r["passed"] for r in rows) / n,
        p95_ms=sorted(r["latency"] for r in rows)[math.ceil(0.95 * n) - 1],
    )


def _list(db):
    sites = []
    for site in db.execute("""SELECT deployment,count(*) AS total,
        sum(status='pending') AS pending,sum(status='redacted') AS redacted
        FROM events GROUP BY deployment ORDER BY max(id) DESC"""):
        rows = db.execute(
            """SELECT passed,latency FROM events WHERE deployment=?
            ORDER BY id DESC LIMIT ?""",
            (site["deployment"], 2 * WINDOW),
        ).fetchall()
        n = max(1, len(rows) // 2)
        recent = _window(rows[:n])
        prior = _window(rows[n : 2 * n])
        entry = dict(site, recent=recent, prior=prior)
        if recent and prior:
            entry["pass_delta_pct"] = round(recent["pass_pct"] - prior["pass_pct"], 2)
        sites.append(entry)
    pending = db.execute("""SELECT id,created,deployment FROM events
        WHERE status='pending' ORDER BY id LIMIT 100""")
    return dict(sites=sites, pending=[dict(r) for r in pending])


def handle(supervisor, action, body):
    with _database(supervisor.workspace_dir) as db, db:
        if action == "list":
            return _list(db)
        if action not in ("open", "review") or type(body.get("id")) is not int:
            raise ValueError("Choose a pending failure")
        if action == "review":
            # Serialize simultaneous decisions before creating a Lab feedback record.
            db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            """SELECT id, deployment, prompt, response FROM events
            WHERE id=? AND status='pending'""",
            (body["id"],),
        ).fetchone()
        if not row:
            raise ValueError("Already reviewed or expired. Refresh this list.")
        if action == "open":
            return dict(row)
        kind = body.get("kind")
        if kind not in ("dismiss", "sft", "dpo", "regression"):
            raise ValueError("Choose a review decision")
        if kind != "dismiss":
            reviewer = lab._text(body.get("reviewer"), 100)
            answer = lab._text(body.get("answer"), 16000)
            if _sensitive(answer) or _sensitive(reviewer):
                raise ValueError("Remove sensitive information first")
            if answer == row["response"]:
                raise ValueError("Provide a correction to the reported failure")
            # Lab also checks held-out prompts again at export. Never use a client-edited prompt.
            lab.handle(
                supervisor,
                "feedback",
                dict(
                    kind=kind,
                    reviewer=reviewer,
                    source=f"Production {row['deployment']} · event {row['id']}",
                    prompt=row["prompt"],
                    answer=answer,
                    rejected=row["response"] if kind == "dpo" else "",
                ),
            )
        db.execute(
            "UPDATE events SET status=?,prompt=NULL,response=NULL WHERE id=?", (kind, row["id"])
        )
        return dict(status=kind)


def _serve(args):
    root = Path(args.workspace).expanduser().resolve()
    with _database(root):
        pass
    with relay.service(args, Intake) as server:
        server.workspace, server.allow_text = root, args.allow_text
        print(
            f"Write-only feedback intake at {server.server_address}, text enabled: {args.allow_text}",
            flush=True,
        )
        server.serve_forever()


def _cmd_feedback(args):
    from .supervisor import JobSupervisor

    try:
        ws = Path(args.workspace).expanduser().resolve(strict=True)
        sup = JobSupervisor(ws)
        op = args.feedback_op
        if op == "list":
            res = handle(sup, "list", {})
        elif op == "open":
            res = handle(sup, "open", dict(id=int(args.id)))
        elif op == "review":
            res = handle(
                sup,
                "review",
                dict(
                    id=int(args.id),
                    kind=args.kind,
                    reviewer=args.reviewer,
                    answer=args.answer,
                ),
            )
        elif op == "export":
            res = lab.handle(sup, "export", dict(kind=args.kind))
        else:
            raise ValueError(f"Unknown feedback command {op!r}")
        print(json.dumps(res, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


def add_commands(sub):
    parser = sub.add_parser("collect-feedback", help="Collect deployment ratings for local review")
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8793)
    parser.add_argument("--cert")
    parser.add_argument("--key")
    parser.add_argument("--token-file", required=True)
    parser.add_argument(
        "--allow-text", action="store_true", help="Allow explicitly shared failed examples"
    )
    parser.set_defaults(func=_serve)

    fb = sub.add_parser(
        "feedback", help="Inspect, review, and export local failure feedback into tuning datasets (JSON)"
    )
    fb.add_argument("--workspace", default=".")
    fb_sub = fb.add_subparsers(dest="feedback_op", required=True)

    fb_list = fb_sub.add_parser("list", help="List deployment pass-rate trends and pending failures")
    fb_list.set_defaults(func=_cmd_feedback)

    fb_open = fb_sub.add_parser("open", help="Inspect a pending failure prompt and response")
    fb_open.add_argument("id", type=int)
    fb_open.set_defaults(func=_cmd_feedback)

    fb_rev = fb_sub.add_parser("review", help="Convert a pending failure into SFT, DPO, regression, or dismiss")
    fb_rev.add_argument("id", type=int)
    fb_rev.add_argument("--kind", required=True, choices=("dismiss", "sft", "dpo", "regression"))
    fb_rev.add_argument("--reviewer", default="cli")
    fb_rev.add_argument("--answer", default="")
    fb_rev.set_defaults(func=_cmd_feedback)

    fb_exp = fb_sub.add_parser("export", help="Export reviewed SFT, DPO, or regression examples to JSONL")
    fb_exp.add_argument("--kind", required=True, choices=("sft", "dpo", "regression"))
    fb_exp.set_defaults(func=_cmd_feedback)
