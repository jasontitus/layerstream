"""Read-only local or private LAN view of the progressive DeepSeek run."""

import argparse
import ipaddress
import json
import os
import re
import secrets
import time
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from layerstream.loop_lab import lines


def read(file):
    return json.loads(file.read_text()) if file.is_file() else {}


def elapsed(seconds):
    if seconds is None:
        return "—"
    mins, secs = divmod(round(seconds), 60)
    hours, mins = divmod(mins, 60)
    return (f"{hours}h " if hours else "") + f"{mins}m {secs:02}s"


def generation_progress(root, current, limit):
    tag = current["tag"]
    if not re.fullmatch(r"(?:dev|holdout)-[0-9]+-(?:stock|t6)", tag):
        return ""
    logs = sorted(root.glob(tag + "-*.log"))
    if not logs:
        return ""
    with logs[-1].open("rb") as stream:
        stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
        steps = re.findall(rb"\[expert-stream\] forward=(\d+) rows=1 ", stream.read())
    if not steps or time.time() <= current["started"]:
        return ""
    n = int(steps[-1])
    rate = n / (time.time() - current["started"])
    if n < 128 or rate <= 0:
        return ""
    return f" · ~{n:,} tokens · {rate:.1f} tok/s · ~{elapsed(max(0, limit - n) / rate)} to cap at this rate"


def page(root):
    plan = read(root / "plan.json")
    worker = read(root / "worker.json")
    current = read(root / "current.json")
    phase = worker.get("phase", "starting")
    if phase == "comparison" and "tag" in current:
        phase = f"{current['phase']} {current['tag']} · {elapsed(time.time() - current['started'])}"
        if current["phase"] == "generating":
            phase += generation_progress(root, current, plan["max_tokens"])
    if phase == "eliminated":
        phase = f"Screen ended · T=6 cannot qualify · {current['remaining']} generations skipped"
    contest = "previous_plan" in plan
    title = "Contest coding · T=6" if contest else "Progressive coding study"
    description = (
        f"{plan['steps'] * plan['batch'] * len(plan['depths'])} training tasks. "
        + (
            "Continues the progressive T=6 adapter. "
            + (
                "Stock programs are rechecked from round one. "
                if "stock_reference" in plan
                else "Both arms generate fresh answers. "
            )
            if contest
            else "Each stage starts with the previous weights. "
        )
        + f"Validation loss uses {plan.get('validation_rows', 4)} separate tasks."
    )
    if worker and worker["phase"] not in {"paused", "complete", "interrupted", "eliminated"}:
        try:
            os.kill(worker["pid"], 0)
        except ProcessLookupError:
            phase = "Worker stopped"
    table = []
    for depth in plan["depths"]:
        path = root / f"fit-{depth}"
        events = lines(path / "events.jsonl")
        last = events[-1] if events else {}
        peak = max([e.get("peak_gib", 0) for e in events] + [0])
        step = 0
        for e in events:
            if e["event"] in ("resumed", "update"):
                step = e["step"]
        scores = [e["nll_by_T"][str(depth)] for e in events if e["event"] == "validation"]
        loss = " → ".join(f"{s:.4f}" for s in scores) or "—"
        status = last.get("event", "queued")
        if status == "prefix":
            status = f"Caching · layer {last['layer'] + 1}/20"
        elif status == "update":
            status = f"Last update {elapsed(last['metrics']['t_step_s'])}"
        elif status == "complete":
            status = "Complete"
        elif status == "loaded":
            status = "Loaded"
        elif status == "checkpoint":
            status = "Checkpoint saved"
        table.append(
            f"<tr><td>T={depth}</td><td>{escape(status)}</td><td>{step} / {plan['steps']}</td><td>{peak:.1f} GiB</td><td>{loss}</td><td>{elapsed(last.get('elapsed_s'))}</td></tr>"
        )
    boards = []
    for split, label in (
        ("dev", "Development · public cases"),
        ("holdout", "Holdout · public and private cases"),
    ):
        summary = read(root / f"{split}.json")
        heading = f"<h2>{label}</h2>"
        if split == "holdout" and not summary:
            msg = (
                "Reserved for one final comparison"
                if not (root / "selection.json").exists()
                else "Final comparison underway"
            )
            if (root / "results.json").exists() or worker.get("phase") == "eliminated":
                msg = "Unused because the development rule was not met"
            boards.append(heading + f"<p>{msg}.</p>")
            continue
        rows = []
        gained = lost = 0
        for i, key in enumerate(plan[split]):
            cells = []
            results = []
            for arm in ["stock", "t6"]:
                a = read(root / f"{split}-{i + 1}-{arm}.json")
                if not a:
                    cells.append("<td>—</td>")
                    continue
                grade = a.get("grade", "grading")
                passed = grade in ("passed", "passed_public")
                if "grade" in a:
                    results.append(int(passed))
                css = "yes" if passed else ("no" if "grade" in a else "")
                timing = "cached" if "cached_generation_s" in a else elapsed(a["seconds"])
                reason = " · reasoning cap" if a.get("reasoning_capped") else ""
                if a.get("reasoning_repetition"):
                    reason += " · repetitive reasoning"
                if a.get("finish_cause") == "repetition_loop":
                    reason += " · repetitive answer cut short"
                cells.append(
                    f'<td><details><summary class="{css}">{escape(grade.replace("_", " "))} · {a["tokens"]:,} tokens · {timing}{reason}</summary><pre>{escape(a["text"])}</pre></details></td>'
                )
            if results == [1, 0]:
                lost += 1
            if results == [0, 1]:
                gained += 1
            rows.append(f"<tr><td>{escape(key)}</td>{''.join(cells)}</tr>")
        details = f"{gained} gains · {lost} losses on completed pairs"
        if summary:
            details = (
                f"Stock {summary['stock']['passed']}/{summary['n']} · T=6 {summary['t6']['passed']}/{summary['n']} · "
                + details
            )
        boards.append(
            heading
            + f"<p>{details}</p><section class=scores><table><tr><th>Problem</th><th>Stock</th><th>Progressive T=6</th></tr>{''.join(rows)}</table></section>"
        )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DeepSeek coding study</title><style>
body{{background:#f5f7f6;color:#173635;font:15px/1.55 system-ui,sans-serif;margin:0}}main{{max-width:1080px;margin:auto;padding:32px 16px}}h1{{font-size:clamp(26px,4vw,38px);letter-spacing:-.04em;margin:4px 0}}h2{{margin:32px 0 8px;font-size:20px}}p{{color:#536663;max-width:86ch}}b,.yes{{color:#006558}}.no{{color:#952f25}}section{{background:white;border:1px solid #dce3e0;border-radius:14px;overflow:auto}}table{{border-collapse:collapse;width:100%;text-align:left;font-variant-numeric:tabular-nums}}th,td{{padding:12px;white-space:nowrap;border-bottom:1px solid #e5ece9;vertical-align:top}}summary{{cursor:pointer}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;max-width:390px;font-size:13px}}small{{color:#536663}}
@media(max-width:760px){{
 main{{padding:20px 12px}}section{{background:transparent;border:0;overflow:visible}}
 table,tbody,tr,td{{display:block;box-sizing:border-box}}tr:first-child{{display:none}}
 tr{{margin:0 0 10px;background:white;border:1px solid #dce3e0;border-radius:12px;padding:10px 14px}}
 td{{padding:4px 0;border:0;white-space:normal;overflow-wrap:anywhere}}
 td:first-child{{font-weight:700;color:#006558}}
 td:before{{display:inline-block;color:#536663;font-size:13px;font-weight:600;min-width:40%}}
 .training td:nth-child(2):before{{content:"Latest event"}}.training td:nth-child(3):before{{content:"Updates"}}
 .training td:nth-child(4):before{{content:"Peak MLX"}}.training td:nth-child(5):before{{content:"Validation loss"}}
 .training td:nth-child(6):before{{content:"Elapsed"}}.scores td:nth-child(2):before{{content:"Stock"}}
 .scores td:nth-child(3):before{{content:"Progressive T=6"}}summary{{padding:5px 0}}
}}
</style><main><b>LAYERSTREAM / DEEPSEEK FLASH 1017</b><h1>{title}</h1>
<strong>{escape(phase)}</strong> · <small>Updated {time.strftime("%H:%M:%S")} local time</small>
<p>{escape(description)}</p>
<section class="training"><table><tr><th>Passes</th><th>Latest event</th><th>Updates</th><th>Peak MLX</th><th>Validation loss</th><th>Elapsed</th></tr>{"".join(table)}</table></section>
{"".join(boards)}
<p>Each arm gets up to {plan["max_tokens"]:,} tokens, including up to {plan["reasoning_budget_tokens"]:,} for reasoning. Select a grade to inspect the generated code. The holdout opens only for a net gain without additional incomplete answers.</p></main>
<script>setInterval(()=>{{if(!document.querySelector('details[open]'))location.reload()}},30000)</script></html>"""


def private_lan(value):
    iface = ipaddress.IPv4Interface(value)
    ranges = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    if "/" not in value or not any(
        iface.network.subnet_of(ipaddress.IPv4Network(r)) for r in ranges
    ):
        raise argparse.ArgumentTypeError("Specify a private IPv4 interface with its subnet prefix")
    return iface


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument(
        "--lan", type=private_lan, help="Bind only to this private interface, e.g. 192.168.1.24/24"
    )
    a = parser.parse_args()
    host = str(a.lan.ip) if a.lan else "127.0.0.1"
    endpoint = "/" + secrets.token_urlsafe(24) if a.lan else "/"

    class Server(ThreadingHTTPServer):
        def verify_request(self, request, client_address):
            return not a.lan or ipaddress.ip_address(client_address[0]) in a.lan.network

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            # Never copy the private URL to HTTP request logs.
            pass

        def do_GET(self):
            if (
                not secrets.compare_digest(self.path.encode(), endpoint.encode())
                or self.headers.get("Host") != f"{host}:{a.port}"
            ):
                return self.send_error(404)
            data = page(a.root).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Robots-Tag", "noindex, nofollow")
            self.end_headers()
            self.wfile.write(data)

    with Server((host, a.port), Handler) as s:
        print(f"http://{host}:{a.port}{endpoint}", flush=True)
        s.serve_forever()
