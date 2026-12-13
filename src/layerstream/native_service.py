"""Paired native job service, independent of Studio, with local management commands."""

from __future__ import annotations

import json
import os
import re
import shutil
import ssl
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .native_hub import Broker, Expired, encode

GIB = 1 << 30


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def log_message(self, *args):
        # Paths contain short-lived lease IDs.
        pass

    def headers_for(self, status, length, content="application/json"):
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(length))
        self.send_header("X-Content-Type-Options", "nosniff")

    def reply(self, status=200, data=None):
        if status >= 400:
            self.close_connection = True
        raw = encode(data or {"ok": status == 200}).encode()
        self.headers_for(status, len(raw))
        self.end_headers()
        self.wfile.write(raw)

    def handle_request(self):
        auth = self.headers.get("Authorization", "")
        if not re.fullmatch("Bearer [A-Za-z0-9_-]{43}", auth):
            return self.reply(401)
        token = auth[7:]
        broker = self.server.broker
        if (
            self.headers.get("Transfer-Encoding")
            or len(self.headers.get_all("Content-Length", [])) > 1
        ):
            return self.reply(400)
        with broker.db() as db:
            broker.auth(db, token)
        path = self.path.split("/")
        if path[:2] != ["", "v1"]:
            return self.reply(404)
        size = int(self.headers.get("Content-Length", "0"))
        if self.command == "GET" and size:
            return self.reply(400)
        if self.command == "POST":
            if not 0 < size <= 1 << 20:
                return self.reply(413)
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                return self.reply(400)
            if self.path == "/v1/claim":
                return self.reply(data={"job": broker.poll(token, data), "retry": 1})
            if self.path == "/v1/heartbeat":
                broker.heartbeat(token, data["id"], data["lease"])
            elif self.path == "/v1/finish":
                broker.finish(
                    token, data["id"], data["lease"], data.get("metrics"), data.get("error")
                )
            else:
                return self.reply(404)
            return self.reply()
        if len(path) != 6:
            return self.reply(404)
        _, _, action, id, lease, key = path
        if action == "output" and self.command == "PUT":
            broker.upload(token, id, lease, key, size, self.rfile)
            return self.reply()
        if action != "input" or self.command != "GET":
            return self.reply(404)
        file = broker.input(token, id, lease, key)
        length = file.stat().st_size
        start = 0
        span = self.headers.get("Range")
        if span:
            match = re.fullmatch(r"bytes=([0-9]{1,16})-", span)
            if not match or (start := int(match[1])) >= length:
                return self.reply(416)
        with file.open("rb") as f:
            f.seek(start)
            self.headers_for(206 if span else 200, length - start, "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            if span:
                self.send_header("Content-Range", f"bytes {start}-{length - 1}/{length}")
            self.end_headers()
            shutil.copyfileobj(f, self.wfile, length=1 << 20)

    def dispatch(self):
        try:
            self.handle_request()
        except PermissionError:
            self.reply(403)
        except Expired:
            self.reply(409)
        except (KeyError, ValueError, TypeError, OverflowError):
            self.reply(400)
        except (ConnectionError, TimeoutError):
            pass
        except OSError:
            self.reply(500)

    do_POST = do_GET = do_PUT = dispatch


class HubServer(ThreadingHTTPServer):
    next_announcement = 0.0

    def service_actions(self):
        if self.next_announcement < time.monotonic():
            self.broker.announce(*self.server_address[:2], isinstance(self.socket, ssl.SSLSocket))
            self.next_announcement = time.monotonic() + 5


def serve(broker, host, port, cert=None, key=None):
    if bool(cert) != bool(key) or (not cert and host != "127.0.0.1"):
        raise ValueError("Use --cert and --key for HTTPS or an SSH tunnel to 127.0.0.1")
    with HubServer((host, port), Handler) as server:
        server.broker = broker
        if cert:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_cert_chain(cert, key)
            server.socket = ctx.wrap_socket(
                server.socket, server_side=True, do_handshake_on_connect=False
            )
        print(f"Native worker service on {host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            broker.announce(None, None, False)


def pair(broker, body):
    from .native_worker import _origin

    url = body["url"].rstrip("/")
    _origin(url)
    qr = None
    if body.get("qr"):
        import qrcode

        qr = qrcode.QRCode(border=4)
    name = body["name"]
    token = broker.enroll(
        name, pool=body["pool"], kinds=body.get("kinds"), models=body.get("models")
    )
    result = dict(url=url, token=token, name=name)
    if qr:
        qr.add_data(encode(result))
        return dict(pairing=result, qr=qr.get_matrix())
    return dict(pairing=result)


def trial(broker, body):
    from .native_worker import submit_trial

    amount = float(body["memory_gb"])
    if not 0.25 <= amount <= 4096:
        raise ValueError("Set the required budget in GiB")
    job = submit_trial(
        broker,
        body["run_dir"],
        body["model"],
        backend=body["backend"],
        memory_bytes=int(amount * GIB),
        target_modules=body.get("targets") or None,
        steps=body.get("steps"),
        seed=body.get("seed"),
        evaluate_only=body.get("evaluate_only") is True,
        lora_rank=body.get("lora_rank"),
        lora_alpha=body.get("lora_alpha"),
        seconds=body.get("seconds", 60),
        include_weights=body.get("include_weights") is True,
        worker=body.get("worker") or None,
        pool=body.get("pool", "lan"),
    )
    return {"id": job}


def inspect_job(broker, job):
    with broker.db() as db:
        row = db.execute("SELECT data,state,owner FROM jobs WHERE id=?", (job,)).fetchone()
        if not row:
            raise ValueError("Unknown job")
        info = json.loads(row["data"])
    response = dict(job=info, state=row["state"], worker=row["owner"])
    if row["state"] == "completed":
        paths, metrics = broker.wait(job, timeout=0)
        response.update(outputs={k: str(v) for k, v in paths.items()}, metrics=metrics)
        if info["kind"] == "trial":
            response["report"] = json.loads(
                paths["report"].read_text(), parse_constant=lambda x: None
            )
    return response


def handle(sup, action, body):
    # Local Studio only, protected by its host and CSRF checks.
    broker = Broker(sup.workspace_dir)
    if action == "status":
        return broker.status()
    if action == "pair":
        try:
            import qrcode  # noqa: F401
        except ImportError:
            body["qr"] = False
        return pair(broker, body)
    if action == "revoke":
        broker.revoke(body["name"])
    elif action == "cancel":
        broker.cancel(body["id"])
    elif action == "inspect":
        return inspect_job(broker, body["id"])
    elif action == "trial":
        body["run_dir"] = str(sup.studio_run(body["run_dir"]))
        return trial(broker, body)
    else:
        raise ValueError("Unknown native worker action")
    return {"ok": True}


def main(args):
    broker = Broker(args.workspace)
    op = args.command
    if op == "native-hub":
        serve(broker, args.host, args.port, args.cert, args.key)
        return 0
    if op == "native-pair":
        path = Path(args.out).expanduser()
        with os.fdopen(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w") as file:
            try:
                data = pair(broker, vars(args))
                file.write(encode(data["pairing"]) + "\n")
            except Exception:
                path.unlink(missing_ok=True)
                raise
        if args.qr:
            for row in data["qr"]:
                print("".join("\033[40m  " if pixel else "\033[47m  " for pixel in row) + "\033[0m")
        print(f"Private pairing saved to {path}")
        return 0
    if op == "native-prune":
        result = broker.prune(hours=args.hours, apply=args.apply)
    elif op == "native-status":
        result = broker.status()
    elif op == "native-revoke":
        broker.revoke(args.name)
        return 0
    elif op == "native-trial":
        result = trial(broker, vars(args))
    elif op == "native-cancel":
        broker.cancel(args.id)
        return 0
    elif op == "native-submit":
        manifest = Path(args.manifest).expanduser().resolve()
        data = json.loads(manifest.read_text())
        if data["kind"] not in ("head", "lora"):
            raise ValueError("Use native-trial for full training jobs")
        result = dict(
            id=broker.submit(
                kind=data["kind"],
                spec=data["spec"],
                model=data["model"],
                inputs={k: manifest.parent / v for k, v in data["inputs"].items()},
                pool=args.pool,
                worker=args.worker,
                seconds=args.seconds,
            )
        )
    elif op == "native-result":
        result = inspect_job(broker, args.id)
        if args.verify:
            from .native_compute import verify_result

            job = result["job"]
            if job["kind"] == "trial" or "outputs" not in result:
                raise ValueError("Verification requires a completed head or lora tensor job")
            verify_result(
                job["kind"],
                job["spec"],
                {k: broker.blobs / v["sha256"] for k, v in job["inputs"].items()},
                {k: Path(v) for k, v in result["outputs"].items()},
                result["metrics"],
            )
            result["verified"] = True
        if args.out:
            outputs, _ = broker.wait(args.id, timeout=0)
            root = Path(args.out).expanduser()
            root.mkdir(mode=0o700, parents=True, exist_ok=False)
            for name, path in outputs.items():
                filename = {"adapter": "adapter_model.safetensors", "report": "report.json"}.get(
                    name, name + ".f32"
                )
                shutil.copyfile(path, root / filename)
            if "adapter" in outputs:
                (root / "adapter_config.json").write_text(
                    encode(result["report"]["adapter_config"])
                )
            (root / "receipt.json").write_text(encode(result))
    else:
        raise ValueError("Unknown operation")
    print(json.dumps(result, indent=2))
    return 0


def add_commands(sub):
    def command(op, help):
        parser = sub.add_parser("native-" + op, help=help)
        parser.add_argument("--workspace", default=".")
        parser.set_defaults(func=main)
        return parser

    p = command("hub", "Serve leased jobs to paired native workers")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8794)
    p.add_argument("--cert")
    p.add_argument("--key")
    p = command("pair", "Issue one private worker credential")
    p.add_argument("name")
    p.add_argument("--pool", choices=["lan", "wan"], default="lan")
    p.add_argument("--kinds", choices=["trial", "head", "lora"], nargs="+")
    p.add_argument("--models", nargs="+")
    p.add_argument("--url", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--qr", action="store_true", help="Show sensitive QR in terminal (requires qrcode)"
    )
    command("revoke", "Disable a worker credential").add_argument("name")
    command("status", "List native workers and recent jobs")
    command("cancel", "Cancel a native job").add_argument("id")
    for op in ("trial", "submit"):
        p = command(
            op, "Send cached training" if op == "trial" else "Send one head or LoRA tensor manifest"
        )
        p.add_argument(
            "--worker", help="Single paired worker name, defaults to automatic selection"
        )
        p.add_argument("--pool", choices=["lan", "wan", "any"], default="lan")
        p.add_argument(
            "--seconds",
            type=float,
            default=60 if op == "trial" else 1,
            help="Estimated compute time at speed 1, in seconds",
        )
        if op == "submit":
            p.add_argument("manifest")
            continue
        p.add_argument("run_dir")
        p.add_argument("--model", required=True, help="Authorized model alias")
        p.add_argument("--backend", choices=["mlx", "cuda"], required=True)
        p.add_argument("--memory-gb", type=float, required=True)
        p.add_argument("--targets", help="Comma-separated LoRA targets, defaults to template")
        p.add_argument("--steps", type=int)
        p.add_argument("--seed", type=int)
        p.add_argument(
            "--evaluate-only",
            action="store_true",
            help="Score the original final export on cached validation only",
        )
        p.add_argument("--lora-rank", type=int)
        p.add_argument("--lora-alpha", type=float)
        p.add_argument("--include-weights", action="store_true")
    p = command("prune", "Preview removal of old private native jobs and unused cached inputs")
    p.add_argument("--hours", type=float, default=24)
    p.add_argument(
        "--apply",
        action="store_true",
        help="Delete eligible records and blobs. Stop submitters first.",
    )
    p = command("result", "Inspect a completed job or export to a new directory")
    p.add_argument("id")
    p.add_argument("--out")
    p.add_argument("--verify", action="store_true")
