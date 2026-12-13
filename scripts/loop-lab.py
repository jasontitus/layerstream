"""Launch the local loop workbench or save an offline interactive report."""

import argparse
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from layerstream.loop_lab import Study


def serve(study, port):
    class Handler(BaseHTTPRequestHandler):
        def allowed(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def reply(self, data, mime="application/json", status=200):
            body = data.encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.allowed():
                return self.send_error(403)
            if self.path == "/":
                return self.reply(study.page(live=True), "text/html")
            if self.path == "/state":
                return self.reply(json.dumps(study.report()))
            self.send_error(404)

        def do_POST(self):
            if (
                self.path != "/trial"
                or not self.allowed()
                or not secrets.compare_digest(self.headers.get("X-Lab", ""), study.token)
            ):
                return self.send_error(403)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 8192:
                    raise ValueError("Invalid request size")
                study.submit(json.loads(self.rfile.read(size)))
            except (TypeError, ValueError, KeyError) as exc:
                return self.reply(json.dumps(dict(error=str(exc))), status=400)
            self.reply('{"ok":true}', status=202)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--port", type=int, default=8786)
    parser.add_argument("--report", type=Path)
    a = parser.parse_args()
    study = Study(a.config)
    if a.report:
        a.report.write_text(study.page())
    else:
        serve(study, a.port)
