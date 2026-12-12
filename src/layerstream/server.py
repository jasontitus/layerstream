"""Local HTTP API + Real-Time Server-Sent Events (SSE) server for LayerStream Studio."""

from __future__ import annotations

import hmac
import json
import mimetypes
import secrets
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .config import MODEL_PRESETS, RunConfig, resolve_model_spec
from .data import SimpleTokenizerAdapter, prepare_dataset
from .evaluator import build_engine_launch_commands, run_external_engine_evaluation
from .hardware import detect_hardware, plan_training_fit
from .supervisor import JobSupervisor, read_run_snapshot


class StudioHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], workspace_dir: str | Path = "."):
        self.supervisor = JobSupervisor(workspace_dir)
        self.ui_dir = Path(__file__).resolve().parent / "ui"
        self.csrf_token = secrets.token_urlsafe(32)
        super().__init__(server_address, StudioRequestHandler)


class StudioRequestHandler(BaseHTTPRequestHandler):
    server: StudioHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console clean; CLI prints startup banner and errors
        return

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _verify_post_csrf(self) -> tuple[bool, str]:
        ctype = (self.headers.get("Content-Type") or "").lower()
        if not ctype.startswith("application/json"):
            return False, "POST requests require Content-Type: application/json"
        sec_site = (self.headers.get("Sec-Fetch-Site") or "").lower()
        if sec_site == "cross-site":
            return False, "Rejected cross-site browser request"
        origin = self.headers.get("Origin")
        if origin:
            o_host = (urlparse(origin).hostname or "").lower()
            allowed_hosts = {"127.0.0.1", "localhost", "::1", str(self.server.server_address[0]).lower()}
            if o_host not in allowed_hosts:
                return False, f"Rejected untrusted Origin {origin!r}"
        supplied_tok = self.headers.get("X-LayerStream-Token") or ""
        if not supplied_tok or not hmac.compare_digest(supplied_tok, self.server.csrf_token):
            return False, "Missing or invalid X-LayerStream-Token header"
        return True, ""

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                html_path = self.server.ui_dir / "index.html"
                html_text = html_path.read_text(encoding="utf-8")
                meta_tag = f'<meta name="layerstream-token" content="{self.server.csrf_token}">'
                html_text = html_text.replace("<head>", f"<head>\n{meta_tag}", 1)
                body = html_text.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if path.startswith("/static/"):
                rel = path.removeprefix("/static/")
                fp = (self.server.ui_dir / rel).resolve()
                if not fp.is_relative_to(self.server.ui_dir) or not fp.is_file():
                    self._send_json({"error": "Not found"}, 404)
                    return
                ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
                data = fp.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/hardware":
                hw = detect_hardware(self.server.supervisor.workspace_dir)
                presets = [
                    {
                        "key": k,
                        "model_id": v.model_id,
                        "total_params_b": v.total_params_b,
                        "num_layers": v.num_layers,
                        "is_moe": v.is_moe,
                        "native_quant": v.native_quant,
                    }
                    for k, v in MODEL_PRESETS.items()
                ]
                self._send_json({"hardware": hw.to_dict(), "presets": presets})
                return

            if path == "/api/runs":
                self._send_json({"runs": self.server.supervisor.list_runs()})
                return

            if path == "/api/run":
                run_dir = (qs.get("run_dir") or [""])[0]
                if not run_dir:
                    self._send_json({"error": "Missing run_dir query parameter"}, 400)
                    return
                self._send_json(read_run_snapshot(run_dir))
                return

            if path == "/api/caches":
                self._send_json({"caches": self.server.supervisor.list_caches()})
                return

            if path == "/api/events":
                # Live Server-Sent Events (SSE) stream for active run + hardware telemetry!
                run_dir = (qs.get("run_dir") or [""])[0]
                once = (qs.get("once") or ["0"])[0] == "1"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close" if once else "keep-alive")
                self.end_headers()
                if once:
                    self.close_connection = True

                while True:
                    payload: dict[str, Any] = {
                        "ts": round(time.time(), 3),
                        "hardware": detect_hardware(self.server.supervisor.workspace_dir).to_dict(),
                        "runs": self.server.supervisor.list_runs(),
                    }
                    if run_dir and Path(run_dir).expanduser().exists():
                        payload["active_run"] = read_run_snapshot(run_dir)
                    msg = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                    try:
                        self.wfile.write(msg)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        break
                    if once:
                        break
                    time.sleep(1.25)
                return

            self._send_json({"error": f"Unknown endpoint {path}"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        ok_csrf, reason = self._verify_post_csrf()
        if not ok_csrf:
            self._send_json({"error": f"Forbidden: {reason}"}, 403)
            return
        try:
            body = self._read_json_body()

            if path == "/api/plan":
                hw = detect_hardware(self.server.supervisor.workspace_dir)
                model_str = str(body.get("model") or "deepseek-v4.1-1017")
                spec = resolve_model_spec(model_str)
                plan = plan_training_fit(
                    spec,
                    hardware=hw,
                    target_memory_gb=float(body["target_memory_gb"]) if body.get("target_memory_gb") else None,
                    boundary_layer=int(body["boundary_layer"]) if body.get("boundary_layer") not in (None, "") else None,
                    quant_mode=str(body.get("quant_mode") or "auto"),
                    rco_target_bpw=float(body.get("rco_target_bpw") or 2.25),
                    cache_dtype=str(body.get("cache_dtype") or "fp8"),
                    objective=str(body.get("objective") or "sft"),
                    lora_rank=int(body.get("lora_rank") or 16),
                    max_seq_len=int(body.get("max_seq_len") or 4096),
                    batch_size=int(body.get("batch_size") or 1),
                    est_num_examples=int(body.get("est_num_examples") or 1000),
                    avg_tokens_per_example=int(body.get("avg_tokens_per_example") or 1024),
                    purge_prefix_shards=bool(body.get("purge_prefix_shards", False)),
                )
                self._send_json({"spec": spec.__dict__, "plan": plan.to_dict()})
                return

            if path == "/api/preview-data":
                data_path = str(body.get("data") or "").strip()
                if not data_path:
                    self._send_json({"error": "Provide a dataset file or folder path"}, 400)
                    return
                model_str = str(body.get("model") or "")
                tok = SimpleTokenizerAdapter.load(model_str or ".")
                ds = prepare_dataset(
                    data_path,
                    tok,
                    objective=str(body.get("objective") or "sft"),
                    max_seq_len=int(body.get("max_seq_len") or 4096),
                )
                self._send_json({"dataset": ds.summary()})
                return

            if path == "/api/train":
                cfg = RunConfig.from_dict(body["config"])
                resume = bool(body.get("resume", False))
                info = self.server.supervisor.launch_run(cfg, resume=resume)
                self._send_json(info)
                return

            if path == "/api/stop":
                run_dir = str(body["run_dir"])
                self._send_json(self.server.supervisor.request_safe_stop(run_dir))
                return

            if path == "/api/resume":
                run_dir = Path(str(body["run_dir"])).expanduser().resolve()
                cfg = RunConfig.load(run_dir / "run_config.json")
                if body.get("steps"):
                    cfg.steps = max(cfg.steps, int(body["steps"]))
                info = self.server.supervisor.launch_run(cfg, resume=True)
                self._send_json(info)
                return

            if path == "/api/eval":
                run_dir = Path(str(body["run_dir"])).expanduser().resolve()
                cfg = RunConfig.load(run_dir / "run_config.json")
                if body.get("engine"):
                    cfg.eval.engine = str(body["engine"])
                if body.get("server_url"):
                    cfg.eval.server_url = str(body["server_url"])
                if body.get("custom_command"):
                    cfg.eval.custom_command = str(body["custom_command"])
                export_file = run_dir / "export_manifest.json"
                exports = (
                    json.loads(export_file.read_text())
                    if export_file.is_file()
                    else {
                        "peft_dir": str(run_dir / "exported_adapters" / "peft"),
                        "mlx_adapter_dir": str(run_dir / "exported_adapters" / "mlx_adapter"),
                        "sushi_adapter_dir": str(run_dir / "exported_adapters" / "sushi_adapter"),
                    }
                )
                if cfg.eval.engine == "builtin":
                    eval_file = run_dir / "eval_report.json"
                    cached_rep = json.loads(eval_file.read_text()) if eval_file.is_file() else {}
                    cached_rep["launch_commands"] = build_engine_launch_commands(cfg, exports)
                    self._send_json(cached_rep)
                else:
                    res = run_external_engine_evaluation(cfg, exports, run_dir)
                    self._send_json(res)
                return

            if path == "/api/cache/purge":
                cdir = str(body["cache_dir"])
                self._send_json(self.server.supervisor.purge_cache(cdir))
                return

            self._send_json({"error": f"Unknown POST endpoint {path}"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 400)


def serve_studio(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    workspace_dir: str | Path = ".",
    open_browser: bool = False,
) -> None:
    srv = StudioHTTPServer((host, port), workspace_dir=workspace_dir)
    actual_port = srv.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"LayerStream Observatory running at {url} (workspace: {Path(workspace_dir).resolve()})")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down LayerStream Observatory.")
    finally:
        srv.server_close()
