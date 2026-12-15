"""Local HTTP API + Real-Time Server-Sent Events (SSE) server for LayerStream Studio."""

from __future__ import annotations

import hmac
import json
import mimetypes
import os
import secrets
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import datasets
from .config import MODEL_PRESETS, RunConfig, resolve_model_spec
from .hardware import HardwareProfile, detect_hardware
from .nodes import describe, workers
from .supervisor import JobSupervisor, jobs, read_run_snapshot


def local_inputs(workspace: Path) -> dict[str, Any]:
    """Discover local model folders without opening weights or contacting a model hub."""
    home = Path.home()
    hf_home = Path(os.getenv("HF_HOME", home / ".cache/huggingface")).expanduser()
    hub = Path(os.getenv("HF_HUB_CACHE", hf_home / "hub")).expanduser()
    found = {}
    for label, root, patterns in (
        ("Workspace", workspace / "models", ("*/config.json", "*/*/config.json")),
        ("Sushi", home / ".sushi/models", ("*/config.json", "*/*/config.json")),
        ("Hugging Face", hub, ("models--*/snapshots/*/config.json",)),
    ):
        for pattern in patterns:
            try:
                for path in root.glob(pattern):
                    directory = path.parent
                    if not path.is_file() or not any(directory.glob("*.safetensors")):
                        continue
                    relative = directory.relative_to(root)
                    name = str(relative)
                    if label == "Hugging Face":
                        repo = relative.parts[0].removeprefix("models--").replace("--", "/")
                        name = f"{repo} · {directory.name[:8]}"
                    found.setdefault(str(directory.absolute()), f"{name} · {label}")
            except OSError:
                # An unavailable optional location must not prevent manual selection.
                continue
    samples = {}
    for key, paths in (
        ("sft", ("sft_sample.jsonl",)),
        ("deepseek", ("deepseek-python-train.jsonl", "deepseek-python-val.jsonl")),
    ):
        files = [Path("examples") / name for name in paths]
        if all((workspace / f).is_file() for f in files):
            samples[key] = [str(f) for f in files]
    return {"models": sorted(found.items(), key=lambda x: x[1].casefold()), "samples": samples}


class StudioHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], workspace_dir: str | Path = "."):
        if server_address[0] not in ("localhost", "127.0.0.1"):
            raise ValueError("Studio is local only. Use an SSH tunnel for remote access.")
        self.supervisor = JobSupervisor(workspace_dir)
        self.ui_dir = Path(__file__).resolve().parent / "ui"
        self.csrf_token = secrets.token_urlsafe(32)
        super().__init__(server_address, StudioRequestHandler)


class StudioRequestHandler(BaseHTTPRequestHandler):
    server: StudioHTTPServer

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionResetError, BrokenPipeError):
            # Switching between dashboards can close a browser's idle connection.
            self.close_connection = True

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
        if length > (
            2**23
            if self.path.startswith(
                (
                    "/api/datasets/",
                    "/api/recipes/",
                    "/api/autotune/",
                    "/api/lab/",
                    "/api/experiments/",
                    "/api/feedback/",
                )
            )
            else 2**20
        ):
            raise ValueError("Request too large")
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
            allowed_hosts = {
                "127.0.0.1",
                "localhost",
                "::1",
                str(self.server.server_address[0]).lower(),
            }
            if (
                o_host not in allowed_hosts
                or origin.lower() != "http://" + self.headers.get("Host", "").lower()
            ):
                return False, f"Rejected untrusted Origin {origin!r}"
        supplied_tok = self.headers.get("X-LayerStream-Token") or ""
        if not supplied_tok or not hmac.compare_digest(supplied_tok, self.server.csrf_token):
            return False, "Missing or invalid X-LayerStream-Token header"
        return True, ""

    def _trusted_host(self):
        host = self.headers.get("Host", "").lower()
        allowed = {"127.0.0.1", "localhost", "[::1]", self.server.server_address[0]}
        return host in {f"{name}:{self.server.server_port}" for name in allowed} or (
            self.server.server_port == 80 and host in allowed
        )

    def do_GET(self) -> None:
        if not self._trusted_host():
            self._send_json({"error": "Unexpected Host"}, 403)
            return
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
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
                )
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
                self._send_json(
                    {
                        "hardware": hw.to_dict(),
                        "presets": presets,
                        "workspace": str(self.server.supervisor.workspace_dir),
                    }
                )
                return

            if path == "/api/datasets":
                self._send_json(datasets.library(self.server.supervisor.workspace_dir))
                return

            if path == "/api/runs":
                self._send_json({"runs": self.server.supervisor.list_runs()})
                return

            if path == "/api/run":
                run_dir = (qs.get("run_dir") or [""])[0]
                if not run_dir:
                    self._send_json({"error": "Missing run_dir query parameter"}, 400)
                    return
                self._send_json(read_run_snapshot(self.server.supervisor.studio_run(run_dir)))
                return

            if path == "/api/caches":
                self._send_json({"caches": self.server.supervisor.list_caches()})
                return

            if path == "/api/events":
                # Live Server-Sent Events (SSE) stream for active run + hardware telemetry!
                run_dir = (qs.get("run_dir") or [""])[0]
                if run_dir:
                    self.server.supervisor.studio_run(run_dir)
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
                    payload["nodes"] = [
                        describe("local", payload["hardware"]),
                        *workers(self.server.supervisor.workspace_dir),
                    ]
                    if run_dir:
                        payload["active_run"] = read_run_snapshot(
                            self.server.supervisor.studio_run(run_dir)
                        )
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
        except (ConnectionResetError, BrokenPipeError):
            return
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        ok_csrf, reason = self._verify_post_csrf()
        if not self._trusted_host() or not ok_csrf:
            self._send_json({"error": f"Forbidden: {reason}"}, 403)
            return
        try:
            body = self._read_json_body()

            workspace = self.server.supervisor.workspace_dir
            if path.startswith(
                (
                    "/api/experiments/",
                    "/api/recipes/",
                    "/api/autotune/",
                    "/api/lab/",
                    "/api/feedback/",
                    "/api/attribution/",
                    "/api/deployment/",
                    "/api/native_service/",
                )
            ):
                from importlib import import_module

                _, _, module, action = path.split("/")
                handler = import_module(f".{module}", package=__package__).handle
                self._send_json(handler(self.server.supervisor, action, body))
                return
            if path == "/api/datasets/import":
                self._send_json(datasets.load_source(workspace, body["path"]))
                return
            if path == "/api/datasets/practice":
                from .practice import examples

                rows = [
                    {**row, "split": "val" if split == "validation" else split}
                    for split in ("train", "validation", "test")
                    for row in examples(body["skill"], split)
                ]
                self._send_json({"rows": rows})
                return
            if path == "/api/local-inputs":
                self._send_json(local_inputs(workspace))
                return
            if path == "/api/inspect-export":
                from .verify import inspect_export

                run = self.server.supervisor.studio_run(body["run_dir"])
                if read_run_snapshot(run)["status"].get("state") != "completed":
                    raise ValueError("Select a completed run before checking its export")
                cfg = RunConfig.load(run / "run_config.json")
                model = workspace / Path(cfg.model).expanduser()
                self._send_json(inspect_export(run, model_dir=model))
                return
            if path == "/api/datasets/open":
                self._send_json(datasets.open_version(workspace, body["version"]))
                return
            if path in ("/api/datasets/review", "/api/datasets/save"):
                self._send_json(datasets.review(workspace, body, save=path.endswith("/save")))
                return

            if path == "/api/plan":
                from .preflight import preflight

                hw = detect_hardware(self.server.supervisor.workspace_dir)
                name = body.get("node") or "local"
                if name != "local":
                    worker = next(
                        (
                            n
                            for n in workers(self.server.supervisor.workspace_dir)
                            if n["name"] == name and n["online"]
                        ),
                        None,
                    )
                    if not worker:
                        raise ValueError("Worker unavailable")
                    hw = HardwareProfile(**worker["hardware"])
                model_str = str(body.get("model") or "").strip()
                if not model_str:
                    raise ValueError("Choose a model to estimate memory")
                local = workspace / Path(model_str).expanduser()
                if local.is_dir():
                    model_str = str(local)
                spec = resolve_model_spec(model_str)
                plan = preflight(
                    spec,
                    hardware=hw,
                    backend=body.get("backend") or "auto",
                    require_cache=bool(body.get("require_cache")),
                    check_files=bool(body.get("check_files")),
                    remote=name != "local",
                    reserve_memory_gb=body.get("reserve_memory_gb"),
                    stem_ram_cache_gb=(body.get("cache") or {}).get("stem_ram_cache_gb"),
                    target_memory_gb=float(body["target_memory_gb"])
                    if body.get("target_memory_gb")
                    else None,
                    boundary_layer=int(body["boundary_layer"])
                    if body.get("boundary_layer") not in (None, "")
                    else None,
                    quant_mode=str(body.get("quant_mode") or "auto"),
                    rco_target_bpw=float(body.get("rco_target_bpw") or 2.25),
                    cache_dtype=str(body.get("cache_dtype") or "fp8"),
                    objective=str(body.get("objective") or "sft"),
                    lora_rank=int(body["lora_rank"]) if body.get("lora_rank") is not None else 16,
                    max_seq_len=int(body.get("max_seq_len") or 4096),
                    batch_size=int(body.get("batch_size") or 1),
                    est_num_examples=int(body.get("est_num_examples") or 1000),
                    avg_tokens_per_example=int(body.get("avg_tokens_per_example") or 1024),
                    purge_prefix_shards=bool(body.get("purge_prefix_shards", False)),
                )
                self._send_json({"spec": spec.__dict__, "plan": plan})
                return

            if path == "/api/preview-data":
                data_path = str(body.get("data") or "").strip()
                if not data_path:
                    self._send_json({"error": "Provide a dataset file or folder path"}, 400)
                    return
                model_str = str(body.get("model") or "")
                ds = datasets.preview(
                    self.server.supervisor.workspace_dir,
                    model_str,
                    self.server.supervisor.workspace_dir / Path(data_path).expanduser(),
                    val_data_path=self.server.supervisor.workspace_dir
                    / Path(body["val_data"]).expanduser()
                    if body.get("val_data")
                    else None,
                    seed=int(body.get("seed", 42)),
                    objective=str(body.get("objective") or "sft"),
                    max_seq_len=int(body.get("max_seq_len") or 4096),
                )
                self._send_json({"dataset": ds.summary()})
                return

            sup = self.server.supervisor
            if path == "/api/train":
                if body.get("resume"):
                    raise ValueError("Use the resume action")
                cfg = RunConfig.from_dict(body["config"])
                self._send_json(sup.start(cfg, node=body.get("node") or "local"))
                return

            if path in {"/api/stop", "/api/resume", "/api/eval"}:
                run = sup.studio_run(body["run_dir"])
                if path == "/api/stop":
                    st = read_run_snapshot(run)["status"]
                    if st.get("state") != "running" or st.get("phase") not in (
                        "training",
                        "validating",
                        "checkpointing",
                    ):
                        raise ValueError("Safe stop is available during optimization")
                    self._send_json(sup.request_safe_stop(run))
                elif path == "/api/resume":
                    cfg = RunConfig.load(run / "run_config.json")
                    if body.get("steps"):
                        cfg.steps = int(body["steps"])
                    self._send_json(sup.start(cfg, resume=True, node=body.get("node") or "local"))
                else:
                    self._send_json(
                        sup.evaluate(run, {k: v for k, v in body.items() if k != "run_dir"}), 202
                    )
                return

            if path == "/api/cache/purge":
                directory = Path(body["cache_dir"]).expanduser().resolve()
                if directory.parent != sup.workspace_dir / "caches":
                    raise ValueError("Only shared cache directories may be purged here")
                if any(
                    r["state"] in ("running", "initializing", "queued")
                    or any(
                        e["state"] in ("running", "initializing") for e in jobs(Path(r["run_dir"]))
                    )
                    for r in sup.list_runs()
                ):
                    raise ValueError("Wait for all training and evaluation workers to finish")
                if any(
                    f.is_symlink()
                    or not f.is_file()
                    or f.name
                    not in ("index.json", "binding.json", "source_files.json", ".writer.lock")
                    and not (f.name.startswith("pack_") and f.suffix == ".bin" and f.is_file())
                    for f in directory.iterdir()
                ):
                    raise ValueError("Unexpected files in cache. Refusing to purge.")
                self._send_json(sup.purge_cache(str(directory)))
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
        from .deployment import shutdown

        shutdown(srv.supervisor)
        srv.server_close()
