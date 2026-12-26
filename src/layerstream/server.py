"""Local HTTP API + Real-Time Server-Sent Events (SSE) server for LayerStream Studio."""

from __future__ import annotations

import hmac
import json
import math
import mimetypes
import os
import secrets
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import datasets
from .config import MODEL_PRESETS, RunConfig, resolve_model_spec
from .hardware import HardwareProfile, detect_hardware
from .nodes import describe, workers
from .supervisor import JobSupervisor, jobs, read_run_snapshot

STUDIO_CSP = (
    "default-src 'self'; style-src 'self' 'unsafe-inline'; "
    "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)
API_MODULES = frozenset(
    {
        "experiments",
        "recipes",
        "autotune",
        "lab",
        "feedback",
        "attribution",
        "deployment",
        "native_service",
    }
)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Unsupported JSON constant {token}")


def _req_str(body: dict[str, Any], key: str, label: str | None = None) -> str:
    val = body.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Missing or invalid {label or key}")
    return val.strip()


def _opt_int(
    value: Any, default: int | None, *, name: str, minimum: int | None = None
) -> int | None:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a whole number")
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number") from None
    if isinstance(value, float) and (not math.isfinite(value) or n != value):
        raise ValueError(f"{name} must be a whole number")
    if isinstance(value, str) and str(n) != value.strip():
        raise ValueError(f"{name} must be a whole number")
    if minimum is not None and n < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return n


def _opt_float(
    value: Any,
    default: float | None,
    *,
    name: str,
    minimum: float | None = None,
    exclusive_min: bool = False,
) -> float | None:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and (x <= minimum if exclusive_min else x < minimum):
        op = "greater than" if exclusive_min else "at least"
        raise ValueError(f"{name} must be {op} {minimum}")
    return x


def _stat_key(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _run_stat_signature(run: Path) -> tuple[Any, ...]:
    return (
        _stat_key(run),
        _stat_key(run / "status.json"),
        _stat_key(run / "events.jsonl"),
        _stat_key(run / "telemetry.jsonl"),
        _stat_key(run / "run_config.json"),
        _stat_key(run / "questions.json"),
        _stat_key(run / "eval_report.json"),
        _stat_key(run / "evaluations"),
        _stat_key(run / "checkpoints"),
        (run / "stop.request").exists(),
    )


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
        self._stop_event = threading.Event()
        self._cache_lock = threading.RLock()
        self._hw_cache: tuple[float, dict[str, Any]] | None = None
        self._run_cache: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
        super().__init__(server_address, StudioRequestHandler)

    def invalidate_caches(self) -> None:
        with self._cache_lock:
            self._hw_cache = None
            self._run_cache.clear()

    def sse_hardware(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._cache_lock:
            if self._hw_cache is not None and now - self._hw_cache[0] < 1.0:
                return dict(self._hw_cache[1])
        hw = detect_hardware(self.supervisor.workspace_dir).to_dict()
        with self._cache_lock:
            self._hw_cache = (time.monotonic(), hw)
        return dict(hw)

    def cached_run_snapshot(self, run: Path) -> dict[str, Any]:
        key = str(run)
        sig = _run_stat_signature(run)
        with self._cache_lock:
            entry = self._run_cache.get(key)
            if entry is not None and entry[0] == sig:
                return entry[1]
        snap = read_run_snapshot(run)
        eval_live = any(
            e.get("state") in ("running", "initializing") for e in snap.get("evaluations", ())
        )
        if not snap.get("alive") and not eval_live:
            with self._cache_lock:
                if len(self._run_cache) >= 32:
                    self._run_cache.pop(next(iter(self._run_cache)))
                self._run_cache[key] = (sig, snap)
        return snap

    def shutdown(self) -> None:
        self._stop_event.set()
        super().shutdown()

    def server_close(self) -> None:
        self._stop_event.set()
        super().server_close()


class StudioRequestHandler(BaseHTTPRequestHandler):
    server: StudioHTTPServer

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(30)

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionResetError, BrokenPipeError, TimeoutError):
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
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        if self.headers.get("Transfer-Encoding"):
            raise ValueError("Transfer-Encoding is not supported")
        length_headers = self.headers.get_all("Content-Length") or []
        if len(length_headers) > 1:
            raise ValueError("Duplicate Content-Length header")
        raw_len = length_headers[0] if length_headers else "0"
        try:
            length = int(raw_len or "0")
        except ValueError:
            raise ValueError("Invalid Content-Length header") from None
        if length < 0:
            raise ValueError("Invalid Content-Length header")
        max_bytes = (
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
        )
        if length > max_bytes:
            raise ValueError("Request too large")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("Truncated request body")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("Request body must be valid UTF-8") from None
        parsed = json.loads(text, parse_constant=_reject_json_constant)
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object")
        return parsed

    def _verify_same_site(self) -> tuple[bool, str]:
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
        return True, ""

    def _verify_post_csrf(self) -> tuple[bool, str]:
        ctype = (self.headers.get("Content-Type") or "").lower()
        if not ctype.startswith("application/json"):
            return False, "POST requests require Content-Type: application/json"
        ok_site, reason = self._verify_same_site()
        if not ok_site:
            return False, reason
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
        if path.startswith("/api/"):
            ok_site, reason = self._verify_same_site()
            if not ok_site:
                self._send_json({"error": f"Forbidden: {reason}"}, 403)
                return

        try:
            if path in ("/", "/index.html"):
                html_path = self.server.ui_dir / "index.html"
                html_text = html_path.read_text(encoding="utf-8")
                meta_tag = f'<meta name="layerstream-token" content="{self.server.csrf_token}">'
                if "<head>" not in html_text:
                    raise RuntimeError("Studio shell is missing <head> tag for CSRF injection")
                html_text = html_text.replace("<head>", f"<head>\n{meta_tag}", 1)
                if meta_tag not in html_text:
                    raise RuntimeError("Failed to inject Studio CSRF token")
                body = html_text.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Security-Policy", STUDIO_CSP)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if path.startswith("/static/"):
                rel = path.removeprefix("/static/")
                fp = (self.server.ui_dir / rel).resolve()
                if (
                    not fp.is_relative_to(self.server.ui_dir)
                    or not fp.is_file()
                    or fp.name == "index.html"
                ):
                    self._send_json({"error": "Not found"}, 404)
                    return
                ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
                data = fp.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Security-Policy", STUDIO_CSP)
                self.send_header("Cache-Control", "no-store")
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
                run = self.server.supervisor.studio_run(run_dir)
                self._send_json(self.server.cached_run_snapshot(run))
                return

            if path == "/api/caches":
                self._send_json({"caches": self.server.supervisor.list_caches()})
                return

            if path == "/api/events":
                # Live Server-Sent Events (SSE) stream for active run + hardware telemetry!
                run_dir = (qs.get("run_dir") or [""])[0]
                target_run = self.server.supervisor.studio_run(run_dir) if run_dir else None
                once = (qs.get("once") or ["0"])[0] == "1"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close" if once else "keep-alive")
                self.end_headers()
                if once:
                    self.close_connection = True

                while not self.server._stop_event.is_set():
                    hw_dict = self.server.sse_hardware()
                    payload: dict[str, Any] = {
                        "ts": round(time.time(), 3),
                        "hardware": hw_dict,
                        "runs": self.server.supervisor.list_runs(),
                    }
                    payload["nodes"] = [
                        describe("local", hw_dict),
                        *workers(self.server.supervisor.workspace_dir),
                    ]
                    if target_run is not None:
                        payload["active_run"] = self.server.cached_run_snapshot(target_run)
                    msg = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                    try:
                        self.wfile.write(msg)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                        break
                    if once or self.server._stop_event.wait(1.25):
                        break
                return

            self._send_json({"error": f"Unknown endpoint {path}"}, 404)
        except (ConnectionResetError, BrokenPipeError, TimeoutError):
            return
        except (ValueError, FileNotFoundError) as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception:
            self._send_json({"error": "Internal server error"}, 500)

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
            parts = path.split("/")
            if len(parts) >= 3 and parts[1] == "api" and parts[2] in API_MODULES:
                if len(parts) != 4 or not parts[3]:
                    self._send_json({"error": f"Unknown POST endpoint {path}"}, 404)
                    return
                _, _, module, action = parts
                handler = import_module(f".{module}", package=__package__).handle
                result = handler(self.server.supervisor, action, body)
                self.server.invalidate_caches()
                self._send_json(result)
                return
            if path == "/api/datasets/import":
                src_path = body.get("path")
                if not isinstance(src_path, str):
                    raise ValueError("Choose a file or folder")
                result = datasets.load_source(workspace, src_path)
                self.server.invalidate_caches()
                self._send_json(result)
                return
            if path == "/api/datasets/practice":
                from .practice import examples

                skill = _req_str(body, "skill", "practice skill")
                rows = [
                    {**row, "split": "val" if split == "validation" else split}
                    for split in ("train", "validation", "test")
                    for row in examples(skill, split)
                ]
                self._send_json({"rows": rows})
                return
            if path == "/api/local-inputs":
                self._send_json(local_inputs(workspace))
                return
            if path == "/api/inspect-export":
                from .verify import inspect_export

                run = self.server.supervisor.studio_run(_req_str(body, "run_dir", "run_dir"))
                if read_run_snapshot(run)["status"].get("state") != "completed":
                    raise ValueError("Select a completed run before checking its export")
                cfg = RunConfig.load(run / "run_config.json")
                model = workspace / Path(cfg.model).expanduser()
                self._send_json(inspect_export(run, model_dir=model))
                return
            if path == "/api/datasets/open":
                version = _req_str(body, "version", "dataset version")
                self._send_json(datasets.open_version(workspace, version))
                return
            if path in ("/api/datasets/review", "/api/datasets/save"):
                if not isinstance(body.get("rows"), list) or not isinstance(body.get("name"), str):
                    raise ValueError("Provide dataset name and rows")
                result = datasets.review(workspace, body, save=path.endswith("/save"))
                if path.endswith("/save"):
                    self.server.invalidate_caches()
                self._send_json(result)
                return

            if path == "/api/plan":
                from .preflight import preflight

                hw = detect_hardware(self.server.supervisor.workspace_dir)
                name = body.get("node") or "local"
                if not isinstance(name, str):
                    raise ValueError("Invalid worker name")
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
                raw_model = body.get("model")
                if raw_model is not None and not isinstance(raw_model, str):
                    raise ValueError("Model must be a string")
                model_str = (raw_model or "").strip()
                if not model_str:
                    raise ValueError("Choose a model to estimate memory")
                cache_cfg = body.get("cache")
                if cache_cfg is not None and not isinstance(cache_cfg, dict):
                    raise ValueError("cache settings must be a JSON object")
                reserve_memory_gb = _opt_float(
                    body.get("reserve_memory_gb"), None, name="reserve_memory_gb", minimum=0.0
                )
                stem_ram_cache_gb = _opt_float(
                    (cache_cfg or {}).get("stem_ram_cache_gb"),
                    None,
                    name="stem_ram_cache_gb",
                    minimum=0.0,
                )
                target_memory_gb = _opt_float(
                    body.get("target_memory_gb"),
                    None,
                    name="target_memory_gb",
                    minimum=0.0,
                    exclusive_min=True,
                )
                boundary_layer = _opt_int(
                    body.get("boundary_layer"), None, name="boundary_layer", minimum=0
                )
                rco_target_bpw = _opt_float(
                    body.get("rco_target_bpw"),
                    2.25,
                    name="rco_target_bpw",
                    minimum=0.0,
                    exclusive_min=True,
                )
                lora_rank = _opt_int(body.get("lora_rank"), 16, name="lora_rank", minimum=0)
                max_seq_len = _opt_int(
                    body.get("max_seq_len"), 4096, name="max_seq_len", minimum=2
                )
                batch_size = _opt_int(body.get("batch_size"), 1, name="batch_size", minimum=1)
                est_num_examples = _opt_int(
                    body.get("est_num_examples"), 1000, name="est_num_examples", minimum=1
                )
                avg_tokens_per_example = _opt_int(
                    body.get("avg_tokens_per_example"),
                    1024,
                    name="avg_tokens_per_example",
                    minimum=1,
                )
                local = workspace / Path(model_str).expanduser()
                if local.is_dir():
                    model_str = str(local)
                spec = resolve_model_spec(model_str)
                plan = preflight(
                    spec,
                    hardware=hw,
                    backend=str(body.get("backend") or "auto"),
                    require_cache=bool(body.get("require_cache")),
                    check_files=bool(body.get("check_files")),
                    remote=name != "local",
                    reserve_memory_gb=reserve_memory_gb,
                    stem_ram_cache_gb=stem_ram_cache_gb,
                    target_memory_gb=target_memory_gb,
                    boundary_layer=boundary_layer,
                    quant_mode=str(body.get("quant_mode") or "auto"),
                    rco_target_bpw=float(rco_target_bpw),
                    cache_dtype=str(body.get("cache_dtype") or "fp8"),
                    objective=str(body.get("objective") or "sft"),
                    lora_rank=int(lora_rank),
                    max_seq_len=int(max_seq_len),
                    batch_size=int(batch_size),
                    est_num_examples=int(est_num_examples),
                    avg_tokens_per_example=int(avg_tokens_per_example),
                    purge_prefix_shards=bool(body.get("purge_prefix_shards", False)),
                )
                self._send_json({"spec": spec.__dict__, "plan": plan})
                return

            if path == "/api/preview-data":
                raw_data = body.get("data")
                if raw_data is not None and not isinstance(raw_data, str):
                    raise ValueError("Dataset path must be a string")
                data_path = (raw_data or "").strip()
                if not data_path:
                    self._send_json({"error": "Provide a dataset file or folder path"}, 400)
                    return
                val_raw = body.get("val_data")
                if val_raw is not None and not isinstance(val_raw, str):
                    raise ValueError("Validation dataset path must be a string")
                val_str = (val_raw or "").strip()
                seed = _opt_int(body.get("seed"), 42, name="seed", minimum=0)
                max_seq_len = _opt_int(
                    body.get("max_seq_len"), 4096, name="max_seq_len", minimum=2
                )
                model_str = str(body.get("model") or "")
                ds = datasets.preview(
                    self.server.supervisor.workspace_dir,
                    model_str,
                    self.server.supervisor.workspace_dir / Path(data_path).expanduser(),
                    val_data_path=self.server.supervisor.workspace_dir
                    / Path(val_str).expanduser()
                    if val_str
                    else None,
                    seed=int(seed),
                    objective=str(body.get("objective") or "sft"),
                    max_seq_len=int(max_seq_len),
                )
                self._send_json({"dataset": ds.summary()})
                return

            sup = self.server.supervisor
            if path == "/api/train":
                if body.get("resume"):
                    raise ValueError("Use the resume action")
                raw_cfg = body.get("config")
                if not isinstance(raw_cfg, dict):
                    raise ValueError("Provide a training configuration object")
                cfg = RunConfig.from_dict(raw_cfg)
                result = sup.start(cfg, node=body.get("node") or "local")
                self.server.invalidate_caches()
                self._send_json(result)
                return

            if path in {"/api/stop", "/api/resume", "/api/eval"}:
                run = sup.studio_run(_req_str(body, "run_dir", "run_dir"))
                if path == "/api/stop":
                    st = read_run_snapshot(run)["status"]
                    if st.get("state") != "running" or st.get("phase") not in (
                        "training",
                        "validating",
                        "checkpointing",
                    ):
                        raise ValueError("Safe stop is available during optimization")
                    result = sup.request_safe_stop(run)
                    self.server.invalidate_caches()
                    self._send_json(result)
                elif path == "/api/resume":
                    cfg = RunConfig.load(run / "run_config.json")
                    if body.get("steps") not in (None, ""):
                        cfg.steps = int(
                            _opt_int(body.get("steps"), cfg.steps, name="steps", minimum=1)
                        )
                    result = sup.start(cfg, resume=True, node=body.get("node") or "local")
                    self.server.invalidate_caches()
                    self._send_json(result)
                else:
                    result = sup.evaluate(
                        run, {k: v for k, v in body.items() if k != "run_dir"}
                    )
                    self.server.invalidate_caches()
                    self._send_json(result, 202)
                return

            if path == "/api/cache/purge":
                raw_cache = Path(_req_str(body, "cache_dir", "cache_dir")).expanduser()
                candidate = raw_cache if raw_cache.is_absolute() else sup.workspace_dir / raw_cache
                if candidate.is_symlink():
                    raise ValueError("Cache directory cannot be a symbolic link")
                directory = candidate.resolve()
                if directory.parent != sup.workspace_dir / "caches" or not directory.is_dir():
                    raise ValueError("Only shared cache directories may be purged here")
                if any(
                    r["state"] in ("running", "initializing", "queued")
                    or any(
                        e["state"] in ("running", "initializing") for e in jobs(Path(r["run_dir"]))
                    )
                    for r in sup.list_runs()
                ):
                    raise ValueError("Wait for all training and evaluation workers to finish")
                def _valid_cache_entry(entry: Path) -> bool:
                    if entry.is_symlink():
                        return False
                    if entry.is_file():
                        return entry.name in (
                            "index.json",
                            "binding.json",
                            "source_files.json",
                            ".writer.lock",
                        ) or (entry.name.startswith("pack_") and entry.suffix == ".bin")
                    if entry.is_dir() and entry.name == "generation-v1":
                        return all(
                            child.is_file() and not child.is_symlink() and child.suffix == ".bin"
                            for child in entry.iterdir()
                        )
                    return False

                if any(not _valid_cache_entry(f) for f in directory.iterdir()):
                    raise ValueError("Unexpected files in cache. Refusing to purge.")
                result = sup.purge_cache(str(directory))
                self.server.invalidate_caches()
                self._send_json(result)
                return

            self._send_json({"error": f"Unknown POST endpoint {path}"}, 404)
        except KeyError as exc:
            self.server.invalidate_caches()
            self._send_json({"error": f"Missing required field {exc.args[0]}"}, 400)
        except Exception as exc:
            self.server.invalidate_caches()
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
