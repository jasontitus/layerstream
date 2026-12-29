"""Explicitly managed, loopback-only serving. Own exactly one direct child per Studio."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from . import lab
from .config import QWEN4_MODEL_TYPES, QWEN4_SUSHI_LORA_TARGETS, RunConfig
from .telemetry import json_file
from .verify import inspect_export

BINS = {
    "sushi": "sushi",
    "mlx-serve": "mlx-serve",
    "mlx_lm": "mlx_lm.server",
    "llamacpp": "llama-server",
}
LOCK = threading.RLock()


def executable(name):
    if name not in BINS:
        raise ValueError("Unknown managed runner")
    binary = os.environ.get("LAYERSTREAM_SUSHI_BIN") if name == "sushi" else None
    path = shutil.which(binary or BINS[name])
    return str(Path(path).resolve()) if path else None


def flags(binary):
    try:
        proc = subprocess.run(
            [binary, "--help"], capture_output=True, timeout=8, text=True, errors="replace"
        )
    except subprocess.TimeoutExpired as e:
        raise ValueError("Runner help timed out") from e
    if proc.returncode != 0:
        raise RuntimeError(
            f"Runner `{binary} --help` failed with exit code {proc.returncode}: "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
    return set(re.findall(r"(?<![\w-])--[a-z0-9][a-z0-9-]*", proc.stdout + proc.stderr))


def local(sup, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Choose an existing local model or adapter path")
    return (sup.workspace_dir / Path(value).expanduser()).resolve(strict=True)


def command(
    runner,
    binary,
    available,
    model,
    adapter,
    port,
    ctx,
    memory,
    legacy=0,
    lazy=False,
    moe_mib=0,
    isolated_text=False,
):
    """Never guess an unsupported adapter switch. No shell or free-form flags."""
    argv = [binary]
    if runner == "sushi":
        # Legacy builds use the serve subcommand to discover the user's entire
        # model library. Bind only the requested pack when --serve is available.
        argv.append("--serve" if "--serve" in available else "serve")
        if isolated_text:
            if "--no-vision" in available:
                argv.append("--no-vision")
            if "--prefix-cache-disk" in available:
                argv += ["--prefix-cache-disk", "off"]
            if "--no-update-check" in available:
                argv.append("--no-update-check")
    elif runner == "mlx-serve":
        argv.append("--serve")
    argv += ["--model", str(model), "--host", "127.0.0.1", "--port", str(port)]
    if runner != "mlx_lm":
        argv += ["--ctx-size", str(ctx)]
        if "--max-concurrent" in available:
            argv += ["--max-concurrent", "1"]
        if "--no-mtp" in available:
            argv.append("--no-mtp")
    if moe_mib:
        if runner != "llamacpp" or not 1 <= moe_mib <= 1048576:
            raise ValueError("Choose a positive llama.cpp expert cache size in MiB")
        argv += ["--cpu-moe", "--moe-cache-mib", str(moe_mib)]
    if lazy or moe_mib:
        argv += ["--load-mode", "mmap"]
    if lazy:
        if runner != "llamacpp":
            raise ValueError("Lazy GGUF loading requires llama.cpp")
        argv += ["--lazy-mode", "on"]
    if legacy:
        if runner != "sushi" or memory or not 1 <= legacy <= 2048:
            raise ValueError("Choose one Sushi budget only")
        argv += ["--ssd-budget-gb", str(legacy)]
    if memory:
        if runner != "sushi":
            raise ValueError("Manual streaming budgets here apply to Sushi only")
        if "--memory-budget-gb" in available:
            argv += ["--memory-budget-gb", str(memory)]
        else:
            raise ValueError(
                "This Sushi build lacks a total-memory budget. Legacy weights-only budgets have different semantics."
            )
    if adapter:
        argv += ["--adapter-path" if runner == "mlx_lm" else "--lora", str(adapter)]
    missing = [x for x in argv if x.startswith("--") and x not in available]
    if missing:
        raise ValueError(
            f"This {runner} build does not advertise {', '.join(missing)}. Choose a compatible build or use built-in scoring."
        )
    return argv


def _strict_int(value, default=0):
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        raise ValueError("Expected a whole number")
    n = int(value)
    if isinstance(value, float) and n != value:
        raise ValueError("Expected a whole number")
    return n


def plan(sup, body):
    name = body.get("runner")
    if not isinstance(name, str) or not name:
        raise ValueError("Choose a managed runner")
    binary = executable(name)
    if not binary:
        raise ValueError(f"Install {BINS[name]} or choose an existing server in Evaluations")
    port = _strict_int(body.get("port"), 12345)
    ctx = _strict_int(body.get("context"), 2048)
    memory = _strict_int(body.get("memory"), 0)
    if not 1024 <= port <= 65535 or not 128 <= ctx <= 131072 or not 0 <= memory <= 2048:
        raise ValueError("Invalid port, context or memory budget")
    source = body.get("source", "final")
    if source not in ("base", "final", "active"):
        raise ValueError("Choose base, final or active")
    raw_run = body.get("run_dir")
    if not isinstance(raw_run, str) or not raw_run.strip():
        raise ValueError("Choose a finished run")
    run = sup.studio_run(raw_run)
    if json_file(run / "status.json", {}).get("state") not in ("completed", "stopped"):
        raise ValueError("Choose a finished run")
    cfg = RunConfig.load(run / "run_config.json")
    model = local(sup, body.get("gguf") if name == "llamacpp" else cfg.model)
    available = flags(binary)
    folder = run / "exported_adapters"
    adapter = None
    hashes = {}
    release = None
    inspection = None
    active_sushi_cfg = None
    if name == "llamacpp":
        if not model.is_file() or model.suffix.lower() != ".gguf":
            raise ValueError("Choose the model GGUF")
        if source == "active":
            raise ValueError("A registry release needs conversion to a compatible GGUF adapter")
        if source == "final":
            adapter = local(sup, body.get("gguf_adapter"))
            if adapter == model or not adapter.is_file() or adapter.suffix.lower() != ".gguf":
                raise ValueError("Choose a separate, converted LoRA GGUF")
            hashes[adapter.name] = lab._sha(adapter)
    elif not model.is_dir():
        raise ValueError("This runner requires a local model directory")
    elif source != "base":
        if cfg.objective != "sft" or cfg.train_full_suffix:
            raise ValueError("Automatic adapter launch supports standard LoRA SFT")
        if name == "sushi":
            deepseek_dir = folder / "deepseek"
            if (deepseek_dir / "adapter_config.json").is_file():
                if source != "final":
                    raise ValueError(
                        "This Sushi profile needs a native DeepSeek layer-39 final export."
                    )
                adapter = deepseek_dir
                inspection = inspect_export(run, model_dir=model)
                if inspection.get("layout") != "sushi_stq":
                    raise ValueError("This Sushi profile requires a matching DeepSeek STQ export")
                if not all(
                    (model / f"engram-model-000{x}-of-00048.safetensors").is_file() for x in (47, 48)
                ):
                    raise ValueError("Full Sushi generation needs both Engram containers")
                filename = "adapter.safetensors"
            else:
                if "--lora" not in available:
                    raise ValueError(
                        "This Sushi build does not advertise --lora. Upgrade Sushi or use built-in scoring."
                    )
                if not (model / "config.json").is_file():
                    raise ValueError("Sushi --lora requires a local Qwen4 model directory with config.json")
                raw_mcfg = json_file(model / "config.json", {})
                if not isinstance(raw_mcfg, dict):
                    raise ValueError("Invalid base model config.json")
                mt = str(
                    raw_mcfg.get("text_config", raw_mcfg).get(
                        "model_type", raw_mcfg.get("model_type", "")
                    )
                ).strip().lower()
                if not (mt in QWEN4_MODEL_TYPES or mt.startswith("qwen4")):
                    raise ValueError(
                        "This Sushi profile needs a Qwen4 --lora export or a native DeepSeek layer-39 export."
                    )
                if source == "final":
                    adapter = folder / "sushi_adapter"
                    if not (adapter / "adapter_config.json").is_file():
                        raise ValueError(
                            "This Sushi profile needs a Qwen4 sushi_adapter export or a native DeepSeek layer-39 export."
                        )
                    inspection = inspect_export(run, model_dir=model)
                    if inspection.get("sushi_compatible") is not True:
                        raise ValueError(
                            "This Qwen4 adapter contains projections or settings not supported by Sushi --lora. Use built-in scoring."
                        )
                    filename = "adapter.safetensors"
                else:
                    root = lab._folder(sup)
                    release = lab._release(root, lab._index(root)["active"].get(cfg.model))
                    if release["model"] != cfg.model or release["format"] != "sushi":
                        raise ValueError("Incompatible promoted adapter format")
                    adapter = Path(release["path"])
                    filename = lab.FORMATS["sushi"][1]
                    active_sushi_cfg = json_file(adapter / "adapter_config.json")
                    if (
                        not isinstance(active_sushi_cfg, dict)
                        or "loop" in active_sushi_cfg
                        or active_sushi_cfg.get("format")
                        not in ("layerstream-sushi-wide1", "sushi-qwen4-lora-v1")
                        or active_sushi_cfg.get("base_model") != cfg.model
                        or active_sushi_cfg.get("sushi_compatible") is not True
                        or active_sushi_cfg.get("unsupported_sushi_targets")
                        or not isinstance(active_sushi_cfg.get("adapter_sha256"), str)
                        or not isinstance(active_sushi_cfg.get("targets"), list)
                        or not active_sushi_cfg.get("targets")
                        or any(
                            t not in QWEN4_SUSHI_LORA_TARGETS
                            for t in active_sushi_cfg.get("targets", [])
                        )
                    ):
                        raise ValueError(
                            "Promoted Sushi adapter is not compatible with Qwen4 --lora"
                        )
        else:
            if cfg.quant_mode in ("stq_175", "stq_270", "stq_4"):
                raise ValueError(
                    "These runners cannot be assumed to bind LayerStream STQ adapters. Use built-in scoring."
                )
            if source == "active":
                root = lab._folder(sup)
                release = lab._release(root, lab._index(root)["active"].get(cfg.model))
                if release["model"] != cfg.model or release["format"] not in (
                    ("mlx", "peft") if name == "mlx-serve" else ("mlx",)
                ):
                    raise ValueError("Incompatible promoted adapter format")
                adapter = Path(release["path"])
                filename = lab.FORMATS[release["format"]][1]
            else:
                fmt = "peft" if name == "mlx-serve" and cfg.backend == "torch" else "mlx"
                artifact = lab._adapter(run, fmt)
                adapter, filename = artifact.parent, artifact.name
                inspection = inspect_export(run, model_dir=model)
                if fmt in inspection["unmapped_targets"]:
                    raise ValueError(
                        f"Unmapped {fmt} adapter targets. Use built-in scoring or re-export."
                    )
        for key in ("adapter_config.json", filename):
            path = adapter / key
            if not path.is_file() or path.resolve() != path:
                raise ValueError("Adapter must be a local export")
            hashes[key] = lab._sha(path)
        if release and hashes != release["sha256"]:
            raise ValueError("Promoted adapter changed")
        if active_sushi_cfg is not None and active_sushi_cfg.get("adapter_sha256") != hashes[filename]:
            raise ValueError("Promoted Sushi adapter checksum mismatch")
        if inspection:
            expected = inspection["sha256"]
            if isinstance(expected, str):
                matches = hashes[filename] == expected
            else:
                matches = all(
                    expected.get(f"{adapter.name}/{key}") == value for key, value in hashes.items()
                )
            if not matches:
                raise ValueError("Adapter changed during inspection. Preview again.")
    argv = command(
        name,
        binary,
        available,
        model,
        adapter,
        port,
        ctx,
        memory,
        _strict_int(body.get("legacy"), 0),
        lazy=body.get("lazy") is True,
        moe_mib=_strict_int(body.get("moe_mib"), 0),
        isolated_text=body.get("isolated_text") is True,
    )
    info = dict(
        command=shlex.join(argv),
        runner=name,
        port=port,
        run_dir=str(run),
        run=run.name,
        source=source,
        version=release["id"] if release else None,
        hashes=hashes,
        adapter_integrity=inspection["integrity"] if inspection else None,
        external_runtime_verified=False,
        binary_mtime=Path(binary).stat().st_mtime_ns,
        model_mtime=model.stat().st_mtime_ns,
    )
    info["fingerprint"] = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return argv, info


def status(sup):
    item = getattr(sup, "_deployment", None)
    if item is None:
        return {"state": "idle"}
    proc, info, log = item
    code = proc.poll()
    if code is not None:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 2000))
            return dict(info, state="exited", code=code, tail=f.read().decode(errors="replace"))
    port = info["port"]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.6)
    try:
        conn.request("GET", "/v1/models")
        response = conn.getresponse()
        if response.status == 200:
            models = [
                m["id"]
                for m in json.loads(response.read(262144))["data"]
                if isinstance(m.get("id"), str)
            ]
            if models and proc.poll() is None and ("alias" not in info or info["alias"] in models):
                if "alias" in info:
                    models = [info["alias"]]
                return dict(info, state="serving", models=models)
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, AttributeError):
        pass
    finally:
        conn.close()
    return dict(info, state="starting")


def evaluation_source(sup, request):
    """Record the managed launch intent. This does not attest to loaded weights."""
    item = getattr(sup, "_deployment", None)
    if not item:
        return None
    proc, info, _ = item
    url = str(request.get("server_url") or "").rstrip("/")
    if url not in {
        f"http://{host}:{info['port']}/v1{suffix}"
        for host in ("localhost", "127.0.0.1")
        for suffix in ("", "/chat/completions")
    }:
        return None
    if proc.poll() is not None:
        raise ValueError("The managed server exited. Refresh the deployment first.")
    if info.get("alias") and request.get("server_model") != info["alias"]:
        raise ValueError("Use the managed adapter model ID for this evaluation")
    return {
        key: info[key]
        for key in ("id", "runner", "run", "source", "version", "hashes", "fingerprint", "command")
    }


def shutdown(sup):
    with LOCK:
        item = getattr(sup, "_deployment", None)
        if item and item[0].poll() is None:
            item[0].terminate()
            try:
                item[0].wait(timeout=10)
            except subprocess.TimeoutExpired:
                item[0].kill()
                item[0].wait(timeout=5)
        sup._deployment = None


def _check_port(port):
    # Allow an immediate restart after the last HTTP connection enters TIME_WAIT.
    # Listen as well as bind so a live listener still fails the check.
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        sock.listen(1)


def _ask(sup, body):
    # Snapshot the owned process without holding a global lock during generation.
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 8000:
        raise ValueError("Enter a question up to 8,000 characters")
    with LOCK:
        item = getattr(sup, "_deployment", None)
        if (
            not item
            or item[0].poll() is not None
            or item[1]["id"] != body.get("id")
            or not item[1].get("alias")
        ):
            raise ValueError("Select a running local adapter")
        info = item[1]
    request = dict(
        model=info["alias"],
        messages=[dict(role="user", content=prompt)],
        max_tokens=128,
        temperature=0,
        reasoning_effort="none",
    )
    conn = http.client.HTTPConnection("127.0.0.1", info["port"], timeout=180)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(request),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        data = json.loads(response.read(1048576))
        if response.status != 200:
            raise ValueError(str(data.get("error", "Local generation failed")))
        result = data["choices"][0]
        if item[0].poll() is not None or getattr(sup, "_deployment", None) is not item:
            raise ValueError("The server changed while generating")
        return dict(
            answer=result["message"]["content"], capped=result.get("finish_reason") == "length"
        )
    finally:
        conn.close()


def handle(sup, action, body):
    if action == "ask":
        return _ask(sup, body)
    with LOCK:
        if action == "status":
            return status(sup)
        if action == "list":
            return dict(runners={x: executable(x) for x in BINS}, deployment=status(sup))
        if action == "choices":
            from .local_model import choices

            return dict(choices=choices(sup.runs_root), deployment=status(sup))
        if action in ("stop", "start", "local") and getattr(sup, "_serving_jobs", None):
            raise ValueError("Wait for the managed server's evaluation to finish before switching")
        if action == "stop":
            item = getattr(sup, "_deployment", None)
            if not item or body.get("id") != item[1]["id"]:
                raise ValueError("Deployment changed. Refresh first.")
            shutdown(sup)
            return status(sup)
        if action == "local":
            from .local_model import bundle, choices

            current = getattr(sup, "_deployment", None)
            if current and current[0].poll() is None:
                raise ValueError("Stop the managed server before loading another adapter")
            path = body.get("run_dir")
            if not any(x["path"] == path for x in choices(sup.runs_root)):
                raise ValueError("Choose a completed local run or search")
            port = body.get("port", 12345)
            if type(port) is not int or not 1024 <= port <= 65535:
                raise ValueError("Choose a port between 1024 and 65535")
            _check_port(port)
            out = lab._folder(sup) / "exports" / uuid.uuid4().hex
            d = bundle(Path(path), out, port)
            argv = [sys.executable, "-I", "-m", "layerstream.cli", "serve", str(out)]
            info = dict(
                command=shlex.join(argv),
                port=port,
                run_dir=path,
                run=Path(path).name,
                source="final",
                version=None,
                runner="mlx-serve" if d["kind"] == "mini" else "openai_http",
                alias=d["alias"],
                hashes=d["hashes"],
                bundle=str(out),
                decision=d["decision"],
                external_runtime_verified=False,
                fingerprint=lab._sha(out / "bundle.json"),
            )
            return _start(sup, argv, info)
        if action not in ("preview", "start"):
            raise ValueError("Unknown deployment action")
        argv, info = plan(sup, body)
        current = getattr(sup, "_deployment", None)
        current_id = current[1]["id"] if current and current[0].poll() is None else None
        if action == "preview":
            return dict(info, replace=current_id)
        if info["fingerprint"] != body.get("fingerprint"):
            raise ValueError("Plan changed. Preview again.")
        if current_id != body.get("replace"):
            raise ValueError("The managed server changed. Review the launch again.")
        if not current_id or info["port"] != current[1]["port"]:
            _check_port(info["port"])
        if current_id:
            shutdown(sup)
        return _start(sup, argv, info)


def _start(sup, argv, info):
    info.update(id=uuid.uuid4().hex, created=time.time())
    log = lab._folder(sup) / (info["id"] + ".log")
    with log.open("xb") as f:
        proc = subprocess.Popen(
            argv,
            cwd=sup.workspace_dir,
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    sup._deployment = (proc, info, log)
    return dict(info, state="starting")
