#!/usr/bin/env python3
"""Run an isolated MLX desktop replay on a Mac. Never uses the Studio queue.

    .venv/bin/python -B scripts/bench-native-trial.py

The default smoke checks the original final adapter, then performs two short,
identical, fresh-adapter training runs. Each worker starts in a new process and
uses the same private download directory. No server or credential survives.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

from layerstream.native_hub import Broker  # noqa: E402
from layerstream.native_service import Handler  # noqa: E402
from layerstream.native_worker import GIB, _adapter_count, _suffix, submit_trial  # noqa: E402

NAME = "smoke-mac"
MODEL = "qwen4"


class MeteredHandler(Handler):
    """Count HTTP body bytes on the real service. No synthetic transport."""

    def headers_for(self, status, length, content="application/json"):
        counts = self.server.counts
        if self.command == "GET" and status in (200, 206):
            counts["download_bytes"] += length
            counts["input_requests"] += 1
        elif self.command == "PUT" and status == 200:
            counts["upload_bytes"] += int(self.headers["Content-Length"])
            counts["control_bytes"] += length
        else:
            counts["control_bytes"] += int(self.headers.get("Content-Length", 0)) + length
        return super().headers_for(status, length, content)


@contextlib.contextmanager
def local_hub(broker):
    with ThreadingHTTPServer(("127.0.0.1", 0), MeteredHandler) as server:
        server.broker = broker
        server.counts = Counter()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=3)


def stop_group(proc):
    # This subprocess alone owns the newly created session. Include its spawned
    # MLX child even if the CLI has not yet started sampling it.
    if proc.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=4)


def run_worker(cmd, env, tmp, timeout):
    """Return wall time and sampled RSS for the worker and its own descendants."""
    log = tmp / "worker.log"
    start = time.monotonic()
    peak_tree = peak_child = 0
    descendants = {}
    with log.open("wb") as output:
        proc = subprocess.Popen(
            cmd,
            cwd=tmp,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while proc.poll() is None:
                if time.monotonic() - start > timeout:
                    raise TimeoutError(f"Desktop job exceeded {timeout} seconds")
                try:
                    parent = psutil.Process(proc.pid)
                    rss = parent.memory_info().rss
                    for child in parent.children(recursive=True):
                        descendants[child.pid] = child
                        with contextlib.suppress(psutil.Error):
                            n = child.memory_info().rss
                            peak_child = max(peak_child, n)
                            rss += n
                    peak_tree = max(peak_tree, rss)
                except psutil.Error:
                    pass
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=0.1)
        finally:
            stop_group(proc)
            # psutil checks process identity before signalling, guarding PID reuse.
            for child in descendants.values():
                with contextlib.suppress(psutil.Error):
                    if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                        child.terminate()
                        try:
                            child.wait(timeout=2)
                        except psutil.TimeoutExpired:
                            child.kill()
        if proc.returncode:
            raise RuntimeError(f"Worker exited with code {proc.returncode}")
    return dict(
        worker_seconds=round(time.monotonic() - start, 4),
        peak_worker_tree_rss_bytes=peak_tree,
        peak_single_child_rss_bytes=peak_child,
    )


def get(path):
    return json.loads(path.read_bytes())


def check_report(paths, metrics, source, cfg, bank, evaluating, steps):
    report = get(paths["report"])
    if report["bank_id"] != bank["id"] or len(report["questions"]) != len(bank["rows"]):
        raise RuntimeError("The worker scored a different validation bank")
    base = source["eval_report"]["builtin"]["base"]["nll"]
    tuned = source["latest_val"]["nll"]
    if evaluating:
        if set(paths) != {"report"}:
            raise RuntimeError("Unexpected outputs for evaluation")
        if [q["id"] for q in report["questions"]] != [q["id"] for q in bank["rows"]]:
            raise RuntimeError("Validation question order changed")
        for key in ("base_nll", "tuned_nll", "delta_nll"):
            if report[key] != metrics[key] or not math.isfinite(metrics[key]):
                raise RuntimeError("Invalid evaluation metrics")
        actual = metrics["tuned_nll"]
        fields = dict(
            base_nll=metrics["base_nll"],
            base_drift=metrics["base_nll"] - base,
            max_question_drift=max(
                abs(a["tuned_nll"] - b["nll"])
                for a, b in zip(report["questions"], source["latest_val"]["questions"], strict=True)
            ),
        )
    else:
        if (
            report["steps"] != steps
            or metrics["steps"] != steps
            or metrics["loss"] != report["loss"]
            or not math.isfinite(metrics["loss"])
        ):
            raise RuntimeError("Training did not complete the requested updates")
        count = _adapter_count(
            paths["adapter"], "cuda", cfg["lora_rank"]
        )  # PEFT layout on both backends
        if count != 2 * source["suffix"]["lora_sites"]:
            raise RuntimeError("Returned PEFT adapter has a different set of LoRA sites")
        actual = report["loss"]
        fields = dict(
            updates=steps,
            adapter_bytes=paths["adapter"].stat().st_size,
            adapter_sha256=hashlib.sha256(paths["adapter"].read_bytes()).hexdigest(),
        )
    return dict(
        validation_nll=actual,
        delta_vs_source_final=actual - tuned,
        delta_vs_source_base=actual - base,
        **fields,
    )


def run(args):
    run_dir = (ROOT / args.run).resolve()
    if run_dir.parent != ROOT / "runs":
        raise ValueError("Choose a run directly under runs/")
    cfg = get(run_dir / "run_config.json")
    status = get(run_dir / "status.json")
    bank = get(run_dir / "questions.json")
    if status["state"] != "completed" or cfg["backend"] != "mlx" or cfg["objective"] != "sft":
        raise ValueError("Use a completed MLX SFT run with a recorded question bank")
    model = (ROOT / Path(cfg["model"]).expanduser()).resolve()
    if not model.is_dir():
        raise ValueError("The recorded local model is missing")
    results = {}
    source = dict(
        run=run_dir.name,
        steps=status["step"],
        grad_accum_steps=cfg["grad_accum_steps"],
        base_nll=status["eval_report"]["builtin"]["base"]["nll"],
        final_nll=status["latest_val"]["nll"],
        bank_id=bank["id"],
        questions=len(bank["rows"]),
    )
    summary = dict(
        source=source,
        memory_gib=args.memory_gb,
        download_budget_gib=args.disk_gb,
        transfer_weights=args.include_weights,
        results=results,
        measurement="Loopback HTTP payloads only. RSS is sampled, excludes the hub, and can double-count shared pages. Each trial starts a new worker and optimizer.",
    )
    with tempfile.TemporaryDirectory(prefix="layerstream-native-smoke-") as name:
        tmp = Path(name).resolve()
        broker = Broker(tmp)
        # Only template lookup resolves against the project. Queue, blobs, result
        # files, pairing token and worker scratch remain under the private tempdir.
        broker.workspace = ROOT
        if not broker.root.is_relative_to(tmp):
            raise RuntimeError("Expected an isolated queue")
        env = dict(
            os.environ,
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=str(ROOT / "src"),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TMPDIR=str(tmp),
            HF_HOME=str(tmp / "hf"),
            XDG_CACHE_HOME=str(tmp / "cache"),
        )
        command = [
            sys.executable,
            "-B",
            "-m",
            "layerstream.native_worker",
            "--home",
            str(tmp / "worker"),
        ]
        worker_model = model
        if args.include_weights:
            # The worker gets only trusted local metadata. All required shards
            # must actually arrive over the leased HTTP download path.
            worker_model = tmp / "metadata"
            shards, metadata = _suffix(model, cfg)
            total = sum((model / shard).stat().st_size for shard in shards)
            if total > args.disk_gb * GIB or 3 * total + 2 * GIB > shutil.disk_usage(tmp).free:
                raise ValueError(
                    "Insufficient cache quota or temporary disk space for selected shards"
                )
            for file in metadata:
                dest = worker_model / file
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(model / file, dest)
        worker = command + [
            "run",
            "--once",
            "--backend",
            "mlx",
            "--model",
            f"{MODEL}={worker_model}",
            "--memory-gb",
            str(args.memory_gb),
            "--disk-gb",
            str(args.disk_gb),
            "--max-seconds",
            str(args.timeout),
        ]
        if args.include_weights:
            worker += ["--receive-model", MODEL]
        with local_hub(broker) as server:
            token = broker.enroll(NAME, kinds=["trial"], models=[MODEL])
            pairing = tmp / "pair.json"
            with os.fdopen(os.open(pairing, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
                json.dump(
                    dict(name=NAME, token=token, url=f"http://127.0.0.1:{server.server_port}"), f
                )
            subprocess.run(
                command + ["pair", "--pair-file", str(pairing)],
                cwd=tmp,
                env=env,
                stdout=subprocess.DEVNULL,
                check=True,
                timeout=30,
            )
            pairing.unlink()
            phases = ["evaluate", "evaluate_repeat"]
            if not args.evaluate_only:
                phases.extend(["train", "repeat"])
            for phase in phases:
                print(f"{phase}: staging", file=sys.stderr, flush=True)
                evaluating = phase.startswith("evaluate")
                start = time.monotonic()
                job = submit_trial(
                    broker,
                    run_dir,
                    MODEL,
                    backend="mlx",
                    memory_bytes=int(args.memory_gb * GIB),
                    worker=NAME,
                    evaluate_only=evaluating,
                    include_weights=args.include_weights,
                    steps=None if evaluating else args.steps,
                )
                stage = time.monotonic() - start
                server.counts.clear()
                try:
                    usage = run_worker(worker, env, tmp, args.timeout + 20)
                    try:
                        paths, metrics = broker.wait(job, timeout=0)
                    except TimeoutError as error:
                        raise RuntimeError(
                            "Worker could not claim trial. Check available RAM and disk against requested limits."
                        ) from error
                    elapsed = time.monotonic() - start
                    score = check_report(paths, metrics, status, cfg, bank, evaluating, args.steps)
                    if evaluating:
                        original = run_dir / "exported_adapters/mlx_adapter/adapters.safetensors"
                        if (
                            get(paths["report"])["candidate_sha256"]
                            != hashlib.sha256(original.read_bytes()).hexdigest()
                        ):
                            raise RuntimeError("Wrong final adapter evaluated")
                    values = dict(
                        stage_seconds=round(stage, 4),
                        total_seconds=round(elapsed, 4),
                        **usage,
                        **score,
                        **{
                            key: server.counts[key]
                            for key in (
                                "download_bytes",
                                "upload_bytes",
                                "control_bytes",
                                "input_requests",
                            )
                        },
                    )
                    results[phase] = values
                    print(f"{phase}: {json.dumps(values)}", file=sys.stderr, flush=True)
                except BaseException:
                    tail = (tmp / "worker.log").read_text(errors="replace")[-3000:]
                    print(tail.replace(token, "[redacted]"), file=sys.stderr)
                    raise
    evaluation = results["evaluate"]
    if results["evaluate_repeat"]["download_bytes"] or any(
        evaluation[k] != results["evaluate_repeat"][k]
        for k in ("validation_nll", "base_nll", "max_question_drift")
    ):
        raise RuntimeError("Repeated evaluation re-downloaded inputs or changed scores")
    summary["source_reproduced"] = (
        max(
            abs(evaluation["delta_vs_source_final"]),
            abs(evaluation["base_drift"]),
            evaluation["max_question_drift"],
        )
        <= args.tolerance
    )
    if not args.evaluate_only:
        summary["repeat_download_free"] = results["repeat"]["download_bytes"] == 0
        summary["identical_adapter"] = (
            results["repeat"]["adapter_sha256"] == results["train"]["adapter_sha256"]
        )
        summary["repeat_loss_drift"] = (
            results["repeat"]["validation_nll"] - results["train"]["validation_nll"]
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/question-bank-distance")
    parser.add_argument("--steps", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--memory-gb", type=float, default=24)
    parser.add_argument("--disk-gb", type=float, default=20)
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per worker invocation")
    parser.add_argument(
        "--tolerance", type=float, default=0.001, help="Absolute smoke-test NLL tolerance"
    )
    parser.add_argument("--include-weights", action="store_true")
    parser.add_argument(
        "--evaluate-only", action="store_true", help="Skip both short training runs"
    )
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        parser.error("Run on an Apple Silicon Mac with Metal and MLX available")
    if not (
        0 < args.timeout <= 604800
        and 0.125 <= args.memory_gb <= 65536
        and 0.125 <= args.disk_gb <= 65536
        and math.isfinite(args.tolerance)
        and args.tolerance >= 0
    ):
        parser.error("Invalid timeout, memory, disk or tolerance")

    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    summary = run(args)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    if (
        not summary["source_reproduced"]
        or not summary.get("repeat_download_free", True)
        or not summary.get("identical_adapter", True)
        or summary.get("repeat_loss_drift", 0) != 0
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
