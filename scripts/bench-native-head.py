"""Compare the same cached MLX updates locally and with a second process handling CE.

Uses the real native worker and loopback HTTP broker. Includes remote dispatch and
verification inside optimizer step timings. Reuses no live worker credentials.
"""

import argparse
import contextlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from layerstream.config import EvalConfig, RunConfig  # noqa: E402
from layerstream.native_hub import Broker  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "trial_bench", Path(__file__).with_name("bench-native-trial.py")
)
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


@contextlib.contextmanager
def helper(root, broker):
    with trial.local_hub(broker) as server:
        name = "local-simulation"
        pair = dict(
            name=name,
            token=broker.enroll(name, kinds=["head"], models=["head-test"]),
            url=f"http://127.0.0.1:{server.server_port}",
        )
        home = root / "helper"
        home.mkdir(mode=0o700)
        with os.fdopen(
            os.open(home / "pairing", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
        ) as f:
            json.dump(pair, f)
        launcher = [
            sys.executable,
            "-m",
            "layerstream.native_worker",
            "--home",
            str(home),
            "run",
            "--backend",
            "mlx",
            "--memory-gb",
            "8",
            "--disk-gb",
            "8",
            "--keep-tensors",
            "180",
        ]
        proc = subprocess.Popen(launcher, stdout=sys.stderr, start_new_session=True, cwd=root)
        try:
            limit = time.monotonic() + 30
            while not broker.status()["workers"][0]["online"]:
                if proc.poll() is not None or time.monotonic() > limit:
                    raise RuntimeError("Local MLX worker failed to connect")
                time.sleep(0.1)
            yield server
        finally:
            trial.stop_group(proc)


@contextlib.contextmanager
def iphone(root, broker, device, host, jobs):
    path = ROOT / "native/apple/Tests/bench_hub.py"
    spec = importlib.util.spec_from_file_location("device_test", path)
    device_test = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(device_test)
    device_test.check_address(device, host)
    cert = device_test.certificate(root, host)
    with ThreadingHTTPServer((host, 0), trial.MeteredHandler) as server:
        server.broker = broker
        server.counts = Counter()
        server.socket = cert.wrap_socket(
            server.socket, server_side=True, do_handshake_on_connect=False
        )
        name = "swift-iphone"
        peer = dict(
            name=name,
            token=broker.enroll(name, kinds=["head"], models=["head-test"]),
            url=f"https://{host}:{server.server_port}",
            backend="accelerate",
            jobs=jobs,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            device_test.launch_device(root, device, [peer])
            deadline = time.monotonic() + 60
            while not broker.status()["workers"][0]["online"]:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "The phone has not connected. Check local network access and foreground activity."
                    )
                time.sleep(0.2)
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=3)


def train(template, root, mode, steps, *, phone_socket=None, timeout=120):
    cfg = RunConfig.load(template / "run_config.json")
    if (
        cfg.backend != "mlx"
        or cfg.objective != "sft"
        or cfg.train_full_suffix
        or not cfg.cache.cache_dir
    ):
        raise ValueError("Use a completed MLX SFT run with cached training rows")
    output = root / mode
    cfg.model = str(Path(cfg.model).expanduser().resolve())
    cfg.data = str(Path(cfg.data).expanduser().resolve())
    if cfg.val_data:
        cfg.val_data = str(Path(cfg.val_data).expanduser().resolve())
    cfg.cache.cache_dir = str(Path(cfg.cache.cache_dir).expanduser().resolve())
    cfg.output_dir = str(output)
    cfg.tracker = "jsonl"
    cfg.phone_gradient = phone_socket is not None
    cfg.native_workspace = str(root) if mode in ("verified", "trusted", "changed") else None
    if mode == "changed":
        # Keep the rows and labels fixed but change subsequent hidden states.
        cfg.learning_rate *= 0.5
    cfg.native_target = "head"
    cfg.native_model = "head-test"
    cfg.native_timeout = timeout
    cfg.native_verify = mode not in ("trusted", "changed")
    cfg.eval = EvalConfig(
        engine="builtin", eval_every_steps=steps, max_eval_samples=8, compare_generations=False
    )
    cfg.steps = cfg.save_every_steps = steps
    cfg.cache.purge_prefix_shards = False
    cfg.require_cache = True
    cfg.cache_only = False
    cfg.target_memory_gb = 24
    cfg.batch_size = cfg.grad_accum_steps = 1
    cfg.early_stopping_patience = 0
    cfg.warmstart_from = None
    cfg.validate()
    path = root / (mode + ".json")
    cfg.save(path)
    print("Training isolated replica", mode, file=sys.stderr, flush=True)
    start = time.monotonic()
    cmd = [sys.executable, "-m", "layerstream.cli"]
    if phone_socket:
        # Bind only to the disposable test service, never a live phone listener.
        cmd = [
            sys.executable,
            "-c",
            "import sys; from layerstream import cli, phone; "
            "path = sys.argv.pop(1); phone.socket_path = lambda: path; sys.exit(cli.main())",
            str(phone_socket),
        ]
    p = subprocess.run(
        [*cmd, "train", "--config", str(path)],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout + 240,
        text=True,
    )
    wall = time.monotonic() - start
    if p.returncode or not (output / "status.json").exists():
        raise RuntimeError(p.stdout[-2400:] or "No training report")
    status = json.loads((output / "status.json").read_text())
    events = [json.loads(r) for r in (output / "events.jsonl").read_text().splitlines()]
    rows = [r for r in events if r["event"] == "train_step"]
    if len(rows) != steps or status["state"] != "completed":
        raise RuntimeError("Incomplete training run")
    if cfg.native_workspace and not all(r.get("native", {}).get("jobs") for r in rows):
        raise RuntimeError("Native assistance missing from step metrics")
    if phone_socket and not any(r["phone"]["accepted"] for r in rows):
        raise RuntimeError(f"No browser gradient accepted: {[r['phone'] for r in rows]}")
    return dict(
        **({"browser": [r["phone"] for r in rows]} if phone_socket else {}),
        steps_s=[r["step_sec"] for r in rows],
        median_after_first_s=statistics.median(r["step_sec"] for r in rows[1:]),
        supervised_tokens=[r["supervised_tokens"] for r in rows],
        training_loss=[r["loss"] for r in rows],
        nll=status["latest_val"]["nll"],
        coordinator_peak_mlx_gib=max(r["peak_memory_gb"] for r in rows),
        wall_s=round(wall, 4),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--template", type=Path, default=ROOT / "runs/question-bank-distance")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument(
        "--verified-only",
        action="store_true",
        help="Skip the extra comparison without local verification",
    )
    p.add_argument(
        "--device",
        help="Paired test iPhone. Sends the decoded model head, hidden rows and targets.",
    )
    p.add_argument("--host", help="Mac private IPv4 address for the test phone")
    p.add_argument(
        "--changed",
        action="store_true",
        help="Also time a warm head with a different learning rate and fresh hidden rows",
    )
    args = p.parse_args()
    if args.changed and args.verified_only:
        p.error("--changed requires trusted runs")
    if bool(args.device) != bool(args.host):
        p.error("Specify --device and --host together")
    if not 2 <= args.steps <= 32:
        p.error("--steps must be 2–32")
    os.environ.update(
        PYTHONPATH=str(ROOT / "src"), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
    )
    with tempfile.TemporaryDirectory(prefix="native-head-") as tmp:
        root = Path(tmp).resolve()
        broker = Broker(root)
        result = {"local": train(args.template, root, "local", args.steps)}
        print(json.dumps(result), file=sys.stderr, flush=True)
        modes = ["verified"] if args.verified_only else ["verified", "trusted"]
        if args.changed:
            modes.append("changed")
        rows = RunConfig.load(args.template / "run_config.json").native_rows
        jobs = len(modes) * sum(
            (n + rows - 1) // rows for n in result["local"]["supervised_tokens"]
        )
        service = (
            iphone(root, broker, args.device, args.host, jobs)
            if args.device
            else helper(root, broker)
        )
        with service as server:
            for mode in modes:
                server.counts.clear()
                outcome = train(
                    args.template, root, mode, args.steps, timeout=300 if args.device else 120
                )
                outcome["http"] = dict(server.counts)
                outcome["delta_nll"] = outcome["nll"] - result["local"]["nll"]
                if outcome["supervised_tokens"] != result["local"]["supervised_tokens"]:
                    raise RuntimeError("Step supervision differs")
                result[mode] = outcome
                print(mode, json.dumps(outcome), file=sys.stderr, flush=True)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
