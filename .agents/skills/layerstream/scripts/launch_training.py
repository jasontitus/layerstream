#!/usr/bin/env python3
"""Helper launcher for the `layerstream` agent skill: plans fit, starts detached training, and ensures UI is up."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path("/Users/jasontitus/experiments/layerstream")


def port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((host, port)) == 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Plan, launch detached LayerStream training, and start Observatory UI.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--objective", default="sft", choices=("sft", "looped_sft", "dpo"))
    ap.add_argument("--quant-mode", default="auto")
    ap.add_argument("--cache-dtype", default="fp8", choices=("fp8", "int4", "bf16"))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--eval-engine", default="builtin")
    ap.add_argument("--ui-port", type=int, default=8765)
    ap.add_argument("--purge-prefix-shards", action="store_true")
    args, extra = ap.parse_known_args()

    py = str(REPO_ROOT / ".venv" / "bin" / "python")
    if not Path(py).is_file():
        py = sys.executable

    plan_cmd = [
        py, "-m", "layerstream.cli", "plan",
        "--model", args.model,
        "--objective", args.objective,
        "--quant-mode", args.quant_mode,
        "--cache-dtype", args.cache_dtype,
        "--json",
    ]
    plan_out = subprocess.check_output(plan_cmd, cwd=str(REPO_ROOT), text=True)
    plan_data = json.loads(plan_out)

    train_cmd = [
        py, "-m", "layerstream.cli", "train",
        "--model", args.model,
        "--data", str(Path(args.data).resolve()),
        "--output", str(Path(args.output).resolve()),
        "--objective", args.objective,
        "--quant-mode", args.quant_mode,
        "--cache-dtype", args.cache_dtype,
        "--steps", str(args.steps),
        "--eval-engine", args.eval_engine,
        "--detach",
        *extra,
    ]
    if args.purge_prefix_shards:
        train_cmd.append("--purge-prefix-shards")

    train_out = subprocess.check_output(train_cmd, cwd=str(REPO_ROOT), text=True)
    train_info = json.loads(train_out)

    ui_url = f"http://127.0.0.1:{args.ui_port}"
    ui_started = False
    if not port_open("127.0.0.1", args.ui_port):
        ui_log = Path(args.output).resolve() / "ui_server.log"
        ui_log.parent.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(
            [
                py, "-m", "layerstream.cli", "ui",
                "--workspace", str(Path(args.output).resolve().parent),
                "--port", str(args.ui_port),
                "--no-open",
            ],
            stdout=ui_log.open("a"),
            stderr=subprocess.STDOUT,
            cwd=str(REPO_ROOT),
            start_new_session=True,
        )
        time.sleep(0.5)
        ui_started = port_open("127.0.0.1", args.ui_port)

    print(
        json.dumps(
            {
                "ui_url": ui_url,
                "ui_started_now": ui_started,
                "ui_reachable": port_open("127.0.0.1", args.ui_port),
                "run": train_info,
                "plan": plan_data["plan"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
