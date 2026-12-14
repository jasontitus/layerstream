"""Run a locked progressive 1017 study in isolated, restartable MLX and Sushi processes."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from layerstream.deepseek_eval import sha
from layerstream.deepseek_loops import fit
from layerstream.eval_guard import Guard
from layerstream.livecodebench import load


def write(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def verify(folder, depth):
    meta = json.loads((folder / "loop.json").read_text())
    if meta["passes"] != depth or any(meta["zero_gates"].values()):
        raise ValueError("Wrong or disabled recurrent depth")
    hashes = {"entry.safetensors": meta["entry_sha256"]}
    for kind in ("core", "coda"):
        hashes[kind + "/adapter.safetensors"] = meta["adapters"][kind]["adapter_sha256"]
    if any(sha(folder / k) != v for k, v in hashes.items()):
        raise ValueError("Bad adapter digest")
    return hashes


def train(root, p, depth):
    out = root / f"fit-{depth}"
    first = depth == p["depths"][0]
    source = Path(p["adapter"]) if first else root / f"fit-{depth - 1}" / "adapter"
    weights = verify(source, p.get("initial_depth", 3) if first else depth - 1)
    if (
        first
        and "initial_weights" in p
        and (weights != p["initial_weights"] or sha(source / "loop.json") != p["initial_meta"])
    ):
        raise ValueError("Starting loop changed")
    a = SimpleNamespace(
        model=Path(p["model"]),
        adapter=source,
        cache=root / "cache",
        out=out,
        family="deepseek",
        depth=depth,
        data=root / f"T{depth}.jsonl",
        validation=root / "validation.jsonl",
        resident_gb=6,
        max_tokens=p.get("train_max_tokens", 512),
        balance=p.get("balance", False),
        lam_stop=p.get("lam_stop", 0.0),
        stop_ce_mask_below=p.get("stop_ce_mask_below", 0),
        seed=p["seed"],
        steps=p["steps"],
        batch=p["batch"],
        gate_mult=p["gate_mult"],
        lr=p["lr"],
        resume_stage=out.exists(),
        checkpoint_interval=p.get("checkpoint_interval", 3),
        pause_file=root / "PAUSE",
        skip_initial=not first or p.get("skip_initial", False),
        entry_only=p.get("entry_only", False),
    )
    a.val_data = a.validation
    check = Guard(load(p["bank"], entire=True)).scan(a)
    if check["checked"] != {
        "training": a.steps * a.batch,
        "validation": p.get("validation_rows", 4),
    }:
        raise ValueError("Invalid split sizes")
    out.mkdir(exist_ok=True)
    journal = out / "events.jsonl"
    start = time.monotonic()
    prior = []
    if journal.exists():
        prior = [json.loads(line) for line in journal.read_text().splitlines()]
        if prior[0]["weights"] != weights:
            raise ValueError("Different starting checkpoint")
    offset = prior[-1]["elapsed_s"] if prior else 0
    exports = []

    def log(event, **fields):
        line = json.dumps(
            dict(event=event, elapsed_s=round(time.monotonic() - start + offset, 3), **fields),
            default=str,
            allow_nan=False,
        )
        with journal.open("a") as f:
            print(line, file=f)
        if event == "export":
            exports.append(fields)
        print(depth, line[:190], flush=True)

    log(
        "restart" if prior else "start",
        weights=weights,
        args=vars(a),
        guard=check,
        train_sha=sha(a.data),
    )
    fit(a, log)
    if not exports or exports[-1]["entry_steps"] != {i: a.steps for i in range(1, depth)}:
        raise ValueError("Expected all transitions to train")
    result = verify(out / "adapter", depth)
    if a.entry_only:
        for kind in ("core", "coda"):
            key = kind + "/adapter.safetensors"
            if result[key] != weights[key]:
                raise ValueError(f"Entry-only trial changed {kind} weights")
        if result["entry.safetensors"] == weights["entry.safetensors"]:
            raise ValueError("No entry change")
    log("complete")
    write(out / "done.json", dict(weights=result, elapsed_s=time.monotonic() - start + offset))


def study(root, p, *, early_stop=False):
    pause = root / "PAUSE"
    with (root / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def status(phase):
            write(root / "worker.json", dict(pid=os.getpid(), phase=phase, changed=time.time()))
            print(time.ctime(), phase, flush=True)

        try:
            for d in p["depths"]:
                phase = f"fit-{d}"
                done = root / phase / "done.json"
                if done.exists():
                    if (
                        verify(done.parent / "adapter", d)
                        != json.loads(done.read_text())["weights"]
                    ):
                        raise ValueError("Checkpoint changed")
                    continue
                if pause.exists():
                    return status("paused")
                if shutil.disk_usage(root).free < 4 * 2**30:
                    raise RuntimeError("Less than 4 GiB free")
                status(phase)
                job = subprocess.run(
                    [sys.executable, "-u", __file__, str(root), "--stage", str(d)],
                    stdin=subprocess.DEVNULL,
                )
                if job.returncode == 75:
                    return status("paused")
                job.check_returncode()
            if pause.exists():
                return status("paused")
            if p.get("training_only"):
                return status("complete")
            status("comparison")
            job = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).with_name("grade-progression.py")),
                    str(root),
                    *(["--stop-if-eliminated"] if early_stop else []),
                ],
                stdin=subprocess.DEVNULL,
            )
            if job.returncode == 75:
                return status("paused")
            job.check_returncode()
            if (
                early_stop
                and json.loads((root / "current.json").read_text())["phase"] == "eliminated"
            ):
                return status("eliminated")
            status("complete")
        except BaseException:
            status("interrupted")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", type=int, choices=[3, 4, 5, 6])
    parser.add_argument(
        "--stop-if-eliminated",
        action="store_true",
        help="Stop development when even a perfect finish cannot qualify",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    plan = root / "plan.json"
    pin = root / "plan.sha256"
    if not pin.exists():
        with pin.open("x") as f:
            f.write(sha(plan))
    if pin.read_text() != sha(plan):
        raise ValueError("Plan changed")
    p = json.loads(plan.read_text())
    if (
        any(sha(root / k) != v for k, v in p["files"].items())
        or sha(Path(p["binary"])) != p["binary_sha"]
    ):
        raise ValueError("Training inputs or binary changed")
    if args.stage:
        train(root, p, args.stage)
    else:
        study(root, p, early_stop=args.stop_if_eliminated)
