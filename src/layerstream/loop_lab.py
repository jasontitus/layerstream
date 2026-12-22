"""Single-host loop trials. No shell strings or generated code execute on the host."""

from __future__ import annotations

import json
import math
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

from .loop_panel import HARD

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def lines(path):
    if not path.is_file():
        return []
    data = path.read_bytes().splitlines(keepends=True)
    return [json.loads(line) for line in data if line.endswith(b"\n")]


def trial_args(spec, request):
    family = request["family"]
    if family not in ("qwen", "deepseek"):
        raise ValueError("Unknown model")
    model = spec["models"][family]
    depth = request["depth"]
    if type(depth) is not int or not 1 <= depth <= (3 if family == "qwen" else 8):
        raise ValueError("Invalid recurrent depth")
    mode = request["mode"]
    if mode not in ("fit", "both", "eval"):
        raise ValueError("Unknown action")
    control = bool(request.get("control", False))
    if control and (family != "deepseek" or depth != 1):
        raise ValueError("Control LoRA mode requires DeepSeek at depth 1")
    if depth == 1 and mode != "eval" and not control:
        raise ValueError("Stock has no loop to train")
    omega = request.get("omega", 0)
    if (
        type(omega) not in (float, int)
        or omega not in (0, 0.3)
        or (omega and (family != "deepseek" or depth == 1 or mode == "fit"))
    ):
        raise ValueError("LoopCD is available when grading DeepSeek loops")
    if mode != "eval":
        if (
            not isinstance(request["data"], list)
            or not request["data"]
            or any(name not in spec["datasets"] for name in request["data"])
        ):
            raise ValueError("Select at least one registered training set")
        if len(set(request["data"])) != len(request["data"]):
            raise ValueError("Repeated training set")
        if type(request["steps"]) is not int or not 1 <= request["steps"] <= 500:
            raise ValueError("Choose 1 to 500 steps")
        resident = request.get("resident", 6)
        if type(resident) is not int or not 0 <= resident <= 24:
            raise ValueError("Choose a resident weight budget from 0 to 24 GiB")
        for key, limit in (("lr", 0.01), ("gate", 50)):
            n = request[key]
            if type(n) not in (int, float) or not math.isfinite(n) or not 0 < n <= limit:
                raise ValueError("Invalid learning rate or gate multiplier")
    return model


def read_trial(folder):
    answers = lines(folder / "answers.jsonl")
    events = lines(folder / "events.jsonl")
    stats = {}
    if events:
        first = events[0]["args"]
        train = [e for e in events if e["event"] == "update"]
        stats = dict(
            family=first["family"],
            depth=first["depth"],
            steps=first["steps"],
            done=len(train),
            lr=first["lr"],
            gate=first["gate_mult"],
            peak=max(e.get("peak_gib", 0) for e in events),
            scores=[e["nll_by_T"] for e in events if e["event"] == "validation"],
            train_seconds=sum(
                e["seconds"] if "seconds" in e else e["metrics"]["t_step_s"] for e in train
            ),
            fit_seconds=events[-1]["elapsed_s"],
            phase=events[-1]["event"],
            train_sha=events[0]["train_sha"],
            frozen_hits=sum(
                e.get("disk_hits", int(e.get("cached", False)))
                for e in events
                if e["event"] == "first_pass"
            ),
            cache=next((e.get("stats", e) for e in events if e["event"] == "cache"), {}),
        )
    if answers:
        first = answers[0]
        if [a["id"] for a in answers] != list(HARD[: len(answers)]) or any(
            (a["family"], a["depth"]) != (first["family"], first["depth"]) for a in answers
        ):
            raise ValueError("Inconsistent question order or settings")
        stats.update(
            family=first["family"],
            depth=first["depth"],
            omega=first.get("omega", 0),
            seconds=sum(a["seconds"] + a["grade_s"] for a in answers),
            passed=sum(a["grade"] == "passed_public" for a in answers),
            answers=answers,
        )
        if (folder / "wall.json").exists():
            stats["seconds"] = json.loads((folder / "wall.json").read_text())["seconds"]
    return stats


class Study:
    def __init__(self, path):
        self.path = path.resolve()
        self.root = self.path.parent
        self.spec = json.loads(path.read_text())
        self.token = secrets.token_hex(24)
        self.lock = threading.Lock()
        self.status = ""

    def history(self):
        trials = []
        for name, record in self.spec.get("history", {}).items():
            trials.append((name, record))
        for base in sorted(self.root.glob("trial-*/trial.json")):
            trials.append((base.parent.name, json.loads(base.read_text())))
        return trials

    def report(self):
        data = []
        for name, record in self.history():
            fit = self.root / record.get("fit", "_none")
            eval_dir = self.root / record.get("eval", "_none")
            train, evaluation = read_trial(fit), read_trial(eval_dir)
            if train and evaluation and any(train[k] != evaluation[k] for k in ("family", "depth")):
                raise ValueError(f"Training and evaluation settings differ for {name}")
            trial = {
                "name": name,
                "title": record["title"],
                **train,
                **evaluation,
            }
            if "family" in trial:
                data.append(trial)
        return dict(
            trials=data,
            ids=HARD,
            models=list(self.spec["models"]),
            datasets=list(self.spec["datasets"]),
            status=self.status,
            busy=self.lock.locked(),
        )

    def submit(self, request):
        if not isinstance(request, dict):
            raise ValueError("Expected a trial object")
        model = trial_args(self.spec, request)
        extra = request.get("also", [])
        if not isinstance(extra, list) or len(extra) > 7:
            raise ValueError("Invalid depth sweep")
        depths = [request["depth"], *extra]
        for depth in depths:
            trial_args(self.spec, {**request, "depth": depth})
        if len(set(depths)) != len(depths):
            raise ValueError("Choose each depth once")
        if request.get("checkpoint"):
            if request["mode"] != "eval" or (1 in depths and not request.get("control", False)):
                raise ValueError("Choose evaluation and a loop depth to use a fitted checkpoint")
            entry = dict(self.history()).get(request["checkpoint"])
            if not entry or "fit" not in entry:
                raise ValueError("Unknown checkpoint")
            source = self.root / entry["fit"]
            result = read_trial(source)
            if result.get("family") != request["family"] or result.get("phase") != "complete":
                raise ValueError("Incompatible or incomplete fit")
            model = {
                **model,
                "adapter": str(source / "adapter"),
                "title": entry["title"] + " · saved",
            }
        if not self.lock.acquire(blocking=False):
            raise ValueError("A trial is already running")
        self.status = "Starting"
        threading.Thread(target=self._series, args=(request, model, depths), daemon=False).start()

    def _series(self, request, model, depths):
        try:
            for depth in depths:
                if not self.work({**request, "depth": depth}, model):
                    return
        finally:
            self.lock.release()

    def work(self, request, model):
        name = time.strftime("trial-%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        base = self.root / name
        try:
            base.mkdir()
            spec = self.spec
            depth = request["depth"]
            family = request["family"]
            mode = request["mode"]
            control = bool(request.get("control", False))
            title = (
                "Stock"
                if (depth == 1 and not control and not request.get("checkpoint"))
                else (
                    model.get("title", "Released adapter")
                    if mode == "eval"
                    else (" + ".join(request["data"]) + (" (T=1 control)" if control else ""))
                )
            )
            if request.get("omega"):
                title += " + LoopCD"
            record = dict(title=title, fit=name + "/fit", eval=name + "/eval", request=request)
            (base / "trial.json").write_text(json.dumps(record))
            common = [
                "--bank",
                spec["bank"],
                "--family",
                family,
                "--model",
                model["model"],
                "--depth",
                str(depth),
            ]
            adapter = model["adapter"]
            jobs = []
            if mode != "eval":
                corpus = base / "data.jsonl"
                with corpus.open("x") as dst:
                    for key in request["data"]:
                        for line in Path(spec["datasets"][key]).read_text().splitlines():
                            if line.strip():
                                print(json.dumps(json.loads(line)), file=dst)
                jobs.append(
                    (
                        "fit",
                        [
                            sys.executable,
                            "-u",
                            str(SCRIPTS / "loop-fit.py"),
                            *common,
                            "--adapter",
                            adapter,
                            "--validation",
                            spec["validation"],
                            "--cache",
                            str(self.root / "cache"),
                            "--out",
                            str(base / "fit"),
                            "--data",
                            str(corpus),
                            "--steps",
                            str(request["steps"]),
                            "--lr",
                            str(request["lr"]),
                            "--resident-gb",
                            str(request.get("resident", 6)),
                            "--gate-mult",
                            str(request["gate"]),
                        ],
                    )
                )
                adapter = str(base / "fit" / "adapter")
            if mode != "fit":
                jobs.append(
                    (
                        "eval",
                        [
                            sys.executable,
                            "-u",
                            str(SCRIPTS / "loop-answers.py"),
                            *common,
                            "--binary",
                            spec["binary"],
                            "--out",
                            str(base / "eval"),
                        ]
                        + (
                            ["--adapter", adapter, "--omega", str(request.get("omega", 0))]
                            if (depth > 1 or control or bool(request.get("checkpoint")))
                            else []
                        ),
                    )
                )
            for phase, cmd in jobs:
                self.status = f"{title} · T={depth} · {phase}"
                with (base / (phase + ".log")).open("x") as log:
                    subprocess.run(
                        cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        stdin=subprocess.DEVNULL,
                    )
            self.status = f"Completed {name}"
            return True
        except Exception as exc:
            self.status = f"{name} failed ({type(exc).__name__}). Check the trial logs."
            (base / "failure.txt").write_text(str(exc))
            return False

    def page(self, live=False):
        template = (Path(__file__).parent / "ui" / "loop_lab.html").read_text()
        state = self.report()
        state["token"] = self.token if live else ""
        return template.replace("/*STUDY*/null", json.dumps(state).replace("<", "\\u003c"))
