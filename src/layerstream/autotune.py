"""Reviewed, bounded local searches shared by Studio and coding agents."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import psutil

from . import datasets, search, tune_data
from .lab import strip_chat_wrappers
from .quant_cache import default_shared_cache_dir
from .shards import SafetensorsShardStreamer
from .telemetry import json_file
from .trainer import _atomic_write_json as write
from .use_cases import register_questions


def root(workspace):
    path = workspace / "runs/autotune"
    if path.resolve() != path:
        raise ValueError("Choose a local workspace without redirected run folders")
    return path


def directory(workspace, key):
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{16}", key):
        raise ValueError("Choose an existing Auto-tune plan")
    path = root(workspace) / key
    if not path.is_dir() or path.resolve() != path or (path / "search").is_symlink():
        raise ValueError("Unknown Auto-tune plan")
    return path


def options(workspace):
    from .server import local_inputs

    paths = [p for p, _ in local_inputs(workspace)["models"]]
    for file in (workspace / "runs").glob("*/run_config.json"):
        model = json_file(file, {}).get("model")
        if isinstance(model, str) and Path(model).is_absolute():
            paths.append(model)
    models = []
    for path in dict.fromkeys(paths):
        try:
            cfg = json_file(Path(path) / "config.json", {})
            if (
                not cfg.get("text_config", cfg)
                .get("model_type", "")
                .startswith(("inkling2_loop", "qwen4_moe"))
            ):
                continue
            kind = tune_data.family(Path(path))
            models.append(dict(path=path, name=Path(path).name, kind=kind))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    return dict(
        models=sorted(models, key=lambda m: ("BF16" not in m["name"], m["name"])),
        versions=[
            dict(name=r["name"], version=r["version"], counts=r["counts"])
            for r in datasets.library(workspace)
            if r["objective"] == "sft"
        ],
    )


def _step_budgets(n_train: int, depth: str) -> tuple[int, int]:
    """Ensure confirm always runs strictly more updates than screen and covers >=1 epoch up to 384."""
    if depth == "quick":
        screen = min(24, max(2, n_train // 2)) if n_train < 48 else 24
    else:
        screen = min(48, max(2, n_train // 2)) if n_train <= 48 else 48
    confirm = min(384, max(48, 2 * n_train if n_train <= 64 else n_train, screen + 16))
    return screen, confirm


def _args(workspace, folder, plan):
    from .cli import build_parser

    model = plan["model"]
    k = 38 if plan["kind"] == "qwen4" else 18
    cache = default_shared_cache_dir(
        workspace, model, SafetensorsShardStreamer(model).identity_sha256(k), k, "bf16"
    )
    if cache.resolve() != cache:
        raise ValueError("Use a local cache directory")
    depth = plan["depth"]
    screen_steps, steps = _step_budgets(plan["counts"]["train"], depth)
    fmt = plan.get("format", "plain")
    score_mode = "json" if fmt == "json" else "label" if fmt == "label" else "exact"
    args = [
        "search",
        "--model",
        model,
        "--data",
        folder / "train.jsonl",
        "--val-data",
        folder / "val.jsonl",
        "--output",
        folder / "search",
        "--cache-dir",
        cache,
        "--max-seq-len",
        plan["limit"],
        "--tokens",
        plan["tokens"],
        "--steps",
        steps,
        "--screen-steps",
        screen_steps,
        "--rates",
        "0.0001",
        "0.0003",
        "--target-memory-gb",
        plan["memory"],
        "--score",
        score_mode,
    ]
    if plan.get("max_regressions") is not None:
        args.extend(["--max-regressions", plan["max_regressions"]])
    if depth != "quick":
        args.extend(["--scan-layers", "--confirm-top", 2])
    if depth == "thorough":
        args.extend(["--ranks", 4, 8])
    if plan["final"]:
        if not plan["counts"].get("test"):
            raise ValueError("Final check requires held-out test questions")
        args.extend(["--test-data", folder / "test.jsonl", "--min-test-gain", plan["goal"]])
    return build_parser().parse_args(list(map(str, args)))


def _active_rows(workspace, plan):
    """Load split rows excluding any training sources omitted by the plan."""
    rows = tune_data.load_rows(workspace, plan)
    excluded = set(plan.get("exclude", []) or [])
    if excluded:
        rows["train"] = [r for r in rows["train"] if r.get("source") not in excluded]
    return rows


def _review(workspace, body):
    depth = body.get("depth", "balanced")
    if depth not in ("quick", "balanced", "thorough"):
        raise ValueError("Choose a search size")
    memory = int(body.get("memory", 24))
    if not 10 <= memory <= 128:
        raise ValueError("Use a training memory budget between 10 and 128 GiB")
    excluded = body.get("exclude", [])
    if not isinstance(excluded, list) or not all(isinstance(x, str) for x in excluded):
        raise ValueError("Choose training sources to omit")
    max_reg_raw = body.get("max_regressions")
    max_regressions = None
    if max_reg_raw is not None:
        if isinstance(max_reg_raw, bool) or int(max_reg_raw) < 0:
            raise ValueError("Use a non-negative integer for max_regressions")
        max_regressions = int(max_reg_raw)
    info = tune_data.snapshot(workspace, body)
    is_final = body.get("final") is True
    goal = int(body.get("goal", 1))
    n_test = info["counts"].get("test", 0)
    if is_final and n_test < 1:
        raise ValueError("Final check requires at least one held-out test question")
    if n_test > 0:
        if not 1 <= goal <= n_test:
            raise ValueError("Set the required gain between one and the number of final questions")
    elif goal < 1:
        raise ValueError("Set the required gain to at least one")
    rows = tune_data.load_rows(workspace, info)
    if set(excluded).difference(info["sources"]):
        raise ValueError("Choose existing training sources to omit")
    rows["train"] = [r for r in rows["train"] if r["source"] not in excluded]
    if len(rows["train"]) < 2:
        raise ValueError("Keep at least two training examples")
    if len({r["source"] for r in rows["train"]}) == 1:
        for row in rows["train"]:
            row.pop("source")
    info["counts"]["train"] = len(rows["train"])
    tok = tune_data.SimpleTokenizerAdapter.load(Path(info["model"]))
    longest = max(
        len(tok.encode(r["prompt"])) + len(tok.encode(r["completion"])) + 2
        for part in rows.values()
        for r in part
    )
    if longest > 512:
        raise ValueError(
            "Shorten the longest example or task instruction. Auto-tune supports 512 tokens per example."
        )
    key = uuid.uuid4().hex[:16]
    folder = root(workspace) / key
    folder.mkdir(parents=True, mode=0o700)
    try:
        for split, part in rows.items():
            search.dump_rows(folder / (split + ".jsonl"), part)
        plan = dict(
            info,
            id=key,
            created=time.time(),
            depth=depth,
            memory=memory,
            exclude=excluded,
            final=is_final,
            goal=goal,
            max_regressions=max_regressions,
            limit=max(64, 32 * ((longest + 31) // 32)),
        )
        args = _args(workspace, folder, plan)
        details = search.search(args, describe=True)
        fit = details["plan"]
        disk = shutil.disk_usage(workspace).free / 2**30
        if disk < fit["cache_disk_gb"]:
            raise ValueError("Insufficient disk space for the training cache")
        plan.update(
            groups=details["groups"],
            max_trials=details["max_trials"],
            steps=details["steps"],
            screen_steps=details.get("screen_steps"),
            score=details.get("score"),
            rates=details["rates"],
            adapters=details["adapters"],
            cache=str(args.cache_dir),
            cache_gb=fit["cache_disk_gb"],
            disk_free_gb=round(disk, 1),
            peak_gb=max(fit["training_peak_gb"], fit["precache_peak_gb"]),
            hashes={
                s: datasets.digest((folder / (s + ".jsonl")).read_text()) for s in datasets.SPLITS
            },
        )
        write(folder / "plan.json", plan)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return plan


def _job_files(folder):
    return (
        ("final-job.json", "final-result.json")
        if (folder / "final.log").exists()
        else ("job.json", "result.json")
    )


def _process(folder):
    job = json_file(folder / _job_files(folder)[0], {})
    try:
        p = psutil.Process(job["pid"])
        if (
            abs(p.create_time() - job["started"]) < 0.01
            and p.status() != psutil.STATUS_ZOMBIE
            and p.cmdline()[-3:] == ["-m", "layerstream.autotune", folder.name]
            and os.getpgid(p.pid) == p.pid
        ):
            return p
    except (psutil.Error, OSError, KeyError, TypeError, ValueError):
        pass
    return None


def _verify(plan, folder):
    for s, checksum in plan["hashes"].items():
        file = folder / (s + ".jsonl")
        if file.is_symlink() or datasets.digest(file.read_text()) != checksum:
            raise ValueError("Prepared examples changed. Review a new plan.")


def _exposure(workspace, plan, rows, finish):
    insts = tuple(
        s
        for s in (plan.get("instruction", ""), plan.get("original_instruction", ""))
        if isinstance(s, str) and s.strip()
    )

    def bank(data):
        entries = []
        for r in data:
            entries.append(dict(question_content=r["source_id"], family=r.get("group_id")))
            raw_q = strip_chat_wrappers(r.get("prompt", ""), instructions=insts)
            if raw_q:
                entries.append(dict(question_content=raw_q, family=r.get("group_id")))
        return entries

    register_questions(
        root(workspace) / "exposure.sqlite3",
        bank(rows["train"] + rows["val"]),
        bank(rows["test"]) if plan["final"] else [],
        finish=finish,
    )


def _worker(key):
    workspace = Path.cwd()
    folder = directory(workspace, key)
    _, result_file = _job_files(folder)
    finishing = result_file == "final-result.json"
    try:
        plan = json_file(folder / "plan.json")
        if finishing:
            plan["final"] = True
        _verify(plan, folder)
        args = _args(workspace, folder, plan)
        rows = _active_rows(workspace, plan)
        search.search(
            args,
            finish_only=finishing,
            exposure=lambda finish: _exposure(workspace, plan, rows, finish),
        )
    except (Exception, KeyboardInterrupt) as exc:
        write(
            folder / result_file,
            dict(
                state="Stopped" if isinstance(exc, KeyboardInterrupt) else "Failed",
                error=str(exc)[:800],
                ended=time.time(),
            ),
        )
        raise
    write(folder / result_file, dict(state="Complete", ended=time.time()))


def launch(workspace, key, *, finishing=False):
    import fcntl
    import threading

    folder = directory(workspace, key)
    plan = json_file(folder / "plan.json")
    if not plan:
        raise ValueError("Review a plan before starting")
    _verify(plan, folder)
    lock = root(workspace) / ".worker.lock"
    if lock.is_symlink():
        raise ValueError("Unexpected lock path")
    with lock.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise ValueError("An Auto-tune job is already running. Open its results first.") from e
        if finishing:
            report = json_file(folder / "search/search.json", {})
            if (
                report.get("decision") != "development_only"
                or not plan["counts"].get("test")
                or (folder / "final.log").exists()
                or json_file(folder / "result.json", {}).get("state") != "Complete"
            ):
                raise ValueError("Choose a finished development winner with unused final questions")
            plan["final"] = True
        elif (folder / "job.json").exists() or (folder / "search").exists():
            raise ValueError("This plan already started. Open the results or review a new plan.")
        rows = _active_rows(workspace, plan)
        insts = tuple(
            s
            for s in (plan.get("instruction", ""), plan.get("original_instruction", ""))
            if isinstance(s, str) and s.strip()
        )
        tune_data.split_history(
            workspace,
            (r for part in rows.values() for r in part),
            reserve=True,
            instructions=insts,
        )
        _exposure(workspace, plan, rows, False)
        with (folder / ("final.log" if finishing else "worker.log")).open("xb") as log:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-m", "layerstream.autotune", key],
                cwd=workspace,
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                pass_fds=(file.fileno(),),
            )
        write(
            folder / _job_files(folder)[0],
            dict(pid=proc.pid, started=psutil.Process(proc.pid).create_time()),
        )
        threading.Thread(target=proc.wait, daemon=True).start()
    return status(workspace, key)


def status(workspace, key):
    folder = directory(workspace, key)
    plan = json_file(folder / "plan.json")
    if not plan:
        raise ValueError("This plan is incomplete")
    j, r = _job_files(folder)
    job = json_file(folder / j, {})
    result = json_file(folder / r, {})
    previous = 0
    if j == "final-job.json":
        previous = (
            json_file(folder / "result.json")["ended"] - json_file(folder / "job.json")["started"]
        )
    out = folder / "search"
    report = json_file(out / "search.json", {})
    active = bool(job and not result and _process(folder))
    state = result.get("state") or (
        report.get("state", "Starting") if active else "Interrupted" if job else "Ready"
    )
    if active and state == "Complete":
        state = "Checking selected adapter" if previous else "Finishing"
    progress = {}
    if active:
        stage = state.removeprefix("Running ") if state.startswith("Running ") else "prepare"
        if re.fullmatch(r"prepare|(?:screen|confirm)-[a-z]+(?:-\d+)?", stage):
            st = json_file(out / stage / "status.json", {})
            progress = {k: st.get(k) for k in ("phase", "step", "total_steps", "precache_progress")}
        winner = report.get("winner") or ""
        if state == "Evaluating final questions" and re.fullmatch(
            r"confirm-(?:all|subset)(?:-\d+)?", winner
        ):
            base = out / winner / "evaluations"
            latest = max(base.glob("*/status.json"), key=lambda f: f.parent.name, default=None)
            if latest and latest.resolve() == latest:
                st = json_file(latest, {})
                # Never forward the evaluator's answer_preview to an agent or browser.
                progress = {k: st.get(k) for k in ("phase", "variant", "done", "total")}
    trials = [
        {
            k: t.get(k)
            for k in (
                "name",
                "adapter",
                "lr",
                "stock",
                "correct",
                "gained",
                "lost",
                "steps",
                "capped",
                "stock_capped",
                "omit",
                "seconds",
                "unique_rows",
                "paired_two_sided_p",
                "slices",
            )
        }
        for t in report.get("trials", [])
    ]
    can_check = False
    if (
        state == "Complete"
        and report.get("decision") == "development_only"
        and not previous
        and plan["counts"].get("test", 0) > 0
    ):
        try:
            rows = _active_rows(workspace, plan)
            _exposure(workspace, dict(plan, final=True), dict(rows, train=[], val=[]), False)
            can_check = True
        except ValueError:
            pass
    diagnosis = report.get("diagnosis")
    return dict(
        can_check=can_check,
        plan=plan,
        state=state,
        active=active,
        progress=progress,
        elapsed=round(previous + result.get("ended", time.time()) - job["started"], 1)
        if job
        else 0,
        error=result.get("error"),
        trials=trials,
        run_dir=str(out),
        diagnosis=diagnosis,
        next_actions=(diagnosis or {}).get("next_actions", []),
        **{
            k: report.get(k)
            for k in (
                "winner",
                "test",
                "decision",
                "stop_reason",
                "development_recipe",
                "cache_s",
                "test-answers_s",
                "effects",
                "contrasts",
                "screen_leader",
            )
        },
    )


def history(workspace):
    items = []
    for file in root(workspace).glob("*/plan.json"):
        if file.resolve() != file:
            continue
        p = json_file(file, {})
        if p.get("id") != file.parent.name:
            continue
        j, r = _job_files(file.parent)
        job = file.parent / j
        result = json_file(file.parent / r, {})
        state = result.get("state") or (
            "Running" if _process(file.parent) else "Interrupted" if job.exists() else "Ready"
        )
        items.append(dict(id=p["id"], name=p["name"], state=state, created=p["created"]))
    return sorted(items, key=lambda item: item["created"], reverse=True)


def diagnose(workspace, key, *, trial_name=None):
    """Return prompt-free failure taxonomy, slice breakdown, and next-trial actions for a finished trial."""
    folder = directory(workspace, key)
    s = status(workspace, key)
    report = json_file(folder / "search" / "search.json", {})
    chosen = (
        trial_name
        or s.get("winner")
        or s.get("screen_leader")
        or (s["trials"][-1]["name"] if s["trials"] else None)
    )
    if (
        not chosen
        or not re.fullmatch(r"(?:screen|confirm)-[a-z]+(?:-\d+)?", chosen)
        or not any(t["name"] == chosen for t in s["trials"])
    ):
        raise ValueError("Choose a finished trial to diagnose")
    ans_file = folder / "search" / chosen / "answers.json"
    if ans_file.resolve() != ans_file or not ans_file.is_file():
        raise ValueError("Trial answer file unavailable")
    answers = json_file(ans_file, {}).get("answers", [])
    trial_rec = next(t for t in report.get("trials", s["trials"]) if t["name"] == chosen)
    return search.diagnose_trial(
        trial_rec,
        answers,
        score_mode=report.get("score", s["plan"].get("score", "exact")),
        effects=report.get("effects") or {},
        min_dev_gain=report.get("min_dev_gain", 1),
        stop_reason=report.get("stop_reason"),
    )


def action(workspace, op, body):
    if op == "options":
        return options(workspace)
    if op == "parse":
        return tune_data.parse(body["name"], body["text"])
    if op == "sample":
        return tune_data.sample()
    if op == "saved":
        return tune_data.saved(workspace, body["version"])
    if op == "list":
        return history(workspace)
    if op == "plan":
        return _review(workspace, body)
    key = body["id"]
    if op in ("start", "final"):
        return launch(workspace, key, finishing=op == "final")
    if op == "status":
        return status(workspace, key)
    if op == "diagnose":
        return diagnose(workspace, key, trial_name=body.get("trial"))
    folder = directory(workspace, key)
    if op == "stop":
        proc = _process(folder)
        if not proc:
            raise ValueError("The search has already stopped")
        os.killpg(proc.pid, signal.SIGINT)
        return dict(id=key, state="Stopping")
    if op == "answers":
        s = status(workspace, key)
        trial = body.get("trial") or s["winner"] or s["screen_leader"]
        if (
            not trial
            or not re.fullmatch(r"(?:screen|confirm)-[a-z]+(?:-\d+)?", trial)
            or not any(t["name"] == trial for t in s["trials"])
        ):
            raise ValueError("Choose a finished trial")
        file = folder / "search" / trial / "answers.json"
        if file.resolve() != file:
            raise ValueError("Redirected answer file")
        return json_file(file)["answers"]
    raise ValueError("Unknown Auto-tune action")


def handle(sup, op, body):
    if (
        op in ("start", "final")
        and getattr(sup, "_deployment", None)
        and sup._deployment[0].poll() is None
    ):
        raise ValueError("Stop the local model before starting Auto-tune")
    return action(sup.workspace_dir, op, body)


if __name__ == "__main__":
    _worker(sys.argv[1])
