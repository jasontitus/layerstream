"""Exercise worker isolation, data separation, telemetry and actual checkpoint replay."""

import json
import subprocess
import sys
import time

import pytest

from layerstream.config import EvalConfig, RunConfig
from layerstream.nodes import check_capacity, workers
from layerstream.supervisor import JobSupervisor, jobs, read_run_snapshot
from layerstream.telemetry import Journal, estimate, history, json_file


def test_journal_partial_rotation_and_peaks(tmp_path):
    p = tmp_path / "events.jsonl"
    reader = Journal()
    p.write_text('bad\n{"ts":1,"x":NaN,"peak_memory_gb":15}\n{"ts":2')
    rows, start, peak = reader.read(p)
    assert rows == [dict(ts=1, x=None, peak_memory_gb=15)]
    assert (start, peak) == (1, 15)
    with p.open("a") as f:
        f.write("}\n")
        for i in range(3, 5000):
            f.write(json.dumps(dict(ts=i, active_memory_gb=9 if i == 2000 else 1)) + "\n")
    rows, start, peak = reader.read(p)
    assert (len(rows), start, peak) == (4096, 1, 15)
    points = history(rows, [], {}, {}, start, peak)["points"]
    assert len(points) <= 640 and max(p["active_memory_gb"] for p in points) == 9
    p.write_text('{"ts":12}\n')
    assert reader.read(p) == ([dict(ts=12)], 12, 0)


def test_phase_aware_eta_stale_and_resume():
    status = dict(state="running", phase="precaching_frozen_layers")
    prefix = [
        dict(ts=i * 10, event="precache_progress", completed_stages=i, total_stages=10)
        for i in (1, 2, 3)
    ]
    assert estimate(prefix[:2], status, {}, 20) is None
    assert estimate(prefix, status, {}, 30)["seconds"] == 70
    status["phase"] = "training"
    assert estimate(prefix, status, {}, 30) is None
    steps = [
        dict(ts=30 + i * 2, event="train_step", step=i, total_steps=10, step_sec=2)
        for i in (1, 2, 3)
    ]
    events = prefix + steps[:2] + [dict(ts=35, event="validation", step=2)] + steps[2:]
    cfg = dict(eval=dict(eval_every_steps=2))
    result = estimate(events, status, cfg, 36)
    assert result["overhead"] == 5 and result["seconds"] == 19
    assert estimate(events, status, cfg, 500) is None
    assert estimate(events, dict(status, state="completed"), cfg, 36) is None
    events.append(dict(ts=37, event="plan_ready", plan=dict(training_peak_gb=23)))
    fresh = history(events, [], status, cfg, 10, 0, 38)
    assert fresh["eta"] is None and fresh["peak"] is None


def test_studio_rejects_path_escape_and_duplicate(tmp_path):
    sup = JobSupervisor(tmp_path)
    run = tmp_path / "runs" / "one"
    run.mkdir()
    (run / "run_config.json").write_text("{}")
    (run.parent / "alias").symlink_to(run)
    for path in ("runs/../other", "runs/.nodes", "runs/alias", "runs/one/nested"):
        with pytest.raises(ValueError):
            sup.studio_run(path, new=True)
    cfg = RunConfig(output_dir=str(run), model="tiny", data="x")
    with pytest.raises(ValueError, match="already exists"):
        sup.start(cfg)
    for node in [
        dict(online=False),
        dict(online=True, queued=True),
        dict(online=True, current="x"),
    ]:
        with pytest.raises(ValueError):
            check_capacity(cfg, node)


def wait_for(fn, timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = fn()
        if value:
            return value
        time.sleep(0.1)
    raise AssertionError("Timed out waiting for " + repr(fn))


def test_worker_and_independent_eval(tmp_path):
    pytest.importorskip("torch")
    from test_e2e_training_and_ui import _create_multishard_llama_checkpoint

    model = _create_multishard_llama_checkpoint(tmp_path / "tiny")
    data = tmp_path / "data.jsonl"
    data.write_text(
        "".join(
            json.dumps(dict(prompt=f"Code {i}?", completion=f"abc{i}")) + "\n" for i in range(6)
        )
    )
    test = tmp_path / "test.jsonl"
    test.write_text(
        "".join(json.dumps(dict(prompt=f"New {i}?", completion="answer")) + "\n" for i in range(4))
    )
    sup = JobSupervisor(tmp_path)
    run = tmp_path / "runs" / "tiny"
    cfg = RunConfig(
        model=str(model),
        data=str(data),
        output_dir=str(run),
        backend="torch",
        quant_mode="bf16",
        boundary_layer=2,
        lora_rank=4,
        steps=2,
        grad_accum_steps=1,
        save_every_steps=1,
        max_seq_len=128,
        eval=EvalConfig(eval_every_steps=1, compare_generations=False),
    )
    agent = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "layerstream.cli",
            "node",
            "--name",
            "test",
            "--workspace",
            str(tmp_path),
        ]
    )
    try:
        node = wait_for(lambda: workers(tmp_path))[0]
        cfg.target_memory_gb = node["hardware"]["accelerator_total_gb"] + 1
        with pytest.raises(ValueError, match="capacity"):
            sup.start(cfg, node="test")
        assert not run.exists()
        cfg.target_memory_gb = None
        assert sup.start(cfg, node="test")["queued"]
        assert sup.studio_run(run) == run
        with pytest.raises(ValueError):
            sup.start(cfg, node="test")
        with pytest.raises(ValueError):
            sup.evaluate(run, {})

        def finished():
            state = json_file(run / "status.json", {})
            return state if state.get("state") in ("completed", "failed") else None

        state = wait_for(finished)
        assert state["state"] == "completed", (
            state.get("error"),
            (run / "worker.log").read_text()[-800:],
        )
        snap = read_run_snapshot(run)
        assert snap["status"]["node"] == "test"
        assert snap["telemetry"]["points"] and snap["checkpoints"][-1]["step"] == 2
        wait_for(lambda: not workers(tmp_path)[0]["queued"])
    finally:
        agent.terminate()
        agent.wait(timeout=10)

    def evaluate(request):
        job = sup.evaluate(run, request)
        with pytest.raises(ValueError, match="already running"):
            sup.evaluate(run, request)

        def done():
            item = jobs(run)[0]
            return (
                item
                if item["id"] == job["id"] and item["state"] in ("completed", "failed")
                else None
            )

        return wait_for(done)

    ok = evaluate(
        dict(dataset=str(test), checkpoints=["step-000001", "final"], generate=1, tokens=2)
    )
    assert ok["state"] == "completed", ok.get("error")
    scores = ok["report"]["scores"]
    assert list(scores) == ["base", "step-000001", "final"]
    assert all(x["count"] == 4 and len(x["comparisons"]) == 1 for x in scores.values())
    assert scores["step-000001"]["sha256"] != scores["final"]["sha256"]
    assert "overlaps" in evaluate(dict(dataset=str(data)))["error"]
    assert "unavailable" in evaluate(dict(checkpoints=["../other"]))["error"]
