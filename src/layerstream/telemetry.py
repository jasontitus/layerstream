"""Worker samples and phase-aware estimates. All memory counters use GiB."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import deque
from statistics import median

import psutil

GIB = 2**30
LIVE = {"running", "initializing"}


def sample_host():
    vm = psutil.virtual_memory()
    return dict(
        host_used=round((vm.total - vm.available) / GIB, 3),
        host_free=round(vm.available / GIB, 3),
        host_total=round(vm.total / GIB, 3),
        swap=round(psutil.swap_memory().used / GIB, 3),
    )


class Sampler:
    """Write separate one-writer samples even during long model loads and validation."""

    def __init__(self, directory):
        self.path = directory / "telemetry.jsonl"
        self.stop = threading.Event()
        self.phase = "initializing"
        self.backend = None
        self.device_sample = None
        self.previous = None
        self.proc = psutil.Process()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=3)

    def loop(self):
        while not self.stop.is_set():
            try:
                row = self.sample()
                with self.path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
            except (psutil.Error, OSError, RuntimeError, NotImplementedError, AttributeError):
                pass  # Monitoring must never terminate the worker.
            self.stop.wait(2)

    def sample(self):
        t = time.time()
        row = dict(
            ts=t,
            phase=self.phase,
            process_rss_gb=round(self.proc.memory_info().rss / GIB, 3),
            **sample_host(),
        )
        try:
            io = psutil.disk_io_counters()
            if io:
                if self.previous:
                    then, old = self.previous
                    for key in ("read_bytes", "write_bytes"):
                        row[key] = round(
                            max(0, getattr(io, key) - getattr(old, key))
                            / 2**20
                            / max(0.1, t - then),
                            2,
                        )
                self.previous = (t, io)
        except (psutil.Error, OSError, NotImplementedError):
            pass
        if self.device_sample:
            row.update(self.device_sample())
        b = self.backend
        if b is not None:
            if b.name == "mlx":
                row.update(
                    active_memory_gb=b.active_memory_gb(),
                    peak_memory_gb=b.peak_memory_gb(),
                    memory_limit_gb=b.memory_limit_gb(),
                )
            elif b.name == "torch" and b.device.type == "cuda":
                import torch

                row.update(
                    active_memory_gb=b.active_memory_gb(),
                    peak_memory_gb=round(torch.cuda.max_memory_allocated(b.device) / GIB, 3),
                )
        return row


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _clean(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def json_file(path, default=None):
    try:
        value = json.loads(path.read_text())
        if isinstance(value, dict):
            return _clean(value)
    except (OSError, ValueError):
        pass
    return default


class Journal:
    """Incrementally tail one file. Retain high-water marks and bounded chart history."""

    def __init__(self):
        self.offset = 0
        self.identity = None
        self.start = None
        self.items = deque(maxlen=4096)
        self.peak = 0
        self.lock = threading.RLock()

    def read(self, path):
        with self.lock:
            try:
                with path.open("rb") as f:
                    st = os.fstat(f.fileno())
                    ident = (st.st_dev, st.st_ino)
                    if self.identity != ident or self.offset > st.st_size:
                        self.start = None
                        self.items.clear()
                        self.offset = self.peak = 0
                        self.identity = ident
                    f.seek(self.offset)
                    for line in f:
                        if not line.endswith(b"\n"):
                            break
                        self.offset += len(line)
                        try:
                            e = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(e, dict) or not finite(e.get("ts")):
                            continue
                        # A partial record or a non-numeric step should not break live views.
                        if any(
                            k in e and e[k] is not None and not finite(e[k])
                            for k in (
                                "step",
                                "total_steps",
                                "completed_stages",
                                "total_stages",
                                "input_tokens",
                                "expected_input_tokens",
                                "active_memory_gb",
                                "memory_limit_gb",
                                "host_free",
                                "host_total",
                                "swap",
                            )
                        ):
                            continue
                        if self.start is None:
                            self.start = e["ts"]
                        if finite(e.get("peak_memory_gb")):
                            self.peak = max(self.peak, e["peak_memory_gb"])
                        self.items.append(_clean(e))
            except FileNotFoundError:
                return [], None, 0
            return list(self.items), self.start, self.peak


def estimate(events, status, config, now):
    """Remaining wall time. Never extrapolate training from the speed of frozen layers."""
    if status.get("state") not in LIVE:
        return None
    phase = status.get("phase")
    if phase == "precaching_frozen_layers":
        rows = [
            e
            for e in events
            if e.get("event") == "precache_progress"
            and e.get("completed_stages")
            and e.get("total_stages")
        ]
        if not rows:
            return None
        last = rows[-1]
        left = last.get("total_stages", 0) - last["completed_stages"]
        observations = [
            (b["ts"] - a["ts"]) / (b["completed_stages"] - a["completed_stages"])
            for a, b in zip(rows, rows[1:])
            if b["completed_stages"] > a["completed_stages"]
        ]
        scope = "Cache ready"
        extra = 0
    elif phase in ("training", "validating", "checkpointing"):
        rows = [
            e
            for e in events
            if e.get("event") == "train_step"
            and finite(e.get("step_sec"))
            and finite(e.get("step"))
        ]
        if not rows:
            return None
        last = rows[-1]
        final = last.get("total_steps") or config.get("steps", 0)
        left = final - last["step"]
        evaluation = config.get("eval") or {}
        unpriced = (
            evaluation.get("compare_generations")
            or evaluation.get("engine", "builtin") != "builtin"
        )
        scope = "Optimization complete" if unpriced else "Run finish"
        observations = [e["step_sec"] for e in rows[-20:]]
        # Normalize for sequence length when a representative dataset mean is known.
        lengths = [e.get("input_tokens") for e in rows[-20:]]
        mean = last.get("expected_input_tokens")
        if mean and all(lengths):
            observations = [s * (0.5 + 0.5 * mean / t) for s, t in zip(observations, lengths)]
        overhead = 0
        for event, period in (
            ("validation", (config.get("eval") or {}).get("eval_every_steps", 25)),
            ("checkpoint_saved", config.get("save_every_steps", 25)),
        ):
            period = max(1, period)
            costs = []
            processed = False
            for prev, e in zip(events, events[1:]):
                if e.get("event") != event:
                    continue
                processed |= e.get("step") == last["step"] and e["ts"] >= last["ts"]
                if prev.get("event") in ("train_step", "validation", "suffix_ready"):
                    costs.append(max(0, e["ts"] - prev["ts"]))
            step = last["step"]
            remaining = final // period - step // period + int(final % period != 0)
            if costs:
                duration = median(costs[-5:])
                if (step % period == 0 or step == final) and not processed:
                    # The step is committed before validation and checkpoint events arrive.
                    overhead += max(0, duration - (now - events[-1]["ts"]))
                overhead += duration * (remaining + int(event == "validation" and not unpriced))
        extra = overhead
    else:
        return None
    samples = [x for x in observations[-12:] if finite(x) and x > 0]
    if left < 0 or (left == 0 and not extra) or len(samples) < 2:
        return None
    center = median(samples)
    recent = sum(min(x, center * 3) for x in samples) / len(samples)
    if now - last["ts"] > max(120, 6 * center + extra):
        return None
    partial_step = (
        min(recent, max(0, now - events[-1]["ts"])) if left and phase != "validating" else 0
    )
    seconds = max(1, round(left * recent + extra - partial_step))
    confidence = "Low" if len(samples) < 5 else "Medium"
    if (
        len(samples) >= 10
        and max(samples) < 1.4 * min(samples)
        and (scope == "Cache ready" or extra)
    ):
        confidence = "High"
    return dict(
        seconds=seconds,
        finish=round(now + seconds),
        scope=scope,
        confidence=confidence,
        samples=len(samples),
        overhead=round(extra),
    )


def history(events, samples, status, config, start, peak, now=None):
    now = now or time.time()
    phase = "initializing"
    points = []
    session = 0
    idle = 0
    finished = None
    for i, e in enumerate(events):
        typ = e.get("event")
        if typ == "plan_ready":
            session = i
            if finished is not None:
                idle += max(0, e["ts"] - finished)
                finished = None
        if typ == "evaluation_complete":
            finished = e["ts"]
        phase = {
            "precache_progress": "precache",
            "train_step": "training",
            "suffix_ready": "loading",
            "validation": "validation",
            "evaluation_complete": "evaluation",
        }.get(typ, phase)
        if any(k in e for k in ("peak_memory_gb", "process_rss_gb", "active_memory_gb")):
            points.append(
                dict(
                    phase=phase,
                    **{
                        k: e[k]
                        for k in (
                            "ts",
                            "step",
                            "active_memory_gb",
                            "peak_memory_gb",
                            "process_rss_gb",
                            "memory_limit_gb",
                        )
                        if k in e
                    },
                )
            )
    points = sorted(points + samples, key=lambda p: p["ts"])
    # Preserve transient peaks in the plotted time series.
    if len(points) > 640:
        stride = math.ceil(len(points) / 320)
        compact = []
        for i in range(0, len(points), stride):
            part = points[i : i + stride]
            high = max(part, key=lambda p: p.get("active_memory_gb") or 0)
            if high is not part[-1]:
                compact.append(high)
            compact.append(part[-1])
        points = compact
    live = status.get("state") in LIVE
    end = now if live else max([status.get("updated_at") or 0] + [e["ts"] for e in events[-1:]])
    latest = points[-1] if points else {}
    limit = next((p["memory_limit_gb"] for p in reversed(points) if p.get("memory_limit_gb")), None)
    warnings = []
    if live and latest and now - latest["ts"] > 30:
        warnings.append("Telemetry is over 30 seconds old")
    if limit and peak >= limit * 0.9:
        warnings.append("Peak allocation reached 90% of the device limit")
    if samples:
        if finite(samples[-1].get("host_free")) and samples[-1]["host_free"] < max(
            1, (samples[-1].get("host_total") or 0) * 0.08
        ):
            warnings.append("Low available system memory")
        if (samples[-1].get("swap") or 0) - (
            samples[max(0, len(samples) - 30)].get("swap") or 0
        ) > 0.25:
            warnings.append("Swap use increased by over 256 MiB")
    return dict(
        points=points,
        peak=peak or None,
        limit=limit,
        alerts=warnings,
        elapsed=round(max(0, end - start - idle)) if start else None,
        eta=estimate(events[session:], status, config, now),
    )
