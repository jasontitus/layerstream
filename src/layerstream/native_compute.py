"""Native tensor jobs. Rows are aligned before submission, gradients are sums.

The output head receives only supervised states after the model's final norm.
Its weight is a decoded row-major matrix, never an opaque packed checkpoint.
Workers keep the optimizer and frozen transformer out of these computations.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

_F32 = np.dtype("<f4")
_U32 = np.dtype("<u4")
_HEAD_DTYPES = {"f16": np.dtype("<f2"), "f32": _F32}


def _positive(n):
    if type(n) is not int or not 1 <= n < 2**31:
        raise ValueError("Expected a positive 32-bit tensor dimension")
    return n


def _layout(kind, spec):
    if not isinstance(spec, dict) or kind not in ("head", "lora"):
        raise ValueError("Expected a head or lora tensor spec")
    fields = {"rows", "width", "scale"}
    fields.update(("vocab", "dtype") if kind == "head" else ("out", "rank", "layer", "target"))
    if set(spec) != fields:
        raise ValueError(f"Unexpected or missing {kind} spec fields")
    n, d = _positive(spec["rows"]), _positive(spec["width"])
    scale = spec["scale"]
    if type(scale) not in (int, float) or not -3.402823466e38 <= scale <= 3.402823466e38:
        raise ValueError("Expected a finite float32 scale")
    inputs = {"x": ((n, d), _F32)}
    outputs = {"dx": ((n, d), _F32)}
    if kind == "head":
        v = _positive(spec["vocab"])
        if spec["dtype"] not in ("f16", "f32"):
            raise ValueError("Use a decoded f16 or f32 output head")
        inputs.update(weight=((v, d), _HEAD_DTYPES[spec["dtype"]]), targets=((n,), _U32))
    else:
        r, o = _positive(spec["rank"]), _positive(spec["out"])
        if (
            type(spec["layer"]) is not int
            or not 0 <= spec["layer"] < 2**31
            or not isinstance(spec["target"], str)
            or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,96}", spec["target"])
        ):
            raise ValueError("Invalid LoRA layer or projection name")
        inputs.update(a=((d, r), _F32), b=((r, o), _F32), dy=((n, o), _F32))
        outputs.update(da=inputs["a"], db=inputs["b"])
    if any(math.prod(shape) * dtype.itemsize >= 2**63 for shape, dtype in inputs.values()):
        raise ValueError("Tensor byte count exceeds supported file size")
    return inputs, outputs


def io_sizes(kind, spec):
    """Validate a protocol spec and return exact input and output byte counts."""
    inputs, outputs = _layout(kind, spec)

    def sizes(layout):
        return {name: math.prod(shape) * dtype.itemsize for name, (shape, dtype) in layout.items()}

    return sizes(inputs), sizes(outputs)


def _tile(n, d, v):
    # Bound temporary scores and weight conversions independently of vocabulary.
    return min(v, 4096, max(1, (1 << 22) // max(n, d)))


def memory_bytes(kind, spec):
    """Conservative working-set estimate excluding OS, ML runtime and evictable mmap pages."""
    ins, outs = io_sizes(kind, spec)
    n, d = spec["rows"], spec["width"]
    scratch = 128 << 20
    if kind == "head":
        t = _tile(min(n, 128), d, spec["vocab"])
        return (
            scratch
            + 4 * (ins["x"] + ins["targets"] + outs["dx"])
            + 24 * t * d
            + 48 * t * min(n, 128)
            + 48 * min(n, 128) * d
        )
    return scratch + 4 * (sum(ins.values()) + sum(outs.values())) + 32 * n * spec["rank"]


def _arrays(data, layout):
    if set(data) != set(layout):
        raise ValueError("Unexpected or missing tensor names")
    result = {}
    for name, (shape, dtype) in layout.items():
        blob = data[name]
        length = math.prod(shape) * dtype.itemsize
        if isinstance(blob, bytes):
            if len(blob) != length:
                raise ValueError(f"Wrong byte count for {name}")
            x = np.frombuffer(blob, dtype=dtype).reshape(shape)
        else:
            path = Path(blob)
            if not path.is_file() or path.stat().st_size != length:
                raise ValueError(f"Wrong byte count for {name}")
            x = np.memmap(path, mode="r", dtype=dtype, shape=shape)
        if name != "weight" and not np.isfinite(x).all():
            raise ValueError(f"Non-finite {name}")
        result[name] = x
    return result


class _Ops:
    """Share the same stable formulas across NumPy, MLX and CUDA without eager imports."""

    def __init__(self, name):
        self.name = name
        if name == "cpu":
            self.xp = np
        elif name == "mlx":
            import mlx.core as mx

            self.xp = mx
        elif name == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            self.xp = torch
        else:
            raise ValueError("Choose cpu, mlx or cuda")

    def array(self, x, *, index=False):
        xp = self.xp
        if self.name == "cuda":
            return xp.tensor(x, device="cuda", dtype=xp.int64 if index else xp.float32)
        if self.name == "mlx":
            return xp.array(np.asarray(x), dtype=xp.int32 if index else xp.float32)
        return np.asarray(x, dtype=np.int64 if index else np.float64)

    def host(self, x):
        if self.name == "cuda":
            x = x.detach().cpu().numpy()
        result = np.asarray(x, dtype=_F32)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite gradient or loss")
        return result

    def rows(self, x, *, maximum=False):
        if self.name == "cuda":
            return (self.xp.amax if maximum else self.xp.sum)(x, dim=1, keepdim=True)
        return (self.xp.max if maximum else self.xp.sum)(x, axis=1, keepdims=True)

    def gather(self, x, ids):
        idx = self.array(ids[:, None], index=True)
        if self.name == "cuda":
            return x.gather(1, idx)
        return self.xp.take_along_axis(x, idx, axis=1)


def _head(op, weight, x, targets, scale):
    """Online log-sum-exp plus the softmax-weighted mean, one vocabulary tile at a time."""
    v, d = weight.shape
    if targets.max() >= v:
        raise ValueError("Target outside head vocabulary")
    dx = np.empty(x.shape, dtype=_F32)
    loss = 0.0
    for start in range(0, len(x), 128):
        h = op.array(x[start : start + 128])
        ids = targets[start : start + 128].astype(np.int64)
        tile = _tile(len(ids), d, v)
        target_weights = np.empty((len(ids), d), dtype=weight.dtype)
        peak = mass = weighted = gold = None
        for k in range(0, v, tile):
            if isinstance(weight, np.memmap):
                # Release the mapping for each tile. Touching an entire persistent
                # mmap can inflate RSS past a worker's memory budget.
                block = np.memmap(
                    weight.filename,
                    mode="r",
                    dtype=weight.dtype,
                    offset=k * d * weight.itemsize,
                    shape=(min(tile, v - k), d),
                )
            else:
                block = weight[k : k + tile]
            if not np.isfinite(block).all():
                raise ValueError("Non-finite head weights")
            w = op.array(block)
            scores = (h @ w.T) * scale
            top = op.rows(scores, maximum=True)
            if peak is not None:
                top = op.xp.maximum(peak, top)
            e = op.xp.exp(scores - top)
            denom = op.rows(e)
            numerator = e @ w
            if peak is not None:
                correction = op.xp.exp(peak - top)
                denom = denom + mass * correction
                numerator = numerator + weighted * correction
            peak, mass, weighted = top, denom, numerator
            active = (ids >= k) & (ids < k + len(block))
            if active.any():
                target_weights[active] = block[ids[active] - k]
                part = op.gather(scores, np.where(active, ids - k, 0)) * op.array(
                    active[:, None].astype(np.float32)
                )
                gold = part if gold is None else gold + part
            if op.name == "mlx":
                # Force each tile before building the next lazy graph.
                op.xp.eval(peak, mass, weighted, *(() if gold is None else (gold,)))
        losses = op.host((peak - gold) + op.xp.log(mass))
        loss += float(losses.sum(dtype=np.float64))
        dx[start : start + len(ids)] = op.host((weighted / mass - op.array(target_weights)) * scale)
    return {"dx": dx}, {"loss": loss}


def compute(kind, spec, inputs, backend):
    """Compute protocol-v1 blobs. CPU uses double intermediates as the parity reference."""
    layout, _ = _layout(kind, spec)
    data = _arrays(inputs, layout)
    op = _Ops(backend)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if kind == "head":
                result, metrics = _head(op, **data, scale=float(spec["scale"]))
            else:
                x, dy, a, b = (op.array(data[k]) for k in ("x", "dy", "a", "b"))
                scale = float(spec["scale"])
                dz = (dy @ b.T) * scale
                result = {
                    "da": op.host(x.T @ dz),
                    "db": op.host(((x @ a).T @ dy) * scale),
                    "dx": op.host(dz @ a.T),
                }
                metrics = {}
    except FloatingPointError as exc:
        raise ValueError("Non-finite tensor computation") from exc
    return {k: v.tobytes() for k, v in result.items()}, metrics


def _checked(kind, spec, outputs, metrics):
    if not isinstance(metrics, dict) or any(
        type(v) not in (float, int) or not math.isfinite(v) for v in metrics.values()
    ):
        raise ValueError("Expected finite numerical metrics")
    if kind == "head" and ("loss" not in metrics or metrics["loss"] < 0):
        raise ValueError("Missing or negative CE loss")
    return _arrays(outputs, _layout(kind, spec)[1])


def verify_result(kind, spec, inputs, outputs, metrics, *, rtol=5e-4, atol=5e-5):
    """Recompute on the coordinator for correctness checks. This adds a full CPU pass."""
    received = _checked(kind, spec, outputs, metrics)
    ref, expected = compute(kind, spec, inputs, "cpu")
    for name, array in received.items():
        want = np.frombuffer(ref[name], dtype=_F32).reshape(array.shape)
        if not np.allclose(array, want, rtol=rtol, atol=atol):
            raise ValueError(f"Worker {name} disagrees with CPU reference")
    for name, value in expected.items():
        if not math.isclose(value, metrics[name], rel_tol=rtol, abs_tol=atol):
            raise ValueError(f"Worker {name} disagrees with CPU reference")
    return True


def _matrix(x):
    a = np.asarray(x)
    if a.ndim != 2 or not min(a.shape) or a.dtype.kind not in "fiu":
        raise ValueError("Expected a nonempty real matrix")
    a = np.ascontiguousarray(a, dtype=_F32)
    if not np.isfinite(a).all():
        raise ValueError("Expected finite float32 matrix values")
    return a


def _distribute(broker, kind, model, common, rows, fixed, rows_per_job, timeout, verify):
    """Keep a bounded window of jobs queued and assemble in input order."""
    from collections import deque
    from time import monotonic

    count = len(rows["x"])
    if any(len(a) != count for a in rows.values()):
        raise ValueError("All row tensors must have the same number of rows")
    _positive(rows_per_job)
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a finite positive timeout")
    whole = dict(common, rows=count)
    _, layout = _layout(kind, whole)
    result = {
        k: np.zeros(shape, dtype=_F32 if k == "dx" else np.float64)
        for k, (shape, _) in layout.items()
    }
    if kind == "head":
        result["loss"] = 0.0
    deadline = monotonic() + timeout
    shared = {k: broker.stage(p) for k, p in fixed.items()}
    waiting = deque()
    start = 0
    try:
        while start < count or waiting:
            while start < count and len(waiting) < 8:
                stop = min(count, start + rows_per_job)
                spec = dict(common, rows=stop - start)
                chunk = {name: a[start:stop].tobytes() for name, a in rows.items()}
                job_id = broker.submit(
                    kind=kind, model=model, spec=spec, inputs={**shared, **chunk}, pool="lan"
                )
                waiting.append((job_id, start, stop, spec, chunk))
                start = stop
            key, begin, end, spec, chunk = waiting[0]
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("Native microbatch timed out")
            blobs, metrics = broker.wait(key, timeout=remaining)
            waiting.popleft()
            arrays = _checked(kind, spec, blobs, metrics)
            if verify:
                verify_result(kind, spec, {**fixed, **chunk}, blobs, metrics)
            result["dx"][begin:end] = arrays["dx"]
            if kind == "head":
                result["loss"] += metrics["loss"]
            else:
                result["da"] += arrays["da"]
                result["db"] += arrays["db"]
    except BaseException:
        for key, *_ in waiting:
            try:
                broker.cancel(key)
            except Exception:
                # Preserve the original error and still try to cancel sibling jobs.
                continue
        raise
    if kind == "lora":
        result["da"] = _matrix(result["da"])
        result["db"] = _matrix(result["db"])
    elif not math.isfinite(result["loss"]):
        raise ValueError("Non-finite aggregate CE")
    return result


def lora_microbatch(
    broker,
    *,
    model,
    layer,
    target,
    x,
    dy,
    a,
    b,
    scale=1.0,
    rows_per_job=128,
    timeout=120,
    verify=True,
):
    """Compute adapter-only dx and summed da/db. Apply loss normalization once upstream."""
    x, dy, a, b = map(_matrix, (x, dy, a, b))
    if a.shape[0] != x.shape[1] or b.shape != (a.shape[1], dy.shape[1]):
        raise ValueError("LoRA needs x[N,D], dy[N,O], a[D,R], b[R,O]")
    spec = dict(
        width=x.shape[1], out=dy.shape[1], rank=a.shape[1], layer=layer, target=target, scale=scale
    )
    return _distribute(
        broker,
        "lora",
        model,
        spec,
        {"x": x, "dy": dy},
        {"a": a.tobytes(), "b": b.tobytes()},
        rows_per_job,
        timeout,
        verify,
    )


def head_microbatch(
    broker,
    *,
    model,
    weight,
    x,
    targets,
    dtype="f16",
    scale=1.0,
    rows_per_job=128,
    timeout=120,
    verify=True,
):
    """Stage a raw [vocab,width] head once. Return summed loss and aligned dx."""
    x = _matrix(x)
    targets = np.asarray(targets)
    path = Path(weight)
    if dtype not in ("f16", "f32") or not path.is_file():
        raise ValueError("Expected a decoded f16 or f32 head file")
    vocab, remainder = divmod(path.stat().st_size, x.shape[1] * _HEAD_DTYPES[dtype].itemsize)
    if remainder or not vocab:
        raise ValueError("Head file does not contain complete vocabulary rows")
    if (
        targets.shape != (len(x),)
        or targets.dtype.kind not in "iu"
        or targets.min() < 0
        or targets.max() >= vocab
    ):
        raise ValueError("Expected one aligned target ID per row in the head vocabulary")
    spec = dict(width=x.shape[1], vocab=vocab, dtype=dtype, scale=scale)
    return _distribute(
        broker,
        "head",
        model,
        spec,
        {"x": x, "targets": targets.astype(_U32, copy=False)},
        {"weight": path},
        rows_per_job,
        timeout,
        verify,
    )
