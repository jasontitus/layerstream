"""Supervised output-head offload for a frozen linear MLX head.

Workers receive the decoded head, supervised states and aligned target IDs.
The returned tangent is applied to the same forward pass that supplied the states.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from .native_compute import head_microbatch
from .native_hub import MAX_INPUT, Broker


def weight_tiles(head, mx):
    import mlx.nn as nn

    from .models.stq import STQLinear
    from .models.stq.decode import decode, hadamard128

    if isinstance(head, STQLinear) and not head.routed:
        # H128 is symmetric. For x S_u H M H S_v store S_v H M.T H S_u.
        for i in range(0, head.output_dims, 4096):
            tn_off = i // 16
            tn_cnt = min(4096, head.output_dims - i) // 16
            m = decode(
                head.trellis, head.decoder, tn_off=tn_off, tn_count=tn_cnt, out_dtype=mx.float32
            )
            transposed = hadamard128(hadamard128(m).T)
            yield transposed * head.suh[None, :] * head.svh[i : i + 4096, None]
    elif type(head) is nn.QuantizedLinear and "bias" not in head:
        for i in range(0, head.weight.shape[0], 4096):
            yield mx.dequantize(
                head.weight[i : i + 4096],
                head.scales[i : i + 4096],
                head.biases[i : i + 4096] if "biases" in head else None,
                group_size=head.group_size,
                bits=head.bits,
                mode=head.mode,
            ).astype(mx.float32)
    elif type(head) is nn.Linear and "bias" not in head:
        for i in range(0, head.weight.shape[0], 4096):
            yield head.weight[i : i + 4096].astype(mx.float32)
    else:
        raise ValueError(
            "Native head jobs require a frozen bias-free linear, quantized or STQ head"
        )


def stage_head(broker, head, mx):
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=broker.blobs, delete=False) as tmp:
        path = Path(tmp.name)
        try:
            for tile in weight_tiles(head, mx):
                buf = np.ascontiguousarray(np.asarray(tile), dtype="<f4")
                if (
                    buf.ndim != 2
                    or not np.isfinite(buf).all()
                    or tmp.tell() + buf.nbytes > MAX_INPUT
                ):
                    raise ValueError("Invalid decoded head or size exceeds 16 GiB")
                digest.update(buf)
                tmp.write(buf)
            if not tmp.tell():
                raise ValueError("Empty decoded head")
            tmp.close()
            dest = broker.blobs / digest.hexdigest()
            os.replace(path, dest)
            return dest
        finally:
            path.unlink(missing_ok=True)


def _parity(head, selected, targets, mean, dx, chunk_tokens):
    import mlx.core as mx
    import mlx.nn as nn

    count = len(targets)
    step = max(16, int(chunk_tokens))
    total = 0.0
    for start in range(0, count, step):
        end = start + step
        labels = mx.array(targets[start:end])

        def local_loss(z):
            scores = head(z).astype(mx.float32)
            return mx.sum(nn.losses.cross_entropy(scores, labels, reduction="none")) / count

        # Finish each graph before building the next vocabulary-sized logits block.
        ref, grad = mx.value_and_grad(local_loss)(selected[start:end])
        mx.eval(ref, grad)
        total += float(ref.item())
        expected = np.asarray(grad.astype(mx.float32)).astype(np.float64)
        error = np.linalg.norm(dx[start:end] - expected, axis=1)
        tolerance = 0.02 * np.linalg.norm(expected, axis=1) + 1e-5 / count
        if not np.isfinite(error).all() or np.any(error > tolerance):
            raise ValueError("Native head hidden gradient diverged from local MLX")
    if not math.isclose(total, mean, rel_tol=0.005, abs_tol=0.005):
        raise ValueError("Native head CE diverged from local MLX")


def assisted_head(backend, h, labels, weight, cfg, stats, *, use_ckpt):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    head = backend.container.head
    if tree_flatten(head.trainable_parameters()):
        raise ValueError("Native sharing requires a frozen output head")
    y = np.asarray(labels)
    if y.ndim != 1 or y.dtype.kind not in "iu":
        raise ValueError("Expected one integer label per token")
    positions = np.flatnonzero(y[1:] != -100).astype(np.int32)
    count = len(positions)
    targets = y[1:][positions]
    if not count or targets.min() < 0 or targets.max() >= 2**31:
        raise ValueError("Expected valid shifted supervised labels")
    targets = targets.astype(np.int32)
    indices = mx.array(positions)

    def features():
        hidden = backend._forward_container(h, use_ckpt=use_ckpt, loop_passes=1)
        if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[1] != len(labels):
            raise ValueError("Unsupported native head hidden-state shape")
        return mx.take(hidden[0], indices, axis=0)

    workspace = Path(cfg.native_workspace).expanduser().resolve()
    if (
        getattr(backend, "_offloaded_head", None) is not head
        or backend._native_broker.workspace != workspace
        or not backend._native_head_path.is_file()
    ):
        broker = Broker(workspace)
        backend._native_head_path = stage_head(broker, head, mx)
        backend._native_broker = broker
        backend._offloaded_head = head
    vocab = head.output_dims if hasattr(head, "output_dims") else head.weight.shape[0]

    def objective(model):
        # One suffix graph. Keep its differentiable states for the VJP and
        # materialize only a detached view to send to the worker.
        actual = features()
        if type(head).__name__ == "STQLinear":
            actual = actual.astype(mx.float32)
        selected = mx.stop_gradient(actual)
        x = np.asarray(selected.astype(mx.float32))
        if (
            targets.max() >= vocab
            or backend._native_head_path.stat().st_size != vocab * x.shape[-1] * 4
        ):
            raise ValueError("Decoded head dimensions or supervised labels disagree with model")
        results = head_microbatch(
            backend._native_broker,
            model=cfg.native_model,
            weight=backend._native_head_path,
            x=x,
            targets=targets,
            dtype="f32",
            rows_per_job=cfg.native_rows,
            timeout=cfg.native_timeout,
            verify=False,
        )
        mean = results["loss"] / count
        dx = results["dx"] / count
        if dx.shape != x.shape or not np.isfinite(dx).all() or not math.isfinite(mean):
            raise ValueError("Invalid native head result")
        if cfg.native_verify:
            _parity(head, selected, targets, mean, dx, cfg.ce_chunk_tokens)
        tangent = mx.array(dx)
        linear = mx.sum(actual.astype(mx.float32) * tangent)
        return (linear - mx.stop_gradient(linear) + mean) * weight

    loss, grads = nn.value_and_grad(backend.container, objective)(backend.container)
    mx.eval(loss, grads)
    if not math.isfinite(float(loss.item())):
        raise ValueError("Non-finite native loss. No optimizer update applied.")
    finite = [mx.all(mx.isfinite(g)) for _, g in tree_flatten(grads)]
    if not finite or not mx.all(mx.stack(finite)).item():
        raise ValueError("Missing or non-finite suffix gradients")
    stats["rows"] += count
    stats["jobs"] += math.ceil(count / cfg.native_rows)
    return loss, grads
