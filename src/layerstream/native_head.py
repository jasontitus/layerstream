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

from .ane.runtime import ANEVocabHeadPool
from .cpu_accel import BoundaryCachePrefetcher
from .native_compute import head_microbatch
from .native_hub import MAX_INPUT, Broker


def _head_dims(head) -> tuple[int, int]:
    """Return `(vocab_size, hidden_dim)` across `STQLinear`, `nn.QuantizedLinear` (packed uint32), and `nn.Linear`."""
    import mlx.nn as nn

    if hasattr(head, "output_dims") and hasattr(head, "input_dims"):
        return int(head.output_dims), int(head.input_dims)
    if isinstance(head, nn.QuantizedLinear):
        vocab = int(head.weight.shape[0])
        hidden_dim = (int(head.weight.shape[1]) * 32) // int(head.bits)
        return vocab, hidden_dim
    return int(head.weight.shape[0]), int(head.weight.shape[1])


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


def _parity(
    head,
    selected,
    targets,
    mean,
    dx,
    chunk_tokens,
    *,
    grad_rel_tol: float = 0.02,
    grad_abs_floor: float = 1e-5,
    ce_rel_tol: float = 0.005,
    ce_abs_tol: float = 0.005,
):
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
        tolerance = grad_rel_tol * np.linalg.norm(expected, axis=1) + grad_abs_floor / count
        if not np.isfinite(error).all() or np.any(error > tolerance):
            raise ValueError("Native head hidden gradient diverged from local MLX")
    if not math.isclose(total, mean, rel_tol=ce_rel_tol, abs_tol=ce_abs_tol):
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
    vocab, _ = _head_dims(head)

    def objective(model):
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


def is_ane_head_enabled(cfg) -> bool:
    target = str(getattr(cfg, "native_target", "") or "").strip().lower()
    if target in ("ane", "ane_head"):
        return True
    return os.environ.get("LAYERSTREAM_ANE_HEAD", "0").strip().lower() in ("1", "true", "yes", "on")


def _should_verify_ane_job(backend, cfg) -> bool:
    if not getattr(cfg, "native_verify", False):
        return False
    if os.environ.get("LAYERSTREAM_ANE_VERIFY_ALL", "0").strip() == "1":
        return True
    max_canary = max(0, int(os.environ.get("LAYERSTREAM_ANE_VERIFY_STEPS", "2") or "2"))
    done = int(getattr(backend, "_ane_verified_jobs", 0))
    return done < max_canary


def _verify_ane_parity(backend, head, selected, targets, mean, dx, chunk_tokens) -> None:
    _parity(
        head,
        selected,
        targets,
        mean,
        dx,
        chunk_tokens,
        grad_rel_tol=0.05,
        grad_abs_floor=5e-4,
        ce_rel_tol=0.008,
        ce_abs_tol=0.015,
    )
    backend._ane_verified_jobs = int(getattr(backend, "_ane_verified_jobs", 0)) + 1


def _ensure_ane_head_pool(backend, head, mx) -> ANEVocabHeadPool:
    pool = getattr(backend, "_ane_head_pool", None)
    if pool is not None and getattr(backend, "_ane_offloaded_head", None) is head and not pool._closed:
        return pool
    if pool is not None:
        pool.close()
    vocab, hidden_dim = _head_dims(head)

    def _stream_tiles():
        v_off = 0
        for tile in weight_tiles(head, mx):
            mx.eval(tile)
            arr = np.ascontiguousarray(np.asarray(tile), dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != hidden_dim or not np.isfinite(arr).all():
                raise ValueError("Invalid decoded head tile during ANE pool initialization")
            yield v_off, arr
            v_off += int(arr.shape[0])

    num_w = max(1, int(os.environ.get("LAYERSTREAM_ANE_WORKERS", "2") or "2"))
    force_amx = os.environ.get("LAYERSTREAM_ANE_FORCE_AMX", "0").strip() == "1"
    pool = ANEVocabHeadPool(
        vocab_size=vocab,
        hidden_dim=hidden_dim,
        tile_iterator=_stream_tiles(),
        mode="fp16",
        include_backward=True,
        num_workers=num_w,
        force_amx=force_amx,
    )
    backend._ane_head_pool = pool
    backend._ane_offloaded_head = head
    backend._ane_verified_jobs = 0
    return pool


def _prep_supervised_positions(labels: list[int] | np.ndarray, vocab: int) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels)
    if y.ndim != 1 or y.dtype.kind not in "iu":
        raise ValueError("Expected one integer label per token")
    positions = np.flatnonzero(y[1:] != -100).astype(np.int32)
    targets = y[1:][positions]
    if len(targets) == 0 or targets.min() < 0 or targets.max() >= vocab:
        raise ValueError("Expected valid shifted supervised labels within vocabulary")
    return positions, targets.astype(np.int32)


def ane_assisted_head(backend, h, labels, weight, cfg, stats, *, use_ckpt):
    """Single-example zero-copy ANE output-head CE + dx offload (0 HTTP loopback, 0 disk staging, 1 forward pass)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    head = backend.container.head
    if tree_flatten(head.trainable_parameters()):
        raise ValueError("ANE head offload requires a frozen output head")
    vocab, _ = _head_dims(head)
    positions, targets = _prep_supervised_positions(labels, vocab)
    count = len(targets)
    indices = mx.array(positions)
    pool = _ensure_ane_head_pool(backend, head, mx)

    def objective(model):
        hidden = backend._forward_container(h, use_ckpt=use_ckpt, loop_passes=1)
        if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[1] != len(labels):
            raise ValueError("Unsupported ANE head hidden-state shape")
        actual = mx.take(hidden[0], indices, axis=0)
        if type(head).__name__ == "STQLinear":
            actual = actual.astype(mx.float32)
        selected = mx.stop_gradient(actual).astype(mx.float32)
        mx.eval(selected)
        x = np.ascontiguousarray(np.asarray(selected), dtype=np.float32)
        res = pool.eval_head_loss_and_dx(x, targets, scale=1.0)
        mean = res.loss_sum / count
        dx = res.dx / count
        if dx.shape != x.shape or not np.isfinite(dx).all() or not math.isfinite(mean):
            raise ValueError("Invalid ANE head result")
        if _should_verify_ane_job(backend, cfg):
            _verify_ane_parity(backend, head, selected, targets, mean, dx, cfg.ce_chunk_tokens)
        stats["hw_tiles"] = stats.get("hw_tiles", 0) + res.hw_tiles
        stats["amx_tiles"] = stats.get("amx_tiles", 0) + res.amx_tiles
        tangent = mx.array(dx)
        linear = mx.sum(actual.astype(mx.float32) * tangent)
        return (linear - mx.stop_gradient(linear) + mean) * weight

    loss, grads = nn.value_and_grad(backend.container, objective)(backend.container)
    mx.eval(loss, grads)
    if not math.isfinite(float(loss.item())):
        raise ValueError("Non-finite ANE head loss. No optimizer update applied.")
    finite = [mx.all(mx.isfinite(g)) for _, g in tree_flatten(grads)]
    if not finite or not mx.all(mx.stack(finite)).item():
        raise ValueError("Missing or non-finite suffix gradients")
    stats["rows"] += count
    stats["jobs"] += 1
    return loss, grads


def ane_pipelined_batch(backend, active_batch, cache, cfg, stats, *, use_ckpt):
    """Pipelined multi-example GPU-suffix || ANE-head overlap with strictly ONE forward pass per example."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_map

    denom = max(1, len(active_batch))
    limit_bytes = getattr(backend, "memory_limit_bytes", None)
    can_overlap_pair = bool(use_ckpt) and len(active_batch) >= 2
    if can_overlap_pair and limit_bytes:
        can_overlap_pair = mx.get_active_memory() <= int(0.75 * limit_bytes)

    use_pf = os.environ.get("LAYERSTREAM_PREFETCH_CACHE", "0").strip().lower() in ("1", "true", "yes", "on")
    pf = BoundaryCachePrefetcher(cache, [ex.cache_key for ex in active_batch]) if use_pf else None
    try:
        if not can_overlap_pair:
            total_loss = 0.0
            total_tokens = 0
            acc_grads = None
            for ex in active_batch:
                h_mx = backend._get_cached_mx(cache, ex.cache_key, prefetcher=pf)
                doc_w = (1.0 / math.sqrt(max(1, ex.supervised_tokens))) * 16.0 if cfg.per_doc_ce == "sqrt" else 1.0
                loss_mx, grads = ane_assisted_head(backend, h_mx, ex.labels, doc_w, cfg, stats, use_ckpt=use_ckpt)
                total_loss += float(loss_mx.item()) / float(denom)
                total_tokens += ex.supervised_tokens
                acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
            return total_loss, total_tokens, acc_grads

        head = backend.container.head
        if tree_flatten(head.trainable_parameters()):
            raise ValueError("ANE head offload requires a frozen output head")
        vocab, _ = _head_dims(head)
        pool = _ensure_ane_head_pool(backend, head, mx)
        timeout_s = float(getattr(cfg, "native_timeout", 300.0) or 300.0)

        total_loss = 0.0
        total_tokens = 0
        acc_grads = None

        for pair_start in range(0, len(active_batch), 2):
            sub_batch = active_batch[pair_start : pair_start + 2]
            if len(sub_batch) == 1:
                ex = sub_batch[0]
                h_mx = backend._get_cached_mx(cache, ex.cache_key, prefetcher=pf)
                doc_w = (1.0 / math.sqrt(max(1, ex.supervised_tokens))) * 16.0 if cfg.per_doc_ce == "sqrt" else 1.0
                loss_mx, grads = ane_assisted_head(backend, h_mx, ex.labels, doc_w, cfg, stats, use_ckpt=use_ckpt)
                total_loss += float(loss_mx.item()) / float(denom)
                total_tokens += ex.supervised_tokens
                acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
                continue

            prepped = []
            for ex in sub_batch:
                h_mx = backend._get_cached_mx(cache, ex.cache_key, prefetcher=pf)
                pos, tgt = _prep_supervised_positions(ex.labels, vocab)
                doc_w = (1.0 / math.sqrt(max(1, ex.supervised_tokens))) * 16.0 if cfg.per_doc_ce == "sqrt" else 1.0
                prepped.append((ex, h_mx, mx.array(pos), tgt, doc_w))

            def pair_objective(model, prepped=prepped):
                actuals = []
                selecteds = []
                futures = []
                try:
                    for ex, h_mx, idx_mx, tgt, _doc_w in prepped:
                        hidden = backend._forward_container(h_mx, use_ckpt=use_ckpt, loop_passes=1)
                        if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[1] != len(ex.labels):
                            raise ValueError("Unsupported ANE head hidden-state shape")
                        act = mx.take(hidden[0], idx_mx, axis=0)
                        if type(head).__name__ == "STQLinear":
                            act = act.astype(mx.float32)
                        sel = mx.stop_gradient(act).astype(mx.float32)
                        mx.eval(sel)
                        x_np = np.ascontiguousarray(np.asarray(sel), dtype=np.float32)
                        futures.append((pool.submit_head_loss_and_dx(x_np, tgt, scale=1.0), x_np.shape))
                        actuals.append(act)
                        selecteds.append(sel)

                    pair_sum = mx.array(0.0, dtype=mx.float32)
                    for (ex, _h_mx, _idx_mx, tgt, doc_w), act, sel, (fut, x_shape) in zip(
                        prepped, actuals, selecteds, futures, strict=True
                    ):
                        count = len(tgt)
                        res = fut.result(timeout=timeout_s)
                        mean = res.loss_sum / count
                        dx = res.dx / count
                        if dx.shape != x_shape or not np.isfinite(dx).all() or not math.isfinite(mean):
                            raise ValueError("Invalid ANE pipelined head result")
                        if _should_verify_ane_job(backend, cfg):
                            _verify_ane_parity(backend, head, sel, tgt, mean, dx, cfg.ce_chunk_tokens)
                        stats["hw_tiles"] = stats.get("hw_tiles", 0) + res.hw_tiles
                        stats["amx_tiles"] = stats.get("amx_tiles", 0) + res.amx_tiles
                        stats["rows"] += count
                        stats["jobs"] += 1
                        tangent = mx.array(dx)
                        linear = mx.sum(act.astype(mx.float32) * tangent)
                        pair_sum = pair_sum + (linear - mx.stop_gradient(linear) + mean) * doc_w
                    return pair_sum
                finally:
                    for fut, _sh in futures:
                        if not fut.done():
                            fut.cancel()

            loss_pair, grads_pair = nn.value_and_grad(backend.container, pair_objective)(backend.container)
            mx.eval(loss_pair, grads_pair)
            if not math.isfinite(float(loss_pair.item())):
                raise ValueError("Non-finite ANE pipelined loss. No optimizer update applied.")
            finite = [mx.all(mx.isfinite(g)) for _, g in tree_flatten(grads_pair)]
            if not finite or not mx.all(mx.stack(finite)).item():
                raise ValueError("Missing or non-finite suffix gradients")
            total_loss += float(loss_pair.item()) / float(denom)
            total_tokens += sum(ex.supervised_tokens for ex in sub_batch)
            acc_grads = grads_pair if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads_pair)

        return total_loss, total_tokens, acc_grads
    finally:
        if pf is not None:
            pf.close()
