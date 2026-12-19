"""Zero-GPU unit, numerical parity, SIGKILL-lifeline, and rollout-safety tests for `layerstream.ane`."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from layerstream import host_lock, native_compute
from layerstream.ane import (
    ANE_MODE_FP16,
    ANE_MODE_W8,
    ANELinearTile,
    ANERolloutController,
    ANEVocabHeadPool,
    ane_device_info,
    compile_ane_bridge,
    compute_aligned_topk_kld,
)


def test_compile_and_tile_cauchy_schwarz_extremes():
    dylib = compile_ane_bridge()
    if sys.platform == "darwin":
        assert dylib is not None and dylib.is_file()
    info = ane_device_info()
    assert isinstance(info.num_ane_cores, int)

    rng = np.random.default_rng(20261219)
    # Include unaligned N=135 (> 2 * 64 spatial tiles), zero rows, padded zero weight rows, and huge norms >> 65504!
    w = (rng.standard_normal((96, 64)) * 250.0).astype(np.float32)
    w[80:] = 0.0  # Padded zero vocab rows must never cause 0/0 NaN in W8 scale computation
    x = (rng.standard_normal((135, 64)) * 400.0).astype(np.float32)
    x[0] = 0.0
    x[64] = 0.0

    ref = x.astype(np.float64) @ w.T.astype(np.float64)

    with ANELinearTile(w, mode=ANE_MODE_FP16) as tile_fp16:
        y16 = tile_fp16.eval(x, scale=1.5)
        assert y16.shape == (135, 96)
        assert np.isfinite(y16).all()
        assert np.all(y16[0] == 0.0) and np.all(y16[64] == 0.0)
        assert np.all(y16[:, 80:] == 0.0)
        ref_scaled = ref * 1.5
        cos16 = float(np.sum(y16 * ref_scaled) / (np.linalg.norm(y16) * np.linalg.norm(ref_scaled)))
        assert cos16 > 0.99999

    with ANELinearTile(w, mode=ANE_MODE_W8) as tile_w8:
        y8 = tile_w8.eval(x, scale=0.75)
        assert y8.shape == (135, 96)
        assert np.isfinite(y8).all()
        assert np.all(y8[0] == 0.0) and np.all(y8[:, 80:] == 0.0)
        ref_scaled8 = ref * 0.75
        cos8 = float(np.sum(y8 * ref_scaled8) / (np.linalg.norm(y8) * np.linalg.norm(ref_scaled8)))
        assert cos8 > 0.9995


def test_vocab_head_zero_bias_at_high_confidence():
    """Fixes C2: When p(target) -> 1.0, dx must vanish to ~0 with zero quantization bias."""
    rng = np.random.default_rng(7)
    vocab, width = 260, 64
    w = (rng.standard_normal((vocab, width)) * 0.2).astype(np.float32)
    targets = np.array([0, 17, 63, 64, 127, 128, 190, 200, 255, 259, 42, 99], dtype=np.int32)
    # Align each hidden state strongly with its target row so logit gap > 35 -> p_target == 1.0
    w_norms_sq = np.sum(w * w, axis=1, keepdims=True)
    x = (w[targets] / np.maximum(w_norms_sq[targets], 1e-6) * 80.0).astype(np.float32)

    with ANEVocabHeadPool.from_weights(
        w, mode="fp16", include_backward=True, num_workers=2, tile_rows=64
    ) as pool:
        res = pool.eval_head_loss_and_dx(x, targets, scale=1.0)
        assert res.loss_sum < 1e-5
        max_dx = float(np.max(np.abs(res.dx)))
        assert max_dx < 1e-5, f"Expected vanishing high-confidence gradient, got max_dx={max_dx}"


def test_vocab_head_parity_against_native_compute_fp64():
    """Verify sharded 2-worker ANEVocabHeadPool matches `native_compute.compute('head', backend='cpu')`."""
    rng = np.random.default_rng(42)
    vocab, width, n_rows = 301, 64, 77
    scale = 1.15
    w_f16 = (rng.standard_normal((vocab, width)) * 0.15).astype(np.float16)
    w_f32 = w_f16.astype(np.float32)
    x = (rng.standard_normal((n_rows, width)) * 0.8).astype(np.float32)
    targets = rng.integers(0, vocab, size=(n_rows,), dtype=np.uint32)

    spec = {"rows": n_rows, "width": width, "vocab": vocab, "dtype": "f16", "scale": scale}
    ref_blobs, ref_metrics = native_compute.compute(
        "head",
        spec,
        {"x": x.tobytes(), "weight": w_f16.tobytes(), "targets": targets.tobytes()},
        backend="cpu",
    )
    ref_dx = np.frombuffer(ref_blobs["dx"], dtype=np.float32).reshape(n_rows, width)
    ref_loss = float(ref_metrics["loss"])

    with ANEVocabHeadPool.from_weights(
        w_f32, mode="fp16", include_backward=True, num_workers=2, tile_rows=64, max_rows_per_call=32
    ) as pool:
        out = pool.eval_head_loss_and_dx(x, targets.astype(np.int32), scale=scale)
        assert abs(out.loss_sum - ref_loss) / max(1.0, ref_loss) < 1e-4
        err = np.linalg.norm(out.dx - ref_dx, axis=1)
        tol = 0.005 * np.linalg.norm(ref_dx, axis=1) + 1e-5
        assert np.all(err <= tol), f"Max row error {err.max()} exceeded tolerance"


def test_sharded_teacher_topk_and_permutation_invariant_canary_kld():
    """Fixes H1: Verify sharded Top-K + gather_ids + permutation-invariant aligned Canary KLD."""
    rng = np.random.default_rng(99)
    vocab, width, n_rows, k = 523, 64, 41, 32
    w = (rng.standard_normal((vocab, width)) * 0.12).astype(np.float32)
    x = (rng.standard_normal((n_rows, width)) * 0.9).astype(np.float32)
    extra_ids = np.array([3, 250, 522], dtype=np.int32)

    logits_ref = x.astype(np.float64) @ w.T.astype(np.float64)
    mx_row = np.max(logits_ref, axis=1, keepdims=True)
    lse_ref = mx_row[:, 0] + np.log(np.sum(np.exp(logits_ref - mx_row), axis=1))
    lp_full_ref = logits_ref - lse_ref[:, None]

    # Simulate unsorted `mx.argpartition` output by randomly permuting the top-K columns per row
    part_ref = np.argpartition(-logits_ref, kth=k - 1, axis=1)[:, :k]
    perm = np.stack([rng.permutation(k) for _ in range(n_rows)], axis=0)
    idx_unsorted = np.take_along_axis(part_ref, perm, axis=1).astype(np.int32)
    lp_unsorted = np.take_along_axis(lp_full_ref, idx_unsorted, axis=1).astype(np.float32)

    with ANEVocabHeadPool.from_weights(
        w, mode="w8", include_backward=False, num_workers=2, tile_rows=128, max_rows_per_call=19
    ) as pool:
        fut = pool.submit_teacher(x, k=k, scale=1.0, gather_ids=extra_ids)
        out = fut.result(timeout=10.0)
        assert out.top_ids.shape == (n_rows, k)
        assert out.gathered_logprobs is not None and out.gathered_logprobs.shape == (n_rows, 3)
        assert np.max(np.abs(out.lse - lse_ref)) < 0.03
        assert np.max(np.abs(out.gathered_logprobs - lp_full_ref[:, extra_ids])) < 0.03

        # Probe ANE at the exact unsorted reference IDs -> KLD must be tiny (< 0.002 nats)
        probe = pool.eval_teacher(x, k=0, scale=1.0, gather_ids=idx_unsorted)
        assert probe.gathered_logprobs is not None
        mean_kld, max_kld = compute_aligned_topk_kld(lp_unsorted, probe.gathered_logprobs)
        assert mean_kld < 0.002
        assert max_kld < 0.005


def test_sigkill_parent_lifeline_terminates_workers_with_zero_orphans():
    """Fixes H2: Killing parent trainer with SIGKILL (-9) must auto-terminate sharded ANE workers via lifeline pipe."""
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    script = (
        "import json, sys, time, numpy as np\n"
        f"sys.path.insert(0, {src_root!r})\n"
        "from layerstream.ane import ANEVocabHeadPool\n"
        "w = np.ones((128, 64), dtype=np.float32) * 0.05\n"
        "pool = ANEVocabHeadPool.from_weights(w, mode='fp16', include_backward=False, num_workers=2, tile_rows=64)\n"
        "print(json.dumps([wc.proc.pid for wc in pool._workers]), flush=True)\n"
        "time.sleep(30)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert parent.stdout is not None
        line = parent.stdout.readline().strip()
        assert line, "Child test parent failed to emit worker PIDs"
        worker_pids: list[int] = json.loads(line)
        assert len(worker_pids) == 2

        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5.0)

        deadline = time.monotonic() + 3.0
        alive = list(worker_pids)
        while alive and time.monotonic() < deadline:
            still = []
            for pid in alive:
                try:
                    os.kill(pid, 0)
                    still.append(pid)
                except ProcessLookupError:
                    pass
            alive = still
            if alive:
                time.sleep(0.05)
        assert not alive, f"Orphan ANE workers survived parent SIGKILL: {alive}"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=2.0)


def test_rollout_controller_and_host_ane_lock(tmp_path: Path):
    """Fixes H4: Verify step-frozen sampling, corrupt-JSON fail-closed, canary->active->trip, and flock schedule."""
    rf = tmp_path / "ane_rollout.json"
    sf = tmp_path / "ane_status.json"
    ctrl = ANERolloutController(rollout_file=rf, status_file=sf)
    assert ctrl.sample_step(0).enabled is False
    assert ctrl.state == "disabled"

    rf.write_text(json.dumps({"enabled": True, "canary_evals": 2, "max_canary_mean_kld": 0.01}), encoding="utf-8")
    # Same step 0 must stay frozen even though file changed mid-step!
    assert ctrl.sample_step(0).enabled is False

    # Next step 1 picks up enabled=True in canary mode
    assert ctrl.sample_step(1).enabled is True
    assert ctrl.state == "canary"
    assert ctrl.record_canary(step=1, mean_kld=0.001, max_kld=0.003) is True
    assert ctrl.state == "canary"
    assert ctrl.record_canary(step=2, mean_kld=0.002, max_kld=0.004) is True
    assert ctrl.state == "active"

    status_data = json.loads(sf.read_text(encoding="utf-8"))
    assert status_data["state"] == "active" and status_data["canary_evals"] == 2

    # Corrupt JSON mid-edit fails closed without permanent trip
    rf.write_text("{truncated_json", encoding="utf-8")
    assert ctrl.sample_step(3).enabled is False
    assert not ctrl.tripped

    # Restore valid JSON, then trip circuit breaker and verify reset_epoch recovery
    rf.write_text(
        json.dumps({"enabled": True, "canary_evals": 1, "max_canary_mean_kld": 0.005, "reset_epoch": 1}),
        encoding="utf-8",
    )
    assert ctrl.sample_step(4).enabled is True
    assert ctrl.record_canary(step=4, mean_kld=0.05, max_kld=0.10) is False
    assert ctrl.tripped and ctrl.state == "tripped"

    rf.write_text(
        json.dumps({"enabled": True, "canary_evals": 1, "max_canary_mean_kld": 0.005, "reset_epoch": 2}),
        encoding="utf-8",
    )
    assert ctrl.sample_step(5).enabled is True
    assert not ctrl.tripped and ctrl.state == "canary"
    assert ctrl.record_canary(step=5, mean_kld=0.001, max_kld=0.002) is True
    assert ctrl.state == "active"

    # Switching mode ("w8" -> "fp16") must reset canary counter and re-verify before going active (fixes H6.4)
    rf.write_text(
        json.dumps(
            {
                "enabled": True,
                "mode": "fp16",
                "canary_evals": 2,
                "max_canary_mean_kld": 0.005,
                "reset_epoch": 2,
            }
        ),
        encoding="utf-8",
    )
    assert ctrl.sample_step(6).mode == "fp16"
    assert ctrl.state == "canary" and ctrl.completed_canary_evals == 0

    # Non-finite JSON constants (`Infinity` / `NaN`) must fail closed without crashing or disabling thresholds
    rf.write_text('{"enabled": true, "max_canary_mean_kld": Infinity}', encoding="utf-8")
    assert ctrl.sample_step(7).enabled is False
    assert not ctrl.tripped

    # Test flock-protected acquire_host_ane_lock on an isolated schedule file
    sched = tmp_path / "schedule.json"
    with pytest.raises(ValueError, match="safety cap"):
        with host_lock.acquire_host_ane_lock("too-big", required_ram_gb=5.0, schedule_path=sched):
            pass

    with host_lock.acquire_host_ane_lock("unit-sidecar", required_ram_gb=0.0, schedule_path=sched):
        live = host_lock.read_memory_schedule(sched)
        assert live["sessions"]["ane:unit-sidecar"]["uses_gpu"] is False
        assert live["sessions"]["ane:unit-sidecar"]["uses_ane"] is True
    after = host_lock.read_memory_schedule(sched)
    assert after["sessions"]["ane:unit-sidecar"]["status"] == "released"
    assert "ane:unit-sidecar" not in after["reservations"]


def test_live_ane_hardware_fp16_and_w8_when_accessible():
    """Zero-GPU live M5 Max / M-series ANE silicon canary (< 2 MB weights, 0 Metal buffers).

    Executes directly on `_ANEInMemoryModel` + `IOSurface` when IOKit ANE access is available
    (unsandboxed host processes), verifying `backend == 'ane_hw'` for both FP16 and W8A16 MIL graphs.
    """
    info = ane_device_info()
    if not info.has_ane:
        pytest.skip("ANE IOKit service masked by sandbox or unavailable on this host")

    assert info.num_anes >= 1
    assert info.num_ane_cores >= 8

    rng = np.random.default_rng(2026)
    w = (rng.standard_normal((128, 128)) * 0.25).astype(np.float32)
    x = (rng.standard_normal((70, 128)) * 1.2).astype(np.float32)
    ref = (x.astype(np.float64) @ w.T.astype(np.float64)).astype(np.float32)

    with ANELinearTile(w, mode=ANE_MODE_FP16) as t16:
        assert t16.backend == "ane_hw", f"Expected physical ANE hardware execution, got {t16.backend} ({t16.last_error})"
        y16 = t16.eval(x, scale=1.0)
        assert t16.backend == "ane_hw", f"ANE eval fell back to {t16.backend} ({t16.last_error})"
        cos16 = float(np.sum(y16 * ref) / (np.linalg.norm(y16) * np.linalg.norm(ref)))
        assert cos16 > 0.99995
        max_err16 = float(np.max(np.abs(y16 - ref)))
        assert max_err16 < 0.02

    with ANELinearTile(w, mode=ANE_MODE_W8) as t8:
        assert t8.backend == "ane_hw", f"Expected W8 physical ANE execution, got {t8.backend} ({t8.last_error})"
        y8 = t8.eval(x, scale=1.0)
        assert t8.backend == "ane_hw", f"W8 ANE eval fell back to {t8.backend} ({t8.last_error})"
        cos8 = float(np.sum(y8 * ref) / (np.linalg.norm(y8) * np.linalg.norm(ref)))
        assert cos8 > 0.9995

    with ANEVocabHeadPool.from_weights(
        w, mode="fp16", include_backward=True, num_workers=2, tile_rows=64
    ) as pool:
        assert pool.hw_tiles_loaded == 4  # 2 fwd + 2 bwd tiles compiled & loaded on physical ANE!
        targets = rng.integers(0, 128, size=(70,), dtype=np.int32)
        out = pool.eval_head_loss_and_dx(x, targets, scale=1.0)
        assert out.hw_tiles > 0 and out.amx_tiles == 0
        assert np.isfinite(out.dx).all() and out.loss_sum > 0.0


def test_tile_coalescing_and_large_k_dynamic_shm_chunking():
    """Fixes H1 & H4: Coalesce small streamed chunks up to `tile_rows` and dynamically chunk large-K/gather SHM."""
    rng = np.random.default_rng(123)
    vocab, width = 512, 64
    w = (rng.standard_normal((vocab, width)) * 0.1).astype(np.float32)

    # Yield 16 small 32-row chunks into a pool with tile_rows=128 -> must coalesce into 4 tiles, not 16!
    small_chunks = [(v0, w[v0 : v0 + 32]) for v0 in range(0, vocab, 32)]
    with ANEVocabHeadPool(
        vocab_size=vocab,
        hidden_dim=width,
        tile_iterator=small_chunks,
        mode="fp16",
        include_backward=False,
        num_workers=2,
        tile_rows=128,
        max_rows_per_call=32,
        force_amx=True,
    ) as pool:
        assert (pool.hw_tiles_loaded + pool.amx_tiles_loaded) == 4

        # Request k=384 + gather_ids=96 rows so bytes_per_row exceeds static 32 KB assumption and triggers dynamic chunking
        n_rows = 45
        x = (rng.standard_normal((n_rows, width)) * 0.8).astype(np.float32)
        g_ids = rng.integers(0, vocab, size=(n_rows, 96), dtype=np.int32)
        out = pool.eval_teacher(x, k=384, scale=1.0, gather_ids=g_ids)
        assert out.top_ids.shape == (n_rows, 384)
        assert out.gathered_logprobs is not None and out.gathered_logprobs.shape == (n_rows, 96)
        assert np.isfinite(out.top_logprobs).all() and np.isfinite(out.gathered_logprobs).all()


def test_quantized_linear_head_dims_unpacked_width():
    """Fixes C1: `_head_dims` must recover true unpacked `hidden_dim` from `nn.QuantizedLinear` uint32 weight."""
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    import mlx.nn as nn

    from layerstream.native_head import _head_dims

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        lin = nn.Linear(128, 96, bias=False)
        qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
        # Packed weight shape is (96, 128 * 4 // 32) == (96, 16), NOT (96, 128)
        assert tuple(qlin.weight.shape) == (96, 16)
        assert _head_dims(qlin) == (96, 128)
        assert _head_dims(lin) == (96, 128)
    finally:
        mx.set_default_device(prev)
