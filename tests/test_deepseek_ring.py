import numpy as np
import pytest

from layerstream.config import RunConfig
from layerstream.deepseek_ring import Ring, allocation


def test_ring_contract_and_numerics():
    assert allocation("1,3", 4) == (1, 3)
    for bad in ("4", "3,0,1", "1,2", "1.2,2", "1,-1,4"):
        with pytest.raises(ValueError):
            allocation(bad, 4)
    ring = Ring.__new__(Ring)
    ring.counts = (1, 3)
    grads = {"z": np.ones((2, 3), np.float32), "a": np.full((2, 1), 2, np.float32)}
    ring.gather = lambda v: np.stack([v, v * 3])
    assert not ring.reduce(grads, False)
    np.testing.assert_array_equal(grads["a"], 8)
    np.testing.assert_array_equal(grads["z"], 4)
    ring.gather = lambda v: np.stack([v, np.full_like(v, np.nan)])
    with pytest.raises(FloatingPointError):
        ring.reduce(grads, False)
    cfg = RunConfig("model", "data", "out")
    ring.gather = lambda v: np.stack([v, v])
    ring.verify(cfg, {}, grads)
    ring.gather = lambda v: np.stack([v, v ^ 1])
    with pytest.raises(ValueError, match="disagree"):
        ring.verify(cfg, {}, grads)


def test_refuse_non_ring_launch(monkeypatch):
    monkeypatch.delenv("MLX_HOSTFILE", raising=False)
    cfg = RunConfig("deepseek-v4.1-stq-1.75bpw", "data", "out", grad_accum_steps=2)
    with pytest.raises(ValueError, match="require-cache"):
        Ring(cfg, "1,1")
    cfg.require_cache = True
    with pytest.raises(ValueError, match="mlx.launch"):
        Ring(cfg, "1,1")
