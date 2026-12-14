from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from layerstream import loop_gradients as bank


@dataclass
class Config:
    steps: int = 1
    rows_per_pass: int = 1
    rows_per_step: int = 1
    lr: float = 0.1
    lora_lr: float = 0.2
    gate_lr_mult: float = 2.0
    gm_lr_mult: float = 1.0
    lam_kl: float = 0.2
    anchor_dropout: float = 0.0
    cot_elision_prob: float = 0.0
    ret_frac: float = 0.0


def setup_run(tmp_path):
    for f in ("model/config.json", "engine/math.py", "adapter/loop.json", "row/receipt.json"):
        path = tmp_path / f
        path.parent.mkdir()
        path.write_text("1")
    args = SimpleNamespace(
        model=tmp_path / "model",
        adapter=tmp_path / "adapter",
        depth=6,
        cache=tmp_path / "cache",
        gradient_bank="populate",
    )
    model = SimpleNamespace(passes=6)
    trainer = SimpleNamespace(cfg=Config(), step=0, m=model)
    return trainer, args


def test_gradient_binding(tmp_path):
    trainer, args = setup_run(tmp_path)

    def key():
        return bank.binding(trainer, args, "model", "version", tmp_path / "engine")

    baseline = key()
    trainer.cfg = replace(trainer.cfg, rows_per_step=3, lr=0.003)
    assert key() == baseline
    trainer.cfg = replace(trainer.cfg, lam_kl=0.1)
    assert key() != baseline
    trainer.cfg = Config()
    args.depth = 1
    assert key() != baseline
    args.depth = 6
    (args.adapter / "loop.json").write_text("new weights")
    assert key() != baseline
    trainer.step = 1
    with pytest.raises(ValueError, match="initial weights"):
        key()
    trainer.step = 0
    trainer.cfg = replace(trainer.cfg, cot_elision_prob=0.1)
    with pytest.raises(ValueError, match="stochastic"):
        key()


def test_row_gradient_memo_preserves_metrics_and_refuses_misses(tmp_path):
    trainer, args = setup_run(tmp_path)

    def head(rows, metrics):
        def callback():
            metrics.append(dict(ce=np.float32(0.25)))

        return callback

    calls = []

    def compute(rows, lora, scale, fn, **opts):
        calls.append(True)
        fn()
        return [
            ({}, dict(route_flips_recompute=0, loop_grads=dict(a=np.array([3.0, 4.0], np.float32))))
        ]

    trainer._head = head
    trainer.m.rows_grads_fn = compute
    bank.install(trainer, args, "model", "version", tmp_path / "engine", lambda *a, **kw: None)

    def fetch(i, loss_start):
        metrics = []
        row = dict(entry=tmp_path / "row", id=i, input_ids=[1, 2, 3], loss_start=loss_start)
        [(_, out)] = trainer.m.rows_grads_fn([row], {}, 2.0, trainer._head([row], metrics))
        assert metrics == [dict(ce=0.25)]
        return out["loop_grads"]["a"]

    cold = fetch("a", 1)
    args.gradient_bank = "only"
    np.testing.assert_array_equal(cold, fetch("b", 1))
    with pytest.raises(ValueError, match="Missing gradient"):
        fetch("a", 2)
    assert calls == [True]
    next(args.cache.rglob("gradient.safetensors")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt"):
        fetch("a", 1)
    trainer.step = 1
    with pytest.raises(ValueError, match="state"):
        fetch("a", 1)
