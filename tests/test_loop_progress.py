import json
import runpy
from pathlib import Path

import pytest

progress = runpy.run_path(str(Path(__file__).parents[1] / "scripts/loop-progress.py"))


def test_loop_control_separate_from_stock(tmp_path):
    path = tmp_path / "log.jsonl"
    events = [
        dict(event="val", step=0, nll_by_T={"1": 5}),
        dict(event="probe_val", step=2, nll_by_T={"1": 5, "2": 1}),
        dict(
            event="val",
            step=4,
            nll_by_T={"1": 5, "2": 3, "3": 4},
            nll_t1_control=2.5,
            nll_by_T_anchor={"2": 3.5},
        ),
    ]
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    rows = progress["read_scores"](path)
    assert len(rows) == 2
    assert rows[1]["Matched T1 minus T2"] == -0.5
    assert rows[1]["T1 minus T2"] == 2
    assert rows[1]["State gain"] == 0.5
    assert rows[1]["T2 minus T3"] == -1
    html, cols = progress["render"](rows, "<trial>")
    assert "&lt;trial&gt;" in html and "State gain" in cols


def test_loop_progress_layerstream(tmp_path):
    path = tmp_path / "events.jsonl"
    row = dict(event="validation", step=4, nll_by_T={"1": 6, "2": 5}, anchor_only_t2=5.5)
    path.write_text(json.dumps(row))
    rows = progress["read_scores"](path)
    assert rows[0]["State gain"] == 0.5 and "Matched T1 minus T2" not in rows[0]
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="increasing"):
        progress["read_scores"](path)


def test_mlx_loop_starts_as_identity_but_mixer_can_learn():
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn

    from layerstream.backends.mlx_backend import _build_mlx_modules

    _, entry = _build_mlx_modules()
    layer = entry(16, entry_rank=4, seed=11)
    a = mx.arange(1, 17, dtype=mx.float32).reshape(1, 1, 16)
    s = a[..., ::-1]

    def forward(module):
        return module(a, s, pass_idx=1, total_passes=2)

    assert mx.array_equal(forward(layer), a).item()
    grad = nn.value_and_grad(layer, lambda m: mx.sum(forward(m) * a))
    _, first = grad(layer)
    assert mx.abs(first["gates"]["gm"]).item() > 0
    layer.gates.gm = mx.ones_like(layer.gates.gm) * 0.03
    _, second = grad(layer)
    assert mx.sum(mx.abs(second["mixer"]["up_proj"]["weight"])).item() > 0


def test_loop_final_report_reuses_last_step_depths():
    from layerstream.config import RunConfig
    from layerstream.evaluator import run_builtin_evaluation

    cfg = RunConfig(model="model", data="train", output_dir="out", objective="looped_sft")
    cfg.eval.loop_eval_depths = [1, 2, 3]
    data = dict(
        by_depth={str(d): {"nll": n} for d, n in [(1, 5), (2, 4), (3, 3)]},
        anchor_only_t2=4.5,
        state_gain_t2=0.5,
    )
    result = run_builtin_evaluation(
        None, None, [object()], None, cfg, include_generations=False, cached_final_depths=data
    )
    assert result["depth_sweep"]["T=2"]["nll"] == 4
    assert result["state_gain_t2"] == 0.5
    assert result["adapter"]["nll"] == 3


def test_loop_schedule_and_cli(tmp_path):
    from layerstream.cli import _build_run_config_from_args, build_parser
    from layerstream.config import RunConfig
    from layerstream.optimizations import StepRNGStreams, sample_loop_depth

    path = tmp_path / "trial.json"
    RunConfig(model="model", data="train", output_dir="out", objective="looped_sft").save(path)
    args = build_parser().parse_args(
        ["train", "--config", str(path)]
        + "--min-train-passes 4 --max-train-passes 4 "
        "--t2-prob 0 --loop-eval-depths 1 3 4 --stq-resident-gb 9".split()
    )
    cfg = _build_run_config_from_args(args)
    cfg.validate()
    assert (cfg.min_train_passes, cfg.max_train_passes, cfg.t2_prob) == (4, 4, 0)
    assert cfg.eval.loop_eval_depths == [1, 3, 4] and cfg.stq_resident_gb == 9
    for key, bad in [
        ("stq_resident_gb", -1),
        ("stq_resident_gb", float("nan")),
        ("t2_prob", 1.1),
        ("max_train_passes", 3),
        ("min_train_passes", 1),
        ("backend", "torch"),
        ("train_full_suffix", True),
    ]:
        old = getattr(cfg, key)
        setattr(cfg, key, bad)
        with pytest.raises(ValueError):
            cfg.validate()
        setattr(cfg, key, old)
    cfg.eval.loop_eval_depths = [0]
    with pytest.raises(ValueError):
        cfg.validate()

    streams = StepRNGStreams(42)

    def depths(lo, hi, p):
        return [sample_loop_depth(streams.batch_rng(i), hi, p, lo) for i in range(100)]

    assert set(depths(2, 5, 0.5)) == {2, 3, 4, 5}
    assert set(depths(2, 5, 0)) == {3, 4, 5}
    assert set(depths(4, 4, 1)) == {4}
    assert depths(2, 3, 0.5) == [
        2 if streams.batch_rng(i).random() < 0.5 else 3 for i in range(100)
    ]

    log = tmp_path / "events.jsonl"
    log.write_text(json.dumps(dict(event="validation", step=1, nll_by_T={"1": 8, "3": 3, "4": 2})))
    rows = progress["read_scores"](log)
    assert rows[0]["T3 minus T4"] == 1 and "T3 minus T4" in progress["render"](rows, "depths")[1]


def test_mlx_shared_pass_matches_individual_depths(tmp_path):
    from types import SimpleNamespace

    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn

    from layerstream.backends.mlx_backend import MLXStreamingBackend, _build_mlx_modules
    from layerstream.loss import mlx_chunked_supervised_nll_sum

    backend = object.__new__(MLXStreamingBackend)
    backend.mx = mx
    backend.inkling = None
    backend._layer_kw_qwen4 = True
    backend.lora_paths = []
    backend.spec = SimpleNamespace(num_layers=5)
    backend.boundary_layer = 1
    backend.loop_core_range = (2, 3)
    backend.container = nn.Module()
    backend.container.blocks = [1, 2, 3, 4]
    backend.container.norm = nn.RMSNorm(8)
    backend.container.head = nn.Linear(8, 5)
    _, entry = _build_mlx_modules()
    backend.workspace_entry = entry(8, entry_rank=4, max_passes=5, seed=1)
    gates = backend.workspace_entry.gates
    gates.gs_rem = mx.arange(5, dtype=mx.float32).reshape(5, 1, 1) / 5
    gates.gs = mx.ones_like(gates.gs) * 0.3
    calls = []

    def forward(block, h, mask, *, use_ckpt):
        calls.append(block)
        return mx.sin(h + block * 0.3)

    backend._run_block = forward
    h = mx.arange(24, dtype=mx.float32).reshape(1, 3, 8)
    backend._get_cached_mx = lambda *_, **_kw: h
    ex = SimpleNamespace(cache_key="a", labels=[-100, 2, 1])
    base = backend.evaluate_nll([ex], None, adapter_enabled=False)
    calls.clear()
    sweep = backend.evaluate_multi_depth_nll([ex], None, [4, 2, 1, 3, 4], cached_stock_t1=base)
    assert calls.count(1) == 1 and calls.count(4) == 4
    assert backend.container.training and sweep["by_depth"]["1"] == base
    for d in [2, 3, 4]:
        assert sweep["by_depth"][str(d)] == backend.evaluate_nll([ex], None, loop_depth=d)
    control = backend._forward_container(h, loop_passes=2, anchor_only=True)
    loss, n = mlx_chunked_supervised_nll_sum(control, ex.labels, backend.container.head)
    assert round(loss.item() / n, 6) == sweep["anchor_only_t2"]

    from layerstream.config import RunConfig

    cfg = RunConfig(
        model="model", data="train", output_dir="out", objective="looped_sft", loop_core_span="0-2"
    )
    with pytest.raises(ValueError, match="complete loop core"):
        backend.setup_suffix(1, cfg)
    other = entry(8, entry_rank=4, max_passes=4, seed=1)
    mx.save_safetensors(
        str(tmp_path / "trainable.safetensors"),
        {f"workspace_entry.gates.{k}": v for k, v in other.gates.parameters().items()},
    )
    with pytest.raises(ValueError, match="Loop gate shapes"):
        backend.load_checkpoint(tmp_path)
